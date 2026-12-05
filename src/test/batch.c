// Batched decode (model_step_batch, decode lanes) against the same conversations stepped alone
// (model_step). Needs SAETTA_PACK (a Flash-family pack: Qwen4-35B-A3B, Qwen3.8-Flash-Next or the
// Coder; skipped for the others): four prompts of different lengths (four places in LICENSE, one past
// the indexer's budget and one crossing it while it decodes) are read into four conversations; each
// one's greedy tokens from model_step are the reference. The lanes are then fed those tokens (teacher
// forced, 128 steps) and every row is checked: the same argmax as model_step (another only at a
// near-tie, TOL_BATCH_ARGMAX_MARGIN), logits within TOL_BATCH_LOGITS_REL of model_step's. Runs B = 4
// together, B = 1 and B = 2, lanes joining while others decode (B = 2, 3, 4, one of them the session
// itself), lanes entering after a speculation round (the live state in a speculation slot, as the
// server joins), a lane leaving back into its session (model_step continues from it), and prints what
// verification chunks (the kernels the batch rows use) already differ from model_step by, and the
// median step times of B = 1..4 against model_step (test timing, not a benchmark).
#include "../gpu.h"
#include "../model.h"
#include "../test.h"
#include "../tokenizer.h"
#include "../tolerances.h"

#include <math.h>
#include <stdlib.h>
#include <time.h>

#define NCONV 4
#define STEPS 128
#define CAP 8192

typedef struct {
    Model *m;
    Gpu *g;
    Session *base; // its conversation buffers swap with held[i]
    Conv held[NCONV];
    int active; // the conversation in base, -1 none
    size_t vocab;
    uint32_t *prompt[NCONV];
    size_t plen[NCONV];
    uint32_t ref_tok[NCONV][STEPS + 1]; // ref_tok[i][k]: the token fed at step k
    float *ref_lg[NCONV];               // [STEPS][vocab]: logits after step k
    double max_err;
    size_t rows, argmax_ok, big; // big: rows past 1e-3
} Ctx;

static double rel_err(const float *a, const float *ref, size_t n) {
    double d = 0, mx = 0;
    for (size_t i = 0; i < n; i++) {
        double e = fabs((double)a[i] - (double)ref[i]);
        if (e > d) d = e;
        if (fabs((double)ref[i]) > mx) mx = fabs((double)ref[i]);
    }
    return mx > 0 ? d / mx : d;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}
static double median(double *v, size_t n) {
    qsort(v, n, sizeof *v, cmp_d);
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

// Conversation i into base (swapping the one there out).
static void activate(Ctx *c, int i) {
    if (c->active == i) return;
    if (c->active >= 0) session_swap_conv(c->base, &c->held[c->active]);
    session_swap_conv(c->base, &c->held[i]);
    c->active = i;
}

// Conversation i read from 0 to its prompt's end in base; the first token to feed is ref_tok[i][0].
static Err prefill(Ctx *c, int i) {
    activate(c, i);
    session_reset(c->base);
    float *lg;
    return model_prefill(c->m, c->base, c->prompt[i], c->plen[i], NULL, &lg);
}

// Checks row lg of conversation i at step k against the reference.
static void check_row(Ctx *c, int i, size_t k, const float *lg, int *failed_) {
    double e = rel_err(lg, c->ref_lg[i] + k * c->vocab, c->vocab);
    if (e > c->max_err) c->max_err = e;
    c->rows++;
    c->big += e > 1e-3;
    uint32_t am = model_argmax(lg, c->vocab);
    if (am == c->ref_tok[i][k + 1]) c->argmax_ok++;
    else
        dbg("batch: conversation %d step %zu argmax %u, model_step %u (model_step logits %.4f / %.4f, batch %.4f / %.4f)\n", i, k, am,
            c->ref_tok[i][k + 1], c->ref_lg[i][k * c->vocab + c->ref_tok[i][k + 1]], c->ref_lg[i][k * c->vocab + am],
            lg[c->ref_tok[i][k + 1]], lg[am]);
    if (e > TOL_BATCH_LOGITS_REL) dbg("batch: conversation %d step %zu logits rel err %.3g\n", i, k, e);
    EXPECT(e <= TOL_BATCH_LOGITS_REL);
    // another pick only at a near-tie of model_step's logits (TOL_BATCH_ARGMAX_MARGIN)
    const float *ref = c->ref_lg[i] + k * c->vocab;
    EXPECT(am == c->ref_tok[i][k + 1] || ref[c->ref_tok[i][k + 1]] - ref[am] <= TOL_BATCH_ARGMAX_MARGIN);
}

static void reset_stats(Ctx *c) {
    c->max_err = 0;
    c->rows = c->argmax_ok = c->big = 0;
}

// Lane schedule: conversation conv[j] starts at outer step start[j] and decodes until its STEPS
// steps are done (or until stop[j] steps). use_base[j]: it decodes in base itself, not a lane.
static void run_schedule(Ctx *c, int *failed_, const char *name, size_t n, const int *conv, const size_t *start, const size_t *stop,
                         const bool *use_base, Session **lanes) {
    reset_stats(c);
    size_t done[NCONV] = {0};
    bool live[NCONV] = {0};
    for (size_t outer = 0;; outer++) {
        bool any = false;
        for (size_t j = 0; j < n; j++)
            if (outer == start[j]) {
                EXPECT_OK(prefill(c, conv[j]));
                if (!use_base[j]) session_lane_enter(lanes[j], c->base);
                live[j] = true;
            }
        Session *ls[MODEL_BATCH_MAX];
        uint32_t toks[MODEL_BATCH_MAX];
        size_t idx[MODEL_BATCH_MAX], B = 0;
        for (size_t j = 0; j < n; j++) {
            if (!live[j]) continue;
            any = true;
            ls[B] = use_base[j] ? c->base : lanes[j];
            toks[B] = c->ref_tok[conv[j]][done[j]];
            idx[B++] = j;
        }
        if (!any) {
            bool later = false;
            for (size_t j = 0; j < n; j++) later = later || start[j] > outer;
            if (!later) break;
            continue;
        }
        float *lg[MODEL_BATCH_MAX];
        Err err = model_step_batch(c->m, ls, B, toks, lg);
        EXPECT_OK(err);
        if (err) return;
        for (size_t b = 0; b < B; b++) {
            size_t j = idx[b];
            check_row(c, conv[j], done[j], lg[b], failed_);
            done[j]++;
            if (done[j] == stop[j]) live[j] = false;
        }
    }
    dbg("batch: %s: %zu rows, argmax equal on %zu, max logits rel err %.3g, %zu rows past 1e-3\n", name, c->rows, c->argmax_ok,
        c->max_err, c->big);
}

TEST(batch_decode_matches_step) {
    const char *dir = getenv("SAETTA_PACK");
    if (!dir) SKIP("SAETTA_PACK not set (loads a model)");
    Arena arena = {0};
    Pack pack;
    EXPECT_OK(pack_open(&arena, dir, &pack));
    const ModelInfo *mi = model_info_for(&arena, &pack);
    if (!mi || mi->no_serve) SKIP("SAETTA_PACK is not a model with batched decode");
    Gpu g;
    EXPECT_OK(gpu_init(&arena, &pack, &g));
    Model *m;
    EXPECT_OK(model_load(&arena, &pack, &g, &m));
    if (model_batch_max(m) < MODEL_BATCH_MAX) {
        gpu_deinit(&g);
        SKIP("SAETTA_PACK's model has no batched decode");
    }
    Tokenizer tk;
    EXPECT_OK(tokenizer_load(&arena, dir, &tk));
    Ctx *c = calloc(1, sizeof *c);
    c->m = m;
    c->g = &g;
    c->vocab = model_info(m)->vocab;
    c->active = -1;
    EXPECT_OK(session_create_cap(m, &g, true, CAP, CAP, &c->base));
    // prompts: 23 tokens, 480, 2,030 (crosses the indexer budget of 2,048 at step 18) and 3,100
    // from LICENSE, which seldom changes (the source files did change the prompts, and so the measured
    // basis, with every edit), at four places
    static const size_t lens[NCONV] = {23, 480, 2030, 3100};
    static const size_t at[NCONV] = {0, 6000, 12000, 20000}; // bytes
    char *lic;
    size_t lic_len;
    EXPECT_OK(read_file("LICENSE", 16u << 20, &lic, &lic_len));
    for (int i = 0; i < NCONV; i++) {
        EXPECT(lic_len > at[i]);
        VecU32 ids = {0};
        EXPECT_OK(tokenizer_encode_text(&tk, str_n(lic + at[i], lic_len - at[i]), &ids));
        EXPECT(ids.len >= lens[i]);
        c->plen[i] = lens[i];
        c->prompt[i] = malloc(lens[i] * sizeof(uint32_t));
        memcpy(c->prompt[i], ids.ptr, lens[i] * sizeof(uint32_t));
        vec_free(&ids);
        EXPECT_OK(session_new_conv(c->base, &g, CAP, &c->held[i]));
    }
    free(lic);
    // the references: each conversation alone, greedy, model_step
    for (int i = 0; i < NCONV; i++) {
        activate(c, i);
        session_reset(c->base);
        float *lg;
        EXPECT_OK(model_prefill(m, c->base, c->prompt[i], c->plen[i], NULL, &lg));
        c->ref_tok[i][0] = model_argmax(lg, c->vocab);
        c->ref_lg[i] = malloc(STEPS * c->vocab * sizeof(float));
        for (size_t k = 0; k < STEPS; k++) {
            EXPECT_OK(model_step(m, c->base, c->ref_tok[i][k], &lg));
            memcpy(c->ref_lg[i] + k * c->vocab, lg, c->vocab * sizeof(float));
            c->ref_tok[i][k + 1] = model_argmax(lg, c->vocab);
        }
    }
    // the basis: verification chunks of 4 and 8 of the same tokens (the batch rows' kernels at
    // T = 4, 8) against model_step's rows
    for (size_t T = 4; T <= 8; T += 4) {
        reset_stats(c);
        for (int i = 0; i < NCONV; i++) {
            EXPECT_OK(prefill(c, i));
            for (size_t k0 = 0; k0 + T <= STEPS; k0 += T) {
                float *lg;
                EXPECT_OK(model_verify_chunk(m, c->base, c->ref_tok[i] + k0, T, &lg));
                for (size_t k = 0; k < T; k++) {
                    double e = rel_err(lg + k * c->vocab, c->ref_lg[i] + (k0 + k) * c->vocab, c->vocab);
                    if (e > c->max_err) c->max_err = e;
                    c->rows++;
                    c->big += e > 1e-3;
                    c->argmax_ok += model_argmax(lg + k * c->vocab, c->vocab) == c->ref_tok[i][k0 + k + 1];
                }
            }
        }
        dbg("batch: basis: verification chunks of %zu against model_step: %zu rows, argmax equal on %zu, max logits rel err %.3g, "
            "%zu rows past 1e-3\n",
            T, c->rows, c->argmax_ok, c->max_err, c->big);
    }
    Session *lanes[NCONV];
    for (int i = 0; i < NCONV; i++) EXPECT_OK(session_new_lane(c->base, &g, &lanes[i]));
    static const int all[NCONV] = {0, 1, 2, 3};
    static const size_t zero[NCONV] = {0}, full[NCONV] = {STEPS, STEPS, STEPS, STEPS};
    static const bool none[NCONV] = {0};
    // B = 4 from the start, every step
    run_schedule(c, failed_, "B = 4", 4, all, zero, full, none, lanes);
    for (int i = 0; i < NCONV; i++) {
        activate(c, i);
        session_lane_leave(lanes[i], c->base);
    }
    // B = 1 for 64 steps, then the lane leaves into its session and model_step continues
    {
        static const int one[1] = {2};
        static const size_t half[1] = {64};
        run_schedule(c, failed_, "B = 1", 1, one, zero, half, none, lanes);
        activate(c, 2);
        session_lane_leave(lanes[0], c->base);
        EXPECT_EQ(c->base->pos, c->plen[2] + 64);
        reset_stats(c);
        for (size_t k = 64; k < STEPS; k++) {
            float *lg;
            EXPECT_OK(model_step(m, c->base, c->ref_tok[2][k], &lg));
            check_row(c, 2, k, lg, failed_);
        }
        dbg("batch: model_step after the lane left: %zu rows, argmax equal on %zu, max logits rel err %.3g\n", c->rows, c->argmax_ok,
            c->max_err);
    }
    // B = 2
    {
        static const int two[2] = {3, 1};
        run_schedule(c, failed_, "B = 2", 2, two, zero, full, none, lanes);
        for (size_t j = 0; j < 2; j++) {
            activate(c, two[j]);
            session_lane_leave(lanes[j], c->base);
        }
    }
    // joining while others decode: 0 and 1 at the start, 2 at step 40, 3 (in the session itself, its
    // conversation active there) at step 80
    {
        static const size_t start[NCONV] = {0, 0, 40, 80};
        static const bool in_base[NCONV] = {false, false, false, true};
        run_schedule(c, failed_, "joining (B = 2, 3, 4)", 4, all, start, full, in_base, lanes);
        for (int i = 0; i < 3; i++) {
            activate(c, i);
            session_lane_leave(lanes[i], c->base);
        }
    }
    // joining after a speculation round, as the server joins: each conversation verifies its first
    // token and three drafts, the last one wrong, so two are accepted and the live recurrent state is
    // left in a speculation slot (roll); its lane enters from there and the batch goes on from step 3
    {
        reset_stats(c);
        size_t joined = 0;
        Session *in[NCONV];
        int which[NCONV];
        for (int i = 0; i < NCONV; i++) {
            EXPECT_OK(prefill(c, i));
            uint32_t d[3] = {c->ref_tok[i][1], c->ref_tok[i][2], (c->ref_tok[i][3] + 1) % (uint32_t)c->vocab};
            SpecResult sr;
            EXPECT_OK(model_spec_greedy(m, c->base, c->ref_tok[i][0], d, 3, &sr));
            if (sr.accepted != 2 || sr.next != c->ref_tok[i][3]) { // a near-tie in the chunk: not this case
                dbg("batch: after speculation: conversation %d accepted %zu, skipped\n", i, sr.accepted);
                continue;
            }
            session_lane_enter(lanes[joined], c->base);
            in[joined] = lanes[joined];
            which[joined++] = i;
        }
        EXPECT(joined >= 2);
        for (size_t k = 3; k < STEPS; k++) {
            uint32_t toks[NCONV];
            float *lgs[NCONV];
            for (size_t j = 0; j < joined; j++) toks[j] = c->ref_tok[which[j]][k];
            EXPECT_OK(model_step_batch(m, in, joined, toks, lgs));
            for (size_t j = 0; j < joined; j++) check_row(c, which[j], k, lgs[j], failed_);
        }
        for (size_t j = 0; j < joined; j++) {
            activate(c, which[j]);
            session_lane_leave(in[j], c->base);
        }
        dbg("batch: after speculation (B = %zu): %zu rows, argmax equal on %zu, max logits rel err %.3g, %zu rows past 1e-3\n",
            joined, c->rows, c->argmax_ok, c->max_err, c->big);
    }
    // timing (not a benchmark): median ms per pass over 64 steps, model_step alone and B = 1..4
    {
        enum { NT = 64 };
        double t[NT], med[MODEL_BATCH_MAX + 1];
        EXPECT_OK(prefill(c, 0));
        float *lg;
        uint32_t tok = c->ref_tok[0][0];
        for (size_t k = 0; k < NT; k++) {
            double t0 = now_ms();
            EXPECT_OK(model_step(m, c->base, tok, &lg));
            t[k] = now_ms() - t0;
            tok = model_argmax(lg, c->vocab);
        }
        med[0] = median(t, NT);
        for (size_t B = 1; B <= MODEL_BATCH_MAX; B++) {
            uint32_t toks[MODEL_BATCH_MAX];
            for (size_t j = 0; j < B; j++) {
                EXPECT_OK(prefill(c, (int)j));
                session_lane_enter(lanes[j], c->base);
                toks[j] = c->ref_tok[j][0];
            }
            float *lgs[MODEL_BATCH_MAX];
            for (size_t k = 0; k < NT; k++) {
                double t0 = now_ms();
                EXPECT_OK(model_step_batch(m, lanes, B, toks, lgs));
                t[k] = now_ms() - t0;
                for (size_t j = 0; j < B; j++) toks[j] = model_argmax(lgs[j], c->vocab);
            }
            med[B] = median(t, NT);
            for (size_t j = 0; j < B; j++) {
                activate(c, (int)j);
                session_lane_leave(lanes[j], c->base);
            }
        }
        dbg("batch: timing (median of %d passes, prompts of 23 / 480 / 2,030 / 3,100 tokens):\n", NT);
        dbg("batch:   model_step   %7.2f ms/pass  %7.1f tok/s\n", med[0], 1e3 / med[0]);
        for (size_t B = 1; B <= MODEL_BATCH_MAX; B++)
            dbg("batch:   B = %zu        %7.2f ms/pass  %7.1f tok/s together\n", B, med[B], 1e3 * (double)B / med[B]);
    }
    for (int i = 0; i < NCONV; i++) {
        session_free_lane(lanes[i]);
        free(c->prompt[i]);
        free(c->ref_lg[i]);
    }
    free(c);
    gpu_deinit(&g);
    arena_reset(&arena);
}
