// Inkling 2 Mini at long contexts, the engine against itself (no oracle reaches these lengths).
// Off in a plain `make test`: it runs with SAETTA_TEST_LONG=1, SAETTA_PACK=<Inkling pack> and
// SAETTA_INK_LONG_IDS (a whitespace-separated file of token ids, repeated to the length), at
// SAETTA_INK_LONG tokens (default and at most 65536; longer contexts are a manual run at release).
// The prompt is read three ways on f16-KV sessions:
//   A: prompt chunks of 256 tokens (the default prefill);
//   B: chunks of 200 (SAETTA_INK_PCH), so chunk boundaries and the ring wraps fall elsewhere;
//   C: chunks of 256 up to the last 32 tokens, then those 32 one at a time (the decode kernels);
// and the last token's distributions must agree: KL(A||B), KL(A||C) at most TOL_PREFILL_FAST_KL
// and the same argmax. Times per path go to stderr. Skipped without the variables.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "../gpu.h"
#include "../model.h"
#include "../test.h"
#include "../tolerances.h"

static double kl_last(const float *ref, const float *eng, size_t n) {
    double mr = -INFINITY, me = -INFINITY, zr = 0, ze = 0, d = 0;
    for (size_t i = 0; i < n; i++) mr = fmax(mr, ref[i]), me = fmax(me, eng[i]);
    for (size_t i = 0; i < n; i++) zr += exp((double)ref[i] - mr), ze += exp((double)eng[i] - me);
    for (size_t i = 0; i < n; i++) {
        const double lp = (double)ref[i] - mr - log(zr), lq = (double)eng[i] - me - log(ze);
        d += exp(lp) * (lp - lq);
    }
    return d;
}

TEST(ink_long_self_consistency) {
    const char *dir = getenv("SAETTA_PACK"), *nv = getenv("SAETTA_INK_LONG"), *idf = getenv("SAETTA_INK_LONG_IDS");
    const char *on = getenv("SAETTA_TEST_LONG");
    if (!on || strcmp(on, "1") != 0 || !dir || !idf) SKIP("SAETTA_TEST_LONG=1, SAETTA_PACK and SAETTA_INK_LONG_IDS not set");
    const size_t N = MIN(nv ? (size_t)strtoull(nv, NULL, 10) : 65536, (size_t)65536);
    EXPECT(N > 64);
    Arena a = {0};
    char *text;
    size_t len;
    EXPECT_OK(read_file(idf, 1u << 30, &text, &len));
    VEC(uint32_t) src = {0};
    for (char *p = text, *e; p < text + len; p = e) {
        unsigned long v = strtoul(p, &e, 10);
        if (e == p) break;
        vec_push(&src, (uint32_t)v);
    }
    free(text);
    EXPECT(src.len > 0);
    uint32_t *toks = ARENA_ARRAY(&a, uint32_t, N);
    for (size_t i = 0; i < N; i++) toks[i] = src.ptr[i % src.len];
    Pack pack;
    EXPECT_OK(pack_open(&a, dir, &pack));
    Gpu g;
    EXPECT_OK(gpu_init(&a, &pack, &g));
    Model *m;
    EXPECT_OK(model_load(&a, &pack, &g, &m));
    const ModelInfo *mi = model_info(m);
    const size_t V = mi->vocab, cap = ALIGN_UP(N + 64, SESSION_CTX_ALIGN);
    float *la = ARENA_ARRAY(&a, float, V), *lb = ARENA_ARRAY(&a, float, V), *lc = ARENA_ARRAY(&a, float, V);
    float *lg;
    Session *s;
    EXPECT_OK(session_create_cap(m, &g, true, cap, cap, &s));
    double t0 = now_s();
    EXPECT_OK(model_prefill(m, s, toks, N, NULL, &lg));
    memcpy(la, lg, V * 4);
    double ta = now_s() - t0;
    double tb = 0;
    {
        session_reset(s);
        setenv("SAETTA_INK_PCH", "200", 1);
        t0 = now_s();
        Err e = model_prefill(m, s, toks, N, NULL, &lg);
        unsetenv("SAETTA_INK_PCH");
        EXPECT_OK(e);
        memcpy(lb, lg, V * 4);
        tb = now_s() - t0;
    }
    session_reset(s);
    t0 = now_s();
    EXPECT_OK(model_prefill(m, s, toks, N - 32, NULL, &lg));
    double tc0 = now_s() - t0;
    t0 = now_s();
    for (size_t i = N - 32; i < N; i++) EXPECT_OK(model_step(m, s, toks[i], &lg));
    memcpy(lc, lg, V * 4);
    double tc1 = now_s() - t0;
    const double kab = kl_last(la, lb, V), kac = kl_last(la, lc, V);
    const uint32_t xa = model_argmax(la, V), xb = model_argmax(lb, V), xc = model_argmax(lc, V);
    dbg("ink_long %zu tokens: prefill 256-chunks %.1f s (%.0f tok/s), 200-chunks %.1f s; %zu + 32 decode steps %.1f s + %.1f s "
        "(%.1f tok/s at the end)\n",
        N, ta, (double)N / ta, tb, N - 32, tc0, tc1, 32.0 / tc1);
    dbg("ink_long %zu tokens: KL(A||B) %.3g, KL(A||C) %.3g, argmax %u %u %u\n", N, kab, kac, xa, xb, xc);
    EXPECT(kab <= TOL_PREFILL_FAST_KL && kac <= TOL_PREFILL_FAST_KL);
    EXPECT(xa == xb && xa == xc);
    vec_free(&src);
}

// Speculative decoding with the DSpark drafter against plain decoding: with SAETTA_PACK=<Inkling
// pack> and the drafter found (src/inkling.c ds_load) and SAETTA_INK_LONG_IDS (the prompt: its
// first 2048 tokens), 200 greedy tokens both ways must be identical, token for token (the
// verification chunk computes each token with the same bits as decode, and only accepted rows are
// committed). Then session_roll_to into the last verification chunk and decoding on from there
// must give the plain run's tokens again (the rings and conv states restored exactly).
static uint32_t pick_greedy(void *ctx, const float *row, bool has_draft, uint32_t draft) {
    (void)has_draft, (void)draft;
    return model_argmax(row, *(const size_t *)ctx);
}

TEST(ink_dspark_greedy_equal) {
    const char *dir = getenv("SAETTA_PACK"), *idf = getenv("SAETTA_INK_LONG_IDS");
    if (!dir || !idf) SKIP("SAETTA_PACK and SAETTA_INK_LONG_IDS not set");
    Arena a = {0};
    char *text;
    size_t len;
    EXPECT_OK(read_file(idf, 1u << 30, &text, &len));
    VEC(uint32_t) src = {0};
    for (char *p = text, *e; p < text + len && src.len < 2048; p = e) {
        unsigned long v = strtoul(p, &e, 10);
        if (e == p) break;
        vec_push(&src, (uint32_t)v);
    }
    free(text);
    // SAETTA_TEST_REPEAT=1: the first 1024 tokens, then their first 512 again (a continuation the
    // drafter should mostly copy)
    if (getenv("SAETTA_TEST_REPEAT") && src.len >= 1024) {
        src.len = 1024;
        for (size_t i = 0; i < 512; i++) vec_push(&src, src.ptr[i]);
    }
    Pack pack;
    EXPECT_OK(pack_open(&a, dir, &pack));
    Gpu g;
    EXPECT_OK(gpu_init(&a, &pack, &g));
    Model *m;
    EXPECT_OK(model_load(&a, &pack, &g, &m));
    if (!model_has_mtp(m)) SKIP("no DSpark drafter downloaded (saetta download inkling-dspark)");
    size_t V = model_info(m)->vocab;
    enum { NG = 200 };
    uint32_t plain[NG + 1], spec[NG + 1];
    Session *s;
    EXPECT_OK(session_create_cap(m, &g, true, 4096, 4096, &s));
    float *lg;
    // plain
    EXPECT_OK(model_prefill(m, s, src.ptr, src.len, NULL, &lg));
    uint32_t t = model_argmax(lg, V);
    double t0 = now_s();
    for (size_t i = 0; i < NG; i++) {
        plain[i] = t;
        EXPECT_OK(model_step(m, s, t, &lg));
        t = model_argmax(lg, V);
    }
    plain[NG] = t;
    const double tp = now_s() - t0;
    // speculative: drafts from the drafter, verified in chunks
    session_reset(s);
    EXPECT_OK(model_prefill(m, s, src.ptr, src.len, NULL, &lg));
    t = model_argmax(lg, V);
    size_t n = 0, passes = 0, acc = 0;
    const char *kde = getenv("SAETTA_TEST_DRAFTS");
    const size_t kd = kde ? (size_t)atoi(kde) : KMAX - 1;
    double tdraft = 0, tver = 0;
    size_t hist[KMAX] = {0};
    t0 = now_s();
    while (n < NG) {
        uint32_t drafts[KMAX], nd = 0;
        size_t ndr = 0;
        const double d0 = now_s();
        EXPECT_OK(model_draft_mtp(m, s, t, kd, drafts, &ndr));
        tdraft += now_s() - d0;
        nd = (uint32_t)ndr;
        passes++;
        if (nd == 0) {
            spec[n++] = t;
            EXPECT_OK(model_step(m, s, t, &lg));
            t = model_argmax(lg, V);
            continue;
        }
        SpecResult r;
        const double v0 = now_s();
        EXPECT_OK(model_spec_verify(m, s, t, drafts, nd, pick_greedy, &V, &r));
        tver += now_s() - v0;
        spec[n++] = t;
        for (size_t i = 0; i < r.accepted && n < NG; i++) spec[n++] = drafts[i];
        acc += r.accepted;
        hist[r.accepted]++;
        t = r.next;
    }
    const double ts = now_s() - t0;
    size_t same = 0;
    while (same < NG && spec[same] == plain[same]) same++;
    dbg("ink_dspark: %d tokens, plain %.1f tok/s, speculative %.1f tok/s (%zu passes, %.2f drafts accepted per pass, draft %.1f ms, "
        "verify %.1f ms per pass); equal for %zu\n",
        NG, NG / tp, NG / ts, passes, (double)acc / (double)passes, 1e3 * tdraft / passes, 1e3 * tver / passes, same);
    dbg("ink_dspark: accepted per pass 0..7:");
    for (size_t i = 0; i < KMAX; i++) dbg(" %zu", hist[i]);
    dbg("\n");
    EXPECT_EQ(same, NG);
    // roll back into the last verification chunk and decode on: the plain tokens again
    const size_t pos = s->pos, base = src.len;
    if (s->chunk_t > 1) {
        const size_t p = s->chunk_pos0 + 1;
        EXPECT(session_roll_to(s, p, NULL));
        t = plain[p - base];
        for (size_t i = p - base; i < NG; i++) {
            EXPECT_EQ(t, plain[i]);
            EXPECT_OK(model_step(m, s, t, &lg));
            t = model_argmax(lg, V);
        }
        dbg("ink_dspark: rolled back from %zu to %zu, plain tokens again\n", pos, p);
    }
    vec_free(&src);
}

// ---- speculative decoding is exact: every verification against plain decoding, bit for bit ----
//
// Runs in `SAETTA_PACK=<Inkling pack> make test` (skipped for other packs) on a self-generated
// prompt (pseudo-random ids repeating with period 200, so prompt lookup finds copies). Two
// sessions read the same tokens: A decodes plainly, B speculates; at probe positions (1000: the
// 1024 ring wrap; 2290: queries of one chunk on different split counts; 5100: past 4K and the
// wrap at 5120) A decodes 48 greedy tokens, B reaches the same 48 with a schedule of single
// steps, the DSpark drafter's drafts (depth 1..7), prompt-lookup drafts, the right tokens (all
// accepted, then a rollback 2..7 deep, then a verification chunk again) and the right tokens
// with one wrong. Every logits row a verification returns for an accepted position, and every
// single step, must equal A's row at that position bit for bit (FNV-1a over the floats), on
// f16 and f32 caches.
#include "../spec.h"

typedef struct {
    size_t V, n;
    uint64_t got[KMAX];
} RowHash;

static uint64_t row_hash(const float *row, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t *b = (const uint8_t *)row;
    for (size_t i = 0; i < n * 4; i++) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

static uint32_t pick_hash(void *ctx, const float *row, bool has_draft, uint32_t draft) {
    (void)has_draft, (void)draft;
    RowHash *h = ctx;
    h->got[h->n++] = row_hash(row, h->V);
    return model_argmax(row, h->V);
}

enum { SPX_G = 48 };
typedef struct {
    size_t rows, mism, depth_seen[KMAX], wrap_verify, wrap_rollback, drafter, lookup, verifies;
} SpxStats;

// One probe at A's position Q (A and B hold the same tokens; t0 the token after them): both end
// at Q + SPX_G + 8 with the same tokens, B's rows checked against A's.
static void spx_probe(Model *m, Session *A, Session *B, Lookup *lk, size_t V, uint32_t t0, SpxStats *st, uint64_t *step,
                      int *failed_) {
    uint32_t ptok[SPX_G + 9];
    uint64_t hA[SPX_G + 8];
    float *lg;
    const size_t Q = A->pos;
    ptok[0] = t0;
    for (size_t i = 0; i < SPX_G + 8; i++) {
        EXPECT_OK(model_step(m, A, ptok[i], &lg));
        hA[i] = row_hash(lg, V);
        ptok[i + 1] = model_argmax(lg, V);
    }
    size_t i = 0;
    uint32_t x = ptok[0];
    bool wrap_done = false;
    while (i < SPX_G) {
        const uint64_t s = (*step)++;
        const size_t pos = Q + i, wrap = (pos / 1024 + 1) * 1024;
        const bool at_wrap = !wrap_done && wrap <= pos + 7; // a chunk of 8 from here crosses the wrap
        int kind = at_wrap ? 3 : (int)(s % 5);
        uint32_t dr[KMAX];
        size_t nd = 0;
        if (kind == 1) {
            EXPECT_OK(model_draft_mtp(m, B, x, 1 + s % 7, dr, &nd));
            st->drafter += nd > 0;
        } else if (kind == 2) {
            nd = lookup_draft(lk, dr, 1 + s % 7);
            st->lookup += nd > 0;
        } else if (kind >= 3) {
            nd = kind == 3 ? KMAX - 1 : 2 + s % 6; // all 7 right (then a rollback), or 2..7 with one wrong
            for (size_t j = 0; j < nd; j++) dr[j] = ptok[i + 1 + j];
            if (kind == 4) dr[s % nd] = (dr[s % nd] + 1) % (uint32_t)V; // one wrong
        }
        if (nd == 0) {
            EXPECT_OK(model_step(m, B, x, &lg));
            st->rows++;
            st->mism += row_hash(lg, V) != hA[i];
            x = ptok[++i];
            continue;
        }
        RowHash h = {.V = V};
        SpecResult r;
        EXPECT_OK(model_spec_verify(m, B, x, dr, nd, pick_hash, &h, &r));
        st->verifies++;
        EXPECT_EQ(h.n, r.accepted + 1);
        for (size_t j = 0; j <= r.accepted; j++) {
            st->rows++;
            st->mism += h.got[j] != hA[i + j];
        }
        if (wrap <= pos + nd) st->wrap_verify++;
        EXPECT_EQ(r.next, ptok[i + r.accepted + 1]);
        i += r.accepted + 1;
        x = r.next;
        if (kind == 3) {
            // all right: roll back 2..7 rows (at a wrap: to just after x, the wrap's row undone),
            // and the next pass verifies from there
            EXPECT_EQ(r.accepted, nd);
            const size_t end = B->pos, p = at_wrap ? pos + 1 : end - (2 + (s / 5) % 6);
            EXPECT(session_roll_to(B, p, NULL));
            EXPECT_EQ(B->pos, p);
            st->depth_seen[end - p]++;
            if (at_wrap) {
                wrap_done = true;
                st->wrap_rollback++;
            }
            i = p - Q;
            x = ptok[i];
        }
    }
    for (; i < SPX_G + 8; i++) {
        EXPECT_OK(model_step(m, B, ptok[i], &lg));
        st->rows++;
        st->mism += row_hash(lg, V) != hA[i];
    }
    EXPECT_EQ(B->pos, A->pos);
    for (size_t j = 0; j < SPX_G + 8; j++) lookup_push(lk, ptok[j]);
}

TEST(ink_spec_exact) {
    const char *dir = getenv("SAETTA_PACK");
    if (!dir) SKIP("SAETTA_PACK not set");
    Arena a = {0};
    Pack pack;
    EXPECT_OK(pack_open(&a, dir, &pack));
    Gpu g;
    EXPECT_OK(gpu_init(&a, &pack, &g));
    Model *m;
    EXPECT_OK(model_load(&a, &pack, &g, &m));
    if (model_info(m)->chat != CHAT_INKLING) SKIP("not an Inkling pack");
    const size_t V = model_info(m)->vocab;
    enum { NP = 5100 };
    static uint32_t prompt[NP], block[200];
    uint64_t lcg = 12345;
    for (size_t i = 0; i < 200; i++) {
        lcg = lcg * 6364136223846793005ull + 1442695040888963407ull;
        block[i] = 1000 + (uint32_t)((lcg >> 33) % 90000);
    }
    for (size_t i = 0; i < NP; i++) prompt[i] = block[i % 200];
    SpxStats st = {0};
    uint64_t step = 0;
    const double t0 = now_s();
    for (int half = 1; half >= 0; half--) {
        static const size_t probes_h[] = {1000, 2290, 5100}, probes_f[] = {1000, 2290};
        const size_t *pr = half ? probes_h : probes_f, np = half ? 3 : 2;
        Session *A, *B;
        EXPECT_OK(session_create_cap(m, &g, half, 6144, 6144, &A));
        EXPECT_OK(session_create_cap(m, &g, half, 6144, 6144, &B));
        Lookup lk = {0};
        for (size_t k = 0; k < np; k++) {
            const size_t from = A->pos, n = pr[k] - from;
            float *la, *lb;
            EXPECT_OK(model_prefill(m, A, prompt + from, n, NULL, &la));
            const uint64_t ha = row_hash(la, V);
            const uint32_t t = model_argmax(la, V);
            EXPECT_OK(model_prefill(m, B, prompt + from, n, NULL, &lb));
            EXPECT_EQ(row_hash(lb, V), ha);
            for (size_t j = 0; j < n; j++) lookup_push(&lk, prompt[from + j]);
            spx_probe(m, A, B, &lk, V, t, &st, &step, failed_);
            if (*failed_) return;
        }
        lookup_free(&lk);
    }
    dbg("ink_spec_exact: %zu rows checked bit for bit (%zu verification chunks: %zu with drafter drafts, %zu with prompt-lookup "
        "drafts, %zu across a ring wrap), %zu different; rollbacks by depth 2..7:",
        st.rows, st.verifies, st.drafter, st.lookup, st.wrap_verify, st.mism);
    for (size_t d = 2; d < KMAX; d++) dbg(" %zu", st.depth_seen[d]);
    dbg(", %zu across a wrap; drafter %s; %.1f s\n", st.wrap_rollback, model_has_mtp(m) ? "loaded" : "not loaded", now_s() - t0);
    EXPECT_EQ(st.mism, 0);
    for (size_t d = 2; d < KMAX; d++) EXPECT(st.depth_seen[d] > 0);
    EXPECT(st.wrap_verify > 0 && st.wrap_rollback > 0 && st.lookup > 0);
    if (model_has_mtp(m)) EXPECT(st.drafter > 0);
}

// A restore point at the prompt's end (ck[0], saved as the server saves it, before the reply)
// survives the reply: after 1100 generated tokens (past a ring wrap) and the reply's restore point
// (ck[1]), a prompt that shares the first prompt but not the reply restarts at ck[0], and the
// logits it reads equal, bit for bit, those of a fresh session reading the same tokens split at
// the same position. Needs SAETTA_PACK (an Inkling pack).
TEST(ink_restore_prompt_end_exact) {
    const char *dir = getenv("SAETTA_PACK");
    if (!dir) SKIP("SAETTA_PACK not set");
    Arena a = {0};
    Pack pack;
    EXPECT_OK(pack_open(&a, dir, &pack));
    Gpu g;
    EXPECT_OK(gpu_init(&a, &pack, &g));
    Model *m;
    EXPECT_OK(model_load(&a, &pack, &g, &m));
    if (model_info(m)->chat != CHAT_INKLING) SKIP("not an Inkling pack");
    const size_t V = model_info(m)->vocab;
    enum { NA = 3000, NX = 600, NG = 1100 };
    static uint32_t p[NA + NX], all[NA + NG];
    uint64_t lcg = 777;
    for (size_t i = 0; i < NA + NX; i++) {
        lcg = lcg * 6364136223846793005ull + 1442695040888963407ull;
        p[i] = 1000 + (uint32_t)((lcg >> 33) % 90000);
    }
    Session *A, *F;
    EXPECT_OK(session_create_cap(m, &g, true, 8192, 8192, &A));
    EXPECT_OK(session_create_cap(m, &g, true, 8192, 8192, &F));
    float *lg;
    // the first request: its prompt to NA - 1, ck[0], its last token, the reply, ck[1]
    EXPECT_OK(model_prefill(m, A, p, NA - 1, NULL, &lg));
    EXPECT_OK(session_save_checkpoint(A, p, NA - 1));
    A->ck[0].next = p[NA - 1];
    A->ck[0].has_next = true;
    EXPECT_OK(model_prefill(m, A, p + NA - 1, 1, NULL, &lg));
    memcpy(all, p, NA * sizeof(uint32_t));
    for (size_t i = 0; i < NG; i++) {
        all[NA + i] = model_argmax(lg, V);
        if (i + 1 < NG) EXPECT_OK(model_step(m, A, all[NA + i], &lg));
    }
    EXPECT_EQ(A->pos, (size_t)NA + NG - 1);
    EXPECT_OK(session_save_checkpoint_at(A, 1, all, NA + NG - 1));
    EXPECT_EQ(A->ck[0].tokens.len, (size_t)NA - 1);
    // a prompt that extends the reply continues the live state
    EXPECT_EQ(session_reusable(A, all, NA + NG), (size_t)NA + NG - 1);
    // the next prompt: the first one, then other tokens (the reply sent back otherwise)
    EXPECT_EQ(session_reusable(A, p, NA + NX), (size_t)NA - 1);
    session_restore(A);
    EXPECT_EQ(A->pos, (size_t)NA - 1);
    EXPECT_EQ(A->ck[1].tokens.len, 0);
    float *la, *lf;
    EXPECT_OK(model_prefill(m, A, p + NA - 1, NX, NULL, &la));
    const uint64_t ha = row_hash(la, V);
    EXPECT_OK(model_prefill(m, F, p, NA - 1, NULL, &lf));
    EXPECT_OK(model_prefill(m, F, p + NA - 1, NX, NULL, &lf));
    EXPECT_EQ(row_hash(lf, V), ha);
    // and decoding on from there agrees too
    uint32_t t = model_argmax(la, V);
    EXPECT_EQ(model_argmax(lf, V), t);
    for (int i = 0; i < 64; i++) {
        EXPECT_OK(model_step(m, A, t, &la));
        const uint64_t h = row_hash(la, V);
        EXPECT_OK(model_step(m, F, t, &lf));
        EXPECT_EQ(row_hash(lf, V), h);
        t = model_argmax(la, V);
    }
}

// Checkpoints at message boundaries: a prompt read with cuts at 1536 and 3072 (multiples of 256,
// as the server snaps them) saves a checkpoint at each, as the server's hook does; a fork that
// leaves it after 3072 restarts at the own checkpoint, and another conversation starts from the
// checkpoint at 1536 copied from the first (session_start_from). Each then reads its new tokens,
// and the logits and 32 decode steps equal, bit for bit, those of a fresh session reading the same
// prompt from 0 in plain 2048-token chunks (model_prefill: no cut there at all).
typedef struct {
    Session *s;
    Gpu *g;
    const uint32_t *ids;
    const size_t *cuts;
    size_t ncuts;
} PtHook;
static Err pt_hook_done(void *ctx, size_t pos) {
    PtHook *h = ctx;
    for (size_t i = 0; i < h->ncuts; i++)
        if (h->cuts[i] == pos) return session_save_point(h->s, h->g, h->ids, pos, true);
    return OK;
}
static Err pt_read(Model *m, Session *s, Gpu *g, const uint32_t *ids, size_t from, size_t to, const size_t *cuts, size_t ncuts,
                   float **lg) {
    PtHook h = {s, g, ids, cuts, ncuts};
    PrefillHook ph = {&h, cuts, ncuts, pt_hook_done};
    return model_prefill_with(m, s, ids + from, to - from, NULL, &ph, lg);
}
static void pt_same_on(Model *m, Session *a, Session *b, const float *la, const float *lb, size_t V, int *failed_) {
    EXPECT_EQ(row_hash(lb, V), row_hash(la, V));
    uint32_t t = model_argmax(la, V);
    float *xa, *xb;
    for (int i = 0; i < 32; i++) {
        EXPECT_OK(model_step(m, a, t, &xa));
        EXPECT_OK(model_step(m, b, t, &xb));
        EXPECT_EQ(row_hash(xb, V), row_hash(xa, V));
        t = model_argmax(xa, V);
    }
}
TEST(ink_points_restart_exact) {
    const char *dir = getenv("SAETTA_PACK");
    if (!dir) SKIP("SAETTA_PACK not set");
    Arena a = {0};
    Pack pack;
    EXPECT_OK(pack_open(&a, dir, &pack));
    Gpu g;
    EXPECT_OK(gpu_init(&a, &pack, &g));
    Model *m;
    EXPECT_OK(model_load(&a, &pack, &g, &m));
    if (model_info(m)->chat != CHAT_INKLING) SKIP("not an Inkling pack");
    const size_t V = model_info(m)->vocab;
    enum { NP = 5000, NX = 800, C1 = 1536, C2 = 3072 };
    static uint32_t p[NP], q[C2 + NX], r[C1 + NX];
    uint64_t lcg = 4242;
    for (size_t i = 0; i < NP; i++) {
        lcg = lcg * 6364136223846793005ull + 1442695040888963407ull;
        p[i] = 1000 + (uint32_t)((lcg >> 33) % 90000);
    }
    memcpy(q, p, C2 * sizeof(uint32_t));
    memcpy(r, p, C1 * sizeof(uint32_t));
    for (size_t i = 0; i < NX; i++) q[C2 + i] = 2000 + (uint32_t)i, r[C1 + i] = 3000 + (uint32_t)i;
    const size_t cuts[2] = {C1, C2};
    Session *A, *F, *B, *G;
    EXPECT_OK(session_create_cap(m, &g, true, 8192, 8192, &A));
    EXPECT_OK(session_create_cap(m, &g, true, 8192, 8192, &F));
    float *lg, *la, *lf;
    EXPECT_OK(pt_read(m, A, &g, p, 0, NP, cuts, 2, &lg));
    EXPECT(session_point_at(A->pts, C1) >= 0 && session_point_at(A->pts, C2) >= 0);
    if (session_point_at(A->pts, C1) < 0 || session_point_at(A->pts, C2) < 0) return;
    // the fork after C2, in A at its own checkpoint
    session_start_at_own_point(A, C2);
    session_invalidate_from(A, C2);
    EXPECT_EQ(A->pos, C2);
    EXPECT_OK(pt_read(m, A, &g, q, C2, C2 + NX, cuts, 2, &la));
    EXPECT_OK(model_prefill(m, F, q, C2 + NX, NULL, &lf));
    pt_same_on(m, A, F, la, lf, V, failed_);
    if (*failed_) return;
    // another conversation from A's checkpoint at C1 (A's buffers held in a Conv, as the server
    // holds an inactive conversation)
    Conv held;
    EXPECT_OK(session_new_conv(A, &g, 8192, &held));
    session_swap_conv(A, &held);
    EXPECT(session_point_at(held.pts, C1) >= 0);
    if (session_point_at(held.pts, C1) < 0) return;
    EXPECT_OK(session_create_cap(m, &g, true, 8192, 8192, &B));
    EXPECT_OK(session_create_cap(m, &g, true, 8192, 8192, &G));
    EXPECT_OK(session_start_from(B, &g, &held, C1, PT_MAX));
    EXPECT_EQ(B->pos, C1);
    EXPECT_OK(pt_read(m, B, &g, r, C1, C1 + NX, cuts, 2, &la));
    EXPECT_OK(model_prefill(m, G, r, C1 + NX, NULL, &lf));
    pt_same_on(m, B, G, la, lf, V, failed_);
}

// Inkling's prompt chunks compute the same bits wherever they end, as long as every end lies at a
// multiple of INK_ALIGN (256) in absolute positions; an end off them changes the rounding. One
// prompt of 2300 tokens (SAETTA_INK_LONG_IDS: its first ids; else random ids), on f16 and f32 KV:
// chunks of 512, 1024 and 2048 and uneven aligned cuts equal 256-token chunks bit for bit; chunks
// of 200, 1000, 1150 and 1500 and cuts at 100 + 256 k and 1100 are reported (KL of the last token),
// not gated; a read in two calls split at 1100 equals one read with a cut there.
TEST(ink_chunk_boundaries) {
    const char *dir = getenv("SAETTA_PACK");
    if (!dir) SKIP("SAETTA_PACK not set");
    Arena a = {0};
    Pack pack;
    EXPECT_OK(pack_open(&a, dir, &pack));
    Gpu g;
    EXPECT_OK(gpu_init(&a, &pack, &g));
    Model *m;
    EXPECT_OK(model_load(&a, &pack, &g, &m));
    if (model_info(m)->chat != CHAT_INKLING) SKIP("not an Inkling pack");
    const size_t V = model_info(m)->vocab;
    enum { N = 2300 };
    static uint32_t p[N];
    uint64_t lcg = 99;
    for (size_t i = 0; i < N; i++) {
        lcg = lcg * 6364136223846793005ull + 1442695040888963407ull;
        p[i] = 1000 + (uint32_t)((lcg >> 33) % 90000);
    }
    const char *idf = getenv("SAETTA_INK_LONG_IDS");
    FILE *fp = idf ? fopen(idf, "r") : NULL;
    if (fp) {
        unsigned v;
        for (size_t i = 0; i < N && fscanf(fp, "%u", &v) == 1; i++) p[i] = v;
        fclose(fp);
    }
    typedef struct {
        size_t every; // cuts at its multiples (0: the listed ones)
        size_t at[4];
        bool aligned;
    } Split;
    static const Split splits[] = {{512, {0}, true},           {1024, {0}, true},          {2048, {0}, true},
                                   {0, {512, 1536}, true},     {0, {768, 1280, 2048}, true}, {200, {0}, false},
                                   {1000, {0}, false},         {1150, {0}, false},         {1500, {0}, false},
                                   {0, {100, 356, 612, 868}, false}, {0, {1100}, false}};
    float *l0 = malloc(V * 4), *lg;
    for (int half = 1; half >= 0; half--) {
        Session *s, *t;
        EXPECT_OK(session_create_cap(m, &g, half, 4096, 4096, &s));
        EXPECT_OK(session_create_cap(m, &g, half, 4096, 4096, &t));
        size_t cuts[16], nc = 0;
        for (size_t c = 256; c < N; c += 256) cuts[nc++] = c;
        PrefillHook h0 = {NULL, cuts, nc, NULL};
        EXPECT_OK(model_prefill_with(m, s, p, N, NULL, &h0, &lg));
        memcpy(l0, lg, V * 4);
        for (size_t k = 0; k < COUNT(splits); k++) {
            const Split *sp = &splits[k];
            nc = 0;
            if (sp->every)
                for (size_t c = sp->every; c < N && nc < 16; c += sp->every) cuts[nc++] = c;
            else
                while (nc < 4 && sp->at[nc]) cuts[nc] = sp->at[nc], nc++;
            session_reset(s);
            PrefillHook h = {NULL, cuts, nc, NULL};
            EXPECT_OK(model_prefill_with(m, s, p, N, NULL, &h, &lg));
            const bool same = memcmp(l0, lg, V * 4) == 0;
            dbg("ink_chunk_boundaries: %s ids, %s KV, %s ends from %zu (every %zu): %s, KL %.3e\n", fp ? "text" : "random",
                half ? "f16" : "f32", sp->aligned ? "aligned" : "unaligned", cuts[0], sp->every, same ? "bit for bit" : "different bits",
                kl_last(l0, lg, V));
            if (sp->aligned) EXPECT(same);
        }
        // after an unaligned start (a read from 1100, as from a request-start point), where the
        // first aligned end falls (1280, 1536, 2048: it moves with the cuts) is reported
        for (int w = 0; w < 3; w++) {
            static const size_t first[3] = {1280, 1536, 2048};
            session_reset(t);
            PrefillHook hn0 = {NULL, NULL, 0, NULL};
            EXPECT_OK(model_prefill_with(m, t, p, 1100, NULL, &hn0, &lg));
            PrefillHook hw = {NULL, &first[w], 1, NULL};
            EXPECT_OK(model_prefill_with(m, t, p + 1100, N - 1100, NULL, &hw, &lg));
            if (w == 0) memcpy(l0, lg, V * 4);
            else
                dbg("ink_chunk_boundaries: %s KV, from 1100, first end %zu against 1280: %s, KL %.3e\n", half ? "f16" : "f32",
                    first[w], memcmp(l0, lg, V * 4) == 0 ? "bit for bit" : "different bits", kl_last(l0, lg, V));
        }
        // a read in two calls split at 1100 against one read with a cut there
        session_reset(s);
        PrefillHook hc = {NULL, (const size_t[]){1100}, 1, NULL}, hn = {NULL, NULL, 0, NULL};
        EXPECT_OK(model_prefill_with(m, s, p, N, NULL, &hc, &lg));
        memcpy(l0, lg, V * 4);
        session_reset(t);
        EXPECT_OK(model_prefill_with(m, t, p, 1100, NULL, &hn, &lg));
        EXPECT_OK(model_prefill_with(m, t, p + 1100, N - 1100, NULL, &hn, &lg));
        EXPECT(memcmp(l0, lg, V * 4) == 0);
    }
    free(l0);
}

// A request that fails part way (DeepSeek's dsv41_failed_request_resume, on Inkling): a request
// continues the reply's end (ck[1], the live state), its prompt read stops with an error after the
// first chunk, another conversation runs, this one is swapped back, and the same prompt is retried
// as the server routes it. The retry's logits and decoding equal a fresh session reading the same
// tokens split where the retry restarts (Inkling's prompt chunks are exact only at multiples of 256
// from an aligned start, so the fresh read splits at the same place). run_chunk drops ck[1] before
// its first write; a chunk that finishes dropped it already (keep_points), so this case passes
// without that line too: the line covers a chunk whose command buffer fails, which a test cannot
// inject. Needs SAETTA_PACK (an Inkling pack).
static Err ink_fail_done(void *ctx, size_t pos) {
    (void)ctx, (void)pos;
    return "ClientGone";
}
TEST(ink_failed_request_resume) {
    const char *dir = getenv("SAETTA_PACK");
    if (!dir) SKIP("SAETTA_PACK not set");
    Arena a = {0};
    Pack pack;
    EXPECT_OK(pack_open(&a, dir, &pack));
    // checked before loading: another model loaded again in this process can run out of its buffers
    const ModelInfo *mi = model_info_for(&a, &pack);
    if (!mi || mi->chat != CHAT_INKLING) SKIP("not an Inkling pack");
    Gpu g;
    EXPECT_OK(gpu_init(&a, &pack, &g));
    Model *m;
    EXPECT_OK(model_load(&a, &pack, &g, &m));
    const size_t V = model_info(m)->vocab;
    enum { NA = 2048, NG = 300, NX = 1500 };
    static uint32_t p[NA + NG + NX], q[1200];
    uint64_t lcg = 555;
    for (size_t i = 0; i < NA + NG + NX; i++) {
        lcg = lcg * 6364136223846793005ull + 1442695040888963407ull;
        p[i] = 1000 + (uint32_t)((lcg >> 33) % 90000);
    }
    for (size_t i = 0; i < 1200; i++) q[i] = 2000 + (uint32_t)i;
    Session *A, *F;
    EXPECT_OK(session_create_cap(m, &g, true, 8192, 8192, &A));
    EXPECT_OK(session_create_cap(m, &g, true, 8192, 8192, &F));
    float *lg;
    EXPECT_OK(model_prefill(m, A, p, NA - 1, NULL, &lg));
    EXPECT_OK(session_save_checkpoint(A, p, NA - 1));
    EXPECT_OK(model_prefill(m, A, p + NA - 1, 1, NULL, &lg));
    for (size_t i = 0; i < NG; i++) {
        p[NA + i] = model_argmax(lg, V);
        if (i + 1 < NG) EXPECT_OK(model_step(m, A, p[NA + i], &lg));
    }
    const size_t N = NA + NG - 1, n = NA + NG + NX;
    EXPECT_OK(session_save_checkpoint_at(A, 1, p, N));
    EXPECT_EQ(session_reusable(A, p, n), N);
    session_restore(A);
    const size_t cut = 2560;
    PrefillHook ph = {NULL, &cut, 1, ink_fail_done};
    EXPECT_ERR(model_prefill_with(m, A, p + N, n - 1 - N, NULL, &ph, &lg), "ClientGone");
    Conv held;
    EXPECT_OK(session_new_conv(A, &g, 8192, &held));
    session_swap_conv(A, &held);
    session_reset(A);
    EXPECT_OK(model_prefill(m, A, q, 1200, NULL, &lg));
    session_swap_conv(A, &held);
    const size_t r = session_reusable(A, p, n);
    dbg("ink_failed_request_resume: the retry restarts at %zu (ck[0] %zu, ck[1] %zu)\n", r, A->ck[0].tokens.len, A->ck[1].tokens.len);
    if (r > 0) session_restore(A);
    else session_reset(A);
    session_invalidate_from(A, r);
    float *la, *lf;
    EXPECT_OK(model_prefill(m, A, p + r, n - r, NULL, &la));
    const uint64_t ha = row_hash(la, V);
    if (r > 0) EXPECT_OK(model_prefill(m, F, p, r, NULL, &lf));
    EXPECT_OK(model_prefill(m, F, p + r, n - r, NULL, &lf));
    EXPECT_EQ(row_hash(lf, V), ha);
    uint32_t t = model_argmax(la, V);
    for (int i = 0; i < 32; i++) {
        EXPECT_OK(model_step(m, A, t, &la));
        const uint64_t h = row_hash(la, V);
        EXPECT_OK(model_step(m, F, t, &lf));
        EXPECT_EQ(row_hash(lf, V), h);
        t = model_argmax(la, V);
    }
}
