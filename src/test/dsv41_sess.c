// DeepSeek-V4.1-Flash sessions (src/dsv41.c): the engine against itself, bit for bit. A restart at
// a restore point or a checkpoint must leave the state a read from 0 of the same tokens leaves:
// the compressed caches below the position, the window rings and the ratio-2 pair state at it (the
// copies), the Engram history (from the tokens). Every test compares a session that restarted
// against a fresh one that read the whole prompt in one call (equal chunks of up to 4096 tokens:
// other boundaries), logits and 32 greedy decode steps, by an FNV-1a hash of the f32 rows. Rows
// are bit-identical across chunk boundaries for chunks of more than DSV41_MOE_SMALL_T tokens
// (dsv41_chunk_boundaries), which the restarts below keep. Needs SAETTA_PACK (the DeepSeek-V4.1
// GGUF pack; the model loads once for all of them); skipped otherwise.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../dsv41.h"
#include "../dsv41_moe.h"
#include "../gpu.h"
#include "../model.h"
#include "../server.h"
#include "../test.h"

static uint64_t d41_hash(const float *row, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t *b = (const uint8_t *)row;
    for (size_t i = 0; i < n * 4; i++) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

static double d41_maxdiff(const float *a, const float *b, size_t n) {
    double d = 0;
    for (size_t i = 0; i < n; i++) d = fmax(d, fabs((double)a[i] - (double)b[i]));
    return d;
}

// The model, loaded once per process (72 GB mapped; about 30 s).
static struct {
    Arena a;
    Pack pack;
    Gpu g;
    Model *m;
    bool tried, ok;
} d41;

static Model *d41_model(void) {
    if (d41.tried) return d41.ok ? d41.m : NULL;
    d41.tried = true;
    const char *dir = getenv("SAETTA_PACK");
    if (!dir || pack_open(&d41.a, dir, &d41.pack)) return NULL;
    const ModelInfo *mi = model_info_for(&d41.a, &d41.pack);
    if (!mi || mi->chat != CHAT_DSV41) return NULL;
    if (gpu_init(&d41.a, &d41.pack, &d41.g) || model_load(&d41.a, &d41.pack, &d41.g, &d41.m)) return NULL;
    d41.ok = true;
    return d41.m;
}
#define D41_MODEL(m)                                                       \
    Model *m = d41_model();                                                \
    if (!m) SKIP("SAETTA_PACK is not a DeepSeek-V4.1 pack (or not set)")

static void d41_ids(uint32_t *p, size_t n, uint64_t seed) {
    for (size_t i = 0; i < n; i++) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        p[i] = 1000 + (uint32_t)((seed >> 33) % 90000);
    }
}

// The model returns its own logits buffer, which the next call overwrites: the reads below hand
// back a snapshot instead, alternating between two buffers, so two reads compared afterwards hold
// their own logits.
enum { D41_VOCAB = 129280 }; // DeepSeek-V4.1's vocabulary (checked against the model below)
static float d41_snap[2][D41_VOCAB];
static unsigned d41_nsnap;
static float *d41_keep(const Model *m, const float *lg) {
    float *k = d41_snap[d41_nsnap++ & 1];
    const size_t V = model_info(m)->vocab;
    memcpy(k, lg, (V < D41_VOCAB ? V : D41_VOCAB) * sizeof(float));
    return k;
}

// A prompt read as the server reads it: tokens [from, n - 1) in one prefill call, then the last one
// as a decode step; logits of the last (a snapshot, d41_keep).
static Err d41_read(Model *m, Session *s, const uint32_t *ids, size_t from, size_t n, float **lg) {
    if (n - 1 > from) TRY(model_prefill(m, s, ids + from, n - 1 - from, NULL, lg));
    TRY(model_prefill(m, s, ids + n - 1, 1, NULL, lg));
    *lg = d41_keep(m, *lg);
    return OK;
}

// a's and b's states and logits equal, and 32 greedy steps from them on both too (states again
// after them). The state hash sees what the last logits may not: a row no later query selects.
static void d41_same_on(Model *m, Session *a, Session *b, const float *la, const float *lb, int *failed_) {
    const size_t V = model_info(m)->vocab;
    EXPECT_EQ(dsv41_state_hash(b), dsv41_state_hash(a));
    if (d41_hash(la, V) != d41_hash(lb, V)) dbg("dsv41: logits differ, max diff %.3e\n", d41_maxdiff(la, lb, V));
    EXPECT_EQ(d41_hash(lb, V), d41_hash(la, V));
    uint32_t t = model_argmax(la, V);
    float *xa, *xb;
    for (int i = 0; i < 32; i++) {
        EXPECT_OK(model_step(m, a, t, &xa));
        const uint64_t ha = d41_hash(xa, V); // xa is the model's buffer: b's step overwrites it
        const uint32_t next = model_argmax(xa, V);
        EXPECT_OK(model_step(m, b, t, &xb));
        EXPECT_EQ(d41_hash(xb, V), ha);
        t = next;
    }
    EXPECT_EQ(dsv41_state_hash(b), dsv41_state_hash(a));
}

// Where chunk boundaries may fall: one read of N tokens against the same tokens read in calls split
// at other positions (each call continues the live state): bit for bit when every call reads more
// than DSV41_MOE_SMALL_T tokens (odd splits cut a ratio-2 pair; 64 and 129 straddle the window);
// a call of DSV41_MOE_SMALL_T tokens or fewer runs other expert kernels (reported, not gated).
TEST(dsv41_chunk_boundaries) {
    D41_MODEL(m);
    Gpu *g = &d41.g;
    const size_t V = model_info(m)->vocab, S = DSV41_MOE_SMALL_T;
    enum { N = 3000 };
    static uint32_t p[N];
    d41_ids(p, N, 4242);
    Session *s;
    EXPECT_OK(session_create_cap(m, g, false, 4096, 4096, &s));
    float *lg, *ref = malloc(V * 4);
    EXPECT_OK(model_prefill(m, s, p, N, NULL, &lg));
    memcpy(ref, lg, V * 4);
    const uint64_t ref_state = dsv41_state_hash(s);
    const size_t splits[][3] = {{1501, 0, 0}, {1500, 0, 0}, {64, 0, 0}, {129, 0, 0}, {1000, 2000, 0}, {2000, 2100, 2500},
                                {N - S - 1, 0, 0}, {S + 1, 0, 0}, {N - S, 0, 0}, {N - 1, 0, 0}};
    for (size_t k = 0; k < COUNT(splits); k++) {
        session_reset(s);
        size_t at = 0, shortest = N;
        for (size_t j = 0; j <= 3 && at < N; j++) {
            const size_t end = j < 3 && splits[k][j] ? splits[k][j] : N;
            EXPECT_OK(model_prefill(m, s, p + at, end - at, NULL, &lg));
            shortest = MIN(shortest, end - at);
            at = end;
        }
        const bool same = d41_hash(lg, V) == d41_hash(ref, V);
        dbg("dsv41_chunk_boundaries: split at %zu %zu %zu (shortest call %zu): %s, max diff %.3e\n", splits[k][0], splits[k][1],
            splits[k][2], shortest, same ? "bit for bit" : "different", d41_maxdiff(lg, ref, V));
        if (shortest > S) {
            EXPECT(same);
            EXPECT_EQ(dsv41_state_hash(s), ref_state);
        }
    }
    free(ref);
}

// Decoder-suffix pruning (prune_rows in src/dsv41.c): a prompt read with the layers after 20
// running only the rows the chunk's end needs, against the same prompt with every row of every
// layer: the prefill's own last logits (the last chunk row through layer 39), the state and 32
// decode steps, bit for bit. Lengths: under every pruned layer's row count (100), pruning only the
// last layers (700), past layer 21's 2414 rows (3000), two chunks of 3000 (6000), and a second
// call continuing the first (3000 then 1500).
TEST(dsv41_prune_exact) {
    D41_MODEL(m);
    Gpu *g = &d41.g;
    const size_t V = model_info(m)->vocab;
    enum { N = 6000 };
    static uint32_t p[N];
    d41_ids(p, N, 9001);
    const size_t runs[][2] = {{100, 0}, {700, 0}, {3000, 0}, {N, 0}, {3000, 1500}};
    Session *A, *F;
    EXPECT_OK(session_create_cap(m, g, false, 8192, 8192, &A));
    EXPECT_OK(session_create_cap(m, g, false, 8192, 8192, &F));
    float *ref = malloc(V * 4), *lg;
    for (size_t i = 0; i < COUNT(runs); i++) {
        for (int pr = 0; pr < 2; pr++) {
            Session *s = pr ? A : F;
            session_reset(s);
            dsv41_set_prune(m, pr);
            EXPECT_OK(model_prefill(m, s, p, runs[i][0], NULL, &lg));
            if (runs[i][1]) EXPECT_OK(model_prefill(m, s, p + runs[i][0], runs[i][1], NULL, &lg));
            if (!pr) memcpy(ref, lg, V * 4);
        }
        const bool same = d41_hash(lg, V) == d41_hash(ref, V);
        dbg("dsv41_prune_exact: %zu + %zu tokens: %s, max diff %.3e\n", runs[i][0], runs[i][1], same ? "bit for bit" : "different",
            d41_maxdiff(lg, ref, V));
        EXPECT(same);
        EXPECT_EQ(dsv41_state_hash(A), dsv41_state_hash(F));
    }
    // decoding on from the last pair
    d41_same_on(m, A, F, ref, lg, failed_);
    dsv41_set_prune(m, true);
    free(ref);
}

// The same past 16,384 tokens, where layer 20's candidate blocks restrict the top-k of layers 24 to
// 36 (SAETTA_TEST_LONG=1: two 17,500-token reads, a few minutes).
TEST(dsv41_prune_exact_long) {
    if (!getenv("SAETTA_TEST_LONG")) SKIP("SAETTA_TEST_LONG not set (two 17,500-token reads)");
    D41_MODEL(m);
    Gpu *g = &d41.g;
    const size_t V = model_info(m)->vocab;
    enum { N = 17500 };
    static uint32_t p[N];
    d41_ids(p, N, 9002);
    Session *A, *F;
    EXPECT_OK(session_create_cap(m, g, false, 20480, 20480, &A));
    EXPECT_OK(session_create_cap(m, g, false, 20480, 20480, &F));
    float *ref = malloc(V * 4), *lg;
    for (int pr = 0; pr < 2; pr++) {
        Session *s = pr ? A : F;
        session_reset(s);
        dsv41_set_prune(m, pr);
        EXPECT_OK(model_prefill(m, s, p, N, NULL, &lg));
        if (!pr) memcpy(ref, lg, V * 4);
    }
    const bool same = d41_hash(lg, V) == d41_hash(ref, V);
    dbg("dsv41_prune_exact_long: %d tokens: %s, max diff %.3e\n", N, same ? "bit for bit" : "different", d41_maxdiff(lg, ref, V));
    EXPECT(same);
    EXPECT_EQ(dsv41_state_hash(A), dsv41_state_hash(F));
    d41_same_on(m, A, F, ref, lg, failed_);
    dsv41_set_prune(m, true);
    free(ref);
}

// The restore point at a prompt's end (ck[0], saved as the server saves it, before the last token)
// survives the reply: after 300 generated tokens (past the 128-slot ring) and the reply's restore
// point (ck[1]), a prompt that shares the first prompt but not the reply restarts at ck[0] (its
// copy of the rings and pair state; 3001 tokens: a ratio-2 pair open) and reads its new tokens; the
// logits and decoding on equal those of a fresh session reading the whole prompt in one call.
TEST(dsv41_restore_prompt_end_exact) {
    D41_MODEL(m);
    Gpu *g = &d41.g;
    const size_t V = model_info(m)->vocab;
    enum { NA = 3002, NX = 700, NG = 300 };
    static uint32_t p[NA + NX], all[NA + NG];
    d41_ids(p, NA + NX, 777);
    Session *A, *F;
    EXPECT_OK(session_create_cap(m, g, false, 8192, 8192, &A));
    EXPECT_OK(session_create_cap(m, g, false, 8192, 8192, &F));
    float *lg;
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
    // the next prompt: the first one, then other tokens
    EXPECT_EQ(session_reusable(A, p, NA + NX), (size_t)NA - 1);
    session_restore(A);
    EXPECT_EQ(A->pos, (size_t)NA - 1);
    EXPECT_EQ(A->ck[1].tokens.len, 0);
    float *la, *lf;
    EXPECT_OK(d41_read(m, A, p, NA - 1, NA + NX, &la));
    EXPECT_OK(d41_read(m, F, p, 0, NA + NX, &lf));
    d41_same_on(m, A, F, la, lf, failed_);
}

// Checkpoints at message boundaries: a prompt read with cuts at 1537 (odd: a ratio-2 pair open) and
// 3072 saves a checkpoint at each, as the server's hook does; a fork that leaves it after 3072
// restarts at the own checkpoint, and another conversation (capacity 2048, grown to 4096 after
// the start: the caches move) starts from the checkpoint at 1537 copied from the first
// (session_start_from, the first held in a Conv as the server holds an inactive conversation).
// Each reads its new tokens; logits and decoding equal a fresh read of the whole prompt.
typedef struct {
    Session *s;
    Gpu *g;
    const uint32_t *ids;
    const size_t *cuts;
    size_t ncuts;
} D41Hook;
static Err d41_hook_done(void *ctx, size_t pos) {
    D41Hook *h = ctx;
    for (size_t i = 0; i < h->ncuts; i++)
        if (h->cuts[i] == pos) return session_save_point(h->s, h->g, h->ids, pos, true);
    return OK;
}
static Err d41_read_cuts(Model *m, Session *s, Gpu *g, const uint32_t *ids, size_t from, size_t n, const size_t *cuts, size_t ncuts,
                         float **lg) {
    D41Hook h = {s, g, ids, cuts, ncuts};
    PrefillHook ph = {&h, cuts, ncuts, d41_hook_done};
    TRY(model_prefill_with(m, s, ids + from, n - 1 - from, NULL, &ph, lg));
    TRY(model_prefill(m, s, ids + n - 1, 1, NULL, lg));
    *lg = d41_keep(m, *lg);
    return OK;
}
TEST(dsv41_points_restart_exact) {
    D41_MODEL(m);
    Gpu *g = &d41.g;
    enum { NP = 5000, NX = 800, C1 = 1537, C2 = 3072 };
    static uint32_t p[NP], q[C2 + NX], r[C1 + NX];
    d41_ids(p, NP, 4243);
    memcpy(q, p, C2 * sizeof(uint32_t));
    memcpy(r, p, C1 * sizeof(uint32_t));
    for (size_t i = 0; i < NX; i++) q[C2 + i] = 2000 + (uint32_t)i, r[C1 + i] = 3000 + (uint32_t)(i * 7);
    const size_t cuts[2] = {C1, C2};
    Session *A, *F, *B, *G;
    EXPECT_OK(session_create_cap(m, g, false, 8192, 8192, &A));
    EXPECT_OK(session_create_cap(m, g, false, 8192, 8192, &F));
    float *lg, *la, *lf;
    EXPECT_OK(d41_read_cuts(m, A, g, p, 0, NP, cuts, 2, &lg));
    EXPECT(session_point_at(A->pts, C1) >= 0 && session_point_at(A->pts, C2) >= 0);
    if (session_point_at(A->pts, C1) < 0 || session_point_at(A->pts, C2) < 0) return;
    // the fork after C2, in A at its own checkpoint
    session_start_at_own_point(A, C2);
    session_invalidate_from(A, C2);
    EXPECT_EQ(A->pos, C2);
    EXPECT_OK(d41_read_cuts(m, A, g, q, C2, C2 + NX, cuts, 2, &la));
    EXPECT_OK(d41_read(m, F, q, 0, C2 + NX, &lf));
    d41_same_on(m, A, F, la, lf, failed_);
    if (*failed_) return;
    Conv held;
    EXPECT_OK(session_new_conv(A, g, 8192, &held));
    session_swap_conv(A, &held);
    EXPECT(session_point_at(held.pts, C1) >= 0);
    if (session_point_at(held.pts, C1) < 0) return;
    EXPECT_OK(session_create_cap(m, g, false, 2048, 8192, &B));
    EXPECT_OK(session_create_cap(m, g, false, 8192, 8192, &G));
    EXPECT_OK(session_start_from(B, g, &held, C1, PT_MAX));
    EXPECT_EQ(B->pos, C1);
    EXPECT(session_point_at(B->pts, C1) >= 0); // adopted, so B can be shared from in turn
    EXPECT_OK(session_grow(B, g, 4096));
    EXPECT_OK(d41_read(m, B, r, C1, C1 + NX, &la));
    EXPECT_OK(d41_read(m, G, r, 0, C1 + NX, &lf));
    d41_same_on(m, B, G, la, lf, failed_);
}

// Two conversations on one session, as the server swaps them: conversation 1 reads a prompt and
// replies (ck[1] the live state), conversation 2 does the same in its own buffers, then
// conversation 1 continues its reply's end (its rings, caches and Engram history back with it). A
// session that ran conversation 1's computation alone (the same prompt read, the same steps)
// gives the same bits.
TEST(dsv41_conv_swap_exact) {
    D41_MODEL(m);
    Gpu *g = &d41.g;
    const size_t V = model_info(m)->vocab;
    enum { NA = 2001, NG = 150, NX = 400, NB = 1500 };
    static uint32_t p[NA + NG + NX], q[NB];
    d41_ids(p, NA + NG + NX, 99);
    d41_ids(q, NB, 100);
    Session *A, *F;
    EXPECT_OK(session_create_cap(m, g, false, 4096, 4096, &A));
    EXPECT_OK(session_create_cap(m, g, false, 4096, 4096, &F));
    float *lg, *lf;
    // conversation 1 on A, and the same computation on F
    for (int w = 0; w < 2; w++) {
        Session *s = w ? F : A;
        EXPECT_OK(model_prefill(m, s, p, NA - 1, NULL, &lg));
        EXPECT_OK(session_save_checkpoint(s, p, NA - 1));
        EXPECT_OK(model_prefill(m, s, p + NA - 1, 1, NULL, &lg));
        for (size_t i = 0; i < NG; i++) {
            p[NA + i] = model_argmax(lg, V);
            if (i + 1 < NG) EXPECT_OK(model_step(m, s, p[NA + i], &lg));
        }
        EXPECT_OK(session_save_checkpoint_at(s, 1, p, NA + NG - 1));
    }
    // conversation 2 in another Conv
    Conv held;
    EXPECT_OK(session_new_conv(A, g, 4096, &held));
    session_swap_conv(A, &held);
    EXPECT_EQ(A->pos, 0);
    session_reset(A);
    EXPECT_OK(model_prefill(m, A, q, NB - 1, NULL, &lg));
    EXPECT_OK(session_save_checkpoint(A, q, NB - 1));
    EXPECT_OK(model_prefill(m, A, q + NB - 1, 1, NULL, &lg));
    for (int i = 0; i < 20; i++) EXPECT_OK(model_step(m, A, model_argmax(lg, V), &lg));
    // back to conversation 1: it continues its reply's end
    session_swap_conv(A, &held);
    EXPECT_EQ(A->pos, (size_t)NA + NG - 1);
    EXPECT_EQ(session_reusable(A, p, NA + NG + NX), (size_t)NA + NG - 1);
    session_restore(A);
    float *la;
    EXPECT_OK(d41_read(m, A, p, NA + NG - 1, NA + NG + NX, &la));
    EXPECT_OK(d41_read(m, F, p, NA + NG - 1, NA + NG + NX, &lf));
    d41_same_on(m, A, F, la, lf, failed_);
    if (*failed_) return;
    // and conversation 2 back at its prompt's end (ck[0]'s copy), against a fresh read
    session_swap_conv(A, &held);
    static uint32_t q2[NB + NX];
    memcpy(q2, q, NB * sizeof(uint32_t));
    d41_ids(q2 + NB, NX, 101);
    EXPECT_EQ(session_reusable(A, q2, NB + NX), (size_t)NB - 1);
    session_restore(A);
    session_reset(F);
    EXPECT_OK(d41_read(m, A, q2, NB - 1, NB + NX, &la));
    EXPECT_OK(d41_read(m, F, q2, 0, NB + NX, &lf));
    d41_same_on(m, A, F, la, lf, failed_);
}

// A request that fails part way leaves no restore point that claims the half-read state: a request
// continues the reply's end (ck[1], the live state, no copy) and its prompt read stops with an error
// after the first chunk (as a client that leaves, a failed keep-alive write or a GPU error stop it
// in the server: nothing is saved); another conversation runs, this one is swapped back, and the
// same prompt is retried through the ck[0] / ck[1] branch of the server's routing (session_reusable,
// then session_restore, or a read from 0; the server also weighs the conversation's own checkpoints,
// which this test does not make). The retry's state and logits equal a fresh read of the whole prompt. Before ck[1] was
// dropped at the first write, the swap back set the position to ck[1] over the rings and pair state
// of the failed read, and the retry continued there.
static Err d41_fail_done(void *ctx, size_t pos) {
    (void)ctx, (void)pos;
    return "ClientGone";
}
TEST(dsv41_failed_request_resume) {
    D41_MODEL(m);
    Gpu *g = &d41.g;
    const size_t V = model_info(m)->vocab;
    enum { NA = 2001, NG = 100, NX = 1500 };
    static uint32_t p[NA + NG + NX], q[1200];
    d41_ids(p, NA + NG + NX, 555);
    d41_ids(q, 1200, 556);
    Session *A, *F;
    EXPECT_OK(session_create_cap(m, g, false, 8192, 8192, &A));
    EXPECT_OK(session_create_cap(m, g, false, 8192, 8192, &F));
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
    // the next request continues ck[1]; its read stops after the chunk that ends at the cut
    EXPECT_EQ(session_reusable(A, p, n), N);
    session_restore(A);
    const size_t cut = N + 600;
    PrefillHook ph = {NULL, &cut, 1, d41_fail_done};
    EXPECT_ERR(model_prefill_with(m, A, p + N, n - 1 - N, NULL, &ph, &lg), "ClientGone");
    EXPECT_EQ(A->pos, cut);
    // another conversation, then this one back
    Conv held;
    EXPECT_OK(session_new_conv(A, g, 8192, &held));
    session_swap_conv(A, &held);
    session_reset(A);
    EXPECT_OK(d41_read(m, A, q, 0, 1200, &lg));
    session_swap_conv(A, &held);
    // the retry, routed as the server routes it
    const size_t r = session_reusable(A, p, n);
    dbg("dsv41_failed_request_resume: the retry restarts at %zu (ck[0] %zu, ck[1] %zu)\n", r, A->ck[0].tokens.len,
        A->ck[1].tokens.len);
    if (r > 0) session_restore(A);
    else session_reset(A);
    session_invalidate_from(A, r);
    float *la, *lf;
    EXPECT_OK(d41_read(m, A, p, r, n, &la));
    EXPECT_OK(d41_read(m, F, p, 0, n, &lf));
    d41_same_on(m, A, F, la, lf, failed_);
}

// Past 16,384 tokens (the candidate stage at layer 20 acts; chunk boundaries move it from chunk to
// chunk): a checkpoint at 16,501, a later read past it, then a restart there and new tokens, against
// a fresh read of the whole prompt. Off unless SAETTA_TEST_LONG=1 (three reads of about 17K tokens).
TEST(dsv41_points_restart_long) {
    if (!getenv("SAETTA_TEST_LONG")) SKIP("SAETTA_TEST_LONG not set");
    D41_MODEL(m);
    Gpu *g = &d41.g;
    enum { C = 16501, NP = 17400, NX = 700 };
    static uint32_t p[NP], q[C + NX];
    d41_ids(p, NP, 31337);
    memcpy(q, p, C * sizeof(uint32_t));
    d41_ids(q + C, NX, 31338);
    const size_t cuts[1] = {C};
    Session *A, *F;
    EXPECT_OK(session_create_cap(m, g, false, 20480, 20480, &A));
    EXPECT_OK(session_create_cap(m, g, false, 20480, 20480, &F));
    float *la, *lf;
    EXPECT_OK(d41_read_cuts(m, A, g, p, 0, NP, cuts, 1, &la));
    EXPECT(session_point_at(A->pts, C) >= 0);
    if (session_point_at(A->pts, C) < 0) return;
    session_start_at_own_point(A, C);
    session_invalidate_from(A, C);
    EXPECT_OK(d41_read(m, A, q, C, C + NX, &la));
    EXPECT_OK(d41_read(m, F, q, 0, C + NX, &lf));
    d41_same_on(m, A, F, la, lf, failed_);
}

// The context `saetta serve` fits for this pack on a Mac of SAETTA_RAM_GB (set by the caller: one
// size per process, as the fit reads the GPU's allocated size): printed, with the checkpoints'
// reserve, which must be set aside. Off unless SAETTA_DSV41_FIT=1 (loads the model in an engine).
TEST(dsv41_serve_fit) {
    if (!getenv("SAETTA_DSV41_FIT") || !getenv("SAETTA_RAM_GB")) SKIP("SAETTA_DSV41_FIT and SAETTA_RAM_GB not set");
    const char *dir = getenv("SAETTA_PACK");
    if (!dir) SKIP("SAETTA_PACK not set");
    Arena a = {0};
    Engine *e;
    EXPECT_OK(server_engine_open(&a, dir, NULL, 0, NULL, &e));
    uint64_t reserved = 0;
    size_t act = 0;
    server_engine_point_slots(e, &act, &reserved);
    dbg("dsv41_serve_fit: %s GB Mac, SAETTA_CTX %s: context %zu, checkpoint reserve %.3f GB\n", getenv("SAETTA_RAM_GB"),
        getenv("SAETTA_CTX") ? getenv("SAETTA_CTX") : "(default)", server_engine_context(e), (double)reserved / 1e9);
    EXPECT(reserved > 0);
    EXPECT(server_engine_context(e) >= 32768);
}
