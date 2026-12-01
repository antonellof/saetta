// DeepSeek-V4.1-Flash attention-side kernels (src/kernels/dsv41_attn.metal) against the
// float64 scalar references (src/dsv41_ref_attn.c), on random and synthetic data (no pack).
#include <math.h>
#include <stdlib.h>

#include "../dsv41_attn.h"
#include "../gpu.h"
#include "../qgen.h"
#include "../test.h"
#include "../tolerances.h"

#define BUF(b) gpu_buf_arg(b)
#define OFF(b, o) ((sx_arg){(b), (o), NULL, 0})
#define BYTES(p) gpu_bytes_arg((p), sizeof(*(p)))

static float urand(QgenCtx *x, float lo, float hi) { return lo + (hi - lo) * qgen_prng_float(&x->rng); }
static Err newbuf(QgenCtx *x, size_t bytes, sx_buffer **b) {
    TRY(gpu_new_buffer(&x->g, MAX(bytes, (size_t)16), b));
    memset(sx_buffer_contents(*b), 0, MAX(bytes, (size_t)16));
    return OK;
}
static float *F(sx_buffer *b) { return gpu_floats(b); }
static uint32_t *U(sx_buffer *b) { return sx_buffer_contents(b); }
static void fill(QgenCtx *x, float *p, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; i++) p[i] = urand(x, lo, hi);
}
static uint16_t bf16_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

typedef struct {
    const char *name;
    size_t nargs, gx, gy, gz, threads;
    sx_arg args[12];
} Disp;

// The dispatches in order in one command buffer (empty grids skipped).
static Err run(QgenCtx *x, const Disp *d, size_t n) {
    sx_pipeline *p[24];
    if (n > COUNT(p)) return "TooManyDispatches";
    for (size_t i = 0; i < n; i++) TRY(qgen_ctx_pipe(x, dsv41_attn_src, d[i].name, &p[i]));
    sx_cmd *cmd = sx_cmd_begin(x->g.dev);
    if (!cmd) return "DispatchFailed";
    for (size_t i = 0; i < n; i++)
        if (d[i].gx && d[i].gy && d[i].gz)
            sx_cmd_dispatch3(cmd, p[i], d[i].args, d[i].nargs, d[i].gx, d[i].gy, d[i].gz, d[i].threads);
    char err[512];
    if (sx_cmd_finish(cmd, err, sizeof err) != 0) {
        dbg("dispatch %s: %s\n", d[0].name, err);
        return "DispatchFailed";
    }
    return OK;
}

// max |a - b| / max |b| over n values (NaN in a fails).
static double rel_err(const float *a, const double *b, size_t n) {
    double md = 0, mb = 0;
    for (size_t i = 0; i < n; i++) {
        const double d = fabs((double)a[i] - b[i]);
        if (!(d <= md)) md = d;
        mb = fmax(mb, fabs(b[i]));
    }
    return mb > 0 ? md / mb : md;
}

TEST(dsv41_rope_table) {
    double low, high;
    dsv41r_yarn_corr(&low, &high);
    EXPECT(low == 15 && high == 25);
    double f0[DSV41A_NPAIR], f1[DSV41A_NPAIR];
    dsv41r_rope_freqs(false, f0);
    dsv41r_rope_freqs(true, f1);
    for (int i = 0; i < DSV41A_NPAIR; i++) {
        const double e0 = pow(10000.0, -i / 32.0), e1 = pow(160000.0, -i / 32.0);
        EXPECT(fabs(f0[i] - e0) <= 1e-15 * e0);
        if (i <= 15) EXPECT(fabs(f1[i] - e1) <= 1e-15 * e1);
        if (i >= 25) EXPECT(fabs(f1[i] - e1 / 16) <= 1e-15 * e1);
        if (i == 20) EXPECT(fabs(f1[i] - e1 * (0.5 / 16 + 0.5)) <= 1e-15 * e1);
    }
    float cs[3 * DSV41A_NPAIR * 2];
    dsv41_rope_table(true, 999998, 3, cs);
    for (int k = 0; k < 3; k++)
        for (int i = 0; i < DSV41A_NPAIR; i++) {
            const double th = (999998.0 + k) * f1[i];
            EXPECT(fabs(cs[(k * 32 + i) * 2] - cos(th)) <= 1e-7 && fabs(cs[(k * 32 + i) * 2 + 1] - sin(th)) <= 1e-7);
        }
    double x[64], y[64];
    for (int i = 0; i < 64; i++) x[i] = y[i] = sin(i + 1.0);
    dsv41r_rope(y, 123456, true, false);
    dsv41r_rope(y, 123456, true, true);
    for (int i = 0; i < 64; i++) EXPECT(fabs(y[i] - x[i]) <= 1e-12);
}

// Rope table of n positions from p0 into a new buffer.
static Err cs_buf(QgenCtx *x, bool yarn, uint32_t p0, size_t n, sx_buffer **b) {
    TRY(newbuf(x, n * DSV41A_NPAIR * 2 * 4, b));
    dsv41_rope_table(yarn, p0, n, F(*b));
    return OK;
}

// dsv41_kv, dsv41_rope_q and dsv41_rope_iq.
TEST(dsv41_attn_kv_rope) {
    Arena arena = {0};
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&arena, &x));
    enum { T = 8 };
    sx_buffer *xb, *wb, *kb, *qb, *ib;
    EXPECT_OK(newbuf(&x, T * DSV41A_HD * 4, &xb));
    EXPECT_OK(newbuf(&x, DSV41A_HD * 4, &wb));
    EXPECT_OK(newbuf(&x, T * DSV41A_HD * 4, &kb));
    EXPECT_OK(newbuf(&x, T * DSV41A_NH * DSV41A_HD * 4, &qb));
    EXPECT_OK(newbuf(&x, T * DSV41A_IXH * DSV41A_IXD * 4, &ib));
    float *qh = ARENA_ARRAY(&arena, float, T * DSV41A_NH * DSV41A_HD);
    float *ih = ARENA_ARRAY(&arena, float, T * DSV41A_IXH * DSV41A_IXD);
    double ref[DSV41A_HD];
    static const uint32_t pos0s[] = {0, 124, 4000, 300001, 1048000};
    double wk = 0, wq = 0, wi = 0;
    for (int yarn = 0; yarn < 2; yarn++)
        for (size_t pi = 0; pi < COUNT(pos0s); pi++) {
            const uint32_t p0 = pos0s[pi], rp0 = p0 >= 2 ? p0 - 2 : 0;
            for (size_t t = 0; t < T; t++) {
                const float a = powf(10.0f, urand(&x, -3, 3));
                fill(&x, F(xb) + t * DSV41A_HD, DSV41A_HD, -a, a);
            }
            fill(&x, F(wb), DSV41A_HD, 0.01f, 3.0f);
            fill(&x, qh, T * DSV41A_NH * DSV41A_HD, -2, 2);
            fill(&x, ih, T * DSV41A_IXH * DSV41A_IXD, -2, 2);
            memcpy(F(qb), qh, T * DSV41A_NH * DSV41A_HD * 4);
            memcpy(F(ib), ih, T * DSV41A_IXH * DSV41A_IXD * 4);
            sx_buffer *cs;
            EXPECT_OK(cs_buf(&x, yarn, rp0, T + 2, &cs));
            const Dsv41AttnP P = {p0, T, rp0, yarn ? 1 : 0, 0, 0, 0, 0};
            const Disp d[3] = {
                {"dsv41_kv", 5, T, 1, 1, 128, {BUF(xb), BUF(wb), BUF(cs), BUF(kb), BYTES(&P)}},
                {"dsv41_rope_q", 3, 8, T, 1, 256, {BUF(qb), BUF(cs), BYTES(&P)}},
                {"dsv41_rope_iq", 3, 4, T, 1, 256, {BUF(ib), BUF(cs), BYTES(&P)}},
            };
            EXPECT_OK(run(&x, d, 3));
            for (size_t t = 0; t < T; t++) {
                dsv41r_kv(F(xb) + t * DSV41A_HD, F(wb), p0 + (uint32_t)t, yarn, ref);
                wk = fmax(wk, rel_err(F(kb) + t * DSV41A_HD, ref, DSV41A_HD));
                for (int h = 0; h < DSV41A_NH; h++) {
                    const float *src = qh + (t * DSV41A_NH + h) * DSV41A_HD;
                    for (int i = 0; i < DSV41A_HD; i++) ref[i] = src[i];
                    dsv41r_rope(ref + DSV41A_HD - DSV41A_RD, p0 + (double)t, yarn, false);
                    wq = fmax(wq, rel_err(F(qb) + (t * DSV41A_NH + h) * DSV41A_HD, ref, DSV41A_HD));
                }
                for (int h = 0; h < DSV41A_IXH; h++) {
                    const float *src = ih + (t * DSV41A_IXH + h) * DSV41A_IXD;
                    for (int i = 0; i < DSV41A_IXD; i++) ref[i] = src[i];
                    dsv41r_rope(ref + DSV41A_IXD - DSV41A_RD, p0 + (double)t, yarn, false);
                    wi = fmax(wi, rel_err(F(ib) + (t * DSV41A_IXH + h) * DSV41A_IXD, ref, DSV41A_IXD));
                }
            }
            sx_buffer_release(cs);
        }
    dbg("dsv41 kv rel %.3g, q rope rel %.3g, iq rope rel %.3g\n", wk, wq, wi);
    EXPECT(wk <= TOL_DSV41_ROW_REL && wq <= TOL_DSV41_ROW_REL && wi <= TOL_DSV41_ROW_REL);
    arena_reset(&arena);
}

// ---- compressor --------------------------------------------------------------------------

typedef struct {
    sx_buffer *skv, *ssc, *st, *nw, *ak, *kn, *cs, *cache;
} CmpBufs;

// The compressor over positions [p0, p0 + T) of the full-sequence inputs (rows at their
// positions; cs covers every position from 0).
static Err cmp_chunk(QgenCtx *x, const CmpBufs *b, uint32_t R, uint32_t p0, uint32_t T) {
    const Dsv41AttnP P = {p0, T, 0, R, 0, 0, 0, 0};
    const size_t o = (size_t)p0 * DSV41A_HD * 4;
    const uint32_t ne = (p0 + T) / R - p0 / R;
    const Disp d[2] = {
        {R == 1 ? "dsv41_cmp_r1" : "dsv41_cmp_r2", 9, ne, 1, 1, 256,
         {OFF(b->skv, o), OFF(b->ssc, o), BUF(b->st), BUF(b->nw), BUF(b->ak), BUF(b->kn), BUF(b->cs), BUF(b->cache), BYTES(&P)}},
        {"dsv41_cmp_state", 4, 2, 1, 1, 256, {OFF(b->skv, o), OFF(b->ssc, o), BUF(b->st), BYTES(&P)}},
    };
    return run(x, d, R == 2 ? 2 : 1);
}

TEST(dsv41_attn_cmp) {
    Arena arena = {0};
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&arena, &x));
    enum { N = 37 };
    CmpBufs b;
    EXPECT_OK(newbuf(&x, N * DSV41A_HD * 4, &b.skv));
    EXPECT_OK(newbuf(&x, N * DSV41A_HD * 4, &b.ssc));
    EXPECT_OK(newbuf(&x, 2 * DSV41A_HD * 4, &b.st));
    EXPECT_OK(newbuf(&x, DSV41A_HD * 4, &b.nw));
    EXPECT_OK(newbuf(&x, DSV41A_IXD * DSV41A_HD * 2, &b.ak));
    EXPECT_OK(newbuf(&x, DSV41A_IXD * 4, &b.kn));
    EXPECT_OK(newbuf(&x, N * DSV41A_ROW * 4, &b.cache));
    EXPECT_OK(cs_buf(&x, true, 0, N, &b.cs));
    float *first = ARENA_ARRAY(&arena, float, N * DSV41A_ROW);
    double row[DSV41A_ROW];
    // schedules: one chunk, token by token, and chunks with odd and even boundaries
    static const uint32_t sched[3][9] = {{0, N}, {0}, {0, 5, 6, 17, 18, 19, 30, N}};
    double worst = 0;
    for (uint32_t R = 1; R <= 2; R++) {
        for (size_t i = 0; i < N * DSV41A_HD; i++) {
            const float a = (i / DSV41A_HD) % 5 == 3 ? 1e-3f : 2.0f; // a few small rows
            F(b.skv)[i] = urand(&x, -a, a);
            F(b.ssc)[i] = urand(&x, -8, 8);
        }
        fill(&x, F(b.nw), DSV41A_HD, 0.1f, 2.0f);
        fill(&x, F(b.kn), DSV41A_IXD, 0.1f, 2.0f);
        uint16_t *ak = sx_buffer_contents(b.ak);
        for (size_t i = 0; i < DSV41A_IXD * DSV41A_HD; i++) ak[i] = bf16_bits(urand(&x, -0.1f, 0.1f));
        for (int s = 0; s < 3; s++) {
            memset(F(b.cache), 0, N * DSV41A_ROW * 4);
            memset(F(b.st), 0xff, 2 * DSV41A_HD * 4); // NaN: a group must not read a stale state
            if (s == 1) {
                for (uint32_t p = 0; p < N; p++) EXPECT_OK(cmp_chunk(&x, &b, R, p, 1));
            } else {
                for (int k = 0; sched[s][k + 1]; k++) EXPECT_OK(cmp_chunk(&x, &b, R, sched[s][k], sched[s][k + 1] - sched[s][k]));
            }
            const uint32_t rows = N / R;
            if (s == 0) memcpy(first, F(b.cache), rows * DSV41A_ROW * 4);
            else EXPECT(memcmp(first, F(b.cache), rows * DSV41A_ROW * 4) == 0); // same rows on every schedule
            for (uint32_t j = 0; j < rows; j++) {
                const float *kv[2] = {F(b.skv) + j * R * DSV41A_HD, F(b.skv) + (j * R + R - 1) * DSV41A_HD};
                const float *sc[2] = {F(b.ssc) + j * R * DSV41A_HD, F(b.ssc) + (j * R + R - 1) * DSV41A_HD};
                dsv41r_cmp_row(kv, sc, R, F(b.nw), ak, F(b.kn), j * R, row);
                worst = fmax(worst, rel_err(F(b.cache) + j * DSV41A_ROW, row, DSV41A_HD));
                worst = fmax(worst, rel_err(F(b.cache) + j * DSV41A_ROW + DSV41A_HD, row + DSV41A_HD, DSV41A_IXD));
            }
            for (uint32_t j = rows; j < N; j++) EXPECT(F(b.cache)[j * DSV41A_ROW] == 0); // nothing past the last group
        }
    }
    dbg("dsv41 compressor rows rel %.3g\n", worst);
    EXPECT(worst <= TOL_DSV41_CMP_REL);
    arena_reset(&arena);
}

// ---- indexer scores ----------------------------------------------------------------------

TEST(dsv41_attn_idx_score) {
    Arena arena = {0};
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&arena, &x));
    enum { T = 5, NR = 1300, LS = 1312, NM = (NR / DSV41A_CBS + 31) / 32 + 1 };
    sx_buffer *cache, *iq, *iwx, *mask, *sc, *cs;
    EXPECT_OK(newbuf(&x, NR * DSV41A_ROW * 4, &cache));
    EXPECT_OK(newbuf(&x, T * DSV41A_IXH * DSV41A_IXD * 4, &iq));
    EXPECT_OK(newbuf(&x, T * DSV41A_IXH * 4, &iwx));
    EXPECT_OK(newbuf(&x, T * NM * 4, &mask));
    EXPECT_OK(newbuf(&x, T * LS * 4, &sc));
    double *ik = ARENA_ARRAY(&arena, double, NR * DSV41A_IXD), *ref = ARENA_ARRAY(&arena, double, NR);
    float *iqh = ARENA_ARRAY(&arena, float, T * DSV41A_IXH * DSV41A_IXD);
    double worst = 0;
    // (ratio, pos0, masked): the last tile partial, ratio 2 halves, a mask over the rows
    static const uint32_t cases[][3] = {{1, 1000, 0}, {2, 1290, 0}, {1, 1290, 1}, {1, 3, 0}, {2, 0, 1}};
    for (size_t ci = 0; ci < COUNT(cases); ci++) {
        const uint32_t R = cases[ci][0], p0 = cases[ci][1], masked = cases[ci][2];
        fill(&x, F(cache), NR * DSV41A_ROW, -1, 1);
        for (size_t s = 0; s < NR; s++)
            for (int i = 0; i < DSV41A_IXD; i++) ik[s * DSV41A_IXD + i] = F(cache)[s * DSV41A_ROW + DSV41A_HD + i];
        fill(&x, iqh, T * DSV41A_IXH * DSV41A_IXD, -1, 1);
        memcpy(F(iq), iqh, T * DSV41A_IXH * DSV41A_IXD * 4);
        fill(&x, F(iwx), T * DSV41A_IXH, -2, 2);
        for (size_t i = 0; i < T * NM; i++) U(mask)[i] = (uint32_t)qgen_prng_next(&x.rng);
        for (size_t i = 0; i < T * LS; i++) F(sc)[i] = 12345.0f;
        EXPECT_OK(cs_buf(&x, true, p0, T, &cs));
        const uint32_t nvmax = (p0 + T) / R;
        const Dsv41AttnP P = {p0, T, p0, R, LS, masked ? NM : 0, 0, 0};
        const Disp d[2] = {
            {"dsv41_rope_iq", 3, 4, T, 1, 256, {BUF(iq), BUF(cs), BYTES(&P)}},
            {"dsv41_idx_score", 6, (nvmax + 31) / 32, T, 1, 128, {BUF(cache), BUF(iq), BUF(iwx), BUF(mask), BUF(sc), BYTES(&P)}},
        };
        EXPECT_OK(run(&x, d, 2));
        for (uint32_t t = 0; t < T; t++) {
            const uint32_t nv = (p0 + t + 1) / R;
            dsv41r_idx_scores(iqh + t * DSV41A_IXH * DSV41A_IXD, F(iwx) + t * DSV41A_IXH, p0 + t, ik, DSV41A_IXD, nv, ref);
            const float *g = F(sc) + t * LS;
            double mb = 0, md = 0;
            for (uint32_t s = 0; s < nv; s++) {
                const bool keep = !masked || (U(mask)[t * NM + s / 8 / 32] >> (s / 8 % 32) & 1);
                if (!keep) {
                    EXPECT(g[s] == -INFINITY);
                    continue;
                }
                mb = fmax(mb, fabs(ref[s]));
                md = fmax(md, fabs(g[s] - ref[s]));
                EXPECT(isfinite(g[s]));
            }
            for (uint32_t s = nv; s < LS; s++) EXPECT(g[s] == 12345.0f); // nothing past the visible rows
            if (mb > 0) worst = fmax(worst, md / mb);
        }
        sx_buffer_release(cs);
    }
    dbg("dsv41 indexer scores rel %.3g\n", worst);
    EXPECT(worst <= TOL_DSV41_IDX_REL);
    arena_reset(&arena);
}

// ---- selection ---------------------------------------------------------------------------

// dsv41_topk on rows t of vals (T rows from position p0 at ratio R) against dsv41r_topk_f.
static bool topk_case(QgenCtx *x, sx_buffer *vals, sx_buffer *idx, sx_buffer *cnt, uint32_t R, uint32_t p0, uint32_t T,
                      uint32_t ls, int32_t *ref) {
    const Dsv41AttnP P = {p0, T, 0, R, ls, 0, DSV41A_TOPK, 0};
    for (uint32_t t = 0; t < T; t++) U(cnt)[t] = 777777;
    const Disp d = {"dsv41_topk", 4, T, 1, 1, 1024, {BUF(vals), BUF(idx), BUF(cnt), BYTES(&P)}};
    if (run(x, &d, 1)) return false;
    for (uint32_t t = 0; t < T; t++) {
        const uint32_t nv = (p0 + t + 1) / R;
        const size_t c = dsv41r_topk_f(F(vals) + (size_t)t * ls, nv, DSV41A_TOPK, ref);
        if (U(cnt)[t] != c) {
            dbg("topk row %u (nv %u): count %u, expected %zu\n", t, nv, U(cnt)[t], c);
            return false;
        }
        for (size_t i = 0; i < c; i++)
            if ((int32_t)U(idx)[t * DSV41A_TOPK + i] != ref[i]) {
                dbg("topk row %u (nv %u): entry %zu = %u, expected %d\n", t, nv, i, U(idx)[t * DSV41A_TOPK + i], ref[i]);
                return false;
            }
    }
    return true;
}

TEST(dsv41_attn_topk) {
    Arena arena = {0};
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&arena, &x));
    enum { LS = 70016, TMAX = 4 };
    sx_buffer *vals, *idx, *cnt;
    EXPECT_OK(newbuf(&x, TMAX * LS * 4, &vals));
    EXPECT_OK(newbuf(&x, TMAX * DSV41A_TOPK * 4, &idx));
    EXPECT_OK(newbuf(&x, TMAX * 4, &cnt));
    int32_t *ref = ARENA_ARRAY(&arena, int32_t, DSV41A_TOPK);
    float *v = F(vals);
    // nv 511, 512, 513 (ratio 1 from position 510): random, then all equal
    for (size_t i = 0; i < TMAX * LS; i++) v[i] = urand(&x, -5, 5);
    EXPECT(topk_case(&x, vals, idx, cnt, 1, 510, 3, LS, ref));
    for (size_t i = 0; i < TMAX * LS; i++) v[i] = 1.5f;
    EXPECT(topk_case(&x, vals, idx, cnt, 1, 510, 3, LS, ref));
    // nv 0 (ratio 2 at position 0), then 1
    EXPECT(topk_case(&x, vals, idx, cnt, 2, 0, 2, LS, ref));
    // tie groups across rank 512/513: 8 levels over 2000 rows, then exactly 511 above one level
    for (size_t i = 0; i < TMAX * LS; i++) v[i] = (float)(qgen_prng_next(&x.rng) % 8);
    EXPECT(topk_case(&x, vals, idx, cnt, 1, 1999, 4, LS, ref));
    for (size_t t = 0; t < TMAX; t++)
        for (size_t i = 0; i < 2000; i++) v[t * LS + i] = i % 3 == 0 && i < 3 * (511 + t) ? 2.0f : 1.0f;
    EXPECT(topk_case(&x, vals, idx, cnt, 1, 1999, 4, LS, ref));
    // keys differing only in the low byte, +0 and -0, negative values, masked (-inf) rows,
    // fewer valid rows than 512
    for (size_t t = 0; t < TMAX; t++)
        for (size_t i = 0; i < 3000; i++) {
            float f = 1.0f;
            uint32_t u;
            memcpy(&u, &f, 4);
            u += (uint32_t)(qgen_prng_next(&x.rng) % 300);
            memcpy(&f, &u, 4);
            const uint64_t r = qgen_prng_next(&x.rng) % 10;
            v[t * LS + i] = r == 0 ? -INFINITY : r == 1 ? 0.0f : r == 2 ? -0.0f : r == 3 ? -f : f;
        }
    EXPECT(topk_case(&x, vals, idx, cnt, 1, 2996, 4, LS, ref));
    for (size_t t = 0; t < TMAX; t++)
        for (size_t i = 0; i < 3000; i++)
            if (i % 7) v[t * LS + i] = -INFINITY;
    EXPECT(topk_case(&x, vals, idx, cnt, 1, 2996, 4, LS, ref));
    // long rows (70000 visible at ratio 1, 35000 at ratio 2)
    for (size_t i = 0; i < TMAX * LS; i++) v[i] = urand(&x, -1, 1) * powf(10.0f, urand(&x, -4, 4));
    EXPECT(topk_case(&x, vals, idx, cnt, 1, 69996, 4, LS, ref));
    EXPECT(topk_case(&x, vals, idx, cnt, 2, 69993, 4, LS, ref));
    arena_reset(&arena);
}

// dsv41_blockmax + dsv41_cand against dsv41r_candidates_f, T rows from position p0 (ratio 1).
static bool cand_case(QgenCtx *x, sx_buffer *sc, sx_buffer *bm, sx_buffer *mask, uint32_t p0, uint32_t T, uint32_t ls,
                      uint32_t nmask, uint8_t *keep) {
    const Dsv41AttnP P = {p0, T, 0, 1, ls, nmask, 0, 0};
    memset(U(mask), 0xab, (size_t)T * nmask * 4);
    const uint32_t nbmax = (p0 + T + 7) / 8;
    const Disp d[2] = {
        {"dsv41_blockmax", 3, (nbmax + 255) / 256, T, 1, 256, {BUF(sc), BUF(bm), BYTES(&P)}},
        {"dsv41_cand", 4, T, 1, 1, 1024, {BUF(bm), BUF(mask), BUF(mask), BYTES(&P)}},
    };
    if (run(x, d, 2)) return false;
    for (uint32_t t = 0; t < T; t++) {
        const uint32_t nv = p0 + t + 1, nb = (nv + 7) / 8;
        dsv41r_candidates_f(F(sc) + (size_t)t * ls, nv, keep);
        size_t kept = 0;
        for (uint32_t b = 0; b < nmask * 32; b++) {
            const bool g = U(mask)[t * nmask + b / 32] >> (b % 32) & 1;
            const bool e = b < nb && keep[b];
            kept += g;
            if (g != e) {
                dbg("cand row %u (nb %u): block %u kept %d, expected %d\n", t, nb, b, g, e);
                return false;
            }
        }
        if (kept != (nb < DSV41A_CTOPK ? nb : DSV41A_CTOPK)) return false;
    }
    return true;
}

TEST(dsv41_attn_cand) {
    Arena arena = {0};
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&arena, &x));
    enum { LS = 40064, T = 3, NM = (LS / 8 + 31) / 32 };
    sx_buffer *sc, *bm, *mask;
    EXPECT_OK(newbuf(&x, T * LS * 4, &sc));
    EXPECT_OK(newbuf(&x, T * LS * 4, &bm));
    EXPECT_OK(newbuf(&x, T * NM * 4, &mask));
    uint8_t *keep = ARENA_ARRAY(&arena, uint8_t, LS);
    float *v = F(sc);
    for (size_t i = 0; i < T * LS; i++) v[i] = urand(&x, -3, 3);
    // nb 2048 (16383, 16384 visible: all kept), 2049 (16385: the stage acts)
    EXPECT(cand_case(&x, sc, bm, mask, 16382, T, LS, NM, keep));
    EXPECT(cand_case(&x, sc, bm, mask, 16384, T, LS, NM, keep));
    // 40000 rows, block maxima in 6 levels: tie groups across rank 2048
    for (size_t i = 0; i < T * LS; i++) v[i] = (float)(qgen_prng_next(&x.rng) % 6) - (float)(qgen_prng_next(&x.rng) % 64);
    EXPECT(cand_case(&x, sc, bm, mask, 39990, T, LS, NM, keep));
    // all equal: the pinned block and the lowest 2047 others
    for (size_t i = 0; i < T * LS; i++) v[i] = 0.25f;
    EXPECT(cand_case(&x, sc, bm, mask, 39990, T, LS, NM, keep));
    // the newest block holding the lowest scores still kept
    for (size_t i = 0; i < T * LS; i++) v[i] = i % LS >= 39980 ? -100.0f : urand(&x, 0, 1);
    EXPECT(cand_case(&x, sc, bm, mask, 39990, T, LS, NM, keep));
    arena_reset(&arena);
}

// ---- sparse attention --------------------------------------------------------------------

typedef struct {
    sx_buffer *q, *ring, *kv, *cache, *idx, *cnt, *asc, *sink, *cs, *o;
} AttnBufs;

static Err attn_run(QgenCtx *x, const AttnBufs *b, const Dsv41AttnP *P) {
    const Disp d[3] = {
        {"dsv41_rope_q", 3, 8, P->T, 1, 256, {BUF(b->q), BUF(b->cs), gpu_bytes_arg(P, sizeof *P)}},
        {"dsv41_attn_scores", 8, DSV41A_LMAX / 64, 4, P->T, 128,
         {BUF(b->q), BUF(b->ring), BUF(b->kv), BUF(b->cache), BUF(b->idx), BUF(b->cnt), BUF(b->asc), gpu_bytes_arg(P, sizeof *P)}},
        {"dsv41_attn_pv", 10, 8, 4, P->T, 128,
         {BUF(b->asc), BUF(b->ring), BUF(b->kv), BUF(b->cache), BUF(b->idx), BUF(b->cnt), BUF(b->sink), BUF(b->cs), BUF(b->o),
          gpu_bytes_arg(P, sizeof *P)}},
    };
    return run(x, d, 3);
}
// The prefill chunk's all-heads forms on q already roped, into asc2 and o2.
static Err attn_run64(QgenCtx *x, const AttnBufs *b, sx_buffer *asc2, sx_buffer *o2, const Dsv41AttnP *P) {
    const Disp d[2] = {
        {"dsv41_attn_scores64", 8, DSV41A_LMAX / 64, 1, P->T, 512,
         {BUF(b->q), BUF(b->ring), BUF(b->kv), BUF(b->cache), BUF(b->idx), BUF(b->cnt), BUF(asc2), gpu_bytes_arg(P, sizeof *P)}},
        {"dsv41_attn_pv64", 10, 8, 1, P->T, 512,
         {BUF(asc2), BUF(b->ring), BUF(b->kv), BUF(b->cache), BUF(b->idx), BUF(b->cnt), BUF(b->sink), BUF(b->cs), BUF(o2),
          gpu_bytes_arg(P, sizeof *P)}},
    };
    return run(x, d, 2);
}

// Also: dsv41_attn_scores64 and dsv41_attn_pv64 (the prefill chunk's forms) give the same bits as
// the 16-head kernels, scores (the list's entries) and outputs, in every case.
TEST(dsv41_attn_sparse) {
    Arena arena = {0};
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&arena, &x));
    enum { TMAX = 130, NR = 3000, SEQ = 1200 };
    AttnBufs b;
    EXPECT_OK(newbuf(&x, TMAX * DSV41A_NH * DSV41A_HD * 4, &b.q));
    EXPECT_OK(newbuf(&x, DSV41A_WIN * DSV41A_HD * 4, &b.ring));
    EXPECT_OK(newbuf(&x, TMAX * DSV41A_HD * 4, &b.kv));
    EXPECT_OK(newbuf(&x, NR * DSV41A_ROW * 4, &b.cache));
    EXPECT_OK(newbuf(&x, TMAX * DSV41A_TOPK * 4, &b.idx));
    EXPECT_OK(newbuf(&x, TMAX * 4, &b.cnt));
    EXPECT_OK(newbuf(&x, TMAX * DSV41A_NH * DSV41A_LMAX * 4, &b.asc));
    EXPECT_OK(newbuf(&x, DSV41A_NH * 4, &b.sink));
    EXPECT_OK(newbuf(&x, TMAX * DSV41A_NH * DSV41A_HD * 4, &b.o));
    sx_buffer *asc2, *o2;
    EXPECT_OK(newbuf(&x, TMAX * DSV41A_NH * DSV41A_LMAX * 4, &asc2));
    EXPECT_OK(newbuf(&x, TMAX * DSV41A_NH * DSV41A_HD * 4, &o2));
    size_t diff64 = 0;
    float *qh = ARENA_ARRAY(&arena, float, TMAX * DSV41A_NH * DSV41A_HD);
    float *seq = ARENA_ARRAY(&arena, float, SEQ * DSV41A_HD); // window rows by position
    double *keyv = ARENA_ARRAY(&arena, double, DSV41A_LMAX * DSV41A_HD);
    const double **keys = ARENA_ARRAY(&arena, const double *, DSV41A_LMAX);
    double *ref = ARENA_ARRAY(&arena, double, DSV41A_NH * DSV41A_HD);
    fill(&x, F(b.cache), NR * DSV41A_ROW, -1, 1);
    // (ratio, pos0, T, cnt mode): partial window, full window, ring wrap, chunks across the ring,
    // window only with a nonzero cnt (ignored), cnt 0 / 1 / 300 / 512
    static const uint32_t cases[][4] = {{1, 5, 1, 0},     {1, 127, 1, 3}, {2, 128, 1, 1},  {1, 300, 1, 2},
                                        {0, 301, 1, 3},  {1, 200, 8, 4}, {2, 1000, 130, 4}, {0, 1000, 130, 4},
                                        {1, 0, 64, 4}};
    double worst = 0;
    for (size_t ci = 0; ci < COUNT(cases); ci++) {
        const uint32_t R = cases[ci][0], p0 = cases[ci][1], T = cases[ci][2], mode = cases[ci][3];
        fill(&x, seq, SEQ * DSV41A_HD, -1, 1);
        for (uint32_t w = p0 >= DSV41A_WIN ? p0 - DSV41A_WIN : 0; w < p0; w++)
            memcpy(F(b.ring) + (w % DSV41A_WIN) * DSV41A_HD, seq + w * DSV41A_HD, DSV41A_HD * 4);
        memcpy(F(b.kv), seq + p0 * DSV41A_HD, (size_t)T * DSV41A_HD * 4);
        fill(&x, qh, (size_t)T * DSV41A_NH * DSV41A_HD, -3, 3);
        memcpy(F(b.q), qh, (size_t)T * DSV41A_NH * DSV41A_HD * 4);
        fill(&x, F(b.sink), DSV41A_NH, -3, 3);
        for (uint32_t t = 0; t < T; t++) {
            static const uint32_t counts[] = {0, 1, 300, 512};
            const uint32_t m = mode == 4 ? counts[t % 4] : counts[mode];
            U(b.cnt)[t] = m;
            // m distinct ascending rows spread over the cache
            const uint32_t step = NR / (m ? m : 1);
            for (uint32_t i = 0; i < m; i++)
                U(b.idx)[t * DSV41A_TOPK + i] = i * step + (uint32_t)(qgen_prng_next(&x.rng) % step);
        }
        EXPECT_OK(cs_buf(&x, R != 0, p0, T, &b.cs));
        const Dsv41AttnP P = {p0, T, p0, R, 0, 0, DSV41A_TOPK, 0};
        EXPECT_OK(attn_run(&x, &b, &P));
        EXPECT_OK(attn_run64(&x, &b, asc2, o2, &P));
        for (uint32_t t = 0; t < T; t++) {
            const uint32_t L = DSV41A_WIN + (R ? U(b.cnt)[t] : 0), Lb = (L + 63) / 64 * 64;
            for (size_t h = 0; h < DSV41A_NH; h++) {
                const size_t ro = ((size_t)t * DSV41A_NH + h) * DSV41A_LMAX, oo = ((size_t)t * DSV41A_NH + h) * DSV41A_HD;
                diff64 += memcmp(F(b.asc) + ro, F(asc2) + ro, MIN(Lb, (uint32_t)DSV41A_LMAX) * 4) != 0;
                diff64 += memcmp(F(b.o) + oo, F(o2) + oo, DSV41A_HD * 4) != 0;
            }
        }
        for (uint32_t t = 0; t < T; t++) {
            const uint32_t qp = p0 + t;
            size_t L = 0;
            for (uint32_t w = qp >= DSV41A_WIN - 1 ? qp - (DSV41A_WIN - 1) : 0; w <= qp; w++, L++)
                for (int i = 0; i < DSV41A_HD; i++) keyv[L * DSV41A_HD + i] = seq[w * DSV41A_HD + i];
            const uint32_t m = R ? U(b.cnt)[t] : 0;
            for (uint32_t i = 0; i < m; i++, L++)
                for (int k = 0; k < DSV41A_HD; k++)
                    keyv[L * DSV41A_HD + k] = F(b.cache)[(size_t)U(b.idx)[t * DSV41A_TOPK + i] * DSV41A_ROW + k];
            for (size_t j = 0; j < L; j++) keys[j] = keyv + j * DSV41A_HD;
            dsv41r_attn(qh + (size_t)t * DSV41A_NH * DSV41A_HD, qp, R != 0, keys, L, F(b.sink), ref);
            for (int h = 0; h < DSV41A_NH; h++)
                worst = fmax(worst, rel_err(F(b.o) + ((size_t)t * DSV41A_NH + h) * DSV41A_HD, ref + h * DSV41A_HD, DSV41A_HD));
        }
        sx_buffer_release(b.cs);
    }
    dbg("dsv41 sparse attention rel %.3g; all-heads kernels: %zu (row, head) results differ\n", worst, diff64);
    EXPECT(worst <= TOL_DSV41_ATTN_REL);
    EXPECT_EQ(diff64, (size_t)0);
    arena_reset(&arena);
}

// ---- the chain, prefill chunks and decode steps -------------------------------------------

// One layer that is its own kv and index source, over N positions in chunks and single steps,
// against the float64 chain: kv rows, compressed rows, scores, top-512, attention.
TEST(dsv41_attn_chain) {
    Arena arena = {0};
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&arena, &x));
    enum { N = 1100, TMAX = 400, LS = N };
    const size_t QN = (size_t)DSV41A_NH * DSV41A_HD, IN = (size_t)DSV41A_IXH * DSV41A_IXD;
    sx_buffer *kvx, *kvw, *kv, *skv, *ssc, *st, *nw, *ak, *kn, *cs, *cache, *iq, *iwx, *mask, *sc, *ring, *sink;
    AttnBufs b;
    EXPECT_OK(newbuf(&x, N * DSV41A_HD * 4, &kvx));
    EXPECT_OK(newbuf(&x, DSV41A_HD * 4, &kvw));
    EXPECT_OK(newbuf(&x, N * DSV41A_HD * 4, &kv));
    EXPECT_OK(newbuf(&x, N * DSV41A_HD * 4, &skv));
    EXPECT_OK(newbuf(&x, N * DSV41A_HD * 4, &ssc));
    EXPECT_OK(newbuf(&x, 2 * DSV41A_HD * 4, &st));
    EXPECT_OK(newbuf(&x, DSV41A_HD * 4, &nw));
    EXPECT_OK(newbuf(&x, DSV41A_IXD * DSV41A_HD * 2, &ak));
    EXPECT_OK(newbuf(&x, DSV41A_IXD * 4, &kn));
    EXPECT_OK(newbuf(&x, N * DSV41A_ROW * 4, &cache));
    EXPECT_OK(newbuf(&x, N * IN * 4, &iq));
    EXPECT_OK(newbuf(&x, N * DSV41A_IXH * 4, &iwx));
    EXPECT_OK(newbuf(&x, 16, &mask));
    EXPECT_OK(newbuf(&x, (size_t)TMAX * LS * 4, &sc));
    EXPECT_OK(newbuf(&x, DSV41A_WIN * DSV41A_HD * 4, &ring));
    EXPECT_OK(newbuf(&x, DSV41A_NH * 4, &sink));
    EXPECT_OK(newbuf(&x, N * QN * 4, &b.q));
    EXPECT_OK(newbuf(&x, N * DSV41A_TOPK * 4, &b.idx));
    EXPECT_OK(newbuf(&x, N * 4, &b.cnt));
    EXPECT_OK(newbuf(&x, (size_t)TMAX * DSV41A_NH * DSV41A_LMAX * 4, &b.asc));
    EXPECT_OK(newbuf(&x, N * QN * 4, &b.o));
    EXPECT_OK(cs_buf(&x, true, 0, N, &cs));
    float *qh = ARENA_ARRAY(&arena, float, N * QN), *iqh = ARENA_ARRAY(&arena, float, N * IN);
    double *kvr = ARENA_ARRAY(&arena, double, N * DSV41A_HD), *rows = ARENA_ARRAY(&arena, double, N * DSV41A_ROW);
    double *scr = ARENA_ARRAY(&arena, double, N), *ref = ARENA_ARRAY(&arena, double, QN);
    int32_t *sel = ARENA_ARRAY(&arena, int32_t, DSV41A_TOPK);
    const double **keys = ARENA_ARRAY(&arena, const double *, DSV41A_LMAX);
    // chunks (pos0, T): a prompt, decode steps across the ratio-2 pairs and nv 512, chunks
    // starting at odd positions, decode at the end
    static const uint32_t sched[][2] = {{0, 300}, {300, 1}, {301, 1}, {302, 211}, {513, 1}, {514, 1},
                                        {515, 1}, {516, 383}, {899, 1}, {900, 200}};
    static const uint32_t checks[] = {0, 1, 2, 126, 127, 128, 129, 255, 299, 300, 301, 302, 400, 510, 511, 512,
                                      513, 514, 515, 516, 700, 898, 899, 900, 1023, 1024, 1025, 1099};
    double worst = 0;
    int flips = 0;
    for (uint32_t R = 1; R <= 2; R++) {
        fill(&x, F(kvx), N * DSV41A_HD, -2, 2);
        fill(&x, F(kvw), DSV41A_HD, 0.2f, 2);
        fill(&x, F(skv), N * DSV41A_HD, -2, 2);
        fill(&x, F(ssc), N * DSV41A_HD, -4, 4);
        fill(&x, F(nw), DSV41A_HD, 0.2f, 2);
        fill(&x, F(kn), DSV41A_IXD, 0.2f, 2);
        uint16_t *akh = sx_buffer_contents(ak);
        for (size_t i = 0; i < DSV41A_IXD * DSV41A_HD; i++) akh[i] = bf16_bits(urand(&x, -0.1f, 0.1f));
        fill(&x, qh, N * QN, -1.5f, 1.5f);
        memcpy(F(b.q), qh, N * QN * 4);
        fill(&x, iqh, N * IN, -1, 1);
        memcpy(F(iq), iqh, N * IN * 4);
        fill(&x, F(iwx), N * DSV41A_IXH, -2, 2);
        fill(&x, F(sink), DSV41A_NH, -2, 2);
        memset(F(ring), 0xff, DSV41A_WIN * DSV41A_HD * 4); // NaN until written
        memset(F(st), 0xff, 2 * DSV41A_HD * 4);
        for (size_t si = 0; si < COUNT(sched); si++) {
            const uint32_t p0 = sched[si][0], T = sched[si][1], ne = (p0 + T) / R - p0 / R, nvmax = (p0 + T) / R;
            const Dsv41AttnP P = {p0, T, 0, R, LS, 0, DSV41A_TOPK, 0};
            const size_t o1 = (size_t)p0 * DSV41A_HD * 4, oq = (size_t)p0 * QN * 4, oi = (size_t)p0 * IN * 4;
            const size_t ow = (size_t)p0 * DSV41A_IXH * 4, ox = (size_t)p0 * DSV41A_TOPK * 4, oc = (size_t)p0 * 4;
            const sx_arg pa = BYTES(&P);
            const Disp d[10] = {
                {"dsv41_kv", 5, T, 1, 1, 128, {OFF(kvx, o1), BUF(kvw), BUF(cs), OFF(kv, o1), pa}},
                {"dsv41_rope_q", 3, 8, T, 1, 256, {OFF(b.q, oq), BUF(cs), pa}},
                {R == 1 ? "dsv41_cmp_r1" : "dsv41_cmp_r2", 9, ne, 1, 1, 256,
                 {OFF(skv, o1), OFF(ssc, o1), BUF(st), BUF(nw), BUF(ak), BUF(kn), BUF(cs), BUF(cache), pa}},
                {"dsv41_cmp_state", 4, R == 2 ? 2 : 0, 1, 1, 256, {OFF(skv, o1), OFF(ssc, o1), BUF(st), pa}},
                {"dsv41_rope_iq", 3, 4, T, 1, 256, {OFF(iq, oi), BUF(cs), pa}},
                {"dsv41_idx_score", 6, (nvmax + 31) / 32, T, 1, 128, {BUF(cache), OFF(iq, oi), OFF(iwx, ow), BUF(mask), BUF(sc), pa}},
                {"dsv41_topk", 4, T, 1, 1, 1024, {BUF(sc), OFF(b.idx, ox), OFF(b.cnt, oc), pa}},
                {"dsv41_attn_scores", 8, DSV41A_LMAX / 64, 4, T, 128,
                 {OFF(b.q, oq), BUF(ring), OFF(kv, o1), BUF(cache), OFF(b.idx, ox), OFF(b.cnt, oc), BUF(b.asc), pa}},
                {"dsv41_attn_pv", 10, 8, 4, T, 128,
                 {BUF(b.asc), BUF(ring), OFF(kv, o1), BUF(cache), OFF(b.idx, ox), OFF(b.cnt, oc), BUF(sink), BUF(cs), OFF(b.o, oq), pa}},
                {"dsv41_kv_store", 3, T < DSV41A_WIN ? T : DSV41A_WIN, 1, 1, 128, {OFF(kv, o1), BUF(ring), pa}},
            };
            EXPECT_OK(run(&x, d, 10));
        }
        // the float64 chain
        for (uint32_t p = 0; p < N; p++) dsv41r_kv(F(kvx) + p * DSV41A_HD, F(kvw), p, true, kvr + p * DSV41A_HD);
        for (uint32_t j = 0; j < N / R; j++) {
            const float *kvp[2] = {F(skv) + j * R * DSV41A_HD, F(skv) + (j * R + R - 1) * DSV41A_HD};
            const float *scp[2] = {F(ssc) + j * R * DSV41A_HD, F(ssc) + (j * R + R - 1) * DSV41A_HD};
            dsv41r_cmp_row(kvp, scp, R, F(nw), akh, F(kn), j * R, rows + j * DSV41A_ROW);
        }
        for (size_t ci = 0; ci < COUNT(checks); ci++) {
            const uint32_t p = checks[ci], nv = (p + 1) / R;
            size_t m = 0;
            if (nv) {
                dsv41r_idx_scores(iqh + p * IN, F(iwx) + p * DSV41A_IXH, p, rows + DSV41A_HD, DSV41A_ROW, nv, scr);
                m = dsv41r_topk(scr, nv, DSV41A_TOPK, sel);
            }
            EXPECT_EQ(U(b.cnt)[p], m);
            // a different selection only by a near tie at the boundary: then attend to the GPU's
            const uint32_t *gi = U(b.idx) + (size_t)p * DSV41A_TOPK;
            if (memcmp(gi, sel, m * 4) != 0) {
                double kth = INFINITY, mx = 0;
                for (size_t i = 0; i < m; i++) kth = fmin(kth, scr[sel[i]]);
                for (size_t i = 0; i < nv; i++) mx = fmax(mx, fabs(scr[i]));
                for (size_t i = 0; i < m; i++) EXPECT(fabs(scr[gi[i]] - kth) <= TOL_DSV41_TIE_REL * mx || scr[gi[i]] > kth);
                for (size_t i = 0; i < m; i++) sel[i] = (int32_t)gi[i];
                flips++;
            }
            size_t L = 0;
            for (uint32_t w = p >= DSV41A_WIN - 1 ? p - (DSV41A_WIN - 1) : 0; w <= p; w++) keys[L++] = kvr + w * DSV41A_HD;
            for (size_t i = 0; i < m; i++) keys[L++] = rows + (size_t)sel[i] * DSV41A_ROW;
            dsv41r_attn(qh + p * QN, p, true, keys, L, F(sink), ref);
            for (int h = 0; h < DSV41A_NH; h++)
                worst = fmax(worst, rel_err(F(b.o) + (size_t)p * QN + h * DSV41A_HD, ref + h * DSV41A_HD, DSV41A_HD));
        }
    }
    dbg("dsv41 chain rel %.3g, selection flips at near ties %d\n", worst, flips);
    EXPECT(worst <= TOL_DSV41_CHAIN_REL);
    arena_reset(&arena);
}
