// Flash-Next prompt-chunk kernels against the kernels they replace, on random data (no pack
// needed): the radix QSA block selection (ix_select_rx_t) against the 32-pass search
// (ix_select_t), list for list; the paired f16 GEMM (mmh_dense_pair, the residual's down and
// inject in one dispatch) against two mmh_dense dispatches, bit for bit; the routed experts'
// fused gate, up and SwiGLU (qmmh_gu_g_4_32, qmmh_gu_g_gen) against the two grouped matmuls and
// swiglu_h, bit for bit; the indexer scores on the accelerators from half pairs (ix_score_mma)
// against an f64 reference and the f32 kernel (ix_score_t), and bit for bit across tilings; the
// routed experts' fragment kernels (qmoe_mpp.metal qn_gu_*, qn_mm_*) against the qmmh kernels
// they replace, bit for bit, and against f64 sums of the same half-rounded weights and inputs.
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../ops.h"
#include "../qgen.h"
#include "../test.h"
#include "../tolerances.h"

static const char dec_src[] = {
#embed "../kernels/decode.metal"
    , 0};

static const char mpp_src[] = {
#embed "../kernels/qmm_mpp.metal"
    , 0};

TEST(prefill_ix_select_radix_matches_the_bitwise_search) {
    static Arena ar;
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&ar, &x));
    sx_pipeline *old, *rx;
    EXPECT_OK(qgen_ctx_pipe(&x, dec_src, "ix_select_t", &old));
    EXPECT_OK(qgen_ctx_pipe(&x, dec_src, "ix_select_rx_t", &rx));
    const uint32_t K = 512, cr = 4, maxsel = 512 * 4 + 4 - 1 + 13;
    // (pos0, T): rows within the budget (skipped), across it, long rows, rows with many ties
    static const struct {
        uint32_t pos0, T;
        int ties;
    } cases[] = {{0, 2100, 0}, {1900, 300, 0}, {8000, 64, 0}, {65000, 40, 0}, {20000, 33, 1}, {3000, 17, 2}};
    for (size_t ci = 0; ci < COUNT(cases); ci++) {
        const uint32_t pos0 = cases[ci].pos0, T = cases[ci].T, nbs = (pos0 + T) / cr, stride = nbs + 3;
        sx_buffer *sc, *s0, *s1, *c0, *c1;
        EXPECT_OK(gpu_new_buffer(&x.g, (size_t)T * stride * 4, &sc));
        EXPECT_OK(gpu_new_buffer(&x.g, (size_t)T * maxsel * 4, &s0));
        EXPECT_OK(gpu_new_buffer(&x.g, (size_t)T * maxsel * 4, &s1));
        EXPECT_OK(gpu_new_buffer(&x.g, (size_t)T * 4, &c0));
        EXPECT_OK(gpu_new_buffer(&x.g, (size_t)T * 4, &c1));
        float *v = gpu_floats(sc);
        for (size_t i = 0; i < (size_t)T * stride; i++) {
            float r = qgen_prng_float(&x.rng);
            // ties: few distinct values (ties == 1), or many exact zeros (relu'd scores, ties == 2)
            if (cases[ci].ties == 1) r = floorf(r * 16) / 16;
            if (cases[ci].ties == 2 && r < 0.7f) r = 0;
            v[i] = r * 3;
        }
        memset(sx_buffer_contents(s0), 0xff, (size_t)T * maxsel * 4);
        memset(sx_buffer_contents(s1), 0xee, (size_t)T * maxsel * 4);
        memset(sx_buffer_contents(c0), 0, (size_t)T * 4);
        memset(sx_buffer_contents(c1), 0, (size_t)T * 4);
        uint32_t p[4] = {pos0, K, cr, stride};
        sx_arg a0[] = {gpu_buf_arg(sc), gpu_buf_arg(s0), gpu_buf_arg(c0), gpu_bytes_arg(p, 16), gpu_bytes_arg(&maxsel, 4)};
        sx_arg a1[] = {gpu_buf_arg(sc), gpu_buf_arg(s1), gpu_buf_arg(c1), gpu_bytes_arg(p, 16), gpu_bytes_arg(&maxsel, 4)};
        EXPECT_OK(qgen_ctx_run(&x, old, a0, 5, T, 1, 1024));
        EXPECT_OK(qgen_ctx_run(&x, rx, a1, 5, T, 1, 1024));
        const uint32_t *l0 = sx_buffer_contents(s0), *l1 = sx_buffer_contents(s1);
        const uint32_t *n0 = sx_buffer_contents(c0), *n1 = sx_buffer_contents(c1);
        size_t bad = 0, listed = 0;
        for (uint32_t t = 0; t < T; t++) {
            const uint32_t n = pos0 + t + 1;
            if (n / cr <= K) continue;
            listed++;
            if (n0[t] != n1[t] || n0[t] == 0 || memcmp(l0 + (size_t)t * maxsel, l1 + (size_t)t * maxsel, n0[t] * 4) != 0) bad++;
        }
        dbg("ix_select radix: pos0 %u T %u: %zu of %zu listed rows differ\n", pos0, T, bad, listed);
        EXPECT(bad == 0);
        sx_buffer *bs[] = {sc, s0, s1, c0, c1};
        for (size_t i = 0; i < COUNT(bs); i++) sx_buffer_release(bs[i]);
    }
}

TEST(prefill_mmh_pair_matches_two_dense_gemms_bitwise) {
    static Arena ar;
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&ar, &x));
    sx_pipeline *one, *pair;
    Err e = qgen_ctx_pipe(&x, mpp_src, "mmh_dense", &one);
    if (e) SKIP("no tensor ops on this GPU");
    EXPECT_OK(qgen_ctx_pipe(&x, mpp_src, "mmh_dense_pair", &pair));
    // the residual's shape (K 10240, down 320, inject 4) and ragged ones
    static const uint32_t cases[][4] = {{10240, 320, 4, 300}, {10240, 320, 4, 64}, {2560, 50, 7, 77}, {512, 32, 33, 130}};
    for (size_t ci = 0; ci < COUNT(cases); ci++) {
        const uint32_t K = cases[ci][0], N0 = cases[ci][1], N1 = cases[ci][2], M = cases[ci][3];
        sx_buffer *xb, *wb, *y0, *y1, *r0, *r1;
        EXPECT_OK(qgen_ctx_halfs(&x, (size_t)M * K, &xb));
        EXPECT_OK(qgen_ctx_halfs(&x, (size_t)(N0 + N1) * K, &wb));
        EXPECT_OK(gpu_new_buffer(&x.g, (size_t)M * N0 * 4, &y0));
        EXPECT_OK(gpu_new_buffer(&x.g, (size_t)M * N1 * 4, &y1));
        EXPECT_OK(gpu_new_buffer(&x.g, (size_t)M * N0 * 4, &r0));
        EXPECT_OK(gpu_new_buffer(&x.g, (size_t)M * N1 * 4, &r1));
        uint32_t d0[3] = {K, N0, M}, d1[3] = {K, N1, M}, dp[4] = {K, N0, N1, M};
        sx_arg a0[] = {gpu_buf_arg(xb), gpu_buf_arg(wb), gpu_buf_arg(r0), gpu_bytes_arg(d0, 12)};
        sx_arg a1[] = {gpu_buf_arg(xb), {wb, (size_t)N0 * K * 2, NULL, 0}, gpu_buf_arg(r1), gpu_bytes_arg(d1, 12)};
        sx_arg ap[] = {gpu_buf_arg(xb), gpu_buf_arg(wb), gpu_buf_arg(y0), gpu_buf_arg(y1), gpu_bytes_arg(dp, 16)};
        EXPECT_OK(qgen_ctx_run(&x, one, a0, 4, (N0 + 31) / 32, (M + 63) / 64, 32));
        EXPECT_OK(qgen_ctx_run(&x, one, a1, 4, (N1 + 31) / 32, (M + 63) / 64, 32));
        EXPECT_OK(qgen_ctx_run(&x, pair, ap, 5, (N0 + 31) / 32 + (N1 + 31) / 32, (M + 63) / 64, 32));
        bool same = memcmp(sx_buffer_contents(y0), sx_buffer_contents(r0), (size_t)M * N0 * 4) == 0 &&
                    memcmp(sx_buffer_contents(y1), sx_buffer_contents(r1), (size_t)M * N1 * 4) == 0;
        dbg("mmh_dense_pair K %u N %u + %u M %u: %s\n", K, N0, N1, M, same ? "identical" : "DIFFERENT");
        EXPECT(same);
        sx_buffer *bs[] = {xb, wb, y0, y1, r0, r1};
        for (size_t i = 0; i < COUNT(bs); i++) sx_buffer_release(bs[i]);
    }
}

TEST(prefill_expert_gate_up_fused_matches_two_matmuls_and_swiglu_bitwise) {
    static Arena ar;
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&ar, &x));
    sx_pipeline *probe;
    if (qgen_ctx_pipe(&x, mpp_src, "qmmh_g_4_32", &probe)) SKIP("no tensor ops on this GPU");
    sx_pipeline *swh;
    EXPECT_OK(qgen_ctx_pipe(&x, dec_src, "swiglu_h", &swh));
    enum { K = 512, N = 128, E = 3, M = 100 };
    static const uint32_t cfgs[][2] = {{4, 32}, {4, 64}, {5, 64}, {6, 64}, {8, 64}};
    for (size_t ci = 0; ci < COUNT(cfgs); ci++) {
        const bool fast = cfgs[ci][0] == 4 && cfgs[ci][1] == 32;
        const char *src = fast ? mpp_src : qgen_mpp_src;
        sx_pipeline *one, *fused;
        EXPECT_OK(qgen_ctx_pipe(&x, src, fast ? "qmmh_g_4_32" : "qmmh_g_gen", &one));
        EXPECT_OK(qgen_ctx_pipe(&x, src, fast ? "qmmh_gu_g_4_32" : "qmmh_gu_g_gen", &fused));
        uint32_t og[3], ou[3];
        qgen_offs_for(ci, 0, og);
        qgen_offs_for(ci, 1, ou);
        QgenMat mg, mu;
        EXPECT_OK(qgen_ctx_mat(&x, E, N, K, cfgs[ci], og, &mg));
        EXPECT_OK(qgen_ctx_mat(&x, E, N, K, cfgs[ci], ou, &mu));
        sx_buffer *xb, *yg, *yu, *hr, *hf, *tb, *nt;
        EXPECT_OK(qgen_ctx_halfs(&x, M * K, &xb));
        EXPECT_OK(gpu_new_buffer(&x.g, M * N * 4, &yg));
        EXPECT_OK(gpu_new_buffer(&x.g, M * N * 4, &yu));
        EXPECT_OK(gpu_new_buffer(&x.g, M * N * 2, &hr));
        EXPECT_OK(gpu_new_buffer(&x.g, M * N * 2, &hf));
        // scale the inputs so that SwiGLU sees both signs and large gates
        _Float16 *xh = sx_buffer_contents(xb);
        for (size_t i = 0; i < M * K; i++) xh[i] = (_Float16)((float)xh[i] * 8);
        const uint32_t tiles[3][4] = {{2, 0, 40, 0}, {0, 40, 70, 0}, {1, 70, 100, 0}};
        EXPECT_OK(gpu_new_buffer(&x.g, sizeof tiles, &tb));
        memcpy(sx_buffer_contents(tb), tiles, sizeof tiles);
        EXPECT_OK(gpu_new_buffer(&x.g, 4, &nt));
        *(uint32_t *)sx_buffer_contents(nt) = 3;
        sx_arg ag[3], au[3];
        qgen_mat_args(&mg, ag);
        qgen_mat_args(&mu, au);
        uint32_t d[3] = {K, N, M}, q2[2] = {cfgs[ci][0], cfgs[ci][1]}, q4[4] = {q2[0], q2[1], q2[0], q2[1]};
        uint32_t st[4] = {(uint32_t)qgen_mat_w_stride(&mg), (uint32_t)qgen_mat_s_stride(&mg), (uint32_t)qgen_mat_w_stride(&mu),
                          (uint32_t)qgen_mat_s_stride(&mu)};
        uint32_t sh6[6] = {mg.sh[0], mg.sh[1], mg.sh[2], mu.sh[0], mu.sh[1], mu.sh[2]};
        sx_arg a1[] = {ag[0], ag[1], ag[2], gpu_buf_arg(xb), gpu_buf_arg(yg), gpu_bytes_arg(d, 12), gpu_bytes_arg(mg.sh, 12),
                       gpu_buf_arg(tb), gpu_buf_arg(nt), gpu_bytes_arg(st, 8), gpu_bytes_arg(q2, 8)};
        sx_arg a2[] = {au[0], au[1], au[2], gpu_buf_arg(xb), gpu_buf_arg(yu), gpu_bytes_arg(d, 12), gpu_bytes_arg(mu.sh, 12),
                       gpu_buf_arg(tb), gpu_buf_arg(nt), gpu_bytes_arg(st + 2, 8), gpu_bytes_arg(q2, 8)};
        EXPECT_OK(qgen_ctx_run(&x, one, a1, fast ? 10 : 11, N / 64, 3 + 1, 128));
        EXPECT_OK(qgen_ctx_run(&x, one, a2, fast ? 10 : 11, N / 64, 3 + 1, 128));
        uint32_t n = M * N;
        sx_arg as[] = {gpu_buf_arg(yg), gpu_buf_arg(yu), gpu_buf_arg(hr), gpu_bytes_arg(&n, 4)};
        EXPECT_OK(qgen_ctx_run(&x, swh, as, 4, (n + 255) / 256, 1, 256));
        sx_arg af[] = {ag[0], ag[1], ag[2], au[0], au[1], au[2], gpu_buf_arg(xb), gpu_buf_arg(hf), gpu_bytes_arg(d, 12),
                       gpu_bytes_arg(sh6, 24), gpu_buf_arg(tb), gpu_buf_arg(nt), gpu_bytes_arg(st, fast ? 8 : 16),
                       gpu_bytes_arg(q4, 16)};
        EXPECT_OK(qgen_ctx_run(&x, fused, af, fast ? 13 : 14, N / 64, 3 + 1, 128));
        const uint16_t *r = sx_buffer_contents(hr), *f = sx_buffer_contents(hf);
        size_t diff = 0;
        for (size_t i = 0; i < M * N; i++) diff += r[i] != f[i];
        dbg("gate+up+swiglu fused %u/%u: %zu of %d values differ\n", cfgs[ci][0], cfgs[ci][1], diff, M * N);
        EXPECT(diff == 0);
        qgen_mat_deinit(&mg);
        qgen_mat_deinit(&mu);
        sx_buffer *bs[] = {xb, yg, yu, hr, hf, tb, nt};
        for (size_t i = 0; i < COUNT(bs); i++) sx_buffer_release(bs[i]);
    }
}

TEST(prefill_ix_score_mma_is_f32_level_and_tiling_independent) {
    static Arena ar;
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&ar, &x));
    sx_pipeline *split, *mma, *ref32;
    if (qgen_ctx_pipe(&x, mpp_src, "ix_score_mma", &mma)) SKIP("no tensor ops on this GPU");
    EXPECT_OK(qgen_ctx_pipe(&x, mpp_src, "split_half", &split));
    EXPECT_OK(qgen_ctx_pipe(&x, dec_src, "ix_score_t", &ref32));
    enum { T = 100, NB = 3001, D = 128, S = NB + 5 };
    sx_buffer *qb, *kb, *qs, *ks, *s0, *s1, *s2;
    EXPECT_OK(gpu_new_buffer(&x.g, T * 4 * D * 4, &qb));
    EXPECT_OK(gpu_new_buffer(&x.g, NB * D * 4, &kb));
    EXPECT_OK(gpu_new_buffer(&x.g, T * 4 * D * 2 * 2, &qs));
    EXPECT_OK(gpu_new_buffer(&x.g, NB * D * 2 * 2, &ks));
    EXPECT_OK(gpu_new_buffer(&x.g, T * S * 4, &s0));
    EXPECT_OK(gpu_new_buffer(&x.g, T * S * 4, &s1));
    EXPECT_OK(gpu_new_buffer(&x.g, T * S * 4, &s2));
    float *q = gpu_floats(qb), *k = gpu_floats(kb);
    // normed, roped vectors: entries of size about 1, a few large ones
    for (size_t i = 0; i < T * 4 * D; i++) q[i] = (qgen_prng_float(&x.rng) * 2 - 1) * (i % 37 == 0 ? 6.0f : 1.5f);
    for (size_t i = 0; i < NB * D; i++) k[i] = (qgen_prng_float(&x.rng) * 2 - 1) * (i % 41 == 0 ? 5.0f : 1.2f);
    uint32_t nq = T * 4 * D, nk = NB * D;
    sx_arg aq[] = {gpu_buf_arg(qb), gpu_buf_arg(qs), {qs, (size_t)nq * 2, NULL, 0}, gpu_bytes_arg(&nq, 4)};
    sx_arg ak[] = {gpu_buf_arg(kb), gpu_buf_arg(ks), {ks, (size_t)nk * 2, NULL, 0}, gpu_bytes_arg(&nk, 4)};
    EXPECT_OK(qgen_ctx_run(&x, split, aq, 4, (nq + 255) / 256, 1, 256));
    EXPECT_OK(qgen_ctx_run(&x, split, ak, 4, (nk + 255) / 256, 1, 256));
    uint32_t p[3] = {T, NB, S}, lo[2] = {nq, nk};
    sx_arg am[] = {gpu_buf_arg(qs), gpu_buf_arg(ks), gpu_buf_arg(s0), gpu_bytes_arg(p, 12), gpu_bytes_arg(lo, 8)};
    EXPECT_OK(qgen_ctx_run(&x, mma, am, 5, (NB + 63) / 64, (T + 15) / 16, 128));
    sx_arg a32[] = {gpu_buf_arg(qb), gpu_buf_arg(kb), gpu_buf_arg(s1), gpu_bytes_arg(p, 12)};
    EXPECT_OK(qgen_ctx_run(&x, ref32, a32, 4, (NB + 31) / 32, (T + 31) / 32, 128));
    // the same queries from token 16 on, as a later slice of a chunk would read them
    uint32_t p2[3] = {T - 16, NB, S};
    sx_arg a2[] = {{qs, (size_t)16 * 4 * D * 2, NULL, 0}, gpu_buf_arg(ks), gpu_buf_arg(s2), gpu_bytes_arg(p2, 12), gpu_bytes_arg(lo, 8)};
    EXPECT_OK(qgen_ctx_run(&x, mma, a2, 5, (NB + 63) / 64, (T - 16 + 15) / 16, 128));
    const float *m = gpu_floats(s0), *f = gpu_floats(s1), *m2 = gpu_floats(s2);
    double worst_m = 0, worst_f = 0;
    size_t tiling_diff = 0;
    for (size_t t = 0; t < T; t++)
        for (size_t b = 0; b < NB; b++) {
            double sc = 0, mag = 0;
            for (size_t h = 0; h < 4; h++) {
                double d = 0, a = 0;
                for (size_t e = 0; e < D; e++) {
                    d += (double)q[(t * 4 + h) * D + e] * (double)k[b * D + e];
                    a += fabs((double)q[(t * 4 + h) * D + e] * (double)k[b * D + e]);
                }
                sc += d > 0 ? d : 0;
                mag += a;
            }
            sc /= sqrt(128.0), mag /= sqrt(128.0);
            worst_m = fmax(worst_m, fabs((double)m[t * S + b] - sc) / mag);
            worst_f = fmax(worst_f, fabs((double)f[t * S + b] - sc) / mag);
            if (t >= 16 && memcmp(&m[t * S + b], &m2[(t - 16) * S + b], 4) != 0) tiling_diff++;
        }
    dbg("ix_score_mma: worst error %.2e of sum |q_e k_e| (f32 kernel %.2e); %zu scores differ across tilings\n", worst_m, worst_f,
        tiling_diff);
    EXPECT(worst_m < TOL_IX_SCORE_REL);
    EXPECT(tiling_diff == 0);
    sx_buffer *bs[] = {qb, kb, qs, ks, s0, s1, s2};
    for (size_t i = 0; i < COUNT(bs); i++) sx_buffer_release(bs[i]);
}

static double dot_f64(const float *w, const float *x, size_t n) {
    double acc = 0;
    for (size_t i = 0; i < n; i++) acc += (double)w[i] * (double)x[i];
    return acc;
}

// Distance from v to the nearest half below or above r, in units of the half spacing at r.
static double half_ulps(float v, double r) {
    const double a = fabs(r) < 6.103515625e-05 ? 6.103515625e-05 : fabs(r);
    const double ulp = ldexp(1.0, (int)floor(log2(a)) - 10);
    return fabs((double)v - r) / ulp;
}

TEST(prefill_expert_fragment_kernels_match_the_qmmh_kernels_bitwise) {
    static Arena ar;
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&ar, &x));
    sx_pipeline *probe;
    if (qgen_ctx_pipe(&x, mpp_src, "qmmh_g_4_32", &probe)) SKIP("no tensor ops on this GPU");
    enum { K = 512, N = 128, E = 3, M = 100 };
    // tiles of 64, 13, 1 and 22 rows (partial simdgroup blocks, one-row tiles)
    const uint32_t tiles[4][4] = {{2, 0, 64, 0}, {2, 64, 77, 0}, {0, 77, 78, 0}, {1, 78, 100, 0}};
    static const uint32_t cfgs[][2] = {{4, 32}, {4, 64}, {5, 32}, {5, 64}, {6, 64}, {8, 64}};
    for (size_t ci = 0; ci < COUNT(cfgs); ci++) {
        char nm[48];
        sx_pipeline *gu, *mf, *mh;
        snprintf(nm, sizeof nm, "qn_gu_%u_%u", cfgs[ci][0], cfgs[ci][1]);
        EXPECT_OK(qgen_ctx_pipe(&x, qgen_moe_src, nm, &gu));
        snprintf(nm, sizeof nm, "qn_mm_%u_%u_f", cfgs[ci][0], cfgs[ci][1]);
        EXPECT_OK(qgen_ctx_pipe(&x, qgen_moe_src, nm, &mf));
        snprintf(nm, sizeof nm, "qn_mm_%u_%u_h", cfgs[ci][0], cfgs[ci][1]);
        EXPECT_OK(qgen_ctx_pipe(&x, qgen_moe_src, nm, &mh));
        uint32_t og[3], ou[3];
        qgen_offs_for(ci, 0, og);
        qgen_offs_for(ci, 1, ou);
        QgenMat mg, mu;
        EXPECT_OK(qgen_ctx_mat(&x, E, N, K, cfgs[ci], og, &mg));
        EXPECT_OK(qgen_ctx_mat(&x, E, N, K, cfgs[ci], ou, &mu));
        sx_buffer *xb, *hb, *yf, *yh, *tb, *nt;
        EXPECT_OK(qgen_ctx_halfs(&x, M * K, &xb));
        _Float16 *xh = sx_buffer_contents(xb);
        // gates of both signs, some large (8-bit weights are 16x larger: outputs stay below the half range)
        const float xs = cfgs[ci][0] == 8 ? 0.5f : 8.0f;
        for (size_t i = 0; i < M * K; i++) xh[i] = (_Float16)((float)xh[i] * xs);
        EXPECT_OK(gpu_new_buffer(&x.g, M * N * 2, &hb));
        EXPECT_OK(gpu_new_buffer(&x.g, M * N * 4, &yf));
        EXPECT_OK(gpu_new_buffer(&x.g, M * N * 2, &yh));
        EXPECT_OK(gpu_new_buffer(&x.g, sizeof tiles, &tb));
        memcpy(sx_buffer_contents(tb), tiles, sizeof tiles);
        EXPECT_OK(gpu_new_buffer(&x.g, 4, &nt));
        *(uint32_t *)sx_buffer_contents(nt) = 4;
        sx_arg ag[3], au[3];
        qgen_mat_args(&mg, ag);
        qgen_mat_args(&mu, au);
        uint32_t d[3] = {K, N, M};
        uint32_t st[4] = {(uint32_t)qgen_mat_w_stride(&mg), (uint32_t)qgen_mat_s_stride(&mg), (uint32_t)qgen_mat_w_stride(&mu),
                          (uint32_t)qgen_mat_s_stride(&mu)};
        uint32_t sh6[6] = {mg.sh[0], mg.sh[1], mg.sh[2], mu.sh[0], mu.sh[1], mu.sh[2]};
        sx_arg a1[] = {ag[0], ag[1], ag[2], au[0], au[1], au[2], gpu_buf_arg(xb), gpu_buf_arg(hb), gpu_bytes_arg(d, 12),
                       gpu_bytes_arg(sh6, 24), gpu_buf_arg(tb), gpu_buf_arg(nt), gpu_bytes_arg(st, 16)};
        EXPECT_OK(qgen_ctx_run(&x, gu, a1, COUNT(a1), N / 32, 4 + 1, 128));
        // the down form on the gate matrix (one matrix, K = 512)
        sx_arg a2[] = {ag[0], ag[1], ag[2], gpu_buf_arg(xb), gpu_buf_arg(yf), gpu_bytes_arg(d, 12), gpu_bytes_arg(mg.sh, 12),
                       gpu_buf_arg(tb), gpu_buf_arg(nt), gpu_bytes_arg(st, 8)};
        EXPECT_OK(qgen_ctx_run(&x, mf, a2, COUNT(a2), N / 64, 4 + 1, 128));
        a2[4] = gpu_buf_arg(yh);
        EXPECT_OK(qgen_ctx_run(&x, mh, a2, COUNT(a2), N / 64, 4 + 1, 128));
        // the kernels these replace, on the same tiles
        const bool fast = cfgs[ci][0] == 4 && cfgs[ci][1] == 32;
        sx_pipeline *ogu, *omm;
        EXPECT_OK(qgen_ctx_pipe(&x, fast ? mpp_src : qgen_mpp_src, fast ? "qmmh_gu_g_4_32" : "qmmh_gu_g_gen", &ogu));
        EXPECT_OK(qgen_ctx_pipe(&x, fast ? mpp_src : qgen_mpp_src, fast ? "qmmh_g_4_32" : "qmmh_g_gen", &omm));
        sx_buffer *ho, *yo;
        EXPECT_OK(gpu_new_buffer(&x.g, M * N * 2, &ho));
        EXPECT_OK(gpu_new_buffer(&x.g, M * N * 4, &yo));
        uint32_t q4[4] = {cfgs[ci][0], cfgs[ci][1], cfgs[ci][0], cfgs[ci][1]};
        sx_arg o1[] = {ag[0], ag[1], ag[2], au[0], au[1], au[2], gpu_buf_arg(xb), gpu_buf_arg(ho), gpu_bytes_arg(d, 12),
                       gpu_bytes_arg(sh6, 24), gpu_buf_arg(tb), gpu_buf_arg(nt), gpu_bytes_arg(st, fast ? 8 : 16), gpu_bytes_arg(q4, 16)};
        EXPECT_OK(qgen_ctx_run(&x, ogu, o1, fast ? 13 : 14, N / 64, 4 + 1, 128));
        sx_arg o2[] = {ag[0], ag[1], ag[2], gpu_buf_arg(xb), gpu_buf_arg(yo), gpu_bytes_arg(d, 12), gpu_bytes_arg(mg.sh, 12),
                       gpu_buf_arg(tb), gpu_buf_arg(nt), gpu_bytes_arg(st, 8), gpu_bytes_arg(q4, 8)};
        EXPECT_OK(qgen_ctx_run(&x, omm, o2, fast ? 10 : 11, N / 64, 4 + 1, 128));
        size_t gu_same = 0, mm_same = 0;
        for (size_t i = 0; i < M * N; i++) {
            gu_same += memcmp((const uint16_t *)sx_buffer_contents(hb) + i, (const uint16_t *)sx_buffer_contents(ho) + i, 2) == 0;
            mm_same += memcmp(gpu_floats(yf) + i, gpu_floats(yo) + i, 4) == 0;
        }
        dbg("qn %u/%u: against the qmmh kernels %zu / %zu (gate+up) and %zu / %zu (matmul) values bit-identical\n", cfgs[ci][0],
            cfgs[ci][1], gu_same, (size_t)(M * N), mm_same, (size_t)(M * N));
        EXPECT(gu_same == (size_t)(M * N) && mm_same == (size_t)(M * N));
        { // the row-mapped form: the same rows read in place from 40 token rows
            enum { T = 40 };
            sx_pipeline *gum;
            snprintf(nm, sizeof nm, "qn_gu_map_%u_%u", cfgs[ci][0], cfgs[ci][1]);
            EXPECT_OK(qgen_ctx_pipe(&x, qgen_moe_src, nm, &gum));
            sx_buffer *tx, *tk, *hm;
            EXPECT_OK(gpu_new_buffer(&x.g, T * K * 2, &tx));
            EXPECT_OK(gpu_new_buffer(&x.g, M * 4, &tk));
            EXPECT_OK(gpu_new_buffer(&x.g, M * N * 2, &hm));
            _Float16 *txh = sx_buffer_contents(tx);
            uint32_t *tki = sx_buffer_contents(tk);
            for (size_t t = 0; t < T; t++) memcpy(txh + t * K, xh + t * K, K * 2);
            for (size_t i = 0; i < M; i++) tki[i] = (uint32_t)((i * 7 + i / 13) % T);
            // the gathered copy those rows make, in xb
            for (size_t i = 0; i < M; i++) memcpy(xh + i * K, txh + (size_t)tki[i] * K, K * 2);
            EXPECT_OK(qgen_ctx_run(&x, gu, a1, COUNT(a1), N / 32, 4 + 1, 128));
            sx_arg am[] = {ag[0], ag[1], ag[2], au[0], au[1], au[2], gpu_buf_arg(tx), gpu_buf_arg(hm), gpu_bytes_arg(d, 12),
                           gpu_bytes_arg(sh6, 24), gpu_buf_arg(tb), gpu_buf_arg(nt), gpu_bytes_arg(st, 16), gpu_buf_arg(tk)};
            EXPECT_OK(qgen_ctx_run(&x, gum, am, COUNT(am), N / 32, 4 + 1, 128));
            const bool same = memcmp(sx_buffer_contents(hb), sx_buffer_contents(hm), M * N * 2) == 0;
            dbg("qn %u/%u: row-mapped gate+up+swiglu %s the gathered rows' result\n", cfgs[ci][0], cfgs[ci][1],
                same ? "equals" : "DIFFERS FROM");
            EXPECT(same);
            sx_buffer_release(tx), sx_buffer_release(tk), sx_buffer_release(hm);
            // the gathered rows stand in xb from here on: the matmul outputs again for the f64 check
            a2[4] = gpu_buf_arg(yf);
            EXPECT_OK(qgen_ctx_run(&x, mf, a2, COUNT(a2), N / 64, 4 + 1, 128));
            a2[4] = gpu_buf_arg(yh);
            EXPECT_OK(qgen_ctx_run(&x, mh, a2, COUNT(a2), N / 64, 4 + 1, 128));
        }
        sx_buffer_release(ho), sx_buffer_release(yo);
        float *xf = calloc(M * K, 4), *wg = calloc(K, 4), *wu = calloc(K, 4), *rf = calloc(M * N, 4);
        double *rh = calloc(M * N, sizeof(double)), hmax = 0;
        for (size_t i = 0; i < M * K; i++) xf[i] = (float)xh[i];
        for (size_t ti = 0; ti < 4; ti++)
            for (size_t n = 0; n < N; n++) {
                qgen_mat_row_half(&mg, tiles[ti][0], n, wg);
                qgen_mat_row_half(&mu, tiles[ti][0], n, wu);
                for (size_t row = tiles[ti][1]; row < tiles[ti][2]; row++) {
                    const double g = dot_f64(wg, xf + row * K, K), u = dot_f64(wu, xf + row * K, K);
                    rf[row * N + n] = (float)g;
                    rh[row * N + n] = g / (1 + exp(-g)) * u;
                    hmax = fmax(hmax, fabs(rh[row * N + n]));
                }
            }
        const _Float16 *hg = sx_buffer_contents(hb), *hh = sx_buffer_contents(yh);
        const float *ff = gpu_floats(yf);
        size_t over = 0, hdiff = 0;
        double worst = 0;
        for (size_t i = 0; i < M * N; i++) {
            const double e = half_ulps((float)hg[i], rh[i]);
            worst = fmax(worst, e);
            // one half rounding, plus the f32 sums' error (TOL_QMM_REL of the largest output)
            if (fabs((double)(float)hg[i] - rh[i]) > ldexp(fmax(fabs(rh[i]), 6.103515625e-05), -10) + TOL_QMM_REL * hmax) over++;
            if (memcmp(&hh[i], &(_Float16){(_Float16)ff[i]}, 2) != 0) hdiff++;
        }
        const float mm_err = ops_max_rel_err(ff, rf, M * N);
        dbg("qn %u/%u: gate+up+swiglu worst %.2f half ulps, %zu over; matmul max rel err %.2e; half output %zu differ from half(f32)\n",
            cfgs[ci][0], cfgs[ci][1], worst, over, (double)mm_err, hdiff);
        EXPECT(over == 0);
        EXPECT(mm_err < TOL_QMM_REL);
        EXPECT(hdiff == 0);
        free(xf), free(wg), free(wu), free(rf), free(rh);
        qgen_mat_deinit(&mg);
        qgen_mat_deinit(&mu);
        sx_buffer *bs[] = {xb, hb, yf, yh, tb, nt};
        for (size_t i = 0; i < COUNT(bs); i++) sx_buffer_release(bs[i]);
    }
}

// The staged GDN prompt kernel against gdn_step (bitwise under SAETTA_METAL_MATH=safe), and
// bitwise independent of chunk boundaries (the state carried between chunks of 9+ tokens).
TEST(prefill_gdn_step_t_matches_gdn_step) {
    static Arena ar;
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&ar, &x));
    sx_pipeline *p0, *p1;
    EXPECT_OK(qgen_ctx_pipe(&x, dec_src, "gdn_step", &p0));
    EXPECT_OK(qgen_ctx_pipe(&x, dec_src, "gdn_step_t", &p1));
    enum { NK = 16, NV = 48, DK = 128, DV = 128, KD = NK * DK, CONV = 2 * KD + NV * DV };
    static const uint32_t Ts[] = {37, 8, 1, 300};
    for (size_t ti = 0; ti < COUNT(Ts); ti++) {
        const uint32_t T = Ts[ti];
        sx_buffer *cv, *ga, *gb, *al, *dt, *s0, *sa, *sb, *oa, *ob, *h;
        EXPECT_OK(qgen_ctx_floats(&x, (size_t)T * CONV, -0.3f, 0.3f, &cv));
        EXPECT_OK(qgen_ctx_floats(&x, (size_t)T * NV, -4, 4, &ga));
        EXPECT_OK(qgen_ctx_floats(&x, (size_t)T * NV, -3, 3, &gb));
        EXPECT_OK(qgen_ctx_floats(&x, NV, -3, 1, &al));
        EXPECT_OK(qgen_ctx_floats(&x, NV, -1, 1, &dt));
        EXPECT_OK(qgen_ctx_floats(&x, (size_t)NV * DK * DV, -0.5f, 0.5f, &s0));
        EXPECT_OK(gpu_new_buffer(&x.g, (size_t)NV * DK * DV * 4, &sa));
        EXPECT_OK(gpu_new_buffer(&x.g, (size_t)NV * DK * DV * 4, &sb));
        EXPECT_OK(gpu_new_buffer(&x.g, (size_t)T * NV * DV * 4, &oa));
        EXPECT_OK(gpu_new_buffer(&x.g, (size_t)T * NV * DV * 4, &ob));
        EXPECT_OK(gpu_new_buffer(&x.g, 16, &h));
        struct { uint32_t nk, nv, dk, dv, key_dim, conv_dim, T; float eps; uint32_t save, slot; } gp = {NK, NV, DK, DV, KD, CONV, T, 1e-6f, 0, 0};
        sx_arg a0[] = {gpu_buf_arg(cv), gpu_buf_arg(ga), gpu_buf_arg(gb), gpu_buf_arg(al), gpu_buf_arg(dt), gpu_buf_arg(sa),
                       gpu_buf_arg(oa), gpu_bytes_arg(&gp, sizeof gp), gpu_buf_arg(h), gpu_buf_arg(s0)};
        EXPECT_OK(qgen_ctx_run(&x, p0, a0, COUNT(a0), DV / 16, NV, 64));
        sx_arg a1[] = {gpu_buf_arg(cv), gpu_buf_arg(ga), gpu_buf_arg(gb), gpu_buf_arg(al), gpu_buf_arg(dt), gpu_buf_arg(sb),
                       gpu_buf_arg(ob), gpu_bytes_arg(&gp, sizeof gp), gpu_buf_arg(h), gpu_buf_arg(s0)};
        EXPECT_OK(qgen_ctx_run(&x, p1, a1, COUNT(a1), DV / 16, NV, 64));
        const bool so = memcmp(sx_buffer_contents(oa), sx_buffer_contents(ob), (size_t)T * NV * DV * 4) == 0;
        const bool ss = memcmp(sx_buffer_contents(sa), sx_buffer_contents(sb), (size_t)NV * DK * DV * 4) == 0;
        const float eo = ops_max_rel_err(gpu_floats(ob), gpu_floats(oa), (size_t)T * NV * DV);
        // the same tokens in two chunks of 9+ tokens, the state carried: bitwise the same as one
        size_t split_diff = 0;
        if (T > 2 * 9) {
            const uint32_t T1 = T / 2 + 3, T2 = T - T1;
            sx_buffer *sc, *oc;
            EXPECT_OK(gpu_new_buffer(&x.g, (size_t)NV * DK * DV * 4, &sc));
            EXPECT_OK(gpu_new_buffer(&x.g, (size_t)T * NV * DV * 4, &oc));
            gp.T = T1;
            sx_arg c1[] = {gpu_buf_arg(cv), gpu_buf_arg(ga), gpu_buf_arg(gb), gpu_buf_arg(al), gpu_buf_arg(dt), gpu_buf_arg(sc),
                           gpu_buf_arg(oc), gpu_bytes_arg(&gp, sizeof gp), gpu_buf_arg(h), gpu_buf_arg(s0)};
            EXPECT_OK(qgen_ctx_run(&x, p1, c1, COUNT(c1), DV / 16, NV, 64));
            gp.T = T2;
            sx_arg c2[] = {{cv, (size_t)T1 * CONV * 4, NULL, 0}, {ga, (size_t)T1 * NV * 4, NULL, 0}, {gb, (size_t)T1 * NV * 4, NULL, 0},
                           gpu_buf_arg(al), gpu_buf_arg(dt), gpu_buf_arg(sc), {oc, (size_t)T1 * NV * DV * 4, NULL, 0},
                           gpu_bytes_arg(&gp, sizeof gp), gpu_buf_arg(h), gpu_buf_arg(sc)};
            EXPECT_OK(qgen_ctx_run(&x, p1, c2, COUNT(c2), DV / 16, NV, 64));
            gp.T = T;
            for (size_t i = 0; i < (size_t)T * NV * DV; i++) split_diff += memcmp(gpu_floats(oc) + i, gpu_floats(ob) + i, 4) != 0;
            for (size_t i = 0; i < (size_t)NV * DK * DV; i++) split_diff += memcmp(gpu_floats(sc) + i, gpu_floats(sb) + i, 4) != 0;
            sx_buffer_release(sc), sx_buffer_release(oc);
        }
        dbg("gdn_step_t T %u: outputs %s gdn_step's (max rel %.2e), state %s; two chunks: %zu values differ from one\n", T,
            so ? "equal" : "differ from", (double)eo, ss ? "equal" : "differs", split_diff);
        // fast math may contract differently from gdn_step: rounding-level (TOL_QMATVEC_REL)
        EXPECT(eo < TOL_QMATVEC_REL);
        EXPECT(split_diff == 0);
        sx_buffer *bs[] = {cv, ga, gb, al, dt, s0, sa, sb, oa, ob, h};
        for (size_t i = 0; i < COUNT(bs); i++) sx_buffer_release(bs[i]);
    }
}

// gdn_step_t against a scalar f64 recurrence (docs/model.md: per token g = -exp(A_log) *
// softplus(a + dt_bias), S <- S * exp(g), delta = (v - S k) * sigmoid(b), S <- S + k delta,
// o = S q), the same layout as the kernel: state [hv][dv][dk], conv rows q | k | v.
TEST(prefill_gdn_step_t_matches_a_scalar_recurrence) {
    static Arena ar;
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&ar, &x));
    sx_pipeline *p1;
    EXPECT_OK(qgen_ctx_pipe(&x, dec_src, "gdn_step_t", &p1));
    enum { NK = 2, NV = 4, DK = 128, DV = 32, KD = NK * DK, CONV = 2 * KD + NV * DV };
    static const uint32_t Ts[] = {1, 8, 21};
    for (size_t ti = 0; ti < COUNT(Ts); ti++) {
        const uint32_t T = Ts[ti];
        sx_buffer *cv, *ga, *gb, *al, *dt, *s0, *sb, *ob, *h;
        EXPECT_OK(qgen_ctx_floats(&x, (size_t)T * CONV, -0.3f, 0.3f, &cv));
        EXPECT_OK(qgen_ctx_floats(&x, (size_t)T * NV, -4, 4, &ga));
        EXPECT_OK(qgen_ctx_floats(&x, (size_t)T * NV, -3, 3, &gb));
        EXPECT_OK(qgen_ctx_floats(&x, NV, -3, 1, &al));
        EXPECT_OK(qgen_ctx_floats(&x, NV, -1, 1, &dt));
        EXPECT_OK(qgen_ctx_floats(&x, (size_t)NV * DK * DV, -0.5f, 0.5f, &s0));
        EXPECT_OK(gpu_new_buffer(&x.g, (size_t)NV * DK * DV * 4, &sb));
        EXPECT_OK(gpu_new_buffer(&x.g, (size_t)T * NV * DV * 4, &ob));
        EXPECT_OK(gpu_new_buffer(&x.g, 16, &h));
        struct { uint32_t nk, nv, dk, dv, key_dim, conv_dim, T; float eps; uint32_t save, slot; } gp = {NK, NV, DK, DV, KD, CONV, T, 1e-6f, 0, 0};
        sx_arg a1[] = {gpu_buf_arg(cv), gpu_buf_arg(ga), gpu_buf_arg(gb), gpu_buf_arg(al), gpu_buf_arg(dt), gpu_buf_arg(sb),
                       gpu_buf_arg(ob), gpu_bytes_arg(&gp, sizeof gp), gpu_buf_arg(h), gpu_buf_arg(s0)};
        EXPECT_OK(qgen_ctx_run(&x, p1, a1, COUNT(a1), DV / 16, NV, 64));
        const float *C = gpu_floats(cv), *A = gpu_floats(ga), *B = gpu_floats(gb), *AL = gpu_floats(al), *DT = gpu_floats(dt);
        double *S = malloc((size_t)NV * DK * DV * sizeof *S), *O = malloc((size_t)T * NV * DV * sizeof *O);
        for (size_t i = 0; i < (size_t)NV * DK * DV; i++) S[i] = gpu_floats(s0)[i];
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t hv = 0; hv < NV; hv++) {
                const uint32_t kh = hv / (NV / NK);
                const float *q = C + (size_t)t * CONV + kh * DK, *k = q + KD, *v = C + (size_t)t * CONV + 2 * KD + hv * DV;
                const double z = (double)A[t * NV + hv] + DT[hv], sp = z > 20 ? z : log1p(exp(z));
                const double decay = exp(-exp((double)AL[hv]) * sp), beta = 1 / (1 + exp(-(double)B[t * NV + hv]));
                for (uint32_t j = 0; j < DV; j++) {
                    double *s = S + ((size_t)hv * DV + j) * DK, kv = 0, o = 0;
                    for (uint32_t r = 0; r < DK; r++) { s[r] *= decay; kv += s[r] * k[r]; }
                    const double delta = (v[j] - kv) * beta;
                    for (uint32_t r = 0; r < DK; r++) { s[r] += k[r] * delta; o += s[r] * q[r]; }
                    O[((size_t)t * NV + hv) * DV + j] = o;
                }
            }
        // f32 sums of 128 products over up to 21 steps of a contracting recurrence, against the
        // largest output (the layer-level f32 bound)
        double omax = 0, oerr = 0, smax = 0, serr = 0;
        const float *go = gpu_floats(ob), *gs = gpu_floats(sb);
        for (size_t i = 0; i < (size_t)T * NV * DV; i++) omax = fmax(omax, fabs(O[i])), oerr = fmax(oerr, fabs(go[i] - O[i]));
        for (size_t i = 0; i < (size_t)NV * DK * DV; i++) smax = fmax(smax, fabs(S[i])), serr = fmax(serr, fabs(gs[i] - S[i]));
        dbg("gdn_step_t T %u vs f64: output err %.2e of max %.2e, state err %.2e of max %.2e\n", T, oerr, omax, serr, smax);
        EXPECT(oerr <= TOL_LAYER_REL * omax);
        EXPECT(serr <= TOL_LAYER_REL * smax);
        free(S), free(O);
        sx_buffer *bs[] = {cv, ga, gb, al, dt, s0, sb, ob, h};
        for (size_t i = 0; i < COUNT(bs); i++) sx_buffer_release(bs[i]);
    }
}

// moe_combine_gh against a scalar f64 sum: y = sum over slots of weight * half slot output
// (read through inv) + sigmoid(shared gate) * shared expert output.
TEST(prefill_moe_combine_gh_matches_a_scalar_sum) {
    static Arena ar;
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&ar, &x));
    sx_pipeline *p;
    EXPECT_OK(qgen_ctx_pipe(&x, dec_src, "moe_combine_gh", &p));
    enum { H = 256, K = 10, T = 7 };
    sx_buffer *yd, *wt, *sy, *sg, *y, *inv;
    EXPECT_OK(gpu_new_buffer(&x.g, (size_t)T * K * H * 2, &yd));
    EXPECT_OK(qgen_ctx_floats(&x, (size_t)T * K, 0, 1, &wt));
    EXPECT_OK(qgen_ctx_floats(&x, (size_t)T * H, -2, 2, &sy));
    EXPECT_OK(qgen_ctx_floats(&x, T, -3, 3, &sg));
    EXPECT_OK(gpu_new_buffer(&x.g, (size_t)T * H * 4, &y));
    EXPECT_OK(gpu_new_buffer(&x.g, (size_t)T * K * 4, &inv));
    _Float16 *hd = sx_buffer_contents(yd);
    uint32_t *iv = sx_buffer_contents(inv);
    for (size_t i = 0; i < (size_t)T * K * H; i++) hd[i] = (_Float16)(((int)(i * 2654435761u % 2001) - 1000) * 0.03f);
    for (uint32_t i = 0; i < T * K; i++) iv[i] = (i * 37 + 5) % (T * K); // a permutation (gcd(37, 70) = 1)
    uint32_t pr[3] = {H, K, T};
    sx_arg a[] = {gpu_buf_arg(yd), gpu_buf_arg(wt), gpu_buf_arg(sy), gpu_buf_arg(sg), gpu_buf_arg(y), gpu_bytes_arg(pr, 12), gpu_buf_arg(inv)};
    EXPECT_OK(qgen_ctx_run(&x, p, a, COUNT(a), (T * H + 63) / 64, 1, 64));
    const float *W = gpu_floats(wt), *SY = gpu_floats(sy), *SG = gpu_floats(sg), *Y = gpu_floats(y);
    double err = 0, ymax = 0;
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t j = 0; j < H; j++) {
            double r = 0;
            for (uint32_t s = 0; s < K; s++) r += (double)W[t * K + s] * (double)hd[(size_t)iv[t * K + s] * H + j];
            r += SY[t * H + j] / (1 + exp(-(double)SG[t]));
            ymax = fmax(ymax, fabs(r));
            err = fmax(err, fabs(Y[t * H + j] - r));
        }
    dbg("moe_combine_gh vs f64: max err %.2e of max %.2e\n", err, ymax);
    EXPECT(err <= TOL_QMATVEC_REL * ymax);
    sx_buffer *bs[] = {yd, wt, sy, sg, y, inv};
    for (size_t i = 0; i < COUNT(bs); i++) sx_buffer_release(bs[i]);
}
