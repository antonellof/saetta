// Flash-Next prompt-chunk kernels against the kernels they replace, on random data (no pack
// needed): the radix QSA block selection (ix_select_rx_t) against the 32-pass search
// (ix_select_t), list for list; the paired f16 GEMM (mmh_dense_pair, the residual's down and
// inject in one dispatch) against two mmh_dense dispatches, bit for bit; the routed experts'
// fused gate, up and SwiGLU (qmmh_gu_g_4_32, qmmh_gu_g_gen) against the two grouped matmuls and
// swiglu_h, bit for bit; the indexer scores on the accelerators from half pairs (ix_score_mma)
// against an f64 reference and the f32 kernel (ix_score_t), and bit for bit across tilings; the
// short-chunk unpack and GEMM in one dispatch (mmh_dense_dq_*) against dq_f16_* then mmh_dense,
// bit for bit.
#include <math.h>
#include <stdlib.h>
#include <string.h>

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

TEST(prefill_short_chunk_unpack_gemm_matches_two_dispatches_bitwise) {
    static Arena ar;
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&ar, &x));
    sx_pipeline *mm;
    if (qgen_ctx_pipe(&x, mpp_src, "mmh_dense", &mm)) SKIP("no tensor ops on this GPU");
    static const uint32_t cfgs[][2] = {{4, 32}, {4, 64}, {5, 64}, {6, 64}, {8, 64}, {8, 128}};
    static const uint32_t shapes[][3] = {{2560, 640, 23}, {1024, 100, 10}, {512, 64, 64}, {2560, 4, 37}};
    for (size_t ci = 0; ci < COUNT(cfgs); ci++)
        for (size_t si = 0; si < COUNT(shapes); si++) {
            const bool fast = cfgs[ci][0] == 4 && cfgs[ci][1] == 32;
            const char *src = fast ? mpp_src : qgen_mpp_src;
            sx_pipeline *dq, *one;
            EXPECT_OK(qgen_ctx_pipe(&x, src, fast ? "dq_f16_4_32" : "dq_f16_gen", &dq));
            EXPECT_OK(qgen_ctx_pipe(&x, src, fast ? "mmh_dense_dq_4_32" : "mmh_dense_dq_gen", &one));
            const uint32_t K = shapes[si][0], N = shapes[si][1], M = shapes[si][2];
            uint32_t offs[3];
            qgen_offs_for(ci + si, 0, offs);
            QgenMat w;
            EXPECT_OK(qgen_ctx_mat(&x, 1, N, K, cfgs[ci], offs, &w));
            sx_buffer *xb, *wh0, *wh1, *y0, *y1;
            EXPECT_OK(qgen_ctx_halfs(&x, (size_t)M * K, &xb));
            EXPECT_OK(gpu_new_buffer(&x.g, (size_t)N * K * 2, &wh0));
            EXPECT_OK(gpu_new_buffer(&x.g, (size_t)N * K * 2, &wh1));
            EXPECT_OK(gpu_new_buffer(&x.g, (size_t)M * N * 4, &y0));
            EXPECT_OK(gpu_new_buffer(&x.g, (size_t)M * N * 4, &y1));
            sx_arg a[3];
            qgen_mat_args(&w, a);
            uint32_t d2[2] = {K, N}, d3[3] = {K, N, M}, q[2] = {cfgs[ci][0], cfgs[ci][1]};
            sx_arg ad[] = {a[0], a[1], a[2], gpu_buf_arg(wh0), gpu_bytes_arg(d2, 8), gpu_bytes_arg(w.sh, 12), gpu_bytes_arg(q, 8)};
            EXPECT_OK(qgen_ctx_run(&x, dq, ad, fast ? 6 : 7, (N * K / 8 + 255) / 256, 1, 256));
            sx_arg am[] = {gpu_buf_arg(xb), gpu_buf_arg(wh0), gpu_buf_arg(y0), gpu_bytes_arg(d3, 12)};
            EXPECT_OK(qgen_ctx_run(&x, mm, am, 4, (N + 31) / 32, (M + 63) / 64, 32));
            sx_arg ao[] = {a[0], a[1], a[2], gpu_buf_arg(xb), gpu_buf_arg(wh1), gpu_buf_arg(y1), gpu_bytes_arg(d3, 12),
                           gpu_bytes_arg(w.sh, 12), gpu_bytes_arg(q, 8)};
            EXPECT_OK(qgen_ctx_run(&x, one, ao, fast ? 8 : 9, (N + 31) / 32, 1, 128));
            bool same = memcmp(sx_buffer_contents(y0), sx_buffer_contents(y1), (size_t)M * N * 4) == 0;
            if (!same) dbg("mmh_dense_dq %u/%u K %u N %u M %u: DIFFERENT\n", cfgs[ci][0], cfgs[ci][1], K, N, M);
            EXPECT(same);
            qgen_mat_deinit(&w);
            sx_buffer *bs[] = {xb, wh0, wh1, y0, y1};
            for (size_t i = 0; i < COUNT(bs); i++) sx_buffer_release(bs[i]);
        }
    dbg("mmh_dense_dq: checked against dq + mmh_dense\n");
}
