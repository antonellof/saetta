// Flash-Next prompt-chunk kernels against the kernels they replace, on random data (no pack
// needed): the radix QSA block selection (ix_select_rx_t) against the 32-pass search
// (ix_select_t), list for list; the paired f16 GEMM (mmh_dense_pair, the residual's down and
// inject in one dispatch) against two mmh_dense dispatches, bit for bit.
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../qgen.h"
#include "../test.h"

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
