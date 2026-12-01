// Ternary Bonsai 2.5 27B prompt matmul on the M5 neural accelerators (Metal 4 tensor ops,
// matmul2d), after bonsai_common.metal: Y[m][n] = sum_k X[m][k] W[n][k], X half [M][BS_IN] (the
// rotated input, bonsai_had_h), Y float [M][BS_N0]. The structure of qgen_mpp.metal's
// qg_qmmh_tile (itself adapted from qwental kernels/qmm.metal, MIT, Copyright (c) 2026 Ong Hoe
// Yuan; b1be701): each K step dequantizes a 64-row x 64-column weight tile into threadgroup half
// and multiply-accumulates it on 4 simdgroups, 64 tokens per threadgroup. The 2-bit tile is exact
// in half (scale * {-1, 0, 1}); only the activations are rounded.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

constant constexpr uint BS_TN = 64, BS_KC = 64, BS_SG = 4;

// W[n0 .. n0 + 63][k0 .. k0 + 63] to half: 128 threads = 64 rows x 2 halves of 32 values (2 words).
inline void bs_dq_tile(device const uint *q, uint sh, device const half *sc, uint N, uint n0, uint k0, uint tid,
                       threadgroup half *Wt) {
    const uint WPR = BS_IN / 16, GPR = BS_IN / BS_GROUP;
    const uint n = tid / 2, part = tid % 2, k = k0 + part * 32, row = n0 + n;
    threadgroup half4 *dst = (threadgroup half4 *)(Wt + n * BS_KC + part * 32);
    if (row < N) {
        const half s = sc[ulong(row) * GPR + k / BS_GROUP];
        const ulong wi = ulong(row) * WPR + k / 16;
#pragma clang loop unroll(full)
        for (int h = 0; h < 2; h++) {
            const uint u = bs_word(q, sh, wi + h);
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; i++)
                dst[h * 4 + i] = (half4(half(extract_bits(u, 8 * i, 2)), half(extract_bits(u, 8 * i + 2, 2)),
                                        half(extract_bits(u, 8 * i + 4, 2)), half(extract_bits(u, 8 * i + 6, 2))) - 1.0h) * s;
        }
    } else {
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; i++) dst[i] = half4(0.0h);
    }
}

// grid (ceil(BS_N0 / 64), ceil(M / 64)) x 128. w, sc at byte offsets shift[0], shift[1].
kernel void bonsai_mmh(device const uchar *w [[buffer(0)]], device const uchar *sc [[buffer(1)]],
                       device half *X [[buffer(2)]], device float *Y [[buffer(3)]],
                       constant uint &M [[buffer(4)]], constant uint *shift [[buffer(5)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Wt[BS_TN * BS_KC];
    const uint K = BS_IN, N = BS_N0, m0 = tg.y * 64, m_end = min(M, m0 + 64u), n0 = tg.x * BS_TN;
    uint sh;
    device const uint *q = bs_words(w + shift[0], sh);
    device const half *s = (device const half *)(sc + shift[1]);
    using T2 = dextents<int32_t, 2>;
    tensor<device half, T2, tensor_inline> tX(X, T2(K, M));
    tensor<threadgroup half, T2, tensor_inline> tW(Wt, T2(BS_KC, BS_TN));
    constexpr auto desc = matmul2d_descriptor(64, BS_TN, BS_KC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<BS_SG>> op;
    auto x0 = tX.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(x0), decltype(tW), float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0;
    for (uint k0 = 0; k0 < K; k0 += BS_KC) {
        bs_dq_tile(q, sh, s, N, n0, k0, tid, Wt);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto xs = tX.slice(k0, m0);
        op.run(xs, tW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) {
            auto ix = acc.get_multidimensional_index(i);
            const uint n = n0 + ix[0], m = m0 + ix[1];
            if (m < m_end && n < N) Y[(ulong)m * N + n] = acc[i];
        }
}
