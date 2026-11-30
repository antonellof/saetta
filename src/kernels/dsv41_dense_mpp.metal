// DeepSeek-V4.1 prompt matmuls on ggml Q5_K / Q8_0 weights, on the M5 neural accelerators (Metal 4
// tensor ops, matmul2d), after dsv41_dense_common.metal. Y[m][n] = sum_k half(W[n][k]) Xh[m][k]:
// each weight decoded exactly (ggml's f32 value) and rounded once to half in the threadgroup
// tile, half inputs, f32 accumulation and output. Rows of group g = n / rpg read columns
// [g K, (g + 1) K) of Xh (the grouped wo_a).
//
// Structure after qmm_mpp.metal (this repo, itself adapted from qwental kernels/qmm.metal, MIT,
// Copyright (c) 2026 Ong Hoe Yuan; b1be701): a 64 x 64 tile, 4 simdgroups, the weight tile
// decoded into threadgroup half then multiply_accumulate. The block decoding follows llama.cpp
// 9197945 ggml/src/ggml-metal/kernels/mul_mm.metal (dequantize_q5_K / dequantize_q8_0 into the
// half tile; MIT, Copyright (c) 2023-2026 The ggml authors). K step 128: one thread decodes 64
// values of one row (Q5_K: one 64-value chunk, every qs and qh word read once; Q8_0: two blocks).
// Requires K % 256 == 0, N % 64 == 0, rpg % 64 == 0, ldx % 4 == 0.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

struct D41MmP {
    uint K, N, M, ldx, rpg, ldy;
};

constant constexpr uint D41M_T = 64, D41M_KC = 128;

// W[n0 + tid / 2][k0 + 64 (tid % 2) .. +63] to half at Wt[(tid / 2) * 128 + 64 (tid % 2)].
template <bool Q5>
inline void d41_dec64(device const uchar *row, uint k0, uint h, threadgroup half *dst) {
    if (Q5) {
        device const uchar *b = row + (ulong)(k0 / 256) * D41_Q5_BYTES;
        const uint c = (k0 % 256) / 64 + h;
        const half2 dm = *(device const half2 *)b;
        uchar s[12];
        d41_q5_scales(b, s);
        const uchar2 s0 = d41_scale_min(s, 2 * c), s1 = d41_scale_min(s, 2 * c + 1);
        const float d = float(dm.x), dmin = float(dm.y);
        for (uint i = 0; i < 8; i++) {
            const uint qsw = d41_u32(b + 48 + 32 * c + 4 * i), qhw = d41_u32(b + 16 + 4 * i);
            ((threadgroup half4 *)dst)[i] = half4(d41_q5_exact4(d41_q5_codes(qsw, qhw, c, 0), d, dmin, s0));
            ((threadgroup half4 *)dst)[8 + i] = half4(d41_q5_exact4(d41_q5_codes(qsw, qhw, c, 1), d, dmin, s1));
        }
    } else {
        for (uint q = 0; q < 2; q++) {
            device const uchar *b = row + (ulong)(k0 / 32 + 2 * h + q) * D41_Q8_BYTES;
            const float d = d41_h(b);
            for (uint i = 0; i < 8; i++)
                ((threadgroup half4 *)dst)[8 * q + i] = half4(d41_q8_exact4(d41_u16(b + 2 + 4 * i), d41_u16(b + 4 + 4 * i), d));
        }
    }
}

// Grid (N / 64, ceil(M / 64)) x 128.
template <bool Q5>
inline void d41_mm(device const uchar *w, device half *X, device float *Y, constant D41MmP &p, uint2 tg, uint tid,
                   threadgroup half *Wt) {
    using T2 = dextents<int32_t, 2>;
    const uint n0 = tg.x * D41M_T, m0 = tg.y * D41M_T;
    const uint nst = p.K / 256;
    const ulong rowb = Q5 ? (ulong)nst * D41_Q5_BYTES : (ulong)nst * 8 * D41_Q8_BYTES;
    const uint xoff = (n0 / p.rpg) * p.K;
    tensor<device half, T2, tensor_inline> tX(X, T2(p.ldx, p.M));
    tensor<threadgroup half, T2, tensor_inline> tW(Wt, T2(D41M_KC, D41M_T));
    constexpr auto desc =
        matmul2d_descriptor(D41M_T, D41M_T, D41M_KC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto x0 = tX.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(x0), decltype(tW), float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    const uint wn = tid / 2, wh = tid % 2;
    device const uchar *wrow = w + (ulong)(n0 + wn) * rowb;
    threadgroup half *dst = Wt + wn * D41M_KC + 64 * wh;
    for (uint k0 = 0; k0 < p.K; k0 += D41M_KC) {
        d41_dec64<Q5>(wrow, k0, wh, dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto xk = tX.slice(xoff + k0, m0);
        op.run(xk, tW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) {
            const auto ix = acc.get_multidimensional_index(i);
            const uint n = n0 + ix[0], m = m0 + ix[1];
            if (m < p.M && n < p.N) Y[(ulong)m * p.ldy + n] = acc[i];
        }
}

kernel void d41_mm_q8(device const uchar *w [[buffer(0)]], device half *X [[buffer(1)]], device float *Y [[buffer(2)]],
                      constant D41MmP &p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Wt[D41M_T * D41M_KC];
    d41_mm<false>(w, X, Y, p, tg, tid, Wt);
}
kernel void d41_mm_q5(device const uchar *w [[buffer(0)]], device half *X [[buffer(1)]], device float *Y [[buffer(2)]],
                      constant D41MmP &p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Wt[D41M_T * D41M_KC];
    d41_mm<true>(w, X, Y, p, tg, tid, Wt);
}
