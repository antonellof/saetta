// Prefill matmul on the M5 neural accelerators (Metal 4 tensor ops, matmul2d), half inputs,
// float accumulation and output: Y[m][n] = sum_k X[m][k] * W[n][k], X half [M][K], Y float [M][N].
// W is the MLX affine pack (BITS bits, GROUP-wide groups, unaligned tensors read bytewise).
// Adapted from qwental kernels/qmm.metal (MIT, Copyright (c) 2026 Ong Hoe Yuan; b1be701): the
// dequantize-a-weight-tile-to-threadgroup-half then multiply_accumulate structure and the
// cooperative-tensor write-out. Changed: group 32 or 64, unaligned byte reads, float output,
// shapes at run time. Not exact: half inputs (quality gate in `saetta verify`).
// Tile: TM = 64 rows of X, TN = 64 rows of W, K step KC = 64, 4 simdgroups (128-row tiles were slower).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float bf16_mp(device const uchar *p, uint i) {
    const uint lo = p[2 * i], hi = p[2 * i + 1];
    return as_type<float>(((hi << 8) | lo) << 16);
}

constant constexpr uint MTN = 64, MKC = 64, MSG = 4, MNT = 32 * MSG;

// Rows m0 .. m_end of X (M rows in all) against rows n0 .. n0+63 of W.
template <int BITS, int GROUP, int MTM>
inline void qmmh_tile(device const uchar *w, device const uchar *scales, device const uchar *biases,
                      device half *X, device float *Y, uint K, uint N, uint M, uint m0, uint m_end, uint n0,
                      uint tid, threadgroup half *Wt) {
    using T2 = dextents<int32_t, 2>;
    tensor<device half, T2, tensor_inline> tX(X, T2(K, M));
    tensor<threadgroup half, T2, tensor_inline> tW(Wt, T2(MKC, MTN));
    constexpr auto desc = matmul2d_descriptor(MTM, MTN, MKC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<MSG>> op;
    auto x0 = tX.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(x0), decltype(tW), float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0;
    const uint groups = K / GROUP;
    for (uint k0 = 0; k0 < K; k0 += MKC) {
        // dequantize W[n0 .. n0+63][k0 .. k0+63] to half: one group of 32 values per thread
        // (128 threads = 64 rows x 2 groups), the group's 16 bytes read as aligned words and
        // shifted across the tensor's misalignment, scale and bias loaded once (4-bit, group 32)
        static_assert(BITS == 4 && GROUP == 32, "qmmh_tile dequantizes 4-bit, group 32");
        {
            const uint n = tid / 2, part = tid % 2, k = k0 + part * 32, row = n0 + n;
            threadgroup half4 *dst = (threadgroup half4 *)(Wt + n * MKC + part * 32);
            if (row < N) {
                const half s = half(bf16_mp(scales, row * groups + k / 32)), b = half(bf16_mp(biases, row * groups + k / 32));
                const ulong addr = (ulong)(w + row * (K / 2) + k / 2);
                const uint sh = uint(addr & 3);
                device const uint *q = (device const uint *)(addr - sh);
                uint wd[4];
                if (sh == 0) {
                    for (uint i2 = 0; i2 < 4; i2++) wd[i2] = q[i2];
                } else {
                    uint prev = q[0];
                    for (uint i2 = 0; i2 < 4; i2++) { const uint nx = q[i2 + 1]; wd[i2] = (prev >> (8 * sh)) | (nx << (32 - 8 * sh)); prev = nx; }
                }
                for (uint i2 = 0; i2 < 4; i2++) {
                    const uint x = wd[i2];
                    dst[i2 * 2] = half4(half(x & 15u), half((x >> 4) & 15u), half((x >> 8) & 15u), half((x >> 12) & 15u)) * s + b;
                    dst[i2 * 2 + 1] = half4(half((x >> 16) & 15u), half((x >> 20) & 15u), half((x >> 24) & 15u), half(x >> 28)) * s + b;
                }
            } else {
                for (uint i2 = 0; i2 < 8; i2++) dst[i2] = half4(0.0h);
            }
        }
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

// Dense: grid (ceil(N/64), ceil(M/64)), 128 threads, 64-row tiles. dims = (K, N, M).
kernel void qmmh_4_32(device const uchar *w [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                      device const uchar *biases [[buffer(2)]], device half *X [[buffer(3)]],
                      device float *Y [[buffer(4)]], constant uint3 &dims [[buffer(5)]],
                      constant uint *shift [[buffer(6)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Wt[MTN * MKC];
    const uint m0 = tg.y * 64;
    qmmh_tile<4, 32, 64>(w + shift[0], scales + shift[1], biases + shift[2], X, Y, dims.x, dims.y, dims.z,
                         m0, min(dims.z, m0 + 64u), tg.x * MTN, tid, Wt);
}

// Grouped routed experts: X rows sorted by expert (M rows in all); tiles[i] = (expert, first
// row, end row), at most 64 rows of one expert. stride: bytes per expert of w and of s/b.
kernel void qmmh_g_4_32(device const uchar *w [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                        device const uchar *biases [[buffer(2)]], device half *X [[buffer(3)]],
                        device float *Y [[buffer(4)]], constant uint3 &dims [[buffer(5)]],
                        constant uint *shift [[buffer(6)]], device const uint4 *tiles [[buffer(7)]],
                        device const uint *ntiles [[buffer(8)]], constant uint2 &stride [[buffer(9)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (tg.y >= ntiles[0]) return;
    threadgroup half Wt[MTN * MKC];
    const uint4 t = tiles[tg.y];
    qmmh_tile<4, 32, 64>(w + shift[0] + ulong(t.x) * stride.x, scales + shift[1] + ulong(t.x) * stride.y, biases + shift[2] + ulong(t.x) * stride.y,
                     X, Y, dims.x, dims.y, dims.z, t.y, t.z, tg.x * MTN, tid, Wt);
}

// ---- routed experts' gate and up with SwiGLU, one dispatch, half output -------------------
// Each threadgroup runs the gate tile and the up tile of the same 64 columns as qmmh_g_4_32 runs
// them (same dequantization, same K steps, same accumulators: the same sums), then writes
// half(silu(g) * u) as swiglu_h does from the two float outputs (decode.metal). The separate
// form wrote both [rows][N] float results and read them back for swiglu_h (about 0.5 GB per layer
// at 4,096 tokens). After Strata metal/kernels/moe_mm.metal (MIT, Copyright (c) 2026 Niko1221
// and the Strata contributors; 13eedf55): gate, up and SwiGLU in one kernel writing half; the
// tiles stay saetta's (qmmh_tile; Strata's expert layout was slower on this pack).
inline float silu_mp(float x) { return x / (1.0f + exp(-x)); }

// Dequantizes W[n0 .. n0+63][k0 .. k0+63] (4-bit, group 32) to half in Wt, 128 threads: the
// code of qmmh_tile's loop body.
inline void dq_tile_4_32(device const uchar *w, device const uchar *scales, device const uchar *biases, uint K, uint N,
                         uint n0, uint k0, uint tid, threadgroup half *Wt) {
    const uint groups = K / 32;
    const uint n = tid / 2, part = tid % 2, k = k0 + part * 32, row = n0 + n;
    threadgroup half4 *dst = (threadgroup half4 *)(Wt + n * MKC + part * 32);
    if (row < N) {
        const half s = half(bf16_mp(scales, row * groups + k / 32)), b = half(bf16_mp(biases, row * groups + k / 32));
        const ulong addr = (ulong)(w + row * (K / 2) + k / 2);
        const uint sh = uint(addr & 3);
        device const uint *q = (device const uint *)(addr - sh);
        uint wd[4];
        if (sh == 0) {
            for (uint i2 = 0; i2 < 4; i2++) wd[i2] = q[i2];
        } else {
            uint prev = q[0];
            for (uint i2 = 0; i2 < 4; i2++) { const uint nx = q[i2 + 1]; wd[i2] = (prev >> (8 * sh)) | (nx << (32 - 8 * sh)); prev = nx; }
        }
        for (uint i2 = 0; i2 < 4; i2++) {
            const uint x = wd[i2];
            dst[i2 * 2] = half4(half(x & 15u), half((x >> 4) & 15u), half((x >> 8) & 15u), half((x >> 12) & 15u)) * s + b;
            dst[i2 * 2 + 1] = half4(half((x >> 16) & 15u), half((x >> 20) & 15u), half((x >> 24) & 15u), half(x >> 28)) * s + b;
        }
    } else {
        for (uint i2 = 0; i2 < 8; i2++) dst[i2] = half4(0.0h);
    }
}

// Grouped as qmmh_g_4_32 (grid (N / 64, tiles) x 128); w*: gate, u*: up (same shapes); Hh [M][N]
// half. stride: bytes per expert of w and of s/b (both matrices).
kernel void qmmh_gu_g_4_32(device const uchar *wg [[buffer(0)]], device const uchar *sg [[buffer(1)]],
                           device const uchar *bg [[buffer(2)]], device const uchar *wu [[buffer(3)]],
                           device const uchar *su [[buffer(4)]], device const uchar *bu [[buffer(5)]],
                           device half *X [[buffer(6)]], device half *Hh [[buffer(7)]], constant uint3 &dims [[buffer(8)]],
                           constant uint *shift [[buffer(9)]] /* 6 */, device const uint4 *tiles [[buffer(10)]],
                           device const uint *ntiles [[buffer(11)]], constant uint2 &stride [[buffer(12)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (tg.y >= ntiles[0]) return;
    threadgroup half Wg[MTN * MKC], Wu[MTN * MKC];
    const uint4 t = tiles[tg.y];
    const ulong ew = ulong(t.x) * stride.x, es = ulong(t.x) * stride.y;
    device const uchar *gw = wg + shift[0] + ew, *gs = sg + shift[1] + es, *gb = bg + shift[2] + es;
    device const uchar *uw = wu + shift[3] + ew, *us = su + shift[4] + es, *ub = bu + shift[5] + es;
    const uint K = dims.x, N = dims.y, M = dims.z, m0 = t.y, m_end = t.z, n0 = tg.x * MTN;
    using T2 = dextents<int32_t, 2>;
    tensor<device half, T2, tensor_inline> tX(X, T2(K, M));
    tensor<threadgroup half, T2, tensor_inline> tWg(Wg, T2(MKC, MTN)), tWu(Wu, T2(MKC, MTN));
    constexpr auto desc = matmul2d_descriptor(64, MTN, MKC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<MSG>> op;
    auto x0 = tX.slice(0, m0);
    auto ag = op.template get_destination_cooperative_tensor<decltype(x0), decltype(tWg), float>();
    auto au = op.template get_destination_cooperative_tensor<decltype(x0), decltype(tWu), float>();
#pragma unroll
    for (uint16_t i = 0; i < ag.get_capacity(); ++i)
        if (ag.is_valid_element(i)) ag[i] = 0, au[i] = 0;
    for (uint k0 = 0; k0 < K; k0 += MKC) {
        dq_tile_4_32(gw, gs, gb, K, N, n0, k0, tid, Wg);
        dq_tile_4_32(uw, us, ub, K, N, n0, k0, tid, Wu);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto xs = tX.slice(k0, m0);
        op.run(xs, tWg, ag);
        op.run(xs, tWu, au);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (uint16_t i = 0; i < ag.get_capacity(); ++i)
        if (ag.is_valid_element(i)) {
            auto ix = ag.get_multidimensional_index(i);
            const uint n = n0 + ix[0], m = m0 + ix[1];
            if (m < m_end && n < N) Hh[(ulong)m * N + n] = half(silu_mp(ag[i]) * au[i]);
        }
}

kernel void to_half(device const float *src [[buffer(0)]], device half *dst [[buffer(1)]], constant uint &n [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    if (i < n) dst[i] = half(src[i]);
}

// ---- QSA attention for prompt chunks on the accelerators ---------------------------------
// Adapted from qwental kernels/qsa_pf.metal qsa_flash_tr (MIT, Copyright (c) 2026 Ong Hoe Yuan; b1be701):
// one threadgroup per (kv head, query token), 8 simdgroups; the 12 query heads
// of a kv head as 16 rows; TR_QCH = 128 visible tokens per step, simdgroup s computes the full
// S [16 x 16] over 256 dims for its 16 tokens (kept in registers), row max and row sum exchanged
// once each, P written as half, then each simdgroup does tot = tot * f + P . V for its 32 dims.
// Selected token ids are double-buffered in threadgroup memory and K / V rows are read straight
// into the right-operand cooperative tensors (half4 per lane: the measured M5 lane layout).
// The sigmoid gate is applied at the write. Changed for saetta: float queries converted to half
// beforehand (qh), the dense / sparse rule and lists of saetta's indexer (all positions while
// n / 4 <= 512, else cnt[t] entries of sel), float output and gate, f16 KV cache layout.
// Not exact: half q, half P (prefill quality gate in `saetta verify`).
constant constexpr int TR_QCH = 128, TR_NSG = 8, TR_GQA = 12, TR_HD = 256, TR_NKV = 2, TR_NQ = 24;

struct QsaTrP { uint pos0, budget_blocks, ratio, maxsel; };

kernel void qsa_flash_tr(device const half *q [[buffer(0)]], device const half *K [[buffer(1)]], device const half *V [[buffer(2)]],
                         device const uint *sel_all [[buffer(3)]], device const uint *cnt [[buffer(4)]],
                         device float *out [[buffer(5)]], constant QsaTrP &a [[buffer(6)]], device const float *qg [[buffer(7)]],
                         uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NTH = TR_NSG * 32, NS = TR_QCH / TR_NSG, DS = TR_HD / TR_NSG;
    threadgroup half p[16 * TR_QCH];
    threadgroup int cid[2][TR_QCH];
    threadgroup float pm[TR_NSG][16], ps[TR_NSG][16];
    const uint g = tg.x, t = tg.y;
    const uint n = a.pos0 + t + 1;
    const bool dense = n / a.ratio <= a.budget_blocks;
    const uint ntok = dense ? n : cnt[t];
    device const uint *sel = sel_all + (ulong)t * a.maxsel;
    const int nch = (int)((ntok + TR_QCH - 1) / TR_QCH);
    using T2 = dextents<int32_t, 2>;
    auto tok_of = [&](int c) -> int { return c < (int)ntok ? (dense ? c : (int)sel[c]) : -1; };

    constexpr auto dS = matmul2d_descriptor(16, NS, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dO = matmul2d_descriptor(16, DS, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;
    tensor<device half, T2, tensor_inline> tQ((device half *)q + ((ulong)t * TR_NQ + g * TR_GQA) * TR_HD, T2(TR_HD, TR_GQA));
    tensor<threadgroup half, T2, tensor_inline> tP(p, T2(TR_QCH, 16));
    auto rv = opO.template get_right_input_cooperative_tensor<half, half, float>();
    auto rk = opS.template get_right_input_cooperative_tensor<half, half, float>();
    auto tPh = tP.template slice<32, 16>(0, 0);
    auto tA0 = tQ.template slice<32, 16>(0, 0);
    auto tot = opO.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tPh)>,
                                                               __tensor_ops_detail::__remove_addrspace_t<decltype(rv)>, float>();
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;
    const int d0 = sg * DS;
    const ulong rs = TR_NKV * TR_HD;
    device const half *Kg = K + g * TR_HD, *Vg = V + g * TR_HD + d0;
    const uint r0 = ((lane >> 1) & 3) + 4 * (lane >> 4);
    const bool wr = (lane & 9) == 0;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    for (int j = tid; j < TR_QCH; j += NTH) cid[0][j] = tok_of(j);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int ch = 0; ch < nch; ++ch) {
        const int c0 = ch * TR_QCH, nc = min(TR_QCH, (int)ntok - c0);
        threadgroup const int *cc_ = cid[ch & 1];
        auto s = opS.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tA0)>,
                                                                 __tensor_ops_detail::__remove_addrspace_t<decltype(rk)>, float>();
        for (uint16_t i = 0; i < s.get_capacity(); ++i) s[i] = 0.0f;
        for (int k0 = 0; k0 < TR_HD; k0 += 32) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < rk.get_capacity(); i += 4) {
                const auto ix = rk.get_multidimensional_index(i);
                const int id = cc_[sg * NS + ix[1]];
                const half4 w = id >= 0 ? *(device const half4 *)(Kg + (ulong)id * rs + k0 + ix[0]) : half4(0.0h);
                rk[i] = w.x; rk[i + 1] = w.y; rk[i + 2] = w.z; rk[i + 3] = w.w;
            }
            auto tA = tQ.template slice<32, 16>(k0, 0);
            opS.run(tA, rk, s);
        }
        float x0 = -INFINITY, x1 = -INFINITY;
        for (uint16_t i = 0; i < s.get_capacity(); ++i) {
            const auto ix = s.get_multidimensional_index(i);
            const bool vis = s.is_valid_element(i) && ix[1] < TR_GQA && sg * NS + ix[0] < nc;
            const float v = vis ? s[i] * 0.0625f : -INFINITY; // 1 / sqrt(256)
            s[i] = v;
            if (ix[1] < 8) x0 = max(x0, v);
            else x1 = max(x1, v);
        }
        x0 = max(x0, simd_shuffle_xor(x0, 1));
        x0 = max(x0, simd_shuffle_xor(x0, 8));
        x1 = max(x1, simd_shuffle_xor(x1, 1));
        x1 = max(x1, simd_shuffle_xor(x1, 8));
        if (wr) { pm[sg][r0] = x0; pm[sg][r0 + 8] = x1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ch + 1 < nch)
            for (int j = tid; j < TR_QCH; j += NTH) cid[(ch + 1) & 1][j] = tok_of(c0 + TR_QCH + j);
        float n0 = m0, n1 = m1;
        for (int k = 0; k < TR_NSG; ++k) { n0 = max(n0, pm[k][r0]); n1 = max(n1, pm[k][r0 + 8]); }
        const float f0 = n0 == -INFINITY ? 1.0f : exp(m0 - n0), f1 = n1 == -INFINITY ? 1.0f : exp(m1 - n1);
        float y0 = 0.0f, y1 = 0.0f;
        for (uint16_t i = 0; i < s.get_capacity(); ++i) {
            const auto ix = s.get_multidimensional_index(i);
            const bool lo = ix[1] < 8;
            const float ev = s[i] == -INFINITY ? 0.0f : exp(s[i] - (lo ? n0 : n1));
            if (lo) y0 += ev;
            else y1 += ev;
            if (s.is_valid_element(i)) p[ix[1] * TR_QCH + sg * NS + ix[0]] = half(ev);
        }
        y0 += simd_shuffle_xor(y0, 1);
        y0 += simd_shuffle_xor(y0, 8);
        y1 += simd_shuffle_xor(y1, 1);
        y1 += simd_shuffle_xor(y1, 8);
        if (wr) { ps[sg][r0] = y0; ps[sg][r0 + 8] = y1; }
        m0 = n0;
        m1 = n1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float z0 = 0.0f, z1 = 0.0f;
        for (int k = 0; k < TR_NSG; ++k) { z0 += ps[k][r0]; z1 += ps[k][r0 + 8]; }
        l0 = l0 * f0 + z0;
        l1 = l1 * f1 + z1;
        for (uint16_t i = 0; i < tot.get_capacity(); ++i) tot[i] *= tot.get_multidimensional_index(i)[1] < 8 ? f0 : f1;
        for (int cc = 0; cc < TR_QCH; cc += 32) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < rv.get_capacity(); i += 4) {
                const auto ix = rv.get_multidimensional_index(i);
                const int id = cc_[cc + ix[1]];
                const half4 w = id >= 0 ? *(device const half4 *)(Vg + (ulong)id * rs + ix[0]) : half4(0.0h);
                rv[i] = w.x; rv[i + 1] = w.y; rv[i + 2] = w.z; rv[i + 3] = w.w;
            }
            tPh = tP.template slice<32, 16>(cc, 0);
            opO.run(tPh, rv, tot);
        }
    }
    for (uint16_t i = 0; i < tot.get_capacity(); ++i)
        if (tot.is_valid_element(i)) {
            const auto ix = tot.get_multidimensional_index(i);
            const int h = ix[1];
            if (h >= TR_GQA) continue;
            const uint hh = g * TR_GQA + h, d = d0 + ix[0];
            const float o = tot[i] / (h < 8 ? l0 : l1);
            const float gate = qg[((ulong)t * TR_NQ + hh) * 2 * TR_HD + TR_HD + d];
            out[((ulong)t * TR_NQ + hh) * TR_HD + d] = o / (1.0f + exp(-gate));
        }
}

// ---- QSA indexer scores of a prompt chunk on the accelerators ------------------------------
// scores[t][b] = sum_h relu(<q[t][h], bk[b]>) / sqrt(128), as ix_score_t (decode.metal) computes
// it in f32, here from half pairs: x = hi + lo with hi = half(x), lo = half(x - hi), and
// q . k = qhi . khi + qhi . klo + qlo . khi summed in f32 by matmul2d (products of halves are
// exact in f32; the dropped lo . lo term and lo's own rounding are about 2^-22 of |q| |k|, the
// size of f32 rounding): f32-level scores, so the same block selection up to near ties, at the
// accelerators' speed. The tile shape follows Strata metal/kernels/qsa_prompt.metal (MIT,
// Copyright (c) 2026 Niko1221 and the Strata contributors; 13eedf55): 16 tokens x 4 heads as 64
// rows against 64 blocks; Strata scores in half alone, this keeps f32 precision.

// hi[i] = half(x[i]), lo[i] = half(x[i] - hi[i]) for i < n.
kernel void split_half(device const float *x [[buffer(0)]], device half *hi [[buffer(1)]], device half *lo [[buffer(2)]],
                       constant uint &n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const float v = x[i];
    const half h = half(v);
    hi[i] = h;
    lo[i] = half(v - float(h));
}

// q: hi [T][4][128] at qh, lo at qh + qlo; bk: hi [nbs][128] at kh, lo at kh + klo. Grid
// (ceil(nbs / 64), ceil(T / 16)), 128 threads. p = (T, nbs, row stride of scores).
kernel void ix_score_mma(device const half *qh [[buffer(0)]], device const half *kh [[buffer(1)]], device float *scores [[buffer(2)]],
                         constant uint3 &p [[buffer(3)]], constant uint2 &lo [[buffer(4)]] /* qlo, klo (elements) */,
                         uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    using T2 = dextents<int32_t, 2>;
    const int T = p.x, nbs = p.y;
    tensor<device half, T2, tensor_inline> tQh((device half *)qh, T2(128, T * 4)), tQl((device half *)qh + lo.x, T2(128, T * 4));
    tensor<device half, T2, tensor_inline> tKh((device half *)kh, T2(128, nbs)), tKl((device half *)kh + lo.y, T2(128, nbs));
    constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    const int r0 = tg.y * 64, b0 = tg.x * 64;
    auto qh0 = tQh.slice(0, r0), ql0 = tQl.slice(0, r0);
    auto kh0 = tKh.slice(0, b0), kl0 = tKl.slice(0, b0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(qh0), decltype(kh0), float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0;
    op.run(qh0, kh0, acc);
    op.run(qh0, kl0, acc);
    op.run(ql0, kh0, acc);
    threadgroup float sh[64][65];
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) {
            auto ix = acc.get_multidimensional_index(i);
            sh[ix[1]][ix[0]] = acc[i];
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = 1.0f / sqrt(128.0f);
    for (uint e = tid; e < 16 * 64; e += 128) {
        const uint t = e / 64, b = e % 64;
        if ((int)(tg.y * 16 + t) >= T || b0 + (int)b >= nbs) continue;
        float tt = 0.0f;
        for (uint h = 0; h < 4; h++) tt += max(sh[t * 4 + h][b], 0.0f);
        scores[(ulong)(tg.y * 16 + t) * p.z + b0 + b] = tt * inv;
    }
}

// ---- dense prompt matmuls: weights unpacked to f16 once per chunk, then an f16 GEMM ------
// After Strata metal/kernels/dense_mm.metal (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors; 13eedf55): dequantize each
// dense matrix into its own f16 buffer per chunk, then matmul2d reads both operands from
// device memory (the probe measured 63 TFLOP/s for that shape; the fused tile-dequant kernel
// above reaches about 47). wh [N][K] half; one thread per 8 weights (one 32-bit word).
kernel void dq_f16_4_32(device const uchar *w [[buffer(0)]], device const uchar *scales [[buffer(1)]], device const uchar *biases [[buffer(2)]],
                        device half4 *wh [[buffer(3)]], constant uint2 &d [[buffer(4)]] /* K, N */, constant uint *shift [[buffer(5)]],
                        uint e [[thread_position_in_grid]]) {
    const uint K = d.x, words = K / 8;
    if (e >= d.y * words) return;
    const uint n = e / words, kw = e % words, g = (kw * 8) / 32, groups = K / 32;
    const ulong addr = (ulong)(w + shift[0] + (ulong)n * (K / 2) + kw * 4);
    const uint sh = uint(addr & 3);
    device const uint *q = (device const uint *)(addr - sh);
    const uint x = sh == 0 ? q[0] : ((q[0] >> (8 * sh)) | (q[1] << (32 - 8 * sh)));
    const half s = half(bf16_mp(scales + shift[1], n * groups + g)), b = half(bf16_mp(biases + shift[2], n * groups + g));
    wh[e * 2] = half4(half(x & 15u), half((x >> 4) & 15u), half((x >> 8) & 15u), half((x >> 12) & 15u)) * s + b;
    wh[e * 2 + 1] = half4(half((x >> 16) & 15u), half((x >> 20) & 15u), half((x >> 24) & 15u), half(x >> 28)) * s + b;
}

// Y[M][N] float = X[M][K] half . Wh[N][K]^T; tile 64 (M) x 32 (N) on one simdgroup (the fast
// shape in the probe). grid (ceil(N / 32), ceil(M / 64)), 32 threads. dims = (K, N, M).
kernel void mmh_dense(device half *X [[buffer(0)]], device half *Wh [[buffer(1)]], device float *Y [[buffer(2)]],
                      constant uint3 &dims [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
    using T2 = dextents<int32_t, 2>;
    const int K = dims.x, N = dims.y, M = dims.z;
    tensor<device half, T2, tensor_inline> tX(X, T2(K, M));
    tensor<device half, T2, tensor_inline> tW(Wh, T2(K, N));
    tensor<device float, T2, tensor_inline> tY(Y, T2(N, M));
    constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto mX = tX.slice(0, tg.y * 64);
    auto mW = tW.slice(0, tg.x * 32);
    auto mY = tY.slice(tg.x * 32, tg.y * 64);
    op.run(mX, mW, mY);
}

// Two GEMMs on the same X in one dispatch (the residual's down and inject projections): Wh holds
// the first matrix's N0 rows then the second's N1; threadgroup columns below ceil(N0 / 32) run the
// first into Y0 [M][N0], the rest the second into Y1 [M][N1], each tile exactly as mmh_dense runs
// it (same results). The 4-row inject alone gave the GPU 64 threadgroups over K = 10240 (1.2
// TFLOP/s); here they run beside down's. grid (ceil(N0 / 32) + ceil(N1 / 32), ceil(M / 64)), 32
// threads. dims = (K, N0, N1, M).
kernel void mmh_dense_pair(device half *X [[buffer(0)]], device half *Wh [[buffer(1)]], device float *Y0 [[buffer(2)]],
                           device float *Y1 [[buffer(3)]], constant uint4 &dims [[buffer(4)]],
                           uint2 tg [[threadgroup_position_in_grid]]) {
    using T2 = dextents<int32_t, 2>;
    const int K = dims.x, N0 = dims.y, N1 = dims.z, M = dims.w;
    const int c0 = (N0 + 31) / 32;
    const bool second = (int)tg.x >= c0;
    const int N = second ? N1 : N0, col = second ? (int)tg.x - c0 : (int)tg.x;
    tensor<device half, T2, tensor_inline> tX(X, T2(K, M));
    tensor<device half, T2, tensor_inline> tW(Wh + (second ? (ulong)N0 * K : 0ul), T2(K, N));
    tensor<device float, T2, tensor_inline> tY(second ? Y1 : Y0, T2(N, M));
    constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto mX = tX.slice(0, tg.y * 64);
    auto mW = tW.slice(0, col * 32);
    auto mY = tY.slice(col * 32, tg.y * 64);
    op.run(mX, mW, mY);
}

// The hyper-connection up projection and stream mix of a prompt chunk in one pass (the f32 up
// output [T][HC * H] is never written): a[t][j] = (1 / HC) sum_s sigmoid(mix[t][s][j]) xn[t][s][j]
// with mix = low . Wh^T (low half [T][K], Wh the up weights unpacked to f16, [HC * H][K]) and xn
// = X[t][s][j] * rr[t][s] * (1 + w[s][j]) rebuilt in f32 as rmsnorm computes it (rr from
// hc_add_norm_h). Simdgroup s computes stream s's 64 x 32 tile of mix as mmh_dense does (one
// simdgroup, K dynamic); the four terms are added in stream order, as hc_mix adds them, so a
// equals mmh_dense + hc_mix's. grid (H / 32, ceil(T / 64)) x 32 * HC; d = (K, H, HC, T).
inline float sigm_mp(float x) { return 1.0f / (1.0f + exp(-x)); }

kernel void hc_up_mix(device half *L [[buffer(0)]], device half *Wh [[buffer(1)]], device const float *X [[buffer(2)]],
                      device const float *rr [[buffer(3)]], device const float *w [[buffer(4)]], device float *a [[buffer(5)]],
                      constant uint4 &d [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]]) {
    using T2 = dextents<int32_t, 2>;
    threadgroup float acc[64 * 32];
    const int K = d.x, H = d.y, hc = d.z, M = d.w;
    const uint t0 = tg.y * 64, j0 = tg.x * 32;
    tensor<device half, T2, tensor_inline> tX(L, T2(K, M));
    tensor<device half, T2, tensor_inline> tW(Wh, T2(K, hc * H));
    constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto mX = tX.slice(0, t0);
    auto mW = tW.slice(0, (int)(sg * H + j0));
    auto c = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    op.run(mX, mW, c);
    for (int s = 0; s < hc; s++) {
        if ((int)sg == s) {
            for (uint16_t i = 0; i < c.get_capacity(); ++i)
                if (c.is_valid_element(i)) {
                    const auto ix = c.get_multidimensional_index(i);
                    const uint n = ix[0], m = ix[1], t = t0 + m;
                    if (t >= (uint)M) continue;
                    const uint j = j0 + n;
                    const float xn = X[((ulong)t * hc + s) * H + j] * rr[t * hc + s] * (1.0f + w[s * H + j]);
                    const float v = sigm_mp(c[i]) * xn;
                    acc[m * 32 + n] = (s == 0 ? 0.0f : acc[m * 32 + n]) + v;
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint e = tid; e < 64 * 32; e += 32 * hc) {
        const uint m = e / 32, n = e % 32, t = t0 + m;
        if (t < (uint)M) a[(ulong)t * H + j0 + n] = acc[e] / float(hc);
    }
}

// A BF16 matrix [N][K] to f16 (the prompt-reading f16 GEMM reads it): exact for values in the
// f16 normal range (routers). dims = (K, N).
kernel void dq_bf16_f16(device const uchar *w [[buffer(0)]], device half *wh [[buffer(1)]], constant uint2 &d [[buffer(2)]],
                        constant uint &shift [[buffer(3)]], uint e [[thread_position_in_grid]]) {
    if (e >= d.x * d.y) return;
    device const uchar *p = w + shift + (ulong)e * 2; // bytewise: pack tensors may start at odd offsets
    wh[e] = half(as_type<float>((uint(p[0]) | (uint(p[1]) << 8)) << 16));
}
