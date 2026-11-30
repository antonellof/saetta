// DeepSeek-V4.1-Flash routed experts of a prompt chunk on the M5 neural accelerators (Metal 4 tensor
// ops), compiled after dsv41_iq_grids.metal and dsv41_iq_dec.metal. Grouped matmuls over the
// expert-major tile table of d41_route / d41_route_tiles (dsv41_moe.metal; tiles of at most 64
// pairs of one expert): each IQ1_M / IQ2_XXS / IQ2_XS weight decoded exactly (ggml's f32 value) and
// rounded once to half in the threadgroup tile, half activations, f32 sums.
//
//   dsv41_mm_gate_up_<type>  indirect grid (D41_INTER / 32, tiles) x 128
//       H[p][n] = half(silu(min(g, 10)) * clamp(u, -10, 10)), g, u = gate / up row n . xh[p / 6]
//   dsv41_mm_down_<type>     indirect grid (D41_DIM / 64, tiles) x 128
//       Yd[p][n] = down row n . H[p]  (f32)
// over the pairs p of the tile (lists[first .. end)). The caller then sums Yd per token in slot
// order with the route weights (d41_moe_combine).
//
// Each threadgroup is 2 x 2 simdgroups over 64 pairs of the tile and 64 rows of the weight tile;
// each simdgroup owns a 32 x 32 block of the product as 2 x 2 fragments of 16 x 16 and multiplies
// them with 16 x 32 x 16 tensor ops (matmul2d on one simdgroup) whose operands it holds in
// registers: the activations read from device memory through the pair list, the weights from the
// decoded tile in threadgroup memory (rows padded to 72 halves). The weight tile of a 64-deep K
// step is decoded once into one of two buffers (one barrier per step): each thread fetches the
// bytes of its next 32-weight sub-block (one row, half of the step) before the step's products and
// decodes them after. Gate and up rows alternate in 16-row blocks of one 64-row weight tile, so each
// lane holds the gate and the up sum of the same outputs, and the clamped SwiGLU is the epilogue.
//
// Structure from this repo's src/kernels/qmoe_mpp.metal (qn_tile: the fragment layout, the register
// operand matmul2d call, the two-buffer weight loader and the gate / up pairing), itself adapted
// from MLX v0.32.2 (github.com/ml-explore/mlx, MIT, Copyright 2023-2025 Apple Inc.; steel/gemm/nax.h
// BaseNAXFrag, quantized_nax.h qmm_t_nax_staged_impl) and oMLX (github.com/jundot/omlx,
// Apache-2.0, Copyright 2025 oMLX contributors, cf6abf1; m5_gather_qmm_nax.py: single-expert row
// tiles, the gate / up pairing, SwiGLU in the epilogue). The IQ block decoding into the half tile
// follows llama.cpp 9197945 ggml/src/ggml-metal/kernels/mul_mm.metal (dequantize_iq1_m,
// dequantize_iq2_xxs, dequantize_iq2_xs; MIT, Copyright (c) 2023-2026 The ggml authors).
// Not exact: half weights, activations and h (quality bound TOL_DSV41_MOE_MM_HALF_REL).
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

typedef vec<half, 8> d41n_hf;
typedef vec<float, 8> d41n_ff;

// Lane coordinates in a 16 x 16 fragment as (column, row): the lane holds rows y and y + 8,
// columns x .. x + 3 (8 values, row-major).
inline short2 d41n_coord(ushort lane) {
    const short qid = lane >> 2;
    return short2(((qid & 2) | (lane & 1)) * 4, (qid & 4) | ((lane >> 1) & 3));
}

// c0 (output columns 0-15) and c1 (16-31) += a [16 rows x 16 of K] times b0 and b1 (16 output
// columns x 16 of K each). Loops over fragment values stay fully unrolled (an indexed fragment
// goes through memory).
inline __attribute__((always_inline)) void d41n_mma(thread d41n_ff &c0, thread d41n_ff &c1, thread const d41n_hf &a,
                                                    thread const d41n_hf &b0, thread const d41n_hf &b1) {
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                             metal::remove_addrspace_t<decltype(cb)>, float>();
#pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) {
        ca[i] = a[i];
        cb[i] = b0[i];
        cb[8 + i] = b1[i];
        cc[i] = c0[i];
        cc[8 + i] = c1[i];
    }
    op.run(ca, cb, cc);
#pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) {
        c0[i] = cc[i];
        c1[i] = cc[8 + i];
    }
}

// The 8 values of a fragment: 4 at p (fragment row y) and 4 at p + 8 * ld (row y + 8).
inline void d41n_frag(thread d41n_hf &f, const threadgroup half4 *p, uint ld) {
    const half4 u = p[0], v = p[8 * ld];
    f[0] = u[0], f[1] = u[1], f[2] = u[2], f[3] = u[3];
    f[4] = v[0], f[5] = v[1], f[6] = v[2], f[7] = v[3];
}

// One tile: pairs lists[m0 .. m_end) (at most 64) against 64 weight rows. GU: w0 gate, w1 up,
// output columns n0 .. n0 + 31 of H; else w0 only, columns n0 .. n0 + 63 of Yd.
template <typename Dec, bool GU>
inline void d41n_tile(device const uchar *w0, device const uchar *w1, device const half *X, device const uint *lists,
                      uint m0, uint m_end, uint n0, ushort sg, ushort lane, threadgroup half *Ws,
                      threadgroup const ulong *grid, device half *H, device float *Yd) {
    constexpr uint K = GU ? D41_DIM : D41_INTER, RB = (K / 256) * Dec::BB, NOUT = GU ? D41_INTER : D41_DIM;
    constexpr int BK = 64, LD = BK + 8, TILE = 64 * LD;
    const uint tid = sg * 32 + lane;
    // loader: tile row r (weight row wrow of w0 or w1), sub-block c of the step
    const uint r = tid / 2, c = tid % 2;
    device const uchar *lw = w0;
    uint wrow = n0 + r;
    if (GU) {
        if ((r >> 4) & 1) lw = w1;
        wrow = n0 + ((r >> 5) << 4) + (r & 15);
    }
    lw += ulong(wrow) * RB;
    typename Dec::Raw raw = Dec::fetch(lw, c);
    threadgroup half4 *dst0 = (threadgroup half4 *)(Ws + r * LD + c * 32), *dst1 = (threadgroup half4 *)(Ws + TILE + r * LD + c * 32);
    // this simdgroup's block: rows sr .. sr + 31 of the tile against weight-tile rows sc .. sc + 31
    const uint sr = (sg / 2) * 32, sc = (sg % 2) * 32;
    const int rows = int(m_end) - int(m0 + sr);
    const short2 fc = d41n_coord(lane);
    // the lane's activation rows (fragment rows y and y + 8 of each 16-row half); rows past the
    // tile read its last row (computed, not written)
    device const half *xa[2][2];
#pragma clang loop unroll(full)
    for (short mm = 0; mm < 2; mm++)
#pragma clang loop unroll(full)
        for (short h = 0; h < 2; h++) {
            const uint p = lists[min(m0 + sr + mm * 16 + fc.y + h * 8, m_end - 1)];
            xa[mm][h] = X + ulong(GU ? p / D41_TOPK : p) * K + fc.x;
        }
    d41n_ff acc[2][2];
    acc[0][0] = 0, acc[0][1] = 0, acc[1][0] = 0, acc[1][1] = 0;
    {
        float4 w[8];
        float2 s;
        Dec::dec(raw, c, grid, w, s);
        d41_store_half(w, s, dst0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint it = 0;
    for (uint k0 = 0; k0 < K; k0 += BK, it++) {
        const bool more = k0 + BK < K;
        const uint ib = ((k0 + BK) % 256) / 32 + c;
        if (more) raw = Dec::fetch(lw + ((k0 + BK) / 256) * Dec::BB, ib);
        if (rows > 0) {
            const threadgroup half *wb = Ws + (it & 1) * TILE + (sc + fc.y) * LD + fc.x;
#pragma clang loop unroll(full)
            for (short s = 0; s < BK / 32; s++) {
                d41n_hf a[2][2], b[2][2];
#pragma clang loop unroll(full)
                for (short mm = 0; mm < 2; mm++)
#pragma clang loop unroll(full)
                    for (short kk = 0; kk < 2; kk++) {
                        const half4 u = *(device const half4 *)(xa[mm][0] + k0 + s * 32 + kk * 16);
                        const half4 v = *(device const half4 *)(xa[mm][1] + k0 + s * 32 + kk * 16);
                        a[mm][kk][0] = u[0], a[mm][kk][1] = u[1], a[mm][kk][2] = u[2], a[mm][kk][3] = u[3];
                        a[mm][kk][4] = v[0], a[mm][kk][5] = v[1], a[mm][kk][6] = v[2], a[mm][kk][7] = v[3];
                    }
#pragma clang loop unroll(full)
                for (short nn = 0; nn < 2; nn++)
#pragma clang loop unroll(full)
                    for (short kk = 0; kk < 2; kk++)
                        d41n_frag(b[nn][kk], (const threadgroup half4 *)(wb + nn * 16 * LD + s * 32 + kk * 16), LD / 4);
#pragma clang loop unroll(full)
                for (short mm = 0; mm < 2; mm++)
#pragma clang loop unroll(full)
                    for (short kk = 0; kk < 2; kk++) d41n_mma(acc[mm][0], acc[mm][1], a[mm][kk], b[0][kk], b[1][kk]);
            }
        }
        if (more) {
            float4 w[8];
            float2 s;
            Dec::dec(raw, ib, grid, w, s);
            d41_store_half(w, s, (it & 1) ? dst0 : dst1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (rows <= 0) return;
#pragma clang loop unroll(full)
    for (short mm = 0; mm < 2; mm++)
#pragma clang loop unroll(full)
        for (short h = 0; h < 2; h++) {
            const int rr = mm * 16 + fc.y + h * 8;
            if (rr >= rows) continue;
            const ulong p = lists[m0 + sr + rr];
            if (GU) {
                half4 o;
#pragma clang loop unroll(full)
                for (short j = 0; j < 4; j++) o[j] = half(d41_swiglu(acc[mm][0][h * 4 + j], acc[mm][1][h * 4 + j]));
                *(device half4 *)(H + p * NOUT + n0 + (sc >> 1) + fc.x) = o;
            } else {
#pragma clang loop unroll(full)
                for (short nn = 0; nn < 2; nn++) {
                    float4 o;
#pragma clang loop unroll(full)
                    for (short j = 0; j < 4; j++) o[j] = acc[mm][nn][h * 4 + j];
                    *(device float4 *)(Yd + p * NOUT + n0 + sc + nn * 16 + fc.x) = o;
                }
            }
        }
}

template <typename Dec>
kernel void dsv41_mm_gate_up(device const uchar *Wg [[buffer(0)]], device const uchar *Wu [[buffer(1)]],
                             device const half *xh [[buffer(2)]], device const uint *lists [[buffer(3)]],
                             device const uint4 *tiles [[buffer(4)]], device half *H [[buffer(5)]],
                             uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half Ws[2 * 64 * 72];
    threadgroup ulong grid[Dec::NTG > 0 ? Dec::NTG : 1];
    Dec::load(grid, sg * 32 + lane, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint4 t = tiles[tg.y];
    const ulong eb = ulong(D41_INTER) * (D41_DIM / 256) * Dec::BB;
    d41n_tile<Dec, true>(Wg + t.x * eb, Wu + t.x * eb, xh, lists, t.y, t.z, tg.x * 32, sg, lane, Ws, grid, H, nullptr);
}

template <typename Dec>
kernel void dsv41_mm_down(device const uchar *Wd [[buffer(0)]], device const half *H [[buffer(1)]],
                          device const uint *lists [[buffer(2)]], device const uint4 *tiles [[buffer(3)]],
                          device float *Yd [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                          ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half Ws[2 * 64 * 72];
    threadgroup ulong grid[Dec::NTG > 0 ? Dec::NTG : 1];
    Dec::load(grid, sg * 32 + lane, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint4 t = tiles[tg.y];
    const ulong eb = ulong(D41_DIM) * (D41_INTER / 256) * Dec::BB;
    d41n_tile<Dec, false>(Wd + t.x * eb, Wd + t.x * eb, H, lists, t.y, t.z, tg.x * 64, sg, lane, Ws, grid, nullptr, Yd);
}

typedef decltype(dsv41_mm_gate_up<DecIq1m>) d41_mm_gate_up_t;
typedef decltype(dsv41_mm_down<DecIq1m>) d41_mm_down_t;

#define D41_MM_KERNELS(name, Dec)                                                                    \
    template [[host_name("dsv41_mm_gate_up_" name)]] kernel d41_mm_gate_up_t dsv41_mm_gate_up<Dec>; \
    template [[host_name("dsv41_mm_down_" name)]] kernel d41_mm_down_t dsv41_mm_down<Dec>;

D41_MM_KERNELS("iq1_m", DecIq1m)
D41_MM_KERNELS("iq2_xxs", DecIq2xxs)
D41_MM_KERNELS("iq2_xs", DecIq2xs)
