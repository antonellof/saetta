// DeepSeek-V4.1-Flash routed experts for decode and small verification chunks (T <= 8 tokens), on
// the GGUF's IQ1_M, IQ2_XXS and IQ2_XS blocks read in place. Compiled after
// src/kernels/dsv41_iq_grids.metal (the grids). Scalar reference: src/dsv41_ref_iq.c.
//
// Per token t and each of its 6 selected experts (pair p = t * 6 + k, expert ids[p], route
// weight rw[p]), as llama.cpp's DEEPSEEK41 graph computes them:
//   h[p] = silu(min(gate_e x[t], 10)) * clamp(up_e x[t], -10, 10)       dsv41_gate_up_<type>
//   y[t] = sum over k = 0..5, in slot order, of (down_e h[p]) * rw[p]   dsv41_down_<type>
// The route weight multiplies the down output (ggml_mul after the down mul_mat_id), not h. The
// caller adds the shared expert.
//
// Weights: the three GGUF tensors of the layer, gate and up [192][2304][5120 / 256 blocks], down
// [192][5120][2304 / 256 blocks], each bound at its first byte. gate and up share a type; down's
// may differ, so each kernel exists per type. Block layouts are ggml's (ggml-common.h):
//   IQ2_XXS 66 bytes: d f16, qs u16[32]
//   IQ2_XS  74 bytes: d f16, qs u16[32], scales u8[8]
//   IQ1_M   56 bytes: qs u8[32], qh u8[16], scales u8[8] (the f16 block scale in their top nibbles)
// Each decoder gives the 32 weights of one sub-block as small exact values w and two scales
// (weights 0-15, 16-31) with ggml's dequantized weight = scale * w exactly (dsv41_dequant_<type>
// checks it bit for bit).
//
// Kernels, all with T tokens per call:
//   dsv41_gate_up_<type>     grid (2304 / 8, 6 T), 64 threads (2 simdgroups of 4 rows)
//   dsv41_down_<type>        grid (5120 / 16),     128 threads (4 simdgroups of 4 rows)
//   dsv41_dequant_<type>     grid (blocks / 8),    64 threads (one sub-block per thread; tests)
// The _t1 variants take T = 1 only (6 distinct experts); the others take T <= 8 and read each
// distinct expert of the chunk once: the gate_up threadgroups of a pair whose expert already
// appeared at an earlier pair exit, and the first pair's threadgroups serve every token that
// selected that expert. Expert ids must be distinct within a token.
//
// Adapted from llama.cpp's Metal matvecs (ggml/src/ggml-metal/kernels/mul_mv.metal,
// kernel_mul_mv_iq1_m_f32, kernel_mul_mv_iq2_xxs_f32, kernel_mul_mv_iq2_xs_f32: 4 rows per
// simdgroup, lanes over 32-weight sub-blocks, IQ2 grids in threadgroup memory), MIT, copyright the
// ggml authors, commit 9197945; and from ds4's fused MoE decode kernels (metal/moe.metal,
// kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32 and kernel_mul_mv_id_iq2_xxs_sum6_f32: gate and up in
// one pass with the clamped SwiGLU in the epilogue, the six down projections in one dispatch),
// MIT, copyright the ds4.c authors, the ggml authors and DeepSeek, commit b3f5018.
#include <metal_stdlib>
using namespace metal;

constant constexpr uint D41_DIM = 5120;   // hidden size: K of gate and up, N of down
constant constexpr uint D41_INTER = 2304; // expert intermediate size
constant constexpr uint D41_TOPK = 6;
constant constexpr uint D41_MAXT = 8;     // tokens per chunk
constant constexpr float D41_LIMIT = 10.0f;

// Flips the sign of each lane of v whose bit in s (bits 0-3) is set.
inline float4 d41_signs(float4 v, uint s) {
    const uint4 m = ((uint4(s) >> uint4(0, 1, 2, 3)) & 1u) << 31;
    return as_type<float4>(as_type<uint4>(v) ^ m);
}

// The 8 magnitudes of an IQ2 grid entry (one per byte) with its sign code: 7 stored bits, the
// eighth their parity (ggml's ksigns_iq2xs).
inline void d41_iq2_eight(ulong g, uint s7, thread float4 *w) {
    const uint s = s7 | ((popcount(s7) & 1u) << 7);
    w[0] = d41_signs(float4(as_type<uchar4>(uint(g))), s);
    w[1] = d41_signs(float4(as_type<uchar4>(uint(g >> 32))), s >> 4);
}

struct DecIq2xxs {
    enum : uint { BB = 66 };  // bytes per block
    enum : uint { NTG = 256 }; // grid entries kept in threadgroup memory
    static void load(threadgroup ulong *tg, uint tid, uint nt) {
        for (uint i = tid; i < NTG; i += nt) tg[i] = dsv41_iq2xxs_grid[i];
    }
    // sub-block ib (0-7) of block b
    static void sub(device const uchar *b, uint ib, threadgroup const ulong *grid, thread float4 *w, thread float2 &sc) {
        device const ushort *q = (device const ushort *)(b + 2) + 4 * ib;
        const uint a0 = uint(q[0]) | (uint(q[1]) << 16), a1 = uint(q[2]) | (uint(q[3]) << 16);
        const float d = float(*(device const half *)b);
        const float s = d * (0.5f + float(a1 >> 28)) * 0.25f;
        sc = float2(s, s);
#pragma clang loop unroll(full)
        for (uint l = 0; l < 4; l++) d41_iq2_eight(grid[(a0 >> (8 * l)) & 255u], (a1 >> (7 * l)) & 127u, w + 2 * l);
    }
};

struct DecIq2xs {
    enum : uint { BB = 74 };
    enum : uint { NTG = 512 };
    static void load(threadgroup ulong *tg, uint tid, uint nt) {
        for (uint i = tid; i < NTG; i += nt) tg[i] = dsv41_iq2xs_grid[i];
    }
    static void sub(device const uchar *b, uint ib, threadgroup const ulong *grid, thread float4 *w, thread float2 &sc) {
        device const ushort *q = (device const ushort *)(b + 2) + 4 * ib;
        const uint s = b[66 + ib];
        const float d = float(*(device const half *)b);
        sc = float2(d * (0.5f + float(s & 15u)) * 0.25f, d * (0.5f + float(s >> 4)) * 0.25f);
#pragma clang loop unroll(full)
        for (uint l = 0; l < 4; l++) {
            const uint v = q[l];
            d41_iq2_eight(grid[v & 511u], v >> 9, w + 2 * l);
        }
    }
};

struct DecIq1m {
    enum : uint { BB = 56 };
    enum : uint { NTG = 0 }; // the grid stays in constant memory, as llama.cpp's kernel
    static void load(threadgroup ulong *, uint, uint) {}
    static void sub(device const uchar *b, uint ib, threadgroup const ulong *, thread float4 *w, thread float2 &sc) {
        device const ushort *scs = (device const ushort *)(b + 48);
        const uint s0 = scs[0], s1 = scs[1], s2 = scs[2], s3 = scs[3];
        const ushort u = ushort((s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u));
        const float d = float(as_type<half>(u));
        const uint sb = scs[ib / 2] >> (6 * (ib % 2));
        sc = float2(d * float(2 * (sb & 7u) + 1), d * float(2 * ((sb >> 3) & 7u) + 1));
        device const uchar *qs = b + 4 * ib, *qh = b + 32 + 2 * ib;
        const uint h0 = qh[0], h1 = qh[1];
        const uint idx[4] = {qs[0] | ((h0 << 8) & 0x700u), qs[1] | ((h0 << 4) & 0x700u), qs[2] | ((h1 << 8) & 0x700u),
                             qs[3] | ((h1 << 4) & 0x700u)};
        // grid value + delta = (field - 1) + (+-0.125): field + (-0.875 or -1.125), exact
        const float off[4] = {(h0 & 0x08u) ? -1.125f : -0.875f, (h0 & 0x80u) ? -1.125f : -0.875f,
                              (h1 & 0x08u) ? -1.125f : -0.875f, (h1 & 0x80u) ? -1.125f : -0.875f};
#pragma clang loop unroll(full)
        for (uint l = 0; l < 4; l++) {
            const uint g = dsv41_iq1s_grid[idx[l]];
            w[2 * l] = float4(as_type<uchar4>(g & 0x0f0f0f0fu)) + off[l];
            w[2 * l + 1] = float4(as_type<uchar4>((g >> 4) & 0x0f0f0f0fu)) + off[l];
        }
    }
};

// sc.x * (w[0..15] . x[0..15]) + sc.y * (w[16..31] . x[16..31])
template <typename P> inline float d41_dot32(thread const float4 *w, float2 sc, P x) {
    const float a = dot(w[0], x[0]) + dot(w[1], x[1]) + dot(w[2], x[2]) + dot(w[3], x[3]);
    const float b = dot(w[4], x[4]) + dot(w[5], x[5]) + dot(w[6], x[6]) + dot(w[7], x[7]);
    return sc.x * a + sc.y * b;
}

// owner[p] = the first pair with the same expert as pair p (threads < np write), then a barrier.
inline void d41_owners(device const uint *ids, uint np, uint tid, threadgroup uint *owner) {
    if (tid < np) {
        const uint e = ids[tid];
        uint o = tid;
        for (uint q = 0; q < tid; q++)
            if (ids[q] == e) { o = q; break; }
        owner[tid] = o;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Pairs owned by pair pr, in pair order (at most one per token).
inline uint d41_matches(threadgroup const uint *owner, uint pr, uint np, thread uint *mp) {
    uint nm = 0;
    for (uint q = pr; q < np && nm < D41_MAXT; q++)
        if (owner[q] == pr) mp[nm++] = q;
    return nm;
}

// ggml_swiglu_clamp: silu(min(g, limit)) * clamp(u, -limit, limit), unfused as ggml's CPU code.
inline float d41_swiglu(float g, float u) {
#pragma clang fp contract(off)
    const float gate = min(g, D41_LIMIT), up = clamp(u, -D41_LIMIT, D41_LIMIT);
    return precise::divide(gate, 1.0f + precise::exp(-gate)) * up;
}

// Gate and up of 8 rows (4 per simdgroup) of one pair's expert, for every token that selected
// it (MAXM = 1: T = 1, no sharing). Grid (D41_INTER / 8, 6 T), 64 threads. x [T][D41_DIM],
// ids [T][6], h [6 T][D41_INTER].
template <typename Dec, uint MAXM>
kernel void dsv41_gate_up(device const uchar *Wg [[buffer(0)]], device const uchar *Wu [[buffer(1)]],
                          device const float *x [[buffer(2)]], device const uint *ids [[buffer(3)]],
                          device float *h [[buffer(4)]], constant uint &T [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NSG = 2, NR = 4;
    constexpr uint RB = (D41_DIM / 256) * Dec::BB; // bytes per row
    threadgroup ulong grid[Dec::NTG > 0 ? Dec::NTG : 1];
    threadgroup uint owner[D41_TOPK * D41_MAXT];
    Dec::load(grid, tid, NSG * 32);
    const uint np = (MAXM == 1 ? 1 : T) * D41_TOPK, pr = tg.y;
    uint mp[MAXM];
    uint nm = 1;
    if (MAXM == 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mp[0] = pr;
    } else {
        d41_owners(ids, np, tid, owner);
        if (pr >= np || owner[pr] != pr) return; // uniform over the threadgroup
        nm = d41_matches(owner, pr, np, mp);
    }

    const uint r0 = (tg.x * NSG + sg) * NR;
    const ulong ebytes = ulong(D41_INTER) * RB;
    device const uchar *gb = Wg + ulong(ids[pr]) * ebytes + ulong(r0) * RB;
    device const uchar *ub = Wu + ulong(ids[pr]) * ebytes + ulong(r0) * RB;

    float ag[MAXM][NR], au[MAXM][NR];
#pragma clang loop unroll(full)
    for (uint m = 0; m < MAXM; m++)
#pragma clang loop unroll(full)
        for (uint r = 0; r < NR; r++) ag[m][r] = au[m][r] = 0.0f;

    for (uint ib = lane; ib < D41_DIM / 32; ib += 32) {
        const uint bo = (ib / 8) * Dec::BB, sub = ib % 8;
        if (MAXM == 1) {
            float4 xl[8];
            device const float4 *xp = (device const float4 *)(x + ib * 32);
#pragma clang loop unroll(full)
            for (uint j = 0; j < 8; j++) xl[j] = xp[j];
#pragma clang loop unroll(full)
            for (uint r = 0; r < NR; r++) {
                float4 wg[8], wu[8];
                float2 sgc, suc;
                Dec::sub(gb + r * RB + bo, sub, grid, wg, sgc);
                Dec::sub(ub + r * RB + bo, sub, grid, wu, suc);
                ag[0][r] += d41_dot32(wg, sgc, (thread const float4 *)xl);
                au[0][r] += d41_dot32(wu, suc, (thread const float4 *)xl);
            }
        } else {
#pragma clang loop unroll(full)
            for (uint r = 0; r < NR; r++) {
                float4 wg[8], wu[8];
                float2 sgc, suc;
                Dec::sub(gb + r * RB + bo, sub, grid, wg, sgc);
                Dec::sub(ub + r * RB + bo, sub, grid, wu, suc);
#pragma clang loop unroll(full)
                for (uint m = 0; m < MAXM; m++) {
                    if (m < nm) {
                        device const float4 *xp = (device const float4 *)(x + (mp[m] / D41_TOPK) * D41_DIM + ib * 32);
                        ag[m][r] += d41_dot32(wg, sgc, xp);
                        au[m][r] += d41_dot32(wu, suc, xp);
                    }
                }
            }
        }
    }
#pragma clang loop unroll(full)
    for (uint m = 0; m < MAXM; m++) {
        if (m < nm) {
#pragma clang loop unroll(full)
            for (uint r = 0; r < NR; r++) {
                const float g = simd_sum(ag[m][r]), u = simd_sum(au[m][r]);
                if (lane == r) h[ulong(mp[m]) * D41_INTER + r0 + r] = d41_swiglu(g, u);
            }
        }
    }
}

// y[t][r] = sum over k, in slot order, of (down_e[r] . h[t * 6 + k]) * rw[t * 6 + k], 16 rows per
// threadgroup: 4 simdgroups of 4 rows, 8 lanes per row (lane l: row l / 8, sub-block l % 8 of
// each of the row's 9 blocks). Grid (D41_DIM / 16), 128 threads. h [6 T][D41_INTER], rw [T][6],
// y [T][D41_DIM].
template <typename Dec, uint MAXM>
kernel void dsv41_down(device const uchar *Wd [[buffer(0)]], device const float *h [[buffer(1)]],
                       device const uint *ids [[buffer(2)]], device const float *rw [[buffer(3)]],
                       device float *y [[buffer(4)]], constant uint &T [[buffer(5)]],
                       uint tgx [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NSG = 4, NB = D41_INTER / 256, RB = NB * Dec::BB;
    threadgroup ulong grid[Dec::NTG > 0 ? Dec::NTG : 1];
    threadgroup uint owner[D41_TOPK * D41_MAXT];
    threadgroup float dv[NSG][4][D41_TOPK * D41_MAXT];
    Dec::load(grid, tid, NSG * 32);
    const uint nt = MAXM == 1 ? 1 : T, np = nt * D41_TOPK;
    if (MAXM == 1) threadgroup_barrier(mem_flags::mem_threadgroup);
    else d41_owners(ids, np, tid, owner);

    const uint rl = lane / 8, sl = lane % 8;
    const uint row = (tgx * NSG + sg) * 4 + rl;
    const ulong ebytes = ulong(D41_DIM) * RB;

    for (uint pr = 0; pr < np; pr++) {
        uint mp[MAXM];
        uint nm = 1;
        if (MAXM == 1) mp[0] = pr;
        else {
            if (owner[pr] != pr) continue;
            nm = d41_matches(owner, pr, np, mp);
        }
        device const uchar *rp = Wd + ulong(ids[pr]) * ebytes + ulong(row) * RB;
        float acc[MAXM];
#pragma clang loop unroll(full)
        for (uint m = 0; m < MAXM; m++) acc[m] = 0.0f;
        for (uint i = 0; i < NB; i++) {
            float4 w[8];
            float2 sc;
            Dec::sub(rp + i * Dec::BB, sl, grid, w, sc);
            const uint ib = i * 8 + sl;
#pragma clang loop unroll(full)
            for (uint m = 0; m < MAXM; m++)
                if (m < nm) acc[m] += d41_dot32(w, sc, (device const float4 *)(h + ulong(mp[m]) * D41_INTER + ib * 32));
        }
#pragma clang loop unroll(full)
        for (uint m = 0; m < MAXM; m++) {
            if (m < nm) {
                float v = acc[m];
                v += simd_shuffle_xor(v, 4);
                v += simd_shuffle_xor(v, 2);
                v += simd_shuffle_xor(v, 1);
                if (sl == 0) dv[sg][rl][mp[m]] = v;
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // lane: row rl, token sl
    if (sl < nt) {
#pragma clang fp contract(off)
        float s = 0.0f;
        for (uint k = 0; k < D41_TOPK; k++) {
            const float t = dv[sg][rl][sl * D41_TOPK + k] * rw[sl * D41_TOPK + k];
            s = s + t;
        }
        y[ulong(sl) * D41_DIM + row] = s;
    }
}

// ggml's dequantized weights of n blocks (tests): thread i writes sub-block i % 8 of block i / 8.
// Grid (n / 8), 64 threads.
template <typename Dec>
kernel void dsv41_dequant(device const uchar *W [[buffer(0)]], device float *y [[buffer(1)]], constant uint &n [[buffer(2)]],
                          uint gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    threadgroup ulong grid[Dec::NTG > 0 ? Dec::NTG : 1];
    Dec::load(grid, tid, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid >= n * 8) return;
    float4 w[8];
    float2 sc;
    Dec::sub(W + ulong(gid / 8) * Dec::BB, gid % 8, grid, w, sc);
    device float4 *o = (device float4 *)(y + ulong(gid) * 32);
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8; j++) o[j] = (j < 4 ? sc.x : sc.y) * w[j];
}

typedef decltype(dsv41_gate_up<DecIq1m, 1>) d41_gate_up_t;
typedef decltype(dsv41_down<DecIq1m, 1>) d41_down_t;
typedef decltype(dsv41_dequant<DecIq1m>) d41_dequant_t;

#define D41_KERNELS(name, Dec)                                                                             \
    template [[host_name("dsv41_gate_up_" name "_t1")]] kernel d41_gate_up_t dsv41_gate_up<Dec, 1>;        \
    template [[host_name("dsv41_gate_up_" name)]] kernel d41_gate_up_t dsv41_gate_up<Dec, D41_MAXT>;       \
    template [[host_name("dsv41_down_" name "_t1")]] kernel d41_down_t dsv41_down<Dec, 1>;                 \
    template [[host_name("dsv41_down_" name)]] kernel d41_down_t dsv41_down<Dec, D41_MAXT>;                \
    template [[host_name("dsv41_dequant_" name)]] kernel d41_dequant_t dsv41_dequant<Dec>;

D41_KERNELS("iq1_m", DecIq1m)
D41_KERNELS("iq2_xxs", DecIq2xxs)
D41_KERNELS("iq2_xs", DecIq2xs)
