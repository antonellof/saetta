// DeepSeek-V4.1-Flash routed experts: decoders of ggml's IQ1_M, IQ2_XXS and IQ2_XS blocks, shared by
// the decode kernels (dsv41_moe.metal) and the prompt matmuls (dsv41_moe_pf.metal on simdgroup
// matrices, dsv41_moe_mpp.metal on tensor ops). Compiled after src/kernels/dsv41_iq_grids.metal
// (the grids). Scalar reference: src/dsv41_ref_iq.c.
//
// Block layouts are ggml's (ggml-common.h, llama.cpp 9197945, MIT, copyright the ggml authors):
//   IQ2_XXS 66 bytes: d f16, qs u16[32]
//   IQ2_XS  74 bytes: d f16, qs u16[32], scales u8[8]
//   IQ1_M   56 bytes: qs u8[32], qh u8[16], scales u8[8] (the f16 block scale in their top nibbles)
// Each decoder gives the 32 weights of one sub-block (ib, 0-7) as small exact values w and two
// scales (weights 0-15, 16-31) with ggml's dequantized weight = scale * w exactly (dsv41_dequant_<type>
// checks it bit for bit). The w values are exact in half as well (IQ2: grid magnitudes up to 43 with
// a sign; IQ1_M: a grid field minus 0.875 or 1.125). fetch reads a sub-block's bytes (so a tile
// loader can issue the reads one K step early), dec turns them into weights; sub is both.
//
// Adapted from llama.cpp's Metal dequantizers and matvecs (ggml/src/ggml-metal/kernels/mul_mv.metal
// kernel_mul_mv_iq1_m_f32, kernel_mul_mv_iq2_xxs_f32, kernel_mul_mv_iq2_xs_f32), MIT, copyright the
// ggml authors, commit 9197945.
#include <metal_stdlib>
using namespace metal;

constant constexpr uint D41_DIM = 5120;   // hidden size: K of gate and up, N of down
constant constexpr uint D41_INTER = 2304; // expert intermediate size
constant constexpr uint D41_TOPK = 6;
constant constexpr uint D41_NEXP = 192;   // routed experts per layer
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
    enum : uint { BB = 66 };   // bytes per block
    enum : uint { NTG = 256 }; // grid entries kept in threadgroup memory
    struct Raw {
        half d;
        uint a0, a1;
    };
    static void load(threadgroup ulong *tg, uint tid, uint nt) {
        for (uint i = tid; i < NTG; i += nt) tg[i] = dsv41_iq2xxs_grid[i];
    }
    static Raw fetch(device const uchar *b, uint ib) {
        device const ushort *q = (device const ushort *)(b + 2) + 4 * ib;
        Raw r;
        r.d = *(device const half *)b;
        r.a0 = uint(q[0]) | (uint(q[1]) << 16);
        r.a1 = uint(q[2]) | (uint(q[3]) << 16);
        return r;
    }
    static void dec(Raw r, uint ib, threadgroup const ulong *grid, thread float4 *w, thread float2 &sc) {
        const float d = float(r.d);
        const float s = d * (0.5f + float(r.a1 >> 28)) * 0.25f;
        sc = float2(s, s);
#pragma clang loop unroll(full)
        for (uint l = 0; l < 4; l++) d41_iq2_eight(grid[(r.a0 >> (8 * l)) & 255u], (r.a1 >> (7 * l)) & 127u, w + 2 * l);
    }
    static void sub(device const uchar *b, uint ib, threadgroup const ulong *grid, thread float4 *w, thread float2 &sc) {
        dec(fetch(b, ib), ib, grid, w, sc);
    }
};

struct DecIq2xs {
    enum : uint { BB = 74 };
    enum : uint { NTG = 512 };
    struct Raw {
        half d;
        uint q01, q23, s;
    };
    static void load(threadgroup ulong *tg, uint tid, uint nt) {
        for (uint i = tid; i < NTG; i += nt) tg[i] = dsv41_iq2xs_grid[i];
    }
    static Raw fetch(device const uchar *b, uint ib) {
        device const ushort *q = (device const ushort *)(b + 2) + 4 * ib;
        Raw r;
        r.d = *(device const half *)b;
        r.q01 = uint(q[0]) | (uint(q[1]) << 16);
        r.q23 = uint(q[2]) | (uint(q[3]) << 16);
        r.s = b[66 + ib];
        return r;
    }
    static void dec(Raw r, uint ib, threadgroup const ulong *grid, thread float4 *w, thread float2 &sc) {
        const float d = float(r.d);
        sc = float2(d * (0.5f + float(r.s & 15u)) * 0.25f, d * (0.5f + float(r.s >> 4)) * 0.25f);
        const uint v[4] = {r.q01 & 0xffffu, r.q01 >> 16, r.q23 & 0xffffu, r.q23 >> 16};
#pragma clang loop unroll(full)
        for (uint l = 0; l < 4; l++) d41_iq2_eight(grid[v[l] & 511u], v[l] >> 9, w + 2 * l);
    }
    static void sub(device const uchar *b, uint ib, threadgroup const ulong *grid, thread float4 *w, thread float2 &sc) {
        dec(fetch(b, ib), ib, grid, w, sc);
    }
};

struct DecIq1m {
    enum : uint { BB = 56 };
    enum : uint { NTG = 0 }; // the grid stays in constant memory, as llama.cpp's kernel
    struct Raw {
        uint s01, s23; // the four scale words
        uint qs;       // the sub-block's four qs bytes
        uint qh;       // its two qh bytes
    };
    static void load(threadgroup ulong *, uint, uint) {}
    static Raw fetch(device const uchar *b, uint ib) {
        device const ushort *scs = (device const ushort *)(b + 48);
        device const uchar *qs = b + 4 * ib, *qh = b + 32 + 2 * ib;
        Raw r;
        r.s01 = uint(scs[0]) | (uint(scs[1]) << 16);
        r.s23 = uint(scs[2]) | (uint(scs[3]) << 16);
        r.qs = uint(qs[0]) | (uint(qs[1]) << 8) | (uint(qs[2]) << 16) | (uint(qs[3]) << 24);
        r.qh = uint(qh[0]) | (uint(qh[1]) << 8);
        return r;
    }
    static void dec(Raw r, uint ib, threadgroup const ulong *, thread float4 *w, thread float2 &sc) {
        const uint s0 = r.s01 & 0xffffu, s1 = r.s01 >> 16, s2 = r.s23 & 0xffffu, s3 = r.s23 >> 16;
        const ushort u = ushort((s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u));
        const float d = float(as_type<half>(u));
        const uint sw = (ib / 2) == 0 ? s0 : (ib / 2) == 1 ? s1 : (ib / 2) == 2 ? s2 : s3;
        const uint sb = sw >> (6 * (ib % 2));
        sc = float2(d * float(2 * (sb & 7u) + 1), d * float(2 * ((sb >> 3) & 7u) + 1));
        const uint h0 = r.qh & 255u, h1 = r.qh >> 8;
        const uint idx[4] = {(r.qs & 255u) | ((h0 << 8) & 0x700u), ((r.qs >> 8) & 255u) | ((h0 << 4) & 0x700u),
                             ((r.qs >> 16) & 255u) | ((h1 << 8) & 0x700u), (r.qs >> 24) | ((h1 << 4) & 0x700u)};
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
    static void sub(device const uchar *b, uint ib, threadgroup const ulong *grid, thread float4 *w, thread float2 &sc) {
        dec(fetch(b, ib), ib, grid, w, sc);
    }
};

// ggml_swiglu_clamp: silu(min(g, limit)) * clamp(u, -limit, limit), unfused as ggml's CPU code.
inline float d41_swiglu(float g, float u) {
#pragma clang fp contract(off)
    const float gate = min(g, D41_LIMIT), up = clamp(u, -D41_LIMIT, D41_LIMIT);
    return precise::divide(gate, 1.0f + precise::exp(-gate)) * up;
}

// The 32 weights of a decoded sub-block, each scale * w rounded once to half, at dst[0..7].
inline void d41_store_half(thread const float4 *w, float2 sc, threadgroup half4 *dst) {
#pragma clang fp contract(off)
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8; j++) dst[j] = half4((j < 4 ? sc.x : sc.y) * w[j]);
}
