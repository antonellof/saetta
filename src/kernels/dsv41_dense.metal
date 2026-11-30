// DeepSeek-V4.1 dense linears on ggml Q5_K / Q8_0 weights, read in place from the GGUF (after
// dsv41_dense_common.metal): decode matvecs, the embedding row gather, and the prompt matmul for
// GPUs without tensor ops (SAETTA_NO_ACCEL=1, M1 to M4). The accelerator matmul is in
// dsv41_dense_mpp.metal.
//
// Adapted from llama.cpp 9197945 (MIT, Copyright (c) 2023-2026 The ggml authors):
// ggml/src/ggml-metal/kernels/mul_mv.metal kernel_mul_mv_q5_K_f32 and kernel_mul_mv_q8_0_f32 (lanes
// over blocks, f32 accumulation, simd_sum per row) and mul_mm.metal kernel_mul_mm (weights decoded
// to half in threadgroup memory, 8x8 simdgroup products into f32). Changed: Q5_K weights
// dequantized per value once for every token of a pass (llama.cpp's factored d sc sum(q x) -
// dmin m sum(x) costs two more sums and products per token at T > 1); one 256-value step
// per simdgroup for both types (Q5_K: one
// superblock, every qs and qh byte read by one lane as a word; Q8_0: eight blocks), up to 8
// tokens per pass with each weight word decoded once for all of them, the simdgroups of a
// threadgroup split along K when the matrix has few rows, paired variants (two matrices on one
// input; gate and up with the clamped SwiGLU), the grouped output projection.
//
// Requirements (checked by the host, src/dsv41_dense.c): in % 256 == 0, out % 64 == 0; tensors
// start 16-byte aligned (GGUF data is 32-byte aligned); f32 x rows 16-byte aligned (ldx % 4 == 0).

// ---- decode matvec ------------------------------------------------------------------------------
// y[t][n] = sum_k W[n][k] x[t][k], t < T, in f32. Rows n of group g = n / rpg read inputs
// [g K, (g + 1) K) of each x row (the grouped wo_a; rpg = N otherwise). Dual: rows N .. N + N1 - 1
// of the grid are matrix 1 (w1, y1, ldy1). Gate-up: each row is computed in w0 (gate) and w1 (up)
// and y0 gets silu(min(g, lim)) * clamp(u, -lim, lim) (silu(g) u when lim <= 1e-6).
// ks: simdgroups per row tile splitting K (1, 2 or 4); a threadgroup (4 simdgroups) covers
// (4 / ks) * D41_R rows. Grid ((N [+ N1]) / rows, ceil(T / TT)) x 128.
struct D41MvP {
    uint K, N, T, ldx, rpg, ldy, ks, N1, ldy1;
    float lim;
};

constant constexpr uint D41_R = 2; // rows per simdgroup

// One 256-value step of one row for one lane: the lane's 8 weights as two float4, wa at inputs
// xa .. xa+3 and wb at xb .. xb+3 (d41_lane_x), dequantized once for all the pass's tokens: Q5_K
// as d1 q - m1 in one fused step (the gather and the matmul tiles round as ggml does; here the
// tolerance gates it), Q8_0 as q d (exact).
struct D41Lane {
    float4 wa, wb;
};

template <bool Q5>
inline D41Lane d41_lane(device const uchar *row, uint it, uint lane) {
    D41Lane r;
    if (Q5) {
        device const uchar *b = row + (ulong)it * D41_Q5_BYTES;
        const uint c = lane / 8, l0 = 4 * (lane % 8);
        const half2 dm = *(device const half2 *)b;
        uchar s[12];
        d41_q5_scales(b, s);
        const uchar2 s0 = d41_scale_min(s, 2 * c), s1 = d41_scale_min(s, 2 * c + 1);
        const uint qsw = d41_u32(b + 48 + 32 * c + l0), qhw = d41_u32(b + 16 + l0);
        const float d = float(dm.x), dmin = float(dm.y);
        r.wa = fma(float4(as_type<uchar4>(d41_q5_codes(qsw, qhw, c, 0))), d * float(s0.x), -(dmin * float(s0.y)));
        r.wb = fma(float4(as_type<uchar4>(d41_q5_codes(qsw, qhw, c, 1))), d * float(s1.x), -(dmin * float(s1.y)));
    } else {
        device const uchar *b = row + ((ulong)it * 8 + lane / 4) * D41_Q8_BYTES;
        const uint o = 2 + 8 * (lane % 4);
        const float d = d41_h(b);
        r.wa = float4(as_type<char4>(uint(d41_u16(b + o)) | (uint(d41_u16(b + o + 2)) << 16))) * d;
        r.wb = float4(as_type<char4>(uint(d41_u16(b + o + 4)) | (uint(d41_u16(b + o + 6)) << 16))) * d;
    }
    return r;
}

// Input offsets of the lane's two float4 within a 256-value step.
template <bool Q5>
inline uint2 d41_lane_x(uint lane) {
    if (Q5) {
        const uint xa = 64 * (lane / 8) + 4 * (lane % 8);
        return uint2(xa, xa + 32);
    }
    return uint2(8 * lane, 8 * lane + 4);
}

inline float d41_silu(float g) { return g / (1.0f + precise::exp(-g)); }

inline float d41_swiglu(float g, float u, float lim) {
    if (lim > 1e-6f) return d41_silu(min(g, lim)) * clamp(u, -lim, lim);
    return d41_silu(g) * u;
}

// MODE 0 single (grouped by rpg), 1 dual, 2 gate-up SwiGLU.
template <bool Q5, uint TT, uint MODE>
inline void d41_mv(device const uchar *w0, device const uchar *w1, device const float *x, device float *y0,
                   device float *y1, constant D41MvP &p, uint2 tg, uint sg, uint lane, threadgroup float *red) {
    constexpr uint R = D41_R, NA = MODE == 2 ? 2 : 1;
    const uint KS = p.ks, rg = sg / KS, kp = sg % KS;
    const uint rows_tg = (4 / KS) * R;
    uint row0 = tg.x * rows_tg + rg * R;
    device const uchar *w = w0;
    device float *y = y0;
    uint ldy = p.ldy;
    if (MODE == 1 && tg.x * rows_tg >= p.N) {
        row0 -= p.N;
        w = w1;
        y = y1;
        ldy = p.ldy1;
    }
    const uint t0 = tg.y * TT, nt = min(TT, p.T - t0);
    const uint nst = p.K / 256;
    const ulong rowb = Q5 ? (ulong)nst * D41_Q5_BYTES : (ulong)nst * 8 * D41_Q8_BYTES;
    const ulong xoff = MODE == 0 ? (ulong)(row0 / p.rpg) * p.K : 0;
    const uint2 lx = d41_lane_x<Q5>(lane);

    float acc[NA][R][TT];
    for (uint a = 0; a < NA; a++)
        for (uint r = 0; r < R; r++)
            for (uint t = 0; t < TT; t++) acc[a][r][t] = 0.0f;

    for (uint it = kp; it < nst; it += KS) {
        float4 xa[TT], xb[TT];
        for (uint t = 0; t < TT; t++) {
            xa[t] = xb[t] = float4(0.0f);
            if (t < nt) {
                device const float *xr = x + (ulong)(t0 + t) * p.ldx + xoff + it * 256;
                xa[t] = *(device const float4 *)(xr + lx.x);
                xb[t] = *(device const float4 *)(xr + lx.y);
            }
        }
        for (uint a = 0; a < NA; a++)
            for (uint r = 0; r < R; r++) {
                const D41Lane l = d41_lane<Q5>((a ? w1 : w) + (ulong)(row0 + r) * rowb, it, lane);
                for (uint t = 0; t < TT; t++) acc[a][r][t] += dot(l.wa, xa[t]) + dot(l.wb, xb[t]);
            }
    }

    // sums: per simdgroup, then over the ks simdgroups of a row tile
    for (uint a = 0; a < NA; a++)
        for (uint r = 0; r < R; r++)
            for (uint t = 0; t < TT; t++) acc[a][r][t] = simd_sum(acc[a][r][t]);
    if (KS > 1) {
        if (lane == 0)
            for (uint a = 0; a < NA; a++)
                for (uint r = 0; r < R; r++)
                    for (uint t = 0; t < TT; t++) red[((sg * NA + a) * R + r) * TT + t] = acc[a][r][t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kp != 0) return;
        for (uint a = 0; a < NA; a++)
            for (uint r = 0; r < R; r++)
                for (uint t = 0; t < TT; t++) {
                    float s = 0.0f;
                    for (uint q = 0; q < KS; q++) s += red[(((rg * KS + q) * NA + a) * R + r) * TT + t];
                    acc[a][r][t] = s;
                }
    }
    if (lane != 0) return;
    for (uint r = 0; r < R; r++)
        for (uint t = 0; t < TT; t++) {
            if (t >= nt) continue;
            const float v = MODE == 2 ? d41_swiglu(acc[0][r][t], acc[NA - 1][r][t], p.lim) : acc[0][r][t];
            y[(ulong)(t0 + t) * ldy + row0 + r] = v;
        }
}

#define D41_MV(NAME, Q5, TT, MODE)                                                                         \
    kernel void NAME(device const uchar *w0 [[buffer(0)]], device const uchar *w1 [[buffer(1)]],          \
                     device const float *x [[buffer(2)]], device float *y0 [[buffer(3)]],                 \
                     device float *y1 [[buffer(4)]], constant D41MvP &p [[buffer(5)]],                    \
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                     uint lane [[thread_index_in_simdgroup]]) {                                           \
        threadgroup float red[4 * 2 * D41_R * TT];                                                         \
        d41_mv<Q5, TT, MODE>(w0, w1, x, y0, y1, p, tg, sg, lane, red);                                     \
    }
#define D41_MV_T(NAME, Q5, MODE)    \
    D41_MV(NAME##1, Q5, 1, MODE)    \
    D41_MV(NAME##2, Q5, 2, MODE)    \
    D41_MV(NAME##4, Q5, 4, MODE)    \
    D41_MV(NAME##8, Q5, 8, MODE)
D41_MV_T(d41_mv_q8_s, false, 0)
D41_MV_T(d41_mv_q8_d, false, 1)
D41_MV_T(d41_mv_q8_g, false, 2)
D41_MV_T(d41_mv_q5_s, true, 0)
D41_MV_T(d41_mv_q5_d, true, 1)
D41_MV_T(d41_mv_q5_g, true, 2)

// ---- row gather (token embeddings) --------------------------------------------------------------
// y[t][k] = W[ids[t]][k] (f32, ggml's exact values), k < K. Grid (K / 256, T) x 32: lane l writes
// the 8 values of d41_lane_x.
struct D41GatherP {
    uint K, ldy;
};

template <bool Q5>
inline void d41_gather(device const uchar *w, device const int *ids, device float *y, constant D41GatherP &p, uint2 tg,
                       uint lane) {
    const uint it = tg.x, t = tg.y;
    const uint nst = p.K / 256;
    const ulong rowb = Q5 ? (ulong)nst * D41_Q5_BYTES : (ulong)nst * 8 * D41_Q8_BYTES;
    device const uchar *row = w + (ulong)uint(ids[t]) * rowb;
    const uint2 lx = d41_lane_x<Q5>(lane);
    float4 a, b;
    if (Q5) {
        device const uchar *blk = row + (ulong)it * D41_Q5_BYTES;
        const uint c = lane / 8, l0 = 4 * (lane % 8);
        const half2 dm = *(device const half2 *)blk;
        uchar s[12];
        d41_q5_scales(blk, s);
        const uint qsw = d41_u32(blk + 48 + 32 * c + l0), qhw = d41_u32(blk + 16 + l0);
        a = d41_q5_exact4(d41_q5_codes(qsw, qhw, c, 0), float(dm.x), float(dm.y), d41_scale_min(s, 2 * c));
        b = d41_q5_exact4(d41_q5_codes(qsw, qhw, c, 1), float(dm.x), float(dm.y), d41_scale_min(s, 2 * c + 1));
    } else {
        device const uchar *blk = row + ((ulong)it * 8 + lane / 4) * D41_Q8_BYTES;
        const uint o = 2 + 8 * (lane % 4);
        const float d = d41_h(blk);
        a = d41_q8_exact4(d41_u16(blk + o), d41_u16(blk + o + 2), d);
        b = d41_q8_exact4(d41_u16(blk + o + 4), d41_u16(blk + o + 6), d);
    }
    device float *yr = y + (ulong)t * p.ldy + it * 256;
    *(device float4 *)(yr + lx.x) = a;
    *(device float4 *)(yr + lx.y) = b;
}

kernel void d41_gather_q8(device const uchar *w [[buffer(0)]], device const int *ids [[buffer(1)]],
                          device float *y [[buffer(2)]], constant D41GatherP &p [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    d41_gather<false>(w, ids, y, p, tg, lane);
}
kernel void d41_gather_q5(device const uchar *w [[buffer(0)]], device const int *ids [[buffer(1)]],
                          device float *y [[buffer(2)]], constant D41GatherP &p [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    d41_gather<true>(w, ids, y, p, tg, lane);
}

// ---- f32 to half (the prompt matmuls' input) ---------------------------------------------------
// dst[t][k] = half(src[t][k]) for k < K, t < T; src rows lds floats apart, dst rows K apart.
// Grid (ceil(K / 256), T) x 256.
struct D41HalfP {
    uint K, lds;
};
kernel void d41_to_half(device const float *src [[buffer(0)]], device half *dst [[buffer(1)]],
                        constant D41HalfP &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x < p.K) dst[(ulong)gid.y * p.K + gid.x] = half(src[(ulong)gid.y * p.lds + gid.x]);
}

// ---- weight tile decoding to half (both prompt matmuls) -----------------------------------------
// Sixteen exact values of row `row`, inputs k0 + 16 part .. +15 (k0 % 32 == 0), as half.
template <bool Q5>
inline void d41_dec16(device const uchar *row, uint k0, uint part, thread half *v) {
    if (Q5) {
        device const uchar *b = row + (ulong)(k0 / 256) * D41_Q5_BYTES;
        const uint j = (k0 % 256) / 32, c = j / 2, hi = j % 2;
        const half2 dm = *(device const half2 *)b;
        uchar s[12];
        d41_q5_scales(b, s);
        const uchar2 sm = d41_scale_min(s, j);
        for (uint i = 0; i < 4; i++) {
            const uint l = 16 * part + 4 * i;
            const float4 f = d41_q5_exact4(d41_q5_codes(d41_u32(b + 48 + 32 * c + l), d41_u32(b + 16 + l), c, hi),
                                           float(dm.x), float(dm.y), sm);
            v[4 * i] = half(f.x), v[4 * i + 1] = half(f.y), v[4 * i + 2] = half(f.z), v[4 * i + 3] = half(f.w);
        }
    } else {
        device const uchar *b = row + (ulong)(k0 / 32) * D41_Q8_BYTES;
        const float d = d41_h(b);
        for (uint i = 0; i < 4; i++) {
            const uint o = 2 + 16 * part + 4 * i;
            const float4 f = d41_q8_exact4(d41_u16(b + o), d41_u16(b + o + 2), d);
            v[4 * i] = half(f.x), v[4 * i + 1] = half(f.y), v[4 * i + 2] = half(f.z), v[4 * i + 3] = half(f.w);
        }
    }
}

// ---- prompt matmul without tensor ops -----------------------------------------------------------
// Y[m][n] = sum_k half(W[n][k]) Xh[m][k], Xh half [M][ldx] (rows of group n / rpg read columns
// [g K, (g + 1) K)), f32 accumulation, Y [M][ldy]. Tile 64 rows of W x 32 tokens, K step 32, 4
// simdgroups (each 32 rows x 16 tokens, 8 accumulators). Grid (N / 64, ceil(M / 32)) x 128.
struct D41MmP {
    uint K, N, M, ldx, rpg, ldy;
};

constant constexpr uint D41P_LDW = 72, D41P_LDX = 40; // padded rows of the W^T and X tiles (halfs)

template <bool Q5>
inline void d41_mmp(device const uchar *w, device const half *X, device float *Y, constant D41MmP &p, uint2 tg,
                    ushort sg, ushort tid, threadgroup half *Ws, threadgroup half *Xs, threadgroup float *Ys) {
    const uint n0 = tg.x * 64, m0 = tg.y * 32;
    const uint nst = p.K / 256;
    const ulong rowb = Q5 ? (ulong)nst * D41_Q5_BYTES : (ulong)nst * 8 * D41_Q8_BYTES;
    const uint xoff = (n0 / p.rpg) * p.K;
    const uint wr = tid / 2, wp = tid % 2;  // decodes row n0 + wr, inputs 16 wp .. +15 of the step
    const uint xm = tid / 4, xp = tid % 4;  // loads token m0 + xm, inputs 8 xp .. +7
    device const uchar *wrow = w + (ulong)(n0 + wr) * rowb;
    device const half *xrow = X + (ulong)min(m0 + xm, p.M - 1) * p.ldx + xoff + 8 * xp;
    const uint mb = 16 * (sg % 2), nb = 32 * (sg / 2);
    simdgroup_float8x8 C[2][4];
    for (uint j = 0; j < 2; j++)
        for (uint i = 0; i < 4; i++) C[j][i] = simdgroup_float8x8(0.0f);
    for (uint k0 = 0; k0 < p.K; k0 += 32) {
        half v[16];
        d41_dec16<Q5>(wrow, k0, wp, v);
        const half4 x0 = *(device const half4 *)(xrow + k0), x1 = *(device const half4 *)(xrow + k0 + 4);
        for (uint i = 0; i < 16; i++) Ws[(16 * wp + i) * D41P_LDW + wr] = v[i];
        *(threadgroup half4 *)(Xs + xm * D41P_LDX + 8 * xp) = x0;
        *(threadgroup half4 *)(Xs + xm * D41P_LDX + 8 * xp + 4) = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 A[2], B[4];
            for (uint j = 0; j < 2; j++) simdgroup_load(A[j], Xs + (mb + 8 * j) * D41P_LDX + 8 * kk, D41P_LDX);
            for (uint i = 0; i < 4; i++) simdgroup_load(B[i], Ws + (8 * kk) * D41P_LDW + nb + 8 * i, D41P_LDW);
            for (uint j = 0; j < 2; j++)
                for (uint i = 0; i < 4; i++) simdgroup_multiply_accumulate(C[j][i], A[j], B[i], C[j][i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m0 + 32 <= p.M) {
        for (uint j = 0; j < 2; j++)
            for (uint i = 0; i < 4; i++)
                simdgroup_store(C[j][i], Y + (ulong)(m0 + mb + 8 * j) * p.ldy + n0 + nb + 8 * i, p.ldy);
        return;
    }
    // ragged token tile: through threadgroup memory [32][64], masked stores
    for (uint j = 0; j < 2; j++)
        for (uint i = 0; i < 4; i++) simdgroup_store(C[j][i], Ys + (mb + 8 * j) * 64 + nb + 8 * i, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < 32 * 64; e += 128) {
        const uint m = e / 64, n = e % 64;
        if (m0 + m < p.M) Y[(ulong)(m0 + m) * p.ldy + n0 + n] = Ys[e];
    }
}

kernel void d41_mmp_q8(device const uchar *w [[buffer(0)]], device const half *X [[buffer(1)]],
                       device float *Y [[buffer(2)]], constant D41MmP &p [[buffer(3)]],
                       uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half Ws[32 * D41P_LDW], Xs[32 * D41P_LDX];
    threadgroup float Ys[32 * 64];
    d41_mmp<false>(w, X, Y, p, tg, sg, tid, Ws, Xs, Ys);
}
kernel void d41_mmp_q5(device const uchar *w [[buffer(0)]], device const half *X [[buffer(1)]],
                       device float *Y [[buffer(2)]], constant D41MmP &p [[buffer(3)]],
                       uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half Ws[32 * D41P_LDW], Xs[32 * D41P_LDX];
    threadgroup float Ys[32 * 64];
    d41_mmp<true>(w, X, Y, p, tg, sg, tid, Ws, Xs, Ys);
}
