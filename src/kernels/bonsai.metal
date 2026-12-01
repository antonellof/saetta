// Ternary Bonsai 2.5 27B kernels for any Apple GPU (after bonsai_common.metal; src/bonsai.h):
// the signed block Hadamard rotation and its inverse in the embedding gather, the decode matvec
// of 1 to 8 tokens, the dequantization to f16, and the prompt matmul without tensor ops.
// The prompt matmul's tiling is adapted from llama.cpp's kernel_mul_mm (ggml/src/ggml-metal/kernels/
// mul_mm.metal at 9197945, MIT, Copyright (c) 2023-2026 The ggml authors), through qmm_plain.metal.

// ---- rotation ------------------------------------------------------------------------------

// y = H(s * x) / 32 per 1024-block of each row, and gs = the sums of y over each group of 128
// (the decode matvec's input). x, y [T][BS_IN] f32, signs [BS_IN / 32] bit words, gs [T][BS_IN /
// 128]. grid (BS_IN / 1024, T) x 32.
kernel void bonsai_had(device const float *x [[buffer(0)]], device const uint *signs [[buffer(1)]],
                       device float *y [[buffer(2)]], device float *gs [[buffer(3)]],
                       uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    float v[32], g[8];
    const ulong row = ulong(tg.y) * BS_IN;
    bh_forward(x + row, signs, tg.x, lane, v);
    device float *yb = y + row + tg.x * BS_BLOCK;
#pragma clang loop unroll(full)
    for (int j = 0; j < 32; j++) yb[j * 32 + lane] = v[j];
    bh_gsum(v, g);
    if (lane < 8) {
        float r = g[0];
#pragma clang loop unroll(full)
        for (int k = 1; k < 8; k++) r = lane == k ? g[k] : r;
        gs[ulong(tg.y) * (BS_IN / BS_GROUP) + tg.x * 8 + lane] = r;
    }
}

// The same rotation written as half (the prompt matmul's input), no sums. grid (BS_IN / 1024, T) x 32.
kernel void bonsai_had_h(device const float *x [[buffer(0)]], device const uint *signs [[buffer(1)]],
                         device half *y [[buffer(2)]],
                         uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    float v[32];
    const ulong row = ulong(tg.y) * BS_IN;
    bh_forward(x + row, signs, tg.x, lane, v);
    device half *yb = y + row + tg.x * BS_BLOCK;
#pragma clang loop unroll(full)
    for (int j = 0; j < 32; j++) yb[j * 32 + lane] = half(v[j]);
}

// Embedding gather with the inverse rotation: out[t] = s * H(r) / 32 per block, r = row ids[t]
// of the 2-bit embedding dequantized (scale * (q - 1), exact in f32). w, sc: the codes and scales
// (byte pointers + shift[0], shift[1]). out [T][BS_IN] f32. grid (BS_IN / 1024, T) x 32.
kernel void bonsai_embed(device const uchar *w [[buffer(0)]], device const uchar *sc [[buffer(1)]],
                         device const uint *ids [[buffer(2)]], device const uint *signs [[buffer(3)]],
                         device float *out [[buffer(4)]], constant uint *shift [[buffer(5)]],
                         uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint WPR = BS_IN / 16, GPR = BS_IN / BS_GROUP, row = ids[tg.y], b = tg.x;
    uint sh;
    device const uint *q = bs_words(w + shift[0], sh);
    device const half *s = (device const half *)(sc + shift[1]) + ulong(row) * GPR + b * 8;
    const ulong wr = ulong(row) * WPR + b * 64 + (lane >> 4);
    const uint bit = 2 * (lane & 15);
    float v[32];
#pragma clang loop unroll(full)
    for (int j = 0; j < 32; j++) {
        const uint u = bs_word(q, sh, wr + 2 * j);
        v[j] = float(s[j / 4]) * (float(extract_bits(u, bit, 2)) - 1.0f);
    }
    bh_wht1024(v, lane);
    bh_sign(v, signs + b * 32, lane);
    device float *ob = out + ulong(tg.y) * BS_IN + b * BS_BLOCK;
#pragma clang loop unroll(full)
    for (int j = 0; j < 32; j++) ob[j * 32 + lane] = v[j];
}

// ---- decode matvec -------------------------------------------------------------------------
// y[t][r] = sum_g s_rg (sum_i q_rgi x_t,gi - sum_i x_t,gi) over the groups g of 128 columns: the
// rotated input x and its group sums xs (from bonsai_had) are shared by every row. Each lane takes
// one word (16 columns, inside one group) of R rows per step of 512 columns; the R words are
// decoded once to floats and used by the T tokens, whose 16 inputs are loaded once per step for
// the R rows. The lane holding a group's first word subtracts that group's input sum.

template <int T, int R>
inline void bs_mv_rows(device const uchar *w, device const half *sc, device const float *x, device const float *xs,
                       device float *y, uint N, uint row0, ushort lane) {
    const uint WPR = BS_IN / 16, GPR = BS_IN / BS_GROUP, STEPS = WPR / 32;
    uint sh;
    device const uint *q = bs_words(w, sh);
    uint rr[R];
#pragma clang loop unroll(full)
    for (int r = 0; r < R; r++) rr[r] = min(row0 + r, N - 1);
    float acc[R][T];
#pragma clang loop unroll(full)
    for (int r = 0; r < R; r++)
#pragma clang loop unroll(full)
        for (int t = 0; t < T; t++) acc[r][t] = 0.0f;
    const bool first = (lane & 7) == 0;
    for (uint st = 0; st < STEPS; st++) {
        const uint wi = st * 32 + lane, g = wi >> 3;
        float4 qv[R][4];
        float s[R];
#pragma clang loop unroll(full)
        for (int r = 0; r < R; r++) {
            const uint u = bs_word(q, sh, rr[r] * WPR + wi);
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; k++)
                qv[r][k] = float4(float(extract_bits(u, 8 * k, 2)), float(extract_bits(u, 8 * k + 2, 2)),
                                  float(extract_bits(u, 8 * k + 4, 2)), float(extract_bits(u, 8 * k + 6, 2)));
            s[r] = float(sc[rr[r] * GPR + g]);
        }
#pragma clang loop unroll(full)
        for (int t = 0; t < T; t++) {
            device const float4 *xp = (device const float4 *)(x + t * BS_IN + wi * 16);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float xm = first ? xs[t * GPR + g] : 0.0f;
#pragma clang loop unroll(full)
            for (int r = 0; r < R; r++) {
                const float d = (dot(qv[r][0], x0) + dot(qv[r][1], x1)) + (dot(qv[r][2], x2) + dot(qv[r][3], x3));
                acc[r][t] = fma(s[r], d - xm, acc[r][t]);
            }
        }
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < R; r++)
#pragma clang loop unroll(full)
        for (int t = 0; t < T; t++) {
            const float v = simd_sum(acc[r][t]);
            if (lane == uint((r * T + t) % 32) && row0 + r < N) y[t * N + row0 + r] = v;
        }
}

#define BS_MV_T(R)                                                                     \
    switch (BS_T) {                                                                    \
    case 1: bs_mv_rows<1, R>(w, s, x, xs, y, N, row0, lane); break;                    \
    case 2: bs_mv_rows<2, R>(w, s, x, xs, y, N, row0, lane); break;                    \
    case 3: bs_mv_rows<3, R>(w, s, x, xs, y, N, row0, lane); break;                    \
    case 4: bs_mv_rows<4, R>(w, s, x, xs, y, N, row0, lane); break;                    \
    case 5: bs_mv_rows<5, R>(w, s, x, xs, y, N, row0, lane); break;                    \
    case 6: bs_mv_rows<6, R>(w, s, x, xs, y, N, row0, lane); break;                    \
    case 7: bs_mv_rows<7, R>(w, s, x, xs, y, N, row0, lane); break;                    \
    case 8: bs_mv_rows<8, R>(w, s, x, xs, y, N, row0, lane); break;                    \
    }

// Up to three matrices reading the same input (q/k/v, GDN qkv/z, gate/up), BS_N0, BS_N1, BS_N2
// rows (0 = absent; bind any buffer there). w_k, s_k: codes and scales at byte offsets shift[2k],
// shift[2k + 1]; x [T][BS_IN] rotated, xs [T][BS_IN / 128] its group sums; y_k [T][BS_Nk].
// grid (sum_k ceil(BS_Nk / (BS_R * BS_NSG))) x (32 * BS_NSG).
kernel void bonsai_mv(device const uchar *w0 [[buffer(0)]], device const uchar *s0 [[buffer(1)]],
                      device const uchar *w1 [[buffer(2)]], device const uchar *s1 [[buffer(3)]],
                      device const uchar *w2 [[buffer(4)]], device const uchar *s2 [[buffer(5)]],
                      device const float *x [[buffer(6)]], device const float *xs [[buffer(7)]],
                      device float *y0 [[buffer(8)]], device float *y1 [[buffer(9)]], device float *y2 [[buffer(10)]],
                      constant uint *shift [[buffer(11)]],
                      uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    const uint RPT = BS_R * BS_NSG;
    const uint e0 = (BS_N0 + RPT - 1) / RPT, e1 = e0 + (BS_N1 + RPT - 1) / RPT;
    device const uchar *w;
    device const half *s;
    device float *y;
    uint N, t0;
    if (tg < e0) {
        w = w0 + shift[0], s = (device const half *)(s0 + shift[1]), y = y0, N = BS_N0, t0 = 0;
    } else if (tg < e1) {
        w = w1 + shift[2], s = (device const half *)(s1 + shift[3]), y = y1, N = BS_N1, t0 = e0;
    } else {
        w = w2 + shift[4], s = (device const half *)(s2 + shift[5]), y = y2, N = BS_N2, t0 = e1;
    }
    const uint row0 = (tg - t0) * RPT + sg * BS_R;
    if (row0 >= N) return;
    switch (BS_R) {
    case 1: BS_MV_T(1) break;
    case 2: BS_MV_T(2) break;
    case 4: BS_MV_T(4) break;
    case 8: BS_MV_T(8) break;
    }
}

// The same product for 3 to 8 tokens on simdgroup matrices (f32 operands, exact weights): the
// lane-wise kernel above reloads each token's inputs for every R rows, so at T = 8 it is bound by
// those loads. Here a threadgroup decodes a 64-row x 64-column weight tile once into threadgroup
// memory (f32), stages the T x 64 inputs (tokens T .. 7 zero), and each simdgroup multiplies its
// 16 rows on 8x8 tiles. Same buffers as bonsai_mv (xs unused); grid (sum_k ceil(BS_Nk / 64)) x 128.
kernel void bonsai_mvm(device const uchar *w0 [[buffer(0)]], device const uchar *s0 [[buffer(1)]],
                       device const uchar *w1 [[buffer(2)]], device const uchar *s1 [[buffer(3)]],
                       device const uchar *w2 [[buffer(4)]], device const uchar *s2 [[buffer(5)]],
                       device const float *x [[buffer(6)]], device const float *xs [[buffer(7)]],
                       device float *y0 [[buffer(8)]], device float *y1 [[buffer(9)]], device float *y2 [[buffer(10)]],
                       constant uint *shift [[buffer(11)]],
                       uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float Wt[2][64 * 32];
    threadgroup float Xt[2][8 * 32];
    threadgroup float Ot[4][8 * 16];
    const uint e0 = (BS_N0 + 63) / 64, e1 = e0 + (BS_N1 + 63) / 64;
    device const uchar *w;
    device const half *s;
    device float *y;
    uint N, t0;
    if (tg < e0) {
        w = w0 + shift[0], s = (device const half *)(s0 + shift[1]), y = y0, N = BS_N0, t0 = 0;
    } else if (tg < e1) {
        w = w1 + shift[2], s = (device const half *)(s1 + shift[3]), y = y1, N = BS_N1, t0 = e0;
    } else {
        w = w2 + shift[4], s = (device const half *)(s2 + shift[5]), y = y2, N = BS_N2, t0 = e1;
    }
    const uint WPR = BS_IN / 16, GPR = BS_IN / BS_GROUP, r0 = (tg - t0) * 64;
    uint sh;
    device const uint *q = bs_words(w, sh);
    // weight tile: row n = tid / 2 (clamped), 16 columns (one word) from 16 * (tid % 2)
    const uint n = tid / 2, part = tid % 2, row = min(r0 + n, N - 1);
    // input tile (threads 0 .. 63): token tid / 8, 4 columns from 4 * (tid % 8)
    const uint xt = tid / 8, xk = 4 * (tid % 8);
    const bool xl = tid < 64 && xt < BS_T;
    device const uint *qr = q + ulong(row) * WPR + part;
    device const half *sr = s + ulong(row) * GPR;
    device const float *xr = x + (xl ? xt : 0) * BS_IN + xk;
    simdgroup_float8x8 acc[2] = {simdgroup_float8x8(0.0f), simdgroup_float8x8(0.0f)};
    // the next step's device reads go to registers before the current step's products
    uint u;
    float sv;
    float4 xv;
    auto fetch = [&](uint k0) {
        u = sh == 0 ? qr[k0 / 16] : (qr[k0 / 16] >> (8 * sh)) | (qr[k0 / 16 + 1] << (32 - 8 * sh));
        sv = float(sr[k0 / BS_GROUP]);
        xv = xl ? *(device const float4 *)(xr + k0) : float4(0.0f);
    };
    auto store = [&](uint b) {
        threadgroup float4 *dst = (threadgroup float4 *)(Wt[b] + n * 32 + part * 16);
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; i++)
            dst[i] = (float4(float(extract_bits(u, 8 * i, 2)), float(extract_bits(u, 8 * i + 2, 2)),
                             float(extract_bits(u, 8 * i + 4, 2)), float(extract_bits(u, 8 * i + 6, 2))) - 1.0f) * sv;
        if (tid < 64) *(threadgroup float4 *)(Xt[b] + xt * 32 + xk) = xv;
    };
    fetch(0);
    store(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint b = 0;
    for (uint k0 = 0; k0 < BS_IN; k0 += 32, b ^= 1) {
        const bool next = k0 + 32 < BS_IN;
        if (next) fetch(k0 + 32);
#pragma clang loop unroll(full)
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 a, m;
            simdgroup_load(a, Xt[b] + kk, 32);
#pragma clang loop unroll(full)
            for (int rt = 0; rt < 2; rt++) {
                simdgroup_load(m, Wt[b] + (sg * 16 + rt * 8) * 32 + kk, 32, 0, true);
                simdgroup_multiply_accumulate(acc[rt], a, m, acc[rt]);
            }
        }
        if (next) store(b ^ 1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // acc[rt] = tokens x rows: through threadgroup memory, masked stores
    simdgroup_store(acc[0], Ot[sg], 16);
    simdgroup_store(acc[1], Ot[sg] + 8, 16);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 8 * 16; e += 32) {
        const uint t = e / 16, rr = r0 + sg * 16 + e % 16;
        if (t < BS_T && rr < N) y[t * N + rr] = Ot[sg][e];
    }
}

// ---- dequantization ------------------------------------------------------------------------

// wh [BS_N0][BS_IN] half = scale * (q - 1), exact. One thread per word (16 values):
// BS_N0 * BS_IN / 16 threads, any threadgroup size.
kernel void bonsai_dq_f16(device const uchar *w [[buffer(0)]], device const uchar *sc [[buffer(1)]],
                          device half4 *wh [[buffer(2)]], constant uint *shift [[buffer(3)]],
                          uint e [[thread_position_in_grid]]) {
    const uint WPR = BS_IN / 16, GPR = BS_IN / BS_GROUP;
    if (e >= BS_N0 * WPR) return;
    uint sh;
    device const uint *q = bs_words(w + shift[0], sh);
    const uint u = bs_word(q, sh, e);
    const uint n = e / WPR, wi = e % WPR;
    const half s = ((device const half *)(sc + shift[1]))[n * GPR + wi / 8];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++)
        wh[ulong(e) * 4 + k] = (half4(half(extract_bits(u, 8 * k, 2)), half(extract_bits(u, 8 * k + 2, 2)),
                                      half(extract_bits(u, 8 * k + 4, 2)), half(extract_bits(u, 8 * k + 6, 2))) - 1.0h) * s;
}

// ---- prompt matmul without tensor ops ------------------------------------------------------
// Y[t][r] = sum_k X[t][k] W[r][k], X [T][BS_IN] f32 (rotated), Y [T][BS_N0] f32. Tiling L of
// qmm_plain.metal (adapted from llama.cpp kernel_mul_mm, ggml/src/ggml-metal/kernels/mul_mm.metal
// at 9197945, MIT, Copyright (c) 2023-2026 The ggml authors): 64 rows x 32 tokens per threadgroup,
// 4 simdgroups, K step 32, double-buffered half tiles pre-blocked as 8x8 blocks, f32 accumulation.
// The ternary weights are exact in half (scale * {-1, 0, 1}); the activations are rounded to half.
// Ragged T and rows: loads clamp to the last valid row or token, stores are masked.
// grid (ceil(BS_N0 / 64), ceil(T / 32)) x 128.

constexpr constant int BS_SA = 64 * 32, BS_SB = 32 * 32;

kernel void bonsai_mmp(device const uchar *w [[buffer(0)]], device const uchar *sc [[buffer(1)]],
                       device const float *X [[buffer(2)]], device float *Y [[buffer(3)]],
                       constant uint &T [[buffer(4)]], constant uint *shift [[buffer(5)]],
                       uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half shmem[2 * (BS_SA + BS_SB)] __attribute__((aligned(16)));
    typedef simdgroup_matrix<half, 8, 8> S8;
    const uint in = BS_IN, out = BS_N0, WPR = BS_IN / 16, GPR = BS_IN / BS_GROUP;
    const uint r0 = tg.x * 64, t0 = tg.y * 32;
    const uint nr0 = min(64u, out - r0), nr1 = min(32u, T - t0);
    // weights: row lr0, 16 values (one word) from k = 16 * il; activations: token lr1, 8 values from 8 * part
    const ushort lr0 = ushort(min(uint(tid / 2), nr0 - 1)), il = tid % 2;
    const ushort lr1 = ushort(min(uint(tid / 4), nr1 - 1)), part = tid % 4;
    uint sh;
    device const uint *q = bs_words(w + shift[0], sh);
    const ulong wrow = ulong(r0 + lr0) * WPR + il;
    device const half *srow = (device const half *)(sc + shift[1]) + ulong(r0 + lr0) * GPR;
    device const float *xrow = X + ulong(t0 + lr1) * in + 8 * part;

    threadgroup half *sa0 = shmem;
    threadgroup half *sb0 = sa0 + BS_SA;
    threadgroup half *sa1 = sb0 + BS_SB;
    threadgroup half *sb1 = sa1 + BS_SA;

    struct Regs {
        uint u;
        half s;
        float4 x0, x1;
    };
    auto fetch = [&](uint k0, thread Regs &r) {
        r.u = bs_word(q, sh, wrow + k0 / 16);
        r.s = srow[k0 / BS_GROUP];
        r.x0 = float4(*(device const packed_float4 *)(xrow + k0));
        r.x1 = float4(*(device const packed_float4 *)(xrow + k0 + 4));
    };
    auto store = [&](thread const Regs &r, threadgroup half *sa, threadgroup half *sb) {
        // element (row, k) at 64 * (8 * (k / 8) + row / 8) + 8 * (k % 8) + row % 8
        const short sy = lr0 / 8, lx = lr0 % 8;
#pragma clang loop unroll(full)
        for (short i = 0; i < 16; i++) {
            const short sx = 2 * il + i / 8, ly = i % 8;
            sa[64 * (8 * sx + sy) + 8 * ly + lx] = (half(extract_bits(r.u, 2 * i, 2)) - 1.0h) * r.s;
        }
        // element (token, k) at 64 * (4 * (k / 8) + token / 8) + 8 * (token % 8) + k % 8
        threadgroup half *d = sb + 64 * (4 * part + lr1 / 8) + 8 * (lr1 % 8);
        *(threadgroup half4 *)d = half4(r.x0);
        *(threadgroup half4 *)(d + 4) = half4(r.x1);
    };

    simdgroup_float8x8 mc[8];
#pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) mc[i] = simdgroup_float8x8(0.0f);
    auto mma = [&](threadgroup const half *sa, threadgroup const half *sb) {
        threadgroup const half *lsma = sa + 4 * 64 * (sg % 2);
        threadgroup const half *lsmb = sb + 2 * 64 * (sg / 2);
#pragma clang loop unroll(full)
        for (short ik = 0; ik < 4; ik++) {
            S8 ma[4], mb[2];
#pragma clang loop unroll(full)
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
#pragma clang loop unroll(full)
            for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
#pragma clang loop unroll(full)
            for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    };

    Regs r;
    fetch(0, r);
    store(r, sa0, sb0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint step = 0;
    for (uint k0 = 0; k0 < in; k0 += 32, step++) {
        const bool next = k0 + 32 < in;
        if (next) fetch(k0 + 32, r);
        mma((step & 1) ? sa1 : sa0, (step & 1) ? sb1 : sb0);
        if (next) store(r, (step & 1) ? sa0 : sa1, (step & 1) ? sb0 : sb1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (nr0 == 64 && nr1 == 32) {
        device float *C = Y + ulong(t0 + 16 * (sg >> 1)) * out + r0 + 32 * (sg & 1);
#pragma clang loop unroll(full)
        for (short i = 0; i < 8; i++) simdgroup_store(mc[i], C + 8 * (i % 4) + ulong(8 * (i / 4)) * out, out, 0, false);
    } else {
        // ragged tile: through threadgroup memory [32 tokens][64 rows] (8 KB), masked stores
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *tmp = (threadgroup float *)shmem;
        threadgroup float *ts = tmp + 32 * (sg & 1) + 16 * (sg >> 1) * 64;
#pragma clang loop unroll(full)
        for (short i = 0; i < 8; i++) simdgroup_store(mc[i], ts + 8 * (i % 4) + 8 * 64 * (i / 4), 64, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < 32 * 64; e += 128) {
            const uint t = e / 64, rr = e % 64;
            if (t < nr1 && rr < nr0) Y[ulong(t0 + t) * out + r0 + rr] = tmp[e];
        }
    }
}
