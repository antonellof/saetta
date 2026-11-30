// DeepSeek-V4.1-Flash routed experts on the GGUF's IQ1_M, IQ2_XXS and IQ2_XS blocks read in place:
// the decode kernels (one token, and chunks of 2 to 32 tokens in f32), the expert-major routing
// shared with the prompt matmuls, the slot-order combine, and the prompt matmul on simdgroup
// matrices (GPUs without tensor ops, SAETTA_NO_ACCEL=1). Compiled after
// src/kernels/dsv41_iq_grids.metal and dsv41_iq_dec.metal. The tensor-op prompt matmul is in
// dsv41_moe_mpp.metal. Scalar reference: src/dsv41_ref_iq.c. Host side: src/dsv41_moe.c.
//
// Per token t and each of its 6 selected experts (pair p = t * 6 + k, expert ids[p], route
// weight rw[p]), as llama.cpp's DEEPSEEK41 graph computes them:
//   h[p] = silu(min(gate_e x[t], 10)) * clamp(up_e x[t], -10, 10)
//   y[t] = sum over k = 0..5, in slot order, of (down_e h[p]) * rw[p]
// The route weight multiplies the down output (ggml_mul after the down mul_mat_id), not h. The
// caller adds the shared expert.
//
// Weights: the three GGUF tensors of the layer, gate and up [192][2304][5120 / 256 blocks], down
// [192][5120][2304 / 256 blocks], each bound at its first byte. gate and up share a type; down's
// may differ, so each kernel exists per type.
//
// Kernels:
//   dsv41_gate_up_<type>_t1  grid (2304 / 8, 6), 64 threads    one token: h [6][2304] f32
//   dsv41_down_<type>_t1     grid (5120 / 16), 128 threads     one token: y [5120], slot order
//   d41_route                grid (192), 1024 threads          expert-major pair lists
//   d41_route_tiles          grid (1), 256 threads             compact tile table, indirect grids
//   dsv41_gate_up_mt_<type>  indirect (2304 / 8, tiles), 64    chunks of 2-32 tokens, h f32
//   dsv41_down_mt_<type>     indirect (5120 / 16, tiles), 128  yd [6 T][5120] f32 per pair
//   d41_moe_combine          grid (5120 / 256, T), 64          y[t] = sum_k yd[6 t + k] rw, in order
//   d41_moe_to_half          grid (5120 / 1024, T), 256        x to half for the prompt matmuls
//   dsv41_pf_gate_up_<type>  indirect (2304 / 32, tiles), 128  prompt chunks, simdgroup matrices
//   dsv41_pf_down_<type>     indirect (5120 / 64, tiles), 128
//   dsv41_dequant_<type>     grid (blocks / 8), 64 threads     ggml's weights (tests)
//
// Expert-major lists (d41_route): lists [192][T] holds, for each expert e, the pairs t * 6 + k with
// ids[t][k] == e in increasing order, cnt[e] of them. d41_route_tiles cuts each list into tiles of
// at most tr pairs, tiles[i] = (expert, first, end, 0) with first and end indexes into lists
// (e * T + ..), only for non-empty experts, and writes the tile count into the x, y, z dispatch
// grids that follow (gate_up columns, tiles, 1), (down columns, tiles, 1). With tr >= T every
// expert has at most one tile, which the decode chunk kernels require.
//
// Adapted from llama.cpp's Metal matvecs (ggml/src/ggml-metal/kernels/mul_mv.metal,
// kernel_mul_mv_iq1_m_f32, kernel_mul_mv_iq2_xxs_f32, kernel_mul_mv_iq2_xs_f32: 4 rows per
// simdgroup, lanes over 32-weight sub-blocks, IQ2 grids in threadgroup memory) and its simdgroup
// matmul (mul_mm.metal kernel_mul_mm_id: weights decoded to half in threadgroup memory, 8x8
// simdgroup products into f32), MIT, copyright the ggml authors, commit 9197945; and from ds4's
// fused MoE decode kernels (metal/moe.metal, kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32 and
// kernel_mul_mv_id_iq2_xxs_sum6_f32: gate and up in one pass with the clamped SwiGLU in the
// epilogue, the six down projections in one dispatch), MIT, copyright the ds4.c authors, the ggml
// authors and DeepSeek, commit b3f5018.

// sc.x * (w[0..15] . x[0..15]) + sc.y * (w[16..31] . x[16..31])
template <typename P> inline float d41_dot32(thread const float4 *w, float2 sc, P x) {
    const float a = dot(w[0], x[0]) + dot(w[1], x[1]) + dot(w[2], x[2]) + dot(w[3], x[3]);
    const float b = dot(w[4], x[4]) + dot(w[5], x[5]) + dot(w[6], x[6]) + dot(w[7], x[7]);
    return sc.x * a + sc.y * b;
}

// ---- one token ----------------------------------------------------------------------------------

// Gate and up of 8 rows (4 per simdgroup) of pair tg.y's expert. Grid (D41_INTER / 8, 6), 64
// threads. x [D41_DIM], ids [6], h [6][D41_INTER].
template <typename Dec>
kernel void dsv41_gate_up_t1(device const uchar *Wg [[buffer(0)]], device const uchar *Wu [[buffer(1)]],
                             device const float *x [[buffer(2)]], device const uint *ids [[buffer(3)]],
                             device float *h [[buffer(4)]], constant uint &T [[buffer(5)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NSG = 2, NR = 4;
    constexpr uint RB = (D41_DIM / 256) * Dec::BB; // bytes per row
    threadgroup ulong grid[Dec::NTG > 0 ? Dec::NTG : 1];
    Dec::load(grid, tid, NSG * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint pr = tg.y;
    const uint r0 = (tg.x * NSG + sg) * NR;
    const ulong ebytes = ulong(D41_INTER) * RB;
    device const uchar *gb = Wg + ulong(ids[pr]) * ebytes + ulong(r0) * RB;
    device const uchar *ub = Wu + ulong(ids[pr]) * ebytes + ulong(r0) * RB;
    float ag[NR], au[NR];
#pragma clang loop unroll(full)
    for (uint r = 0; r < NR; r++) ag[r] = au[r] = 0.0f;
    for (uint ib = lane; ib < D41_DIM / 32; ib += 32) {
        const uint bo = (ib / 8) * Dec::BB, sub = ib % 8;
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
            ag[r] += d41_dot32(wg, sgc, (thread const float4 *)xl);
            au[r] += d41_dot32(wu, suc, (thread const float4 *)xl);
        }
    }
#pragma clang loop unroll(full)
    for (uint r = 0; r < NR; r++) {
        const float g = simd_sum(ag[r]), u = simd_sum(au[r]);
        if (lane == r) h[ulong(pr) * D41_INTER + r0 + r] = d41_swiglu(g, u);
    }
}

// y[r] = sum over k, in slot order, of (down_e[r] . h[k]) * rw[k], 16 rows per threadgroup: 4
// simdgroups of 4 rows, 8 lanes per row (lane l: row l / 8, sub-block l % 8 of each of the row's
// 9 blocks). Grid (D41_DIM / 16), 128 threads. h [6][D41_INTER], rw [6], y [D41_DIM].
template <typename Dec>
kernel void dsv41_down_t1(device const uchar *Wd [[buffer(0)]], device const float *h [[buffer(1)]],
                          device const uint *ids [[buffer(2)]], device const float *rw [[buffer(3)]],
                          device float *y [[buffer(4)]], constant uint &T [[buffer(5)]],
                          uint tgx [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NSG = 4, NB = D41_INTER / 256, RB = NB * Dec::BB;
    threadgroup ulong grid[Dec::NTG > 0 ? Dec::NTG : 1];
    threadgroup float dv[NSG][4][D41_TOPK];
    Dec::load(grid, tid, NSG * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rl = lane / 8, sl = lane % 8;
    const uint row = (tgx * NSG + sg) * 4 + rl;
    const ulong ebytes = ulong(D41_DIM) * RB;
    for (uint pr = 0; pr < D41_TOPK; pr++) {
        device const uchar *rp = Wd + ulong(ids[pr]) * ebytes + ulong(row) * RB;
        float acc = 0.0f;
        for (uint i = 0; i < NB; i++) {
            float4 w[8];
            float2 sc;
            Dec::sub(rp + i * Dec::BB, sl, grid, w, sc);
            acc += d41_dot32(w, sc, (device const float4 *)(h + ulong(pr) * D41_INTER + (i * 8 + sl) * 32));
        }
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (sl == 0) dv[sg][rl][pr] = acc;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (sl == 0) {
#pragma clang fp contract(off)
        float s = 0.0f;
        for (uint k = 0; k < D41_TOPK; k++) {
            const float t = dv[sg][rl][k] * rw[k];
            s = s + t;
        }
        y[row] = s;
    }
}

// ---- expert-major routing -----------------------------------------------------------------------

// Pairs of expert e (threadgroup e) in increasing order into lists[e * T ..], their count into
// cnt[e]. Each thread reads one token's 6 ids per pass (expert ids distinct within a token). Grid
// (D41_NEXP), 1024 threads.
kernel void d41_route(device const uint *ids [[buffer(0)]], device uint *lists [[buffer(1)]], device uint *cnt [[buffer(2)]],
                      constant uint &T [[buffer(3)]], uint e [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint part[32];
    uint base = 0;
    for (uint t0 = 0; t0 < T; t0 += nt) {
        const uint t = t0 + tid;
        uint k = D41_TOPK;
        if (t < T) {
#pragma clang loop unroll(full)
            for (uint j = 0; j < D41_TOPK; j++)
                if (ids[t * D41_TOPK + j] == e) k = j;
        }
        const uint f = k < D41_TOPK ? 1u : 0u;
        const uint pre = simd_prefix_exclusive_sum(f), tot = simd_sum(f);
        if (lane == 0) part[sg] = tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint off = 0, all = 0;
        for (uint s = 0; s < nsg; s++) {
            const uint v = part[s];
            off += s < sg ? v : 0u;
            all += v;
        }
        if (f) lists[e * T + base + off + pre] = t * D41_TOPK + k;
        base += all;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) cnt[e] = base;
}

// The tile table of d41_route's lists (tiles of at most p.y pairs, see the header) and the
// indirect grids args[0..2] = (p.z, tiles, 1), args[3..5] = (p.w, tiles, 1). p = (T, tr, gate_up
// columns, down columns). Grid (1), 256 threads.
kernel void d41_route_tiles(device const uint *cnt [[buffer(0)]], device uint4 *tiles [[buffer(1)]],
                            device uint *args [[buffer(2)]], constant uint4 &p [[buffer(3)]],
                            uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint part[8];
    const uint T = p.x, tr = p.y;
    const uint c = tid < D41_NEXP ? cnt[tid] : 0u;
    const uint n = (c + tr - 1) / tr;
    const uint pre = simd_prefix_exclusive_sum(n), tot = simd_sum(n);
    if (lane == 0) part[sg] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off = 0, all = 0;
    for (uint s = 0; s < 8; s++) {
        const uint v = part[s];
        off += s < sg ? v : 0u;
        all += v;
    }
    for (uint j = 0; j < n; j++)
        tiles[off + pre + j] = uint4(tid, tid * T + j * tr, tid * T + min(c, (j + 1) * tr), 0u);
    if (tid == 0) {
        args[0] = p.z, args[1] = all, args[2] = 1;
        args[3] = p.w, args[4] = all, args[5] = 1;
    }
}

// y[t][j] = sum over k = 0..5, in slot order, of yd[6 t + k][j] * rw[6 t + k], each product and
// each sum rounded to f32 from 0. Grid (D41_DIM / 256, T), 64 threads (4 values each).
kernel void d41_moe_combine(device const float4 *yd [[buffer(0)]], device const float *rw [[buffer(1)]],
                            device float4 *y [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    const uint t = tg.y, j = tg.x * 64 + tid;
    float4 s = 0.0f;
    for (uint k = 0; k < D41_TOPK; k++) {
        const float4 v = yd[ulong(t * D41_TOPK + k) * (D41_DIM / 4) + j] * rw[t * D41_TOPK + k];
        s = s + v;
    }
    y[ulong(t) * (D41_DIM / 4) + j] = s;
}

// xh[t] = half(x[t]), rows of D41_DIM. Grid (D41_DIM / 1024, T), 256 threads.
kernel void d41_moe_to_half(device const float4 *x [[buffer(0)]], device half4 *xh [[buffer(1)]],
                            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const ulong i = ulong(tg.y) * (D41_DIM / 4) + tg.x * 256 + tid;
    xh[i] = half4(x[i]);
}

// ---- chunks of 2 to 32 tokens -------------------------------------------------------------------

// One expert's 8 rows of gate and up (4 per simdgroup) for every pair of its tile (one tile per
// expert: at most 32 pairs), in batches of D41_MB pairs: each weight sub-block is decoded once per
// batch, so once for the up to D41_MB tokens that chose the expert. h [6 T][D41_INTER] f32.
// Indirect grid (D41_INTER / 8, tiles), 64 threads.
constant constexpr uint D41_MB = 4;

template <typename Dec>
kernel void dsv41_gate_up_mt(device const uchar *Wg [[buffer(0)]], device const uchar *Wu [[buffer(1)]],
                             device const float *x [[buffer(2)]], device const uint *lists [[buffer(3)]],
                             device const uint4 *tiles [[buffer(4)]], device float *h [[buffer(5)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NSG = 2, NR = 4;
    constexpr uint RB = (D41_DIM / 256) * Dec::BB;
    threadgroup ulong grid[Dec::NTG > 0 ? Dec::NTG : 1];
    Dec::load(grid, tid, NSG * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint4 tl = tiles[tg.y];
    const uint r0 = (tg.x * NSG + sg) * NR;
    const ulong ebytes = ulong(D41_INTER) * RB;
    device const uchar *gb = Wg + ulong(tl.x) * ebytes + ulong(r0) * RB;
    device const uchar *ub = Wu + ulong(tl.x) * ebytes + ulong(r0) * RB;
    for (uint b0 = tl.y; b0 < tl.z; b0 += D41_MB) {
        const uint nb = min(D41_MB, tl.z - b0);
        uint pr[D41_MB];
        device const float *xr[D41_MB];
#pragma clang loop unroll(full)
        for (uint m = 0; m < D41_MB; m++) {
            pr[m] = lists[b0 + min(m, nb - 1)];
            xr[m] = x + ulong(pr[m] / D41_TOPK) * D41_DIM;
        }
        float ag[D41_MB][NR], au[D41_MB][NR];
#pragma clang loop unroll(full)
        for (uint m = 0; m < D41_MB; m++)
#pragma clang loop unroll(full)
            for (uint r = 0; r < NR; r++) ag[m][r] = au[m][r] = 0.0f;
        for (uint ib = lane; ib < D41_DIM / 32; ib += 32) {
            const uint bo = (ib / 8) * Dec::BB, sub = ib % 8;
            // x is read per row (from the cache): holding the first pair's x in registers across
            // the rows made this kernel 2.7x slower (measured 2026-11-30, register pressure)
#pragma clang loop unroll(full)
            for (uint r = 0; r < NR; r++) {
                float4 wg[8], wu[8];
                float2 sgc, suc;
                Dec::sub(gb + r * RB + bo, sub, grid, wg, sgc);
                Dec::sub(ub + r * RB + bo, sub, grid, wu, suc);
#pragma clang loop unroll(full)
                for (uint m = 0; m < D41_MB; m++) {
                    if (m < nb) {
                        float4 xl[8];
                        device const float4 *xp = (device const float4 *)(xr[m] + ib * 32);
#pragma clang loop unroll(full)
                        for (uint j = 0; j < 8; j++) xl[j] = xp[j];
                        ag[m][r] += d41_dot32(wg, sgc, (thread const float4 *)xl);
                        au[m][r] += d41_dot32(wu, suc, (thread const float4 *)xl);
                    }
                }
            }
        }
#pragma clang loop unroll(full)
        for (uint m = 0; m < D41_MB; m++) {
#pragma clang loop unroll(full)
            for (uint r = 0; r < NR; r++) {
                const float g = simd_sum(ag[m][r]), u = simd_sum(au[m][r]);
                if (m < nb && lane == r) h[ulong(pr[m]) * D41_INTER + r0 + r] = d41_swiglu(g, u);
            }
        }
    }
}

// yd[p][r] = down_e[r] . h[p] for every pair p of the tile's expert, 16 rows per threadgroup (as
// dsv41_down_t1), in batches of D41_MB pairs (each sub-block decoded once per batch). Indirect
// grid (D41_DIM / 16, tiles), 128 threads.
template <typename Dec>
kernel void dsv41_down_mt(device const uchar *Wd [[buffer(0)]], device const float *h [[buffer(1)]],
                          device const uint *lists [[buffer(2)]], device const uint4 *tiles [[buffer(3)]],
                          device float *yd [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NSG = 4, NB = D41_INTER / 256, RB = NB * Dec::BB;
    threadgroup ulong grid[Dec::NTG > 0 ? Dec::NTG : 1];
    Dec::load(grid, tid, NSG * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint4 tl = tiles[tg.y];
    const uint rl = lane / 8, sl = lane % 8;
    const uint row = (tg.x * NSG + sg) * 4 + rl;
    device const uchar *rp = Wd + ulong(tl.x) * (ulong(D41_DIM) * RB) + ulong(row) * RB;
    for (uint b0 = tl.y; b0 < tl.z; b0 += D41_MB) {
        const uint nb = min(D41_MB, tl.z - b0);
        uint pr[D41_MB];
#pragma clang loop unroll(full)
        for (uint m = 0; m < D41_MB; m++) pr[m] = lists[b0 + min(m, nb - 1)];
        float acc[D41_MB];
#pragma clang loop unroll(full)
        for (uint m = 0; m < D41_MB; m++) acc[m] = 0.0f;
        for (uint i = 0; i < NB; i++) {
            float4 w[8];
            float2 sc;
            Dec::sub(rp + i * Dec::BB, sl, grid, w, sc);
#pragma clang loop unroll(full)
            for (uint m = 0; m < D41_MB; m++)
                if (m < nb) acc[m] += d41_dot32(w, sc, (device const float4 *)(h + ulong(pr[m]) * D41_INTER + (i * 8 + sl) * 32));
        }
#pragma clang loop unroll(full)
        for (uint m = 0; m < D41_MB; m++) {
            float v = acc[m];
            v += simd_shuffle_xor(v, 4);
            v += simd_shuffle_xor(v, 2);
            v += simd_shuffle_xor(v, 1);
            if (m < nb && sl == 0) yd[ulong(pr[m]) * D41_DIM + row] = v;
        }
    }
}

// ---- prompt chunks on simdgroup matrices --------------------------------------------------------
// Y[p] = W_e h(p) over the pairs p of one tile (at most 32, tr = 32), weights decoded exactly and
// rounded once to half in threadgroup memory, half inputs, f32 accumulation. Tile 64 weight rows
// x 32 pairs, K step 64 (each thread decodes one 32-weight sub-block of one row), 4 simdgroups of
// 32 rows x 16 pairs. GU: rows 0-31 of the weight tile are gate rows n0 .. n0 + 31, rows 32-63
// the up rows of the same outputs, and H[p][n0 ..] = half(swiglu(g, u)) (grid (D41_INTER / 32,
// tiles)); else Yd[p][n0 .. n0 + 63] f32 (grid (D41_DIM / 64, tiles)). X rows: the pair's token
// (xh [T][D41_DIM], GU) or the pair (h [6 T][D41_INTER], down).
constant constexpr uint D41P_LDW = 72, D41P_LDX = 72; // padded rows of the W^T and X tiles (halfs)

template <typename Dec, bool GU>
inline void d41_pf(device const uchar *w0, device const uchar *w1, device const half *X, device const uint *lists,
                   uint4 tl, uint n0, ushort sg, ushort tid, threadgroup half *Ws, threadgroup half *Xs,
                   threadgroup float *Ys, threadgroup const ulong *grid, device half *H, device float *Yd) {
    constexpr uint K = GU ? D41_DIM : D41_INTER, RB = (K / 256) * Dec::BB;
    const uint m0 = tl.y, nm = tl.z - tl.y;
    // loader: weight-tile row wr (sub-block wc of the K step), activation row xm (16 values at 16 xq)
    const uint wr = tid / 2, wc = tid % 2;
    device const uchar *wrow = GU ? (wr < 32 ? w0 + ulong(n0 + wr) * RB : w1 + ulong(n0 + wr - 32) * RB)
                                  : w0 + ulong(n0 + wr) * RB;
    const uint xm = tid / 4, xq = tid % 4;
    const uint pr = lists[m0 + min(xm, nm - 1)];
    device const half *xrow = X + ulong(GU ? pr / D41_TOPK : pr) * K + 16 * xq;
    const uint mb = 16 * (sg % 2), nb = 32 * (sg / 2);
    simdgroup_float8x8 C[2][4];
    for (uint j = 0; j < 2; j++)
        for (uint i = 0; i < 4; i++) C[j][i] = simdgroup_float8x8(0.0f);
    for (uint k0 = 0; k0 < K; k0 += 64) {
        float4 w[8];
        float2 sc;
        Dec::sub(wrow + (k0 / 256) * Dec::BB, (k0 % 256) / 32 + wc, grid, w, sc);
        const half4 x0 = *(device const half4 *)(xrow + k0), x1 = *(device const half4 *)(xrow + k0 + 4);
        const half4 x2 = *(device const half4 *)(xrow + k0 + 8), x3 = *(device const half4 *)(xrow + k0 + 12);
        {
#pragma clang fp contract(off)
            for (uint j = 0; j < 8; j++) {
                const half4 v = half4((j < 4 ? sc.x : sc.y) * w[j]);
                for (uint i = 0; i < 4; i++) Ws[(32 * wc + 4 * j + i) * D41P_LDW + wr] = v[i];
            }
        }
        threadgroup half4 *xd = (threadgroup half4 *)(Xs + xm * D41P_LDX + 16 * xq);
        xd[0] = x0, xd[1] = x1, xd[2] = x2, xd[3] = x3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 8; kk++) {
            simdgroup_half8x8 A[2], B[4];
            for (uint j = 0; j < 2; j++) simdgroup_load(A[j], Xs + (mb + 8 * j) * D41P_LDX + 8 * kk, D41P_LDX);
            for (uint i = 0; i < 4; i++) simdgroup_load(B[i], Ws + (8 * kk) * D41P_LDW + nb + 8 * i, D41P_LDW);
            for (uint j = 0; j < 2; j++)
                for (uint i = 0; i < 4; i++) simdgroup_multiply_accumulate(C[j][i], A[j], B[i], C[j][i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < 2; j++)
        for (uint i = 0; i < 4; i++) simdgroup_store(C[j][i], Ys + (mb + 8 * j) * 64 + nb + 8 * i, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (GU) {
        for (uint e = tid; e < 32 * 32; e += 128) {
            const uint m = e / 32, n = e % 32;
            if (m < nm) H[ulong(lists[m0 + m]) * D41_INTER + n0 + n] = half(d41_swiglu(Ys[m * 64 + n], Ys[m * 64 + 32 + n]));
        }
    } else {
        for (uint e = tid; e < 32 * 64; e += 128) {
            const uint m = e / 64, n = e % 64;
            if (m < nm) Yd[ulong(lists[m0 + m]) * D41_DIM + n0 + n] = Ys[e];
        }
    }
}

template <typename Dec>
kernel void dsv41_pf_gate_up(device const uchar *Wg [[buffer(0)]], device const uchar *Wu [[buffer(1)]],
                             device const half *xh [[buffer(2)]], device const uint *lists [[buffer(3)]],
                             device const uint4 *tiles [[buffer(4)]], device half *H [[buffer(5)]],
                             uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half Ws[64 * D41P_LDW], Xs[32 * D41P_LDX];
    threadgroup float Ys[32 * 64];
    threadgroup ulong grid[Dec::NTG > 0 ? Dec::NTG : 1];
    Dec::load(grid, tid, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint4 tl = tiles[tg.y];
    const ulong eb = ulong(D41_INTER) * (D41_DIM / 256) * Dec::BB;
    d41_pf<Dec, true>(Wg + tl.x * eb, Wu + tl.x * eb, xh, lists, tl, tg.x * 32, sg, tid, Ws, Xs, Ys, grid, H, nullptr);
}

template <typename Dec>
kernel void dsv41_pf_down(device const uchar *Wd [[buffer(0)]], device const half *H [[buffer(1)]],
                          device const uint *lists [[buffer(2)]], device const uint4 *tiles [[buffer(3)]],
                          device float *Yd [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                          ushort sg [[simdgroup_index_in_threadgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half Ws[64 * D41P_LDW], Xs[32 * D41P_LDX];
    threadgroup float Ys[32 * 64];
    threadgroup ulong grid[Dec::NTG > 0 ? Dec::NTG : 1];
    Dec::load(grid, tid, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint4 tl = tiles[tg.y];
    const ulong eb = ulong(D41_DIM) * (D41_INTER / 256) * Dec::BB;
    d41_pf<Dec, false>(Wd + tl.x * eb, Wd + tl.x * eb, H, lists, tl, tg.x * 64, sg, tid, Ws, Xs, Ys, grid, nullptr, Yd);
}

// ---- tests ---------------------------------------------------------------------------------------

// ggml's dequantized weights of n blocks: thread i writes sub-block i % 8 of block i / 8.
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

typedef decltype(dsv41_gate_up_t1<DecIq1m>) d41_gate_up_t1_t;
typedef decltype(dsv41_down_t1<DecIq1m>) d41_down_t1_t;
typedef decltype(dsv41_gate_up_mt<DecIq1m>) d41_gate_up_mt_t;
typedef decltype(dsv41_down_mt<DecIq1m>) d41_down_mt_t;
typedef decltype(dsv41_pf_gate_up<DecIq1m>) d41_pf_gate_up_t;
typedef decltype(dsv41_pf_down<DecIq1m>) d41_pf_down_t;
typedef decltype(dsv41_dequant<DecIq1m>) d41_dequant_t;

#define D41_KERNELS(name, Dec)                                                                             \
    template [[host_name("dsv41_gate_up_" name "_t1")]] kernel d41_gate_up_t1_t dsv41_gate_up_t1<Dec>;     \
    template [[host_name("dsv41_down_" name "_t1")]] kernel d41_down_t1_t dsv41_down_t1<Dec>;              \
    template [[host_name("dsv41_gate_up_mt_" name)]] kernel d41_gate_up_mt_t dsv41_gate_up_mt<Dec>;        \
    template [[host_name("dsv41_down_mt_" name)]] kernel d41_down_mt_t dsv41_down_mt<Dec>;                 \
    template [[host_name("dsv41_pf_gate_up_" name)]] kernel d41_pf_gate_up_t dsv41_pf_gate_up<Dec>;        \
    template [[host_name("dsv41_pf_down_" name)]] kernel d41_pf_down_t dsv41_pf_down<Dec>;                 \
    template [[host_name("dsv41_dequant_" name)]] kernel d41_dequant_t dsv41_dequant<Dec>;

D41_KERNELS("iq1_m", DecIq1m)
D41_KERNELS("iq2_xxs", DecIq2xxs)
D41_KERNELS("iq2_xs", DecIq2xs)
