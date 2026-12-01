// DeepSeek-V4.1-Flash attention side: window KV, KV compressor with its index key, indexer
// scores, top-k and candidate selection, sparse attention over [window | selected compressed
// rows] with the per-head sink. f32 throughout (rows, caches, scores). One query position per
// row: decode is T = 1, a prefill chunk is T rows from pos0, each evaluated as the decode step
// at its position would be. The scalar reference and the exact formulas are in
// src/dsv41_ref_attn.h; the host side (dispatch order, buffers) in src/dsv41_attn.h.
//
// Semantics of llama.cpp's DEEPSEEK41 graph at 9197945 (MIT, Copyright (c) 2023-2026 The ggml
// authors): src/models/deepseek41.cpp build_attention41 (compressor, indexer, candidate stage),
// src/llama-kv-cache-dsv4.cpp (visible rows, row positions), ggml rope_yarn (NORM pairs,
// YaRN). The attention kernels follow saetta's DeepSeek-V4 ones (dsv4_attn.metal) without the
// BF16 and FP8 rounding.
//
// Kernels (P = Dsv41AttnP; cs = cos/sin table [pos - rope_pos0][32] float2 from the host):
//   dsv41_kv          kv rows [T][512] = rope(rms(x) w): grid T x 128 threads.
//   dsv41_rope_q      rope in place on the last 64 dims of q [T][64][512]: grid (8, T) x 256.
//   dsv41_rope_iq     the same on iq [T][32][128]: grid (4, T) x 256.
//   dsv41_cmp_r1/_r2  compressed rows completing in the chunk: grid n_emit x 256 threads.
//   dsv41_cmp_state   ratio-2 state (the chunk's last kv and gate rows): grid 2 x 256.
//   dsv41_idx_score   indexer scores [T][ls] of the visible rows: grid (ceil(nv_max/32), T) x 128.
//   dsv41_blockmax    candidate block maxima [T][ls], newest block pinned: grid (ceil(nb/256), T) x 256.
//   dsv41_topk        top-512 rows [T][cap] ascending, count [T]: grid T x 1024.
//   dsv41_cand        top-2048 blocks as a bit mask [T][nmask]: grid T x 1024.
//   dsv41_attn_scores q.k / sqrt(512) per head and key, [T][64][640]: grid (10, 4, T) x 128.
//   dsv41_attn_pv     softmax with the sink, values, conjugate rope: o [T][64][512]: grid (8, 4, T) x 128.
//   dsv41_attn_scores64, dsv41_attn_pv64  the same for all 64 heads per threadgroup (prefill chunks;
//                     the same bits): grids (10, 1, T) and (8, 1, T) x 512.
//   dsv41_kv_store    the chunk's last min(T, 128) kv rows into the ring: grid min(T, 128) x 128.
#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

constant constexpr uint A_NH = 64;              // query heads, one KV head
constant constexpr uint A_HD = 512;             // head dim
constant constexpr uint A_RD = 64;              // rope dims (the last 64)
constant constexpr uint A_NOPE = A_HD - A_RD;   // 448
constant constexpr uint A_NPAIR = 32;           // rope pairs
constant constexpr uint A_WIN = 128;            // window ring
constant constexpr uint A_IXH = 32;             // indexer heads
constant constexpr uint A_IXD = 128;            // indexer head dim
constant constexpr uint A_ROW = A_HD + A_IXD;   // compressed row [latent | index key]
constant constexpr uint A_TOPK = 512;
constant constexpr uint A_CBS = 8;              // candidate block
constant constexpr uint A_CTOPK = 2048;         // candidate blocks kept
constant constexpr uint A_BLK = 64;             // attention key block
constant constexpr uint A_HG = 16;              // heads per attention threadgroup
constant constexpr uint A_SLICE = 64;           // head dims per pv threadgroup
constant constexpr uint IX_TILE = 32;           // keys per indexer threadgroup
constant constexpr float A_EPS = 1e-20f;
constant constexpr float A_SCALE = 0.04419417382415922f; // f32(1 / sqrt(512))
constant constexpr float A_IWSCALE = 0.015625f;          // 1 / sqrt(128 * 32), exact

struct Dsv41AttnP {
    uint pos0;      // position of row 0
    uint T;         // rows
    uint rope_pos0; // position of row 0 of the cs table
    uint ratio;     // the layer's compression ratio: 0 (window only), 1 or 2
    uint ls;        // row stride of the scores scratch (floats)
    uint nmask;     // words per candidate mask row; dsv41_idx_score: 0 = no mask
    uint cap;       // row stride of the index lists (entries)
    uint pad;
};

inline float2 rope2(float a, float b, float2 cs, bool inverse) {
    const float c = cs.x, s = inverse ? -cs.y : cs.y;
    return float2(a * c - b * s, a * s + b * c);
}
inline float bf_val(ushort u) { return as_type<float>(uint(u) << 16); }
inline float4 bf_val4(ushort4 u) { return float4(bf_val(u.x), bf_val(u.y), bf_val(u.z), bf_val(u.w)); }

// Sum over a threadgroup of NT threads; every thread gets it.
template <uint NT>
inline float tg_sum(float v, threadgroup float *sh, uint tid) {
    v = simd_sum(v);
    if (tid % 32 == 0) sh[tid / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0.0f;
    for (uint i = 0; i < NT / 32; i++) r += sh[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// Compressed rows visible to the query at position qp: rows j < (qp + 1) / ratio.
inline uint visible(uint qp, uint ratio) { return ratio ? (qp + 1) / ratio : 0u; }

// ------------------------------------------------------------------------ window KV -----

kernel void dsv41_kv(device const float4 *x [[buffer(0)]], device const float4 *w [[buffer(1)]],
                     device const float2 *cs [[buffer(2)]], device float4 *out [[buffer(3)]],
                     constant Dsv41AttnP &p [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[4];
    const float4 v = x[(size_t)t * (A_HD / 4) + tid];
    float s = ((v.x * v.x + v.y * v.y) + v.z * v.z) + v.w * v.w;
    s = tg_sum<128>(s, sh, tid);
    const float r = precise::rsqrt(s * (1.0f / float(A_HD)) + A_EPS);
    float4 y = (v * r) * w[tid];
    if (tid >= A_NOPE / 4) {
        device const float2 *c = cs + (size_t)(p.pos0 + t - p.rope_pos0) * A_NPAIR;
        const uint i = (tid - A_NOPE / 4) * 2;
        y = float4(rope2(y.x, y.y, c[i], false), rope2(y.z, y.w, c[i + 1], false));
    }
    out[(size_t)t * (A_HD / 4) + tid] = y;
}

// RoPE in place on the last 64 dims of each of the H heads (width D) of row t. 256 threads:
// 8 heads of 32 pairs.
template <uint H, uint D>
kernel void dsv41_rope_heads(device float2 *x [[buffer(0)]], device const float2 *cs [[buffer(1)]],
                             constant Dsv41AttnP &p [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    const uint h = g.x * 8 + tid / 32, i = tid % 32, t = g.y;
    device float2 *r = x + ((size_t)t * H + h) * (D / 2) + (D - A_RD) / 2 + i;
    const float2 v = *r;
    *r = rope2(v.x, v.y, cs[(size_t)(p.pos0 + t - p.rope_pos0) * A_NPAIR + i], false);
}
template [[host_name("dsv41_rope_q")]] kernel void dsv41_rope_heads<A_NH, A_HD>(
    device float2 *, device const float2 *, constant Dsv41AttnP &, uint2, uint);
template [[host_name("dsv41_rope_iq")]] kernel void dsv41_rope_heads<A_IXH, A_IXD>(
    device float2 *, device const float2 *, constant Dsv41AttnP &, uint2, uint);

kernel void dsv41_kv_store(device const float4 *kv [[buffer(0)]], device float4 *ring [[buffer(1)]],
                           constant Dsv41AttnP &p [[buffer(2)]], uint g [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    const uint t = p.T - min(p.T, A_WIN) + g;
    ring[(size_t)((p.pos0 + t) % A_WIN) * (A_HD / 4) + tid] = kv[(size_t)t * (A_HD / 4) + tid];
}

// ------------------------------------------------------------------------ compressor ----

// Row j = pos0 / R + g of the cache, from positions j R .. j R + R - 1 (a position before pos0
// is the state's row, written by dsv41_cmp_state of the previous dispatch). Buffers: skv, ssc
// [T][512] the compressor kv and gate outputs (ssc unused at R = 1), st [2][512] the state (kv,
// gate), normw [512], ak [128][512] BF16 bits (indexer.attn_k), knorm [128], cs, cache [rows][640].
template <uint R>
kernel void dsv41_cmp(device const float *skv [[buffer(0)]], device const float *ssc [[buffer(1)]],
                      device const float *st [[buffer(2)]], device const float *normw [[buffer(3)]],
                      device const ushort4 *ak [[buffer(4)]], device const float *knorm [[buffer(5)]],
                      device const float2 *cs [[buffer(6)]], device float2 *cache [[buffer(7)]],
                      constant Dsv41AttnP &p [[buffer(8)]], uint g [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float lat[A_HD];
    threadgroup float ikv[A_IXD];
    threadgroup float sh[8];
    const uint j = p.pos0 / R + g, q0 = j * R;
    float v[2];
    for (uint k = 0; k < 2; k++) {
        const uint c = tid + k * 256;
        if (R == 1) {
            v[k] = skv[(size_t)(q0 - p.pos0) * A_HD + c];
        } else {
            float kv0, sc0;
            if (q0 >= p.pos0) {
                kv0 = skv[(size_t)(q0 - p.pos0) * A_HD + c];
                sc0 = ssc[(size_t)(q0 - p.pos0) * A_HD + c];
            } else {
                kv0 = st[c];
                sc0 = st[A_HD + c];
            }
            const float kv1 = skv[(size_t)(q0 + 1 - p.pos0) * A_HD + c];
            const float sc1 = ssc[(size_t)(q0 + 1 - p.pos0) * A_HD + c];
            const float m = max(sc0, sc1);
            const float e0 = precise::exp(sc0 - m), e1 = precise::exp(sc1 - m), z = e0 + e1;
            v[k] = precise::divide(e0, z) * kv0 + precise::divide(e1, z) * kv1;
        }
    }
    const float s = tg_sum<256>(v[0] * v[0] + v[1] * v[1], sh, tid);
    const float r = precise::rsqrt(s * (1.0f / float(A_HD)) + A_EPS);
    for (uint k = 0; k < 2; k++) lat[tid + k * 256] = (v[k] * r) * normw[tid + k * 256];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // index key before its norm: 8 simdgroups x 16 rows of ak, lanes across the 512 inputs
    threadgroup const float4 *l4 = (threadgroup const float4 *)lat;
    for (uint o = 0; o < A_IXD / 8; o++) {
        const uint row = sg * (A_IXD / 8) + o;
        device const ushort4 *wr = ak + (size_t)row * (A_HD / 4);
        float acc = 0.0f;
        for (uint i = lane; i < A_HD / 4; i += 32) {
            const float4 wv = bf_val4(wr[i]), lv = l4[i];
            acc += ((wv.x * lv.x + wv.y * lv.y) + wv.z * lv.z) + wv.w * lv.w;
        }
        acc = simd_sum(acc);
        if (lane == 0) ikv[row] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ik = tid < A_IXD ? ikv[tid] : 0.0f;
    const float s2 = tg_sum<256>(ik * ik, sh, tid);
    const float r2 = precise::rsqrt(s2 * (1.0f / float(A_IXD)) + A_EPS);
    if (tid < A_IXD) ikv[tid] = (ik * r2) * knorm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // write: thread tid = latent pair tid, and index-key pair tid for tid < 64; rope at q0
    device const float2 *c = cs + (size_t)(q0 - p.rope_pos0) * A_NPAIR;
    device float2 *row = cache + (size_t)j * (A_ROW / 2);
    float2 lv = float2(lat[2 * tid], lat[2 * tid + 1]);
    if (tid >= A_NOPE / 2) lv = rope2(lv.x, lv.y, c[tid - A_NOPE / 2], false);
    row[tid] = lv;
    if (tid < A_IXD / 2) {
        float2 kv = float2(ikv[2 * tid], ikv[2 * tid + 1]);
        if (tid >= (A_IXD - A_RD) / 2) kv = rope2(kv.x, kv.y, c[tid - (A_IXD - A_RD) / 2], false);
        row[A_HD / 2 + tid] = kv;
    }
}
template [[host_name("dsv41_cmp_r1")]] kernel void dsv41_cmp<1>(
    device const float *, device const float *, device const float *, device const float *, device const ushort4 *,
    device const float *, device const float2 *, device float2 *, constant Dsv41AttnP &, uint, uint, uint, uint);
template [[host_name("dsv41_cmp_r2")]] kernel void dsv41_cmp<2>(
    device const float *, device const float *, device const float *, device const float *, device const ushort4 *,
    device const float *, device const float2 *, device float2 *, constant Dsv41AttnP &, uint, uint, uint, uint);

// The state after the chunk: its last kv and gate rows (ratio 2). Encode after dsv41_cmp_r2.
kernel void dsv41_cmp_state(device const float *skv [[buffer(0)]], device const float *ssc [[buffer(1)]],
                            device float *st [[buffer(2)]], constant Dsv41AttnP &p [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    st[i] = skv[(size_t)(p.T - 1) * A_HD + i];
    st[A_HD + i] = ssc[(size_t)(p.T - 1) * A_HD + i];
}

// ------------------------------------------------------------------------ indexer -------

// Scores of 32 visible rows for query row t: S[h][s] = iq_h . ik_s on 8x8 f32 matrices, then
// score = sum_h relu(S[h][s]) (iwx_h / 64) in head order. iq [T][32][128] roped (dsv41_rope_iq),
// iwx [T][32] the proj output, ik = the cache's index keys (row stride 640, offset 512). With
// P.nmask, rows outside the query's candidate blocks (mask [T][nmask], bit b of block b) score
// -inf, and a tile of 4 masked blocks is not computed.
kernel void dsv41_idx_score(device const float *cache [[buffer(0)]], device const float *iq [[buffer(1)]],
                            device const float *iwx [[buffer(2)]], device const uint *mask [[buffer(3)]],
                            device float *scores [[buffer(4)]], constant Dsv41AttnP &p [[buffer(5)]],
                            uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float ks[IX_TILE * A_IXD];
    threadgroup float S[A_IXH * IX_TILE];
    const uint row = g.y, s0 = g.x * IX_TILE;
    const uint nv = visible(p.pos0 + row, p.ratio);
    if (s0 >= nv) return;
    device float *dst = scores + (size_t)row * p.ls + s0;
    uint bits = 0xfu;
    if (p.nmask) {
        const uint b0 = s0 / A_CBS; // a multiple of 4: the tile's 4 blocks share a word
        bits = (mask[(size_t)row * p.nmask + b0 / 32] >> (b0 % 32)) & 0xfu;
        if (bits == 0) {
            if (t < IX_TILE && s0 + t < nv) dst[t] = -INFINITY;
            return;
        }
    }
    threadgroup float4 *k4 = (threadgroup float4 *)ks;
    for (uint i = t; i < IX_TILE * A_IXD / 4; i += 128) {
        const uint s = s0 + i / (A_IXD / 4);
        k4[i] = s < nv ? *((device const float4 *)(cache + (size_t)s * A_ROW + A_HD) + i % (A_IXD / 4)) : float4(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float *qr = iq + (size_t)row * A_IXH * A_IXD;
    simdgroup_float8x8 acc[A_IXH / 8];
    for (uint hb = 0; hb < A_IXH / 8; hb++) acc[hb] = simdgroup_float8x8(0.0f);
    for (uint kk = 0; kk < A_IXD / 8; kk++) {
        simdgroup_float8x8 B;
        simdgroup_load(B, ks + sg * 8 * A_IXD + kk * 8, A_IXD, ulong2(0, 0), true);
        for (uint hb = 0; hb < A_IXH / 8; hb++) {
            simdgroup_float8x8 A;
            simdgroup_load(A, qr + hb * 8 * A_IXD + kk * 8, A_IXD);
            simdgroup_multiply_accumulate(acc[hb], A, B, acc[hb]);
        }
    }
    for (uint hb = 0; hb < A_IXH / 8; hb++) simdgroup_store(acc[hb], S + hb * 8 * IX_TILE + sg * 8, IX_TILE);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < IX_TILE && s0 + t < nv) {
        device const float *w = iwx + (size_t)row * A_IXH;
        float sum = 0.0f;
        for (uint h = 0; h < A_IXH; h++) sum += max(S[h * IX_TILE + t], 0.0f) * (w[h] * A_IWSCALE);
        dst[t] = ((bits >> (t / A_CBS)) & 1u) ? sum : -INFINITY;
    }
}

// Candidate block maxima of query row t: bm[b] = max of its scores in block b (rows < nv),
// +inf for the block holding row nv - 1. Same row stride as the scores.
kernel void dsv41_blockmax(device const float *scores [[buffer(0)]], device float *bm [[buffer(1)]],
                           constant Dsv41AttnP &p [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    const uint row = g.y, b = g.x * 256 + tid;
    const uint nv = visible(p.pos0 + row, p.ratio), nb = (nv + A_CBS - 1) / A_CBS;
    if (b >= nb) return;
    device const float *s = scores + (size_t)row * p.ls + b * A_CBS;
    float m = -INFINITY;
    for (uint k = 0; k < A_CBS; k++)
        if (b * A_CBS + k < nv) m = max(m, s[k]);
    bm[(size_t)row * p.ls + b] = b == (nv - 1) / A_CBS ? INFINITY : m;
}

// Order key of an f32: larger value, larger key; -0 as +0. -inf (a masked row) has the key
// KEY_NINF and is never selected.
inline uint fkey(float v) {
    uint u = as_type<uint>(v);
    if (u == 0x80000000u) u = 0;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
constant constexpr uint KEY_NINF = 0x007fffffu;

// Top min(K, valid) of the n values of row t (ties to the lower index): a radix select over
// the 32-bit keys, 8 bits per pass, finds the threshold key kt, then one ordered pass takes
// every key above kt and the first ties at kt in index order. MASK: n = the query's candidate
// blocks, out = bit mask [T][nmask]; otherwise n = its visible rows, out = indices [T][cap]
// ascending and cnt[t] their count. 1024 threads.
template <uint K, bool MASK>
kernel void dsv41_select(device const float *vals [[buffer(0)]], device uint *out [[buffer(1)]],
                         device uint *cnt [[buffer(2)]], constant Dsv41AttnP &p [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint sh[48];
    const uint nv = visible(p.pos0 + row, p.ratio);
    const uint n = MASK ? (nv + A_CBS - 1) / A_CBS : nv;
    device const float *v = vals + (size_t)row * p.ls;
    uint prefix = 0, pmask = 0, above = 0, m = 0;
    bool all = false;
    for (uint pass = 0; pass < 4; pass++) {
        const uint shift = 24 - 8 * pass;
        if (t < 256) atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = t; i < n; i += 1024) {
            const uint key = fkey(v[i]);
            if (key > KEY_NINF && (key & pmask) == prefix)
                atomic_fetch_add_explicit(&hist[(key >> shift) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            uint mm = m, all_ = 0;
            if (pass == 0) {
                uint tot = 0;
                for (uint b = 0; b < 256; b++) tot += atomic_load_explicit(&hist[b], memory_order_relaxed);
                mm = min(K, tot);
                all_ = tot <= K;
            }
            uint b = 255, cum = 0;
            if (!all_) {
                const uint need = mm - above;
                for (;; b--) {
                    const uint h = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (cum + h >= need || b == 0) break;
                    cum += h;
                }
            }
            sh[0] = mm;
            sh[1] = all_;
            sh[2] = above + cum;
            sh[3] = b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m = sh[0];
        all = all || sh[1] != 0;
        if (all) break;
        above = sh[2];
        prefix |= sh[3] << shift;
        pmask |= 0xffu << shift;
        threadgroup_barrier(mem_flags::mem_threadgroup); // sh is rewritten by the next pass
    }
    const uint need = m - above; // ties at kt = prefix to take
    uint base_sel = 0, base_tie = 0;
    for (uint i0 = 0; i0 < n; i0 += 1024) {
        if (!MASK && base_sel >= m) break;
        const uint i = i0 + t;
        const uint key = i < n ? fkey(v[i]) : 0u;
        const bool valid = i < n && key > KEY_NINF;
        const bool tie = !all && valid && key == prefix;
        // ranks in index order of the ties and of the selected: (tie << 16) | sel, packed
        const uint tie_pre = simd_prefix_exclusive_sum(tie ? 1u : 0u);
        const uint tie_tot = simd_sum(tie ? 1u : 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) sh[sg] = tie_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tie_off = 0, tie_all = 0;
        for (uint s = 0; s < 32; s++) {
            tie_off += s < sg ? sh[s] : 0u;
            tie_all += sh[s];
        }
        const bool sel = valid && (all || key > prefix || (tie && base_tie + tie_off + tie_pre < need));
        if (MASK) {
            const uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(sel)));
            const uint wi = i0 / 32 + sg;
            if (lane == 0 && wi < p.nmask) out[(size_t)row * p.nmask + wi] = word;
            base_tie += tie_all;
            continue;
        }
        const uint sel_pre = simd_prefix_exclusive_sum(sel ? 1u : 0u);
        const uint sel_tot = simd_sum(sel ? 1u : 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) sh[sg] = sel_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sel_off = 0, sel_all = 0;
        for (uint s = 0; s < 32; s++) {
            sel_off += s < sg ? sh[s] : 0u;
            sel_all += sh[s];
        }
        if (sel) out[(size_t)row * p.cap + base_sel + sel_off + sel_pre] = i;
        base_sel += sel_all;
        base_tie += tie_all;
    }
    if (MASK) {
        for (uint wi = (n + 1023) / 1024 * 32 + t; wi < p.nmask; wi += 1024) out[(size_t)row * p.nmask + wi] = 0u;
    } else if (t == 0) {
        cnt[row] = m;
    }
}
template [[host_name("dsv41_topk")]] kernel void dsv41_select<A_TOPK, false>(
    device const float *, device uint *, device uint *, constant Dsv41AttnP &, uint, uint, uint, uint);
template [[host_name("dsv41_cand")]] kernel void dsv41_select<A_CTOPK, true>(
    device const float *, device uint *, device uint *, constant Dsv41AttnP &, uint, uint, uint, uint);

// ------------------------------------------------------------------------ attention -----

// Where list entry j of the row at position qp lives: kind in bits 30-31 (0 ring slot, 1 chunk
// row, 2 compressed row), row in the low 30 bits; A_NONE for an empty entry. Entries 0..127 are
// the window positions max(qp, 127) - 127 + j (none beyond qp); then the n selected rows.
constant constexpr uint A_NONE = 0xffffffffu;
inline uint key_code(uint j, uint qp, uint pos0, uint n, device const uint *idx_row) {
    if (j < A_WIN) {
        const uint w = max(qp, A_WIN - 1) - (A_WIN - 1) + j;
        if (w > qp) return A_NONE;
        return w >= pos0 ? ((1u << 30) | (w - pos0)) : (w % A_WIN);
    }
    const uint c = j - A_WIN;
    return c < n ? ((2u << 30) | idx_row[c]) : A_NONE;
}
inline device const float *key_row(uint code, device const float *ring, device const float *chunk,
                                   device const float *comp) {
    const uint kind = code >> 30, r = code & 0x3fffffffu;
    return kind == 0 ? ring + (size_t)r * A_HD : kind == 1 ? chunk + (size_t)r * A_HD : comp + (size_t)r * A_ROW;
}
// Selected rows of row t: none at a window-only layer.
inline uint n_sel(constant Dsv41AttnP &p, device const uint *cnt, uint t) { return p.ratio ? cnt[t] : 0u; }

// Stages dims [d0, d0 + 64) of the 64 keys of a block into dst [64][64] (zeros for empty
// entries). 128 threads: 2 per key, 32 dims each.
inline void stage_keys(threadgroup float *dst, threadgroup const uint *kc, uint d0, device const float *ring,
                       device const float *chunk, device const float *comp, uint tid) {
    const uint k = tid / 2, h = (tid % 2) * 32;
    threadgroup float4 *o4 = (threadgroup float4 *)(dst + k * 64 + h);
    const uint code = kc[k];
    if (code == A_NONE) {
        for (uint i = 0; i < 8; i++) o4[i] = float4(0.0f);
        return;
    }
    device const float4 *src = (device const float4 *)(key_row(code, ring, chunk, comp) + d0 + h);
    for (uint i = 0; i < 8; i++) o4[i] = src[i];
}

// Scores. Threadgroup (b, hg, t): s = (q_h . k_j) / sqrt(512) for heads 16 hg .. 16 hg + 15 and
// entries 64 b .. 64 b + 63 of row t's list, -inf for empty entries, into scores[(t * 64 + h) *
// 640 + j]. q [T][64][512] roped. Blocks past the row's list are skipped.
kernel void dsv41_attn_scores(device const float *q [[buffer(0)]], device const float *ring [[buffer(1)]],
                              device const float *chunk [[buffer(2)]], device const float *comp [[buffer(3)]],
                              device const uint *idx [[buffer(4)]], device const uint *cnt [[buffer(5)]],
                              device float *scores [[buffer(6)]], constant Dsv41AttnP &p [[buffer(7)]],
                              uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float ks[A_BLK * 64];
    threadgroup float st[A_HG * 64];
    threadgroup uint kc[A_BLK];
    const uint b = g.x, hg = g.y, t = g.z;
    const uint n = n_sel(p, cnt, t);
    if (b * A_BLK >= A_WIN + n) return;
    const uint qp = p.pos0 + t;
    if (tid < A_BLK) kc[tid] = key_code(b * A_BLK + tid, qp, p.pos0, n, idx + (size_t)t * p.cap);
    device const float *qg = q + ((size_t)t * A_NH + hg * A_HG) * A_HD;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    for (uint d0 = 0; d0 < A_HD; d0 += 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stage_keys(ks, kc, d0, ring, chunk, comp, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint dd = 0; dd < 64; dd += 8) {
            simdgroup_float8x8 a[2], bm[2];
            for (uint i = 0; i < 2; i++) simdgroup_load(a[i], qg + i * 8 * A_HD + d0 + dd, A_HD);
            for (uint j = 0; j < 2; j++) simdgroup_load(bm[j], ks + (sg * 16 + j * 8) * 64 + dd, 64, 0, true);
            for (uint i = 0; i < 2; i++)
                for (uint j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]);
        }
    }
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++) simdgroup_store(acc[i][j], st + i * 8 * 64 + sg * 16 + j * 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hh = tid / 8, c = (tid % 8) * 8;
    device float *dst = scores + ((size_t)t * A_NH + hg * A_HG + hh) * (A_WIN + A_TOPK) + b * A_BLK + c;
    for (uint k = 0; k < 8; k++) dst[k] = kc[c + k] == A_NONE ? -INFINITY : st[hh * 64 + c + k] * A_SCALE;
}

// Softmax and values. Threadgroup (sl, hg, t): heads 16 hg .. 16 hg + 15 of row t, dims
// 64 sl .. 64 sl + 63. m = max(sink, scores), p_j = exp(s_j - m), o = sum p_j v_j / (sum p_j +
// exp(sink - m)); the last slice (the rope dims) gets the conjugate rope at the row's position.
kernel void dsv41_attn_pv(device const float *scores [[buffer(0)]], device const float *ring [[buffer(1)]],
                          device const float *chunk [[buffer(2)]], device const float *comp [[buffer(3)]],
                          device const uint *idx [[buffer(4)]], device const uint *cnt [[buffer(5)]],
                          device const float *sink [[buffer(6)]], device const float2 *cs [[buffer(7)]],
                          device float *o [[buffer(8)]], constant Dsv41AttnP &p [[buffer(9)]],
                          uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float ps[A_HG * A_BLK]; // p [16 heads][64 keys]
    threadgroup float vs[A_BLK * 64];   // v [64 keys][64 dims]; at the end acc [16][64]
    threadgroup uint kc[A_BLK];
    const uint sl = g.x, hg = g.y, t = g.z;
    const uint n = n_sel(p, cnt, t), L = A_WIN + n, nb = (L + A_BLK - 1) / A_BLK;
    const uint qp = p.pos0 + t;
    const uint hh = tid / 8, c = (tid % 8) * 8; // this thread's head and 8 entries of a block
    const uint h = hg * A_HG + hh;
    device const float4 *srow = (device const float4 *)(scores + ((size_t)t * A_NH + h) * (A_WIN + A_TOPK) + c);
    float m = sink[h];
    for (uint b = 0; b < nb; b++) {
        const float4 s0 = srow[b * (A_BLK / 4)], s1 = srow[b * (A_BLK / 4) + 1];
        m = max(m, max(max(max(s0.x, s0.y), max(s0.z, s0.w)), max(max(s1.x, s1.y), max(s1.z, s1.w))));
    }
    m = max(m, simd_shuffle_xor(m, 1));
    m = max(m, simd_shuffle_xor(m, 2));
    m = max(m, simd_shuffle_xor(m, 4));
    float den = 0.0f;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    for (uint b = 0; b < nb; b++) {
        if (tid < A_BLK) kc[tid] = key_code(b * A_BLK + tid, qp, p.pos0, n, idx + (size_t)t * p.cap);
        const float4 s0 = srow[b * (A_BLK / 4)], s1 = srow[b * (A_BLK / 4) + 1];
        const float4 p0 = float4(precise::exp(s0.x - m), precise::exp(s0.y - m), precise::exp(s0.z - m),
                                 precise::exp(s0.w - m));
        const float4 p1 = float4(precise::exp(s1.x - m), precise::exp(s1.y - m), precise::exp(s1.z - m),
                                 precise::exp(s1.w - m));
        den += ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
        threadgroup float4 *pd = (threadgroup float4 *)(ps + hh * A_BLK + c);
        pd[0] = p0;
        pd[1] = p1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stage_keys(vs, kc, sl * A_SLICE, ring, chunk, comp, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < A_BLK; kk += 8) {
            simdgroup_float8x8 a[2], bm[2];
            for (uint i = 0; i < 2; i++) simdgroup_load(a[i], ps + i * 8 * A_BLK + kk, A_BLK);
            for (uint j = 0; j < 2; j++) simdgroup_load(bm[j], vs + kk * 64 + sg * 16 + j * 8, 64);
            for (uint i = 0; i < 2; i++)
                for (uint j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    den += simd_shuffle_xor(den, 1);
    den += simd_shuffle_xor(den, 2);
    den += simd_shuffle_xor(den, 4);
    den += precise::exp(sink[h] - m);
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++) simdgroup_store(acc[i][j], vs + i * 8 * 64 + sg * 16 + j * 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v[8];
    for (uint k = 0; k < 8; k++) v[k] = precise::divide(vs[hh * 64 + c + k], den);
    if (sl == A_NOPE / A_SLICE) { // dims 448..511: pairs c / 2 .. c / 2 + 3
        device const float2 *cr = cs + (size_t)(qp - p.rope_pos0) * A_NPAIR + c / 2;
        for (uint k = 0; k < 8; k += 2) {
            const float2 z = rope2(v[k], v[k + 1], cr[k / 2], true);
            v[k] = z.x;
            v[k + 1] = z.y;
        }
    }
    device float4 *dst = (device float4 *)(o + ((size_t)t * A_NH + h) * A_HD + sl * A_SLICE + c);
    dst[0] = float4(v[0], v[1], v[2], v[3]);
    dst[1] = float4(v[4], v[5], v[6], v[7]);
}

// ---------------------------------------------------------- attention, all heads per group -----
//
// The prefill chunk's forms of dsv41_attn_scores and dsv41_attn_pv: one threadgroup of 512 threads
// (16 simdgroups) for all 64 heads, so each key block is staged once per row instead of once per
// group of 16 heads. Every score, max, denominator and output is computed by the same operations in
// the same order as in the 16-head kernels (each 8x8 tile's multiply-accumulate sequence over the
// dims or keys, each thread's 8 entries of a block, the 8-lane reductions), so the results are the
// same bits. The key codes are computed by the threads that stage a key (no table: the 32 KB of
// threadgroup memory hold the staged block and the per-head tiles).

// Stages dims [d0, d0 + 64) of the 64 keys of block b into dst [64][64] (zeros for empty entries).
// 512 threads: 8 per key, 8 dims each.
inline void stage_keys64(threadgroup float *dst, uint b, uint d0, uint qp, uint pos0, uint n, device const uint *idx_row,
                         device const float *ring, device const float *chunk, device const float *comp, uint tid) {
    const uint k = tid / 8, h = (tid % 8) * 8;
    threadgroup float4 *o4 = (threadgroup float4 *)(dst + k * 64 + h);
    const uint code = key_code(b * A_BLK + k, qp, pos0, n, idx_row);
    if (code == A_NONE) {
        o4[0] = float4(0.0f);
        o4[1] = float4(0.0f);
        return;
    }
    device const float4 *src = (device const float4 *)(key_row(code, ring, chunk, comp) + d0 + h);
    o4[0] = src[0];
    o4[1] = src[1];
}

// Scores of row t (threadgroup (b, 0, t)) for entries 64 b .. 64 b + 63 of its list and all heads:
// simdgroup sg holds heads 16 (sg / 4) .. + 15 and keys 16 (sg % 4) .. + 15 of the block (the
// 16-head kernel's simdgroup sg % 4 of head group sg / 4). The tiles go to scores, then each
// thread scales (or sets -inf) 8 of them.
kernel void dsv41_attn_scores64(device const float *q [[buffer(0)]], device const float *ring [[buffer(1)]],
                                device const float *chunk [[buffer(2)]], device const float *comp [[buffer(3)]],
                                device const uint *idx [[buffer(4)]], device const uint *cnt [[buffer(5)]],
                                device float *scores [[buffer(6)]], constant Dsv41AttnP &p [[buffer(7)]],
                                uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float ks[A_BLK * 64];
    const uint b = g.x, t = g.z;
    const uint n = n_sel(p, cnt, t);
    if (b * A_BLK >= A_WIN + n) return;
    const uint qp = p.pos0 + t;
    device const uint *idx_row = idx + (size_t)t * p.cap;
    const uint hg = sg / 4, kq = sg % 4;
    device const float *qg = q + ((size_t)t * A_NH + hg * A_HG) * A_HD;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    for (uint d0 = 0; d0 < A_HD; d0 += 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stage_keys64(ks, b, d0, qp, p.pos0, n, idx_row, ring, chunk, comp, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint dd = 0; dd < 64; dd += 8) {
            simdgroup_float8x8 a[2], bm[2];
            for (uint i = 0; i < 2; i++) simdgroup_load(a[i], qg + i * 8 * A_HD + d0 + dd, A_HD);
            for (uint j = 0; j < 2; j++) simdgroup_load(bm[j], ks + (kq * 16 + j * 8) * 64 + dd, 64, 0, true);
            for (uint i = 0; i < 2; i++)
                for (uint j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]);
        }
    }
    device float *srow = scores + (size_t)t * A_NH * (A_WIN + A_TOPK) + b * A_BLK;
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++)
            simdgroup_store(acc[i][j], srow + (size_t)(hg * A_HG + i * 8) * (A_WIN + A_TOPK) + kq * 16 + j * 8, A_WIN + A_TOPK);
    threadgroup_barrier(mem_flags::mem_device);
    const uint hh = tid / 8, c = (tid % 8) * 8;
    device float *dst = srow + (size_t)hh * (A_WIN + A_TOPK) + c;
    for (uint k = 0; k < 8; k++) {
        const bool none = key_code(b * A_BLK + c + k, qp, p.pos0, n, idx_row) == A_NONE;
        dst[k] = none ? -INFINITY : dst[k] * A_SCALE;
    }
}

// Softmax and values of row t (threadgroup (sl, 0, t)), dims 64 sl .. 64 sl + 63, all heads:
// thread (hh, c) as the 16-head kernel's thread of head hh; simdgroup sg holds heads
// 16 (sg / 4) .. + 15 and dims 16 (sg % 4) .. + 15 of the slice.
kernel void dsv41_attn_pv64(device const float *scores [[buffer(0)]], device const float *ring [[buffer(1)]],
                            device const float *chunk [[buffer(2)]], device const float *comp [[buffer(3)]],
                            device const uint *idx [[buffer(4)]], device const uint *cnt [[buffer(5)]],
                            device const float *sink [[buffer(6)]], device const float2 *cs [[buffer(7)]],
                            device float *o [[buffer(8)]], constant Dsv41AttnP &p [[buffer(9)]],
                            uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float ps[A_NH * A_BLK]; // p [64 heads][64 keys]
    threadgroup float vs[A_BLK * 64];   // v [64 keys][64 dims]; at the end acc [64][64]
    const uint sl = g.x, t = g.z;
    const uint n = n_sel(p, cnt, t), L = A_WIN + n, nb = (L + A_BLK - 1) / A_BLK;
    const uint qp = p.pos0 + t;
    device const uint *idx_row = idx + (size_t)t * p.cap;
    const uint hh = tid / 8, c = (tid % 8) * 8; // this thread's head and 8 entries of a block
    const uint hg = sg / 4, kq = sg % 4;
    device const float4 *srow = (device const float4 *)(scores + ((size_t)t * A_NH + hh) * (A_WIN + A_TOPK) + c);
    float m = sink[hh];
    for (uint b = 0; b < nb; b++) {
        const float4 s0 = srow[b * (A_BLK / 4)], s1 = srow[b * (A_BLK / 4) + 1];
        m = max(m, max(max(max(s0.x, s0.y), max(s0.z, s0.w)), max(max(s1.x, s1.y), max(s1.z, s1.w))));
    }
    m = max(m, simd_shuffle_xor(m, 1));
    m = max(m, simd_shuffle_xor(m, 2));
    m = max(m, simd_shuffle_xor(m, 4));
    float den = 0.0f;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    for (uint b = 0; b < nb; b++) {
        const float4 s0 = srow[b * (A_BLK / 4)], s1 = srow[b * (A_BLK / 4) + 1];
        const float4 p0 = float4(precise::exp(s0.x - m), precise::exp(s0.y - m), precise::exp(s0.z - m),
                                 precise::exp(s0.w - m));
        const float4 p1 = float4(precise::exp(s1.x - m), precise::exp(s1.y - m), precise::exp(s1.z - m),
                                 precise::exp(s1.w - m));
        den += ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
        threadgroup float4 *pd = (threadgroup float4 *)(ps + hh * A_BLK + c);
        pd[0] = p0;
        pd[1] = p1;
        stage_keys64(vs, b, sl * A_SLICE, qp, p.pos0, n, idx_row, ring, chunk, comp, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < A_BLK; kk += 8) {
            simdgroup_float8x8 a[2], bm[2];
            for (uint i = 0; i < 2; i++) simdgroup_load(a[i], ps + (hg * A_HG + i * 8) * A_BLK + kk, A_BLK);
            for (uint j = 0; j < 2; j++) simdgroup_load(bm[j], vs + kk * 64 + kq * 16 + j * 8, 64);
            for (uint i = 0; i < 2; i++)
                for (uint j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    den += simd_shuffle_xor(den, 1);
    den += simd_shuffle_xor(den, 2);
    den += simd_shuffle_xor(den, 4);
    den += precise::exp(sink[hh] - m);
    // acc [64 heads][64 dims] into ps (no longer read)
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++) simdgroup_store(acc[i][j], ps + (hg * A_HG + i * 8) * 64 + kq * 16 + j * 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v[8];
    for (uint k = 0; k < 8; k++) v[k] = precise::divide(ps[hh * 64 + c + k], den);
    if (sl == A_NOPE / A_SLICE) { // dims 448..511: pairs c / 2 .. c / 2 + 3
        device const float2 *cr = cs + (size_t)(qp - p.rope_pos0) * A_NPAIR + c / 2;
        for (uint k = 0; k < 8; k += 2) {
            const float2 z = rope2(v[k], v[k + 1], cr[k / 2], true);
            v[k] = z.x;
            v[k + 1] = z.y;
        }
    }
    device float4 *dst = (device float4 *)(o + ((size_t)t * A_NH + hh) * A_HD + sl * A_SLICE + c);
    dst[0] = float4(v[0], v[1], v[2], v[3]);
    dst[1] = float4(v[4], v[5], v[6], v[7]);
}
