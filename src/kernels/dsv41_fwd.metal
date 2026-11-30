// DeepSeek-V4.1-Flash decode glue (src/dsv41.c): the hyper-connection mixer (mixes, pre, post
// and the Sinkhorn-normalized comb), the collapse of the 4 streams with its RMSNorm, the
// post-mix, a plain RMSNorm, the router's selection, Engram's gate, an add and a copy. f32
// throughout: llama.cpp's DEEPSEEK41 graph keeps the streams in f32 (no BF16 rounding, unlike
// DeepSeek-V4's reference), and the oracle (tools/ref_dsv41.py, saetta_private) states every
// formula used here. Decode runs one token per call (one threadgroup row); a prefill chunk of T
// tokens runs the same kernels with T rows on the grid (row t at the threadgroup index the
// kernel names), plus the chunk-only kernels at the end: an f32 tiled matmul on BF16 or f32
// weights (the mixer's mixes, router, compressor and indexer projections), the slice sums of
// squares of the mixer, the shared expert's clamped SwiGLU into half, and a strided row copy.
//
// Semantics of llama.cpp at 9197945 (MIT, Copyright (c) 2023-2026 The ggml authors):
// src/models/deepseek4.cpp (hc helpers: mixes, Sinkhorn, post), src/models/deepseek41.cpp (the
// lagged single pass, build_engram), src/llama-graph.cpp build_moe_ffn (sqrt-softplus gating,
// selection bias, weight normalization and scale). The mixer kernels follow saetta's
// DeepSeek-V4 ones (src/kernels/dsv4_hc.metal) without their BF16 rounding.
#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

constant constexpr uint F_D = 5120;              // hidden
constant constexpr uint F_HC = 4;                // streams
constant constexpr uint F_HCD = F_HC * F_D;      // 20480
constant constexpr uint F_MIX = (2 + F_HC) * F_HC; // 24
constant constexpr uint F_SINKHORN = 20;
constant constexpr float F_HC_EPS = 9.9999997e-7f; // hyper_connection.epsilon (f32)
constant constexpr float F_EPS = 9.9999997e-21f;   // attention.layer_norm_rms_epsilon (f32)
constant constexpr uint F_SLICES = 8;
constant constexpr uint F_SLICE = F_HCD / F_SLICES; // 2560
constant constexpr uint F_NE = 192;              // routed experts
constant constexpr uint F_TOPK = 6;
constant constexpr float F_ROUTE_SCALE = 1.5f;

inline float f_sigmoid(float z) { return precise::divide(1.0f, 1.0f + precise::exp(-max(z, -87.0f))); }

// Sum over a threadgroup of nt threads (a multiple of 32, at most 1024); every thread gets it.
inline float f_tg_sum(float v, threadgroup float *sh, uint tid, uint nt) {
    v = simd_sum(v);
    if (tid % 32 == 0) sh[tid / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = (tid % 32 < nt / 32) ? sh[tid % 32] : 0.0f;
    r = simd_sum(r);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// Partial mixes: part[s][r] = fn[r][slice s] . x[slice s] (r < 24), part[s][24] = sum of x^2
// over slice s. fn [24][20480] f32, x [20480] the 4 streams. Grid (24, 8), 128 threads.
kernel void d41_hc_mix(device const float4 *fn [[buffer(0)]], device const float4 *x [[buffer(1)]],
                       device float *part [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
    const uint r = g.x, s = g.y;
    device const float4 *w4 = fn + (size_t)r * (F_HCD / 4) + s * (F_SLICE / 4);
    device const float4 *x4 = x + s * (F_SLICE / 4);
    float acc = 0, ss = 0;
    for (uint i = tid; i < F_SLICE / 4; i += 128) {
        const float4 xv = x4[i], wv = w4[i];
        acc += ((wv.x * xv.x + wv.y * xv.y) + wv.z * xv.z) + wv.w * xv.w;
        if (r == 0) ss += ((xv.x * xv.x + xv.y * xv.y) + xv.z * xv.z) + xv.w * xv.w;
    }
    acc = f_tg_sum(acc, sh, tid, 128);
    device float *o = part + s * (F_MIX + 1);
    if (r == 0) {
        ss = f_tg_sum(ss, sh, tid, 128);
        if (tid == 0) o[F_MIX] = ss;
    }
    if (tid == 0) o[r] = acc;
}

// m[r] * rsqrt(mean(x^2) + eps): the mixes of rms(x) (no weight).
inline float f_mix_final(device const float *pt, uint r) {
    float ss = 0, m = 0;
    for (uint s = 0; s < F_SLICES; s++) {
        ss += pt[s * (F_MIX + 1) + F_MIX];
        m += pt[s * (F_MIX + 1) + r];
    }
    return m * precise::rsqrt(ss * (1.0f / float(F_HCD)) + F_EPS);
}
inline float f_row_sum(float v) {
    v = v + simd_shuffle_xor(v, 1);
    return v + simd_shuffle_xor(v, 2);
}
inline float f_col_sum(float v) {
    v = v + simd_shuffle_xor(v, 4);
    return v + simd_shuffle_xor(v, 8);
}
inline float f_row_max(float v) {
    v = max(v, simd_shuffle_xor(v, 1));
    return max(v, simd_shuffle_xor(v, 2));
}

// pre [4] = sigmoid(m[0:4] s0 + b) + eps, post [4] = 2 sigmoid(m[4:8] s1 + b), comb [src 4][dst
// 4] = m[8:24] s2 + b, softmax over dst + eps, divided by (column sum + eps), then 19 rounds of
// row and column division. part from d41_hc_mix, scale [3], base [24]. One simdgroup.
kernel void d41_hc_split(device const float *part [[buffer(0)]], device const float *scale [[buffer(1)]],
                         device const float *base [[buffer(2)]], device float *pre [[buffer(3)]],
                         device float *post [[buffer(4)]], device float *comb [[buffer(5)]],
                         uint l [[thread_index_in_simdgroup]], uint t [[threadgroup_position_in_grid]]) {
    part += t * F_SLICES * (F_MIX + 1);
    pre += t * F_HC;
    post += t * F_HC;
    comb += t * F_HC * F_HC;
    if (l < 2 * F_HC) {
        const float m = f_mix_final(part, l);
        if (l < F_HC) pre[l] = f_sigmoid(m * scale[0] + base[l]) + F_HC_EPS;
        else post[l - F_HC] = 2.0f * f_sigmoid(m * scale[1] + base[l]);
    }
    float c = 0;
    if (l < F_HC * F_HC) c = f_mix_final(part, 2 * F_HC + l) * scale[2] + base[2 * F_HC + l];
    const float mx = f_row_max(c);
    c = precise::exp(c - mx);
    c = precise::divide(c, f_row_sum(c)) + F_HC_EPS;
    c = precise::divide(c, f_col_sum(c) + F_HC_EPS);
    for (uint it = 0; it < F_SINKHORN - 1; it++) {
        c = precise::divide(c, f_row_sum(c) + F_HC_EPS);
        c = precise::divide(c, f_col_sum(c) + F_HC_EPS);
    }
    if (l < F_HC * F_HC) comb[l] = c;
}

// y = rms(sum_h w[h] x_h) * nw: the streams collapsed with the weights w [4] (a pre-mix, or
// (1, 0, 0, 0) for stream 0), then RMSNorm with weight nw [5120]. Row t (threadgroup t of 256)
// reads x [t][4][5120] and w + t wst, writes y [t][5120].
kernel void d41_collapse_norm(device const float4 *x [[buffer(0)]], device const float *w [[buffer(1)]],
                              device const float4 *nw [[buffer(2)]], device float4 *y [[buffer(3)]],
                              constant uint &wst [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
                              uint t [[threadgroup_position_in_grid]]) {
    threadgroup float sh[32];
    x += (ulong)t * (F_HCD / 4);
    w += t * wst;
    y += (ulong)t * (F_D / 4);
    constexpr uint NV = F_D / 4 / 256;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float4 v[NV];
    float ss = 0;
    for (uint k = 0; k < NV; k++) {
        const uint i = tid + k * 256;
        float4 a = x[i] * w0;
        a = a + x[i + F_D / 4] * w1;
        a = a + x[i + 2 * F_D / 4] * w2;
        a = a + x[i + 3 * F_D / 4] * w3;
        v[k] = a;
        ss += ((a.x * a.x + a.y * a.y) + a.z * a.z) + a.w * a.w;
    }
    ss = f_tg_sum(ss, sh, tid, 256);
    const float r = precise::rsqrt(ss * (1.0f / float(F_D)) + F_EPS);
    for (uint k = 0; k < NV; k++) y[tid + k * 256] = (v[k] * r) * nw[tid + k * 256];
}

// y = rms(x) * w over n values (n % 4 == 0, at most 4096). Row t: threadgroup t of 256.
kernel void d41_rmsnorm(device const float4 *x [[buffer(0)]], device const float4 *w [[buffer(1)]],
                        device float4 *y [[buffer(2)]], constant uint &n [[buffer(3)]],
                        uint tid [[thread_index_in_threadgroup]], uint t [[threadgroup_position_in_grid]]) {
    threadgroup float sh[32];
    x += (ulong)t * (n / 4);
    y += (ulong)t * (n / 4);
    float ss = 0;
    for (uint i = tid; i < n / 4; i += 256) {
        const float4 a = x[i];
        ss += ((a.x * a.x + a.y * a.y) + a.z * a.z) + a.w * a.w;
    }
    ss = f_tg_sum(ss, sh, tid, 256);
    const float r = precise::rsqrt(ss / float(n) + F_EPS);
    for (uint i = tid; i < n / 4; i += 256) y[i] = (x[i] * r) * w[i];
}

// out_d = post[d] f + sum over s, in order, of comb[s][d] res_s. f [5120], res and out [4][5120]
// (out may alias res). Grid (1280, T) threads: row t at y.
kernel void d41_hc_post(device const float4 *f [[buffer(0)]], device const float4 *res [[buffer(1)]],
                        device const float *post [[buffer(2)]], device const float *comb [[buffer(3)]],
                        device float4 *out [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, t = gid.y;
    if (i >= F_D / 4) return;
    f += (ulong)t * (F_D / 4);
    res += (ulong)t * (F_HCD / 4);
    out += (ulong)t * (F_HCD / 4);
    post += t * F_HC;
    comb += t * F_HC * F_HC;
    const float4 fv = f[i];
    const float4 r0 = res[i], r1 = res[i + F_D / 4], r2 = res[i + 2 * F_D / 4], r3 = res[i + 3 * F_D / 4];
    float4 o[F_HC];
    for (uint d = 0; d < F_HC; d++) {
        float4 a = comb[d] * r0;
        a = a + comb[F_HC + d] * r1;
        a = a + comb[2 * F_HC + d] * r2;
        a = a + comb[3 * F_HC + d] * r3;
        o[d] = post[d] * fv + a;
    }
    for (uint d = 0; d < F_HC; d++) out[i + d * (F_D / 4)] = o[d];
}

// sqrt(softplus(l)): l above 20 as is (ggml's threshold), else sqrt(log1p(exp(l))). log1p of a
// small u by its series (u < 1/16: 8 terms, relative error under 3e-11): precise::log is not
// accurate relative to a result near 0, so log(1 + u) and the log(w) u / (w - 1) form lose up to
// 4e-3 of the routing weight at the very negative logits this router produces (measured at
// layer 39 of the BOS token, logits -8 to -12).
inline float f_log1p(float u) {
    if (u < 0.0625f) {
        float p = -1.0f / 8.0f;
        p = p * u + 1.0f / 7.0f;
        p = p * u - 1.0f / 6.0f;
        p = p * u + 1.0f / 5.0f;
        p = p * u - 1.0f / 4.0f;
        p = p * u + 1.0f / 3.0f;
        p = p * u - 1.0f / 2.0f;
        p = p * u + 1.0f;
        return p * u;
    }
    return precise::log(1.0f + u);
}
inline float f_sqrt_softplus(float l) { return precise::sqrt(l > 20.0f ? l : f_log1p(precise::exp(l))); }
inline bool f_better(float v, uint i, float v2, uint i2) { return v > v2 || (v == v2 && i < i2); }

struct D41RouteP {
    uint forced; // 1: the ids are given (fids), only their weights are computed
    uint ldo;    // row stride of ids and weights (row t: threadgroup t)
    uint ldf;    // row stride of fids
};

// Router: s = sqrt(softplus(logits)), the 6 experts of largest s + bias (ties to the lower id),
// ids in selection order; weights = s at them / (their sum + 1e-20) * 1.5. With P.forced the
// ids come from fids [6] instead (the oracle's choices). logits [T][192], bias [192]. Row t:
// threadgroup t of 192 threads (6 simdgroups), thread e owns expert e.
kernel void d41_router(device const float *logits [[buffer(0)]], device const float *bias [[buffer(1)]],
                       device const uint *fids [[buffer(2)]], device uint *ids [[buffer(3)]],
                       device float *weights [[buffer(4)]], constant D41RouteP &p [[buffer(5)]],
                       uint e [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint t [[threadgroup_position_in_grid]]) {
    logits += t * F_NE;
    fids += t * p.ldf;
    ids += t * p.ldo;
    weights += t * p.ldo;
    threadgroup float sv[F_NE];
    threadgroup float bv[F_NE / 32];
    threadgroup uint bi[F_NE / 32];
    threadgroup uint sel[F_TOPK];
    const float s = f_sqrt_softplus(logits[e]);
    sv[e] = s;
    if (p.forced) {
        if (e < F_TOPK) sel[e] = fids[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        const float key = s + bias[e];
        bool taken = false;
        for (uint k = 0; k < F_TOPK; k++) {
            float v = taken ? -INFINITY : key;
            uint i = taken ? 0xffffffffu : e;
            for (uint off = 16; off > 0; off >>= 1) {
                const float v2 = simd_shuffle_xor(v, off);
                const uint i2 = simd_shuffle_xor(i, off);
                if (f_better(v2, i2, v, i)) {
                    v = v2;
                    i = i2;
                }
            }
            if (lane == 0) {
                bv[sg] = v;
                bi[sg] = i;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (e == 0) {
                float bvv = bv[0];
                uint bii = bi[0];
                for (uint j = 1; j < F_NE / 32; j++)
                    if (f_better(bv[j], bi[j], bvv, bii)) {
                        bvv = bv[j];
                        bii = bi[j];
                    }
                sel[k] = bii;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sel[k] == e) taken = true;
        }
    }
    if (e == 0) {
        float sum = 0;
        for (uint k = 0; k < F_TOPK; k++) sum += sv[sel[k]];
        sum += 1e-20f;
        for (uint k = 0; k < F_TOPK; k++) {
            ids[k] = sel[k];
            weights[k] = precise::divide(sv[sel[k]], sum) * F_ROUTE_SCALE;
        }
    }
}

// Engram's gate on stream g of x [4][5120] (in place): key = kv[g * 5120 ..], value = kv[20480
// ..], gw [4][5120] (engram_gate); dot = sum_i rms(x)_i rms(key)_i gw_i / sqrt(5120), gate =
// sigmoid(sign(dot) sqrt(max(|dot|, 1e-6))) with sign(0) = +1; x += gate value. Grid (4, T),
// 256 threads: row t reads x [t][4][5120], kv [t][25600].
kernel void d41_engram(device float4 *x [[buffer(0)]], device const float4 *kv [[buffer(1)]],
                       device const float4 *gw [[buffer(2)]], uint2 gg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
    const uint g = gg.x;
    x += (ulong)gg.y * (F_HCD / 4);
    kv += (ulong)gg.y * ((F_HC + 1) * F_D / 4);
    constexpr uint NV = F_D / 4 / 256;
    device float4 *xs = x + g * (F_D / 4);
    device const float4 *ks = kv + g * (F_D / 4);
    device const float4 *val = kv + F_HC * (F_D / 4);
    device const float4 *ws = gw + g * (F_D / 4);
    float sx = 0, sk = 0;
    for (uint k = 0; k < NV; k++) {
        const uint i = tid + k * 256;
        const float4 a = xs[i], b = ks[i];
        sx += ((a.x * a.x + a.y * a.y) + a.z * a.z) + a.w * a.w;
        sk += ((b.x * b.x + b.y * b.y) + b.z * b.z) + b.w * b.w;
    }
    sx = f_tg_sum(sx, sh, tid, 256);
    sk = f_tg_sum(sk, sh, tid, 256);
    const float rx = precise::rsqrt(sx * (1.0f / float(F_D)) + F_EPS);
    const float rk = precise::rsqrt(sk * (1.0f / float(F_D)) + F_EPS);
    float d = 0;
    for (uint k = 0; k < NV; k++) {
        const uint i = tid + k * 256;
        const float4 t = ((xs[i] * rx) * (ks[i] * rk)) * ws[i];
        d += ((t.x + t.y) + t.z) + t.w;
    }
    d = f_tg_sum(d, sh, tid, 256);
    d = d * precise::rsqrt(float(F_D));
    const float sgn = d < 0.0f ? -1.0f : 1.0f;
    const float gate = f_sigmoid(precise::sqrt(max(fabs(d), 1e-6f)) * sgn);
    for (uint k = 0; k < NV; k++) {
        const uint i = tid + k * 256;
        xs[i] = xs[i] + gate * val[i];
    }
}

// y = a + b, n values (grid n threads).
kernel void d41_add(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                    device float *y [[buffer(2)]], constant uint &n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = a[i] + b[i];
}

// dst = src, n4 float4 (grid n4 threads).
kernel void d41_copy(device const float4 *src [[buffer(0)]], device float4 *dst [[buffer(1)]],
                     constant uint &n4 [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n4) dst[i] = src[i];
}

// ---- prefill chunks --------------------------------------------------------------------------

// The constant D41MmfP of d41_mmf_bf16 / d41_mmf_f32.
struct D41MmfP {
    uint zk;    // inputs per z slice (a multiple of 32): slice z sums k in [z zk, (z + 1) zk)
    uint N, M;  // output columns (weight rows), rows (tokens)
    uint ldw;   // weight row stride (elements, even)
    uint ldx;   // x row stride (floats, a multiple of 4)
    uint ldy;   // y row stride (floats)
    uint zy;    // y offset of slice z (floats)
    uint shift; // byte offset of the weights from the bound address (a multiple of 4)
};

constant constexpr uint MF_T = 32, MF_K = 32;

// y[z zy + m ldy + n] = sum over k of slice z of W[n][k] x[m][k]: f32 products and sums on
// simdgroup matrices (a 32 x 32 tile, k in steps of 32). W BF16 (BF) or f32, rows ldw apart;
// rows past N or M read as 0 and are not written. Grid (ceil(N / 32), ceil(M / 32), slices),
// 128 threads: simdgroup s owns the 16 x 16 block (s / 2, s % 2) of the tile.
template <bool BF>
inline void d41_mmf(device const uchar *w, device const float *x, device float *y, constant D41MmfP &p, uint3 tg,
                    uint tid, uint sg, threadgroup float *xs, threadgroup float *ws) {
    const uint n0 = tg.x * MF_T, m0 = tg.y * MF_T, kb = tg.z * p.zk;
    const uint r = tid / 4, c0 = (tid % 4) * 8; // this thread stages row r, columns c0 .. c0 + 7
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    const uint sm = (sg / 2) * 16, sn = (sg % 2) * 16;
    for (uint k0 = kb; k0 < kb + p.zk; k0 += MF_K) {
        float4 xa = 0.0f, xb = 0.0f, wa = 0.0f, wb = 0.0f;
        if (m0 + r < p.M) {
            device const float4 *xr = (device const float4 *)(x + (ulong)(m0 + r) * p.ldx + k0 + c0);
            xa = xr[0];
            xb = xr[1];
        }
        if (n0 + r < p.N) {
            if (BF) {
                device const uint *wr = (device const uint *)(w + p.shift) + ((ulong)(n0 + r) * p.ldw + k0 + c0) / 2;
                const uint u0 = wr[0], u1 = wr[1], u2 = wr[2], u3 = wr[3];
                wa = float4(as_type<float>(u0 << 16), as_type<float>(u0 & 0xffff0000u), as_type<float>(u1 << 16),
                            as_type<float>(u1 & 0xffff0000u));
                wb = float4(as_type<float>(u2 << 16), as_type<float>(u2 & 0xffff0000u), as_type<float>(u3 << 16),
                            as_type<float>(u3 & 0xffff0000u));
            } else {
                device const float *wf = (device const float *)(w + p.shift) + (ulong)(n0 + r) * p.ldw + k0 + c0;
                wa = ((device const float4 *)wf)[0];
                wb = ((device const float4 *)wf)[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ((threadgroup float4 *)(xs + r * MF_K + c0))[0] = xa;
        ((threadgroup float4 *)(xs + r * MF_K + c0))[1] = xb;
        ((threadgroup float4 *)(ws + r * MF_K + c0))[0] = wa;
        ((threadgroup float4 *)(ws + r * MF_K + c0))[1] = wb;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < MF_K; kk += 8) {
            simdgroup_float8x8 a[2], b[2];
            for (uint i = 0; i < 2; i++) simdgroup_load(a[i], xs + (sm + i * 8) * MF_K + kk, MF_K);
            for (uint j = 0; j < 2; j++) simdgroup_load(b[j], ws + (sn + j * 8) * MF_K + kk, MF_K, ulong2(0, 0), true);
            for (uint i = 0; i < 2; i++)
                for (uint j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *cs = xs; // the tile's results [32][32], after the last read of xs
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++) simdgroup_store(acc[i][j], cs + (sm + i * 8) * MF_T + sn + j * 8, MF_T);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *yz = y + (ulong)tg.z * p.zy;
    for (uint i = tid; i < MF_T * MF_T; i += 128) {
        const uint m = m0 + i / MF_T, n = n0 + i % MF_T;
        if (m < p.M && n < p.N) yz[(ulong)m * p.ldy + n] = cs[i];
    }
}
kernel void d41_mmf_bf16(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                         device float *y [[buffer(2)]], constant D41MmfP &p [[buffer(3)]],
                         uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xs[MF_T * MF_K], ws[MF_T * MF_K];
    d41_mmf<true>(w, x, y, p, tg, tid, sg, xs, ws);
}
kernel void d41_mmf_f32(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]], constant D41MmfP &p [[buffer(3)]],
                        uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xs[MF_T * MF_K], ws[MF_T * MF_K];
    d41_mmf<false>(w, x, y, p, tg, tid, sg, xs, ws);
}

// part[t][s][24] = the sum of squares of slice s of row t of x [T][20480] (the mixer's norm; the
// mixes part[t][s][0..23] come from d41_mmf_f32 on 8 slices). Grid (8, T), 256 threads.
kernel void d41_hc_sumsq(device const float4 *x [[buffer(0)]], device float *part [[buffer(1)]],
                         uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
    const uint s = g.x, t = g.y;
    device const float4 *x4 = x + (ulong)t * (F_HCD / 4) + s * (F_SLICE / 4);
    float ss = 0;
    for (uint i = tid; i < F_SLICE / 4; i += 256) {
        const float4 xv = x4[i];
        ss += ((xv.x * xv.x + xv.y * xv.y) + xv.z * xv.z) + xv.w * xv.w;
    }
    ss = f_tg_sum(ss, sh, tid, 256);
    if (tid == 0) part[(t * F_SLICES + s) * (F_MIX + 1) + F_MIX] = ss;
}

// h[t][j] = half(silu(min(g, lim)) * clamp(u, -lim, lim)) (silu(g) u when lim <= 1e-6): the
// shared expert's activation, the formula of the dense gate-up matvec (dsv41_dense.metal
// d41_swiglu), into half for the down matmul. g, u [T][n] f32; p = (n, lim's bits). Grid
// (ceil(n / 256), T) x 256.
kernel void d41_swiglu_h(device const float *g [[buffer(0)]], device const float *u [[buffer(1)]],
                         device half *h [[buffer(2)]], constant uint2 &p [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const uint n = p.x, j = gid.x;
    if (j >= n) return;
    const float lim = as_type<float>(p.y);
    const ulong i = (ulong)gid.y * n + j;
    const float gv = g[i], uv = u[i];
    float v;
    if (lim > 1e-6f) {
        const float gm = min(gv, lim);
        v = (gm / (1.0f + precise::exp(-gm))) * clamp(uv, -lim, lim);
    } else {
        v = (gv / (1.0f + precise::exp(-gv))) * uv;
    }
    h[i] = half(v);
}

// dst[t][i] = src[t][i] for i < p.x float4, rows p.y (src) and p.z (dst) float4 apart. Grid
// (ceil(p.x / 256), T) x 256.
kernel void d41_copy_rows(device const float4 *src [[buffer(0)]], device float4 *dst [[buffer(1)]],
                          constant uint4 &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x < p.x) dst[(ulong)gid.y * p.z + gid.x] = src[(ulong)gid.y * p.y + gid.x];
}
