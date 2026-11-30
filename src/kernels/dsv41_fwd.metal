// DeepSeek-V4.1-Flash decode glue (src/dsv41.c): the hyper-connection mixer (mixes, pre, post
// and the Sinkhorn-normalized comb), the collapse of the 4 streams with its RMSNorm, the
// post-mix, a plain RMSNorm, the router's selection, Engram's gate, an add and a copy. f32
// throughout: llama.cpp's DEEPSEEK41 graph keeps the streams in f32 (no BF16 rounding, unlike
// DeepSeek-V4's reference), and the oracle (tools/ref_dsv41.py, saetta_private) states every
// formula used here. One token per call (decode).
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
                         uint l [[thread_index_in_simdgroup]]) {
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
// (1, 0, 0, 0) for stream 0), then RMSNorm with weight nw [5120]. One threadgroup of 256.
kernel void d41_collapse_norm(device const float4 *x [[buffer(0)]], device const float *w [[buffer(1)]],
                              device const float4 *nw [[buffer(2)]], device float4 *y [[buffer(3)]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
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

// y = rms(x) * w over n values (n % 4 == 0, at most 4096). One threadgroup of 256.
kernel void d41_rmsnorm(device const float4 *x [[buffer(0)]], device const float4 *w [[buffer(1)]],
                        device float4 *y [[buffer(2)]], constant uint &n [[buffer(3)]],
                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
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
// (out may alias res). Grid 1280 threads.
kernel void d41_hc_post(device const float4 *f [[buffer(0)]], device const float4 *res [[buffer(1)]],
                        device const float *post [[buffer(2)]], device const float *comb [[buffer(3)]],
                        device float4 *out [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= F_D / 4) return;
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
};

// Router: s = sqrt(softplus(logits)), the 6 experts of largest s + bias (ties to the lower id),
// ids in selection order; weights = s at them / (their sum + 1e-20) * 1.5. With P.forced the
// ids come from fids [6] instead (the oracle's choices). logits [192], bias [192]. One
// threadgroup of 192 threads (6 simdgroups), thread e owns expert e.
kernel void d41_router(device const float *logits [[buffer(0)]], device const float *bias [[buffer(1)]],
                       device const uint *fids [[buffer(2)]], device uint *ids [[buffer(3)]],
                       device float *weights [[buffer(4)]], constant D41RouteP &p [[buffer(5)]],
                       uint e [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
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
// sigmoid(sign(dot) sqrt(max(|dot|, 1e-6))) with sign(0) = +1; x += gate value. Grid 4, 256
// threads.
kernel void d41_engram(device float4 *x [[buffer(0)]], device const float4 *kv [[buffer(1)]],
                       device const float4 *gw [[buffer(2)]], uint g [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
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
