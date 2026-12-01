// Ternary Bonsai 2.5 27B: the 27B forward's small kernels with the input rotation of the next
// linear fused in (src/dense.c with CONFIG_HADAMARD), after bonsai_common.metal. BS_IN is the
// width of the rotated rows. Each writes the rotated rows H(s * v) / 32 as
//   mode 0: f32 rows y and their group-of-128 sums gs (the decode matvec's input, bonsai_mv);
//   mode 1: the same with each value rounded to half first (the sums of the rounded values);
//   mode 2: half rows yh (the prompt matmuls' input).
// Formulas as the kernels they replace (dense.metal add_rmsnorm and gdn_gnorm_silu, decode.metal
// rmsnorm and swiglu); only the order of the f32 sums of squares differs.

inline float bz_sigm(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float bz_silu(float x) { return x / (1.0f + exp(-x)); }

// Rotates v (block b of a row, the layout of bh_wht1024) and stores it by mode.
inline void bz_rotate_store(thread float *v, device const uint *signs, uint b, ushort lane, uint mode, ulong row,
                            device float *y, device float *gs, device half *yh) {
    bh_sign(v, signs + b * 32, lane);
    bh_wht1024(v, lane);
    if (mode == 2) {
        device half *o = yh + row * BS_IN + b * BS_BLOCK;
#pragma clang loop unroll(full)
        for (int j = 0; j < 32; j++) o[j * 32 + lane] = half(v[j]);
        return;
    }
    if (mode == 1)
#pragma clang loop unroll(full)
        for (int j = 0; j < 32; j++) v[j] = float(half(v[j]));
    device float *o = y + row * BS_IN + b * BS_BLOCK;
#pragma clang loop unroll(full)
    for (int j = 0; j < 32; j++) o[j * 32 + lane] = v[j];
    float g[8];
    bh_gsum(v, g);
    if (lane < 8) {
        float r = g[0];
#pragma clang loop unroll(full)
        for (int k = 1; k < 8; k++) r = lane == k ? g[k] : r;
        gs[row * (BS_IN / BS_GROUP) + b * 8 + lane] = r;
    }
}

// p: add (x += yin first), mode.
struct BzNormP {
    uint add, mode;
    float eps;
};

// Row t: (add) x += yin; xa = x * rsqrt(mean(x^2) + eps) * w (the plain RMSNorm, w stored as
// 1 + w by the pack), then the rotated xa by mode. One simdgroup per 1024-block:
// grid T x (32 * BS_IN / 1024).
kernel void bonsai_add_norm(device float *x [[buffer(0)]], device const float *yin [[buffer(1)]],
                            device const float *w [[buffer(2)]], device float *xa [[buffer(3)]],
                            device const uint *signs [[buffer(4)]], device float *y [[buffer(5)]],
                            device float *gs [[buffer(6)]], device half *yh [[buffer(7)]],
                            constant BzNormP &p [[buffer(8)]], uint t [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint NB = BS_IN / BS_BLOCK; // at most 32 (BS_IN <= 32768)
    threadgroup float sh[32];
    const ulong row = ulong(t), base = row * BS_IN + sg * BS_BLOCK;
    // every load before any store (the buffers may alias as far as the compiler knows, which would
    // otherwise serialize each load behind the previous store)
    float v[32], wv[32], ss = 0.0f;
#pragma clang loop unroll(full)
    for (int j = 0; j < 32; j++) v[j] = x[base + j * 32 + lane];
    if (p.add) {
        float yv[32];
#pragma clang loop unroll(full)
        for (int j = 0; j < 32; j++) yv[j] = yin[base + j * 32 + lane];
#pragma clang loop unroll(full)
        for (int j = 0; j < 32; j++) v[j] += yv[j];
    }
#pragma clang loop unroll(full)
    for (int j = 0; j < 32; j++) wv[j] = w[sg * BS_BLOCK + j * 32 + lane];
    if (p.add)
#pragma clang loop unroll(full)
        for (int j = 0; j < 32; j++) x[base + j * 32 + lane] = v[j];
#pragma clang loop unroll(full)
    for (int j = 0; j < 32; j++) ss += v[j] * v[j];
    ss = simd_sum(ss);
    if (lane == 0) sh[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint k = 0; k < NB; k++) ss += sh[k];
    const float r = 1.0f / sqrt(ss / float(BS_IN) + p.eps);
#pragma clang loop unroll(full)
    for (int j = 0; j < 32; j++) {
        v[j] = v[j] * r * wv[j];
        xa[base + j * 32 + lane] = v[j];
    }
    bz_rotate_store(v, signs, sg, lane, p.mode, row, y, gs, yh);
}

// h = silu(g) * u (decode.metal swiglu) rotated by mode; with keep, h also unrotated in hh (a LoRA
// on down_proj reads it). grid (BS_IN / 1024, T) x 32.
kernel void bonsai_swiglu(device const float *g [[buffer(0)]], device const float *u [[buffer(1)]],
                          device const uint *signs [[buffer(2)]], device float *y [[buffer(3)]],
                          device float *gs [[buffer(4)]], device half *yh [[buffer(5)]], device float *hh [[buffer(6)]],
                          constant uint2 &p [[buffer(7)]] /* mode, keep */, uint2 tg [[threadgroup_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    const ulong row = tg.y, base = row * BS_IN + tg.x * BS_BLOCK;
    float v[32], uv[32];
#pragma clang loop unroll(full)
    for (int j = 0; j < 32; j++) v[j] = g[base + j * 32 + lane];
#pragma clang loop unroll(full)
    for (int j = 0; j < 32; j++) uv[j] = u[base + j * 32 + lane];
#pragma clang loop unroll(full)
    for (int j = 0; j < 32; j++) v[j] = bz_silu(v[j]) * uv[j];
    if (p.y)
#pragma clang loop unroll(full)
        for (int j = 0; j < 32; j++) hh[base + j * 32 + lane] = v[j];
    bz_rotate_store(v, signs, tg.x, lane, p.x, row, y, gs, yh);
}

// The GDN output's gated RMSNorm (dense.metal gdn_gnorm_silu: per value head of 128,
// o * rsqrt(mean(o^2) + eps) * w * silu(z)) rotated by mode. A 1024-block holds 8 heads, head
// k of the block in v[4k .. 4k + 3] over all lanes. o, z [T][BS_IN]; w [128]. grid (BS_IN / 1024, T) x 32.
kernel void bonsai_gnorm(device const float *o [[buffer(0)]], device const float *z [[buffer(1)]],
                         device const float *w [[buffer(2)]], device const uint *signs [[buffer(3)]],
                         device float *y [[buffer(4)]], device float *gs [[buffer(5)]], device half *yh [[buffer(6)]],
                         constant BzNormP &p [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    const ulong row = tg.y, base = row * BS_IN + tg.x * BS_BLOCK;
    float v[32], zv[32], wv[4];
#pragma clang loop unroll(full)
    for (int j = 0; j < 32; j++) v[j] = o[base + j * 32 + lane];
#pragma clang loop unroll(full)
    for (int j = 0; j < 32; j++) zv[j] = z[base + j * 32 + lane];
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) wv[i] = w[i * 32 + lane];
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; k++) {
        const float ss = simd_sum((v[4 * k] * v[4 * k] + v[4 * k + 1] * v[4 * k + 1]) +
                                  (v[4 * k + 2] * v[4 * k + 2] + v[4 * k + 3] * v[4 * k + 3]));
        const float d = sqrt(ss / 128.0f + p.eps);
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; i++) {
            const int j = 4 * k + i;
            const float zz = zv[j];
            v[j] = v[j] / d * wv[i] * (zz * bz_sigm(zz));
        }
    }
    bz_rotate_store(v, signs, tg.x, lane, p.mode, row, y, gs, yh);
}

// x rotated by mode (attention's gated output before o_proj; the last row before lm_head).
// grid (BS_IN / 1024, T) x 32.
kernel void bonsai_rot(device const float *x [[buffer(0)]], device const uint *signs [[buffer(1)]],
                       device float *y [[buffer(2)]], device float *gs [[buffer(3)]], device half *yh [[buffer(4)]],
                       constant uint &mode [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const ulong row = tg.y, base = row * BS_IN + tg.x * BS_BLOCK;
    float v[32];
#pragma clang loop unroll(full)
    for (int j = 0; j < 32; j++) v[j] = x[base + j * 32 + lane];
    bz_rotate_store(v, signs, tg.x, lane, mode, row, y, gs, yh);
}

// GDN in_proj_b and in_proj_a (plain, unrotated; bf16, exact for this pack's F32 values) in one
// dispatch: w [2 nv][in], b rows first. Row r of token t: r < nv to yb[t][r], else ya[t][r - nv].
// The arithmetic of decode.metal mv_bf16. grid (2 nv, T) x 32.
kernel void bonsai_ab(device const uint4 *w [[buffer(0)]], device const float *x [[buffer(1)]],
                      device float *yb [[buffer(2)]], device float *ya [[buffer(3)]],
                      constant uint2 &d [[buffer(4)]] /* in, nv */, uint2 tg [[threadgroup_position_in_grid]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    const uint r = tg.x, t = tg.y;
    device const uint4 *wr = w + ulong(r) * (d.x / 8);
    device const float4 *xt = (device const float4 *)(x + ulong(t) * d.x);
    float acc = 0.0f;
    for (uint i = lane; i < d.x / 8; i += 32) {
        const uint4 q = wr[i];
        const float4 x0 = xt[2 * i], x1 = xt[2 * i + 1];
        acc += as_type<float>(q.x << 16) * x0.x + as_type<float>(q.x & 0xffff0000u) * x0.y
             + as_type<float>(q.y << 16) * x0.z + as_type<float>(q.y & 0xffff0000u) * x0.w
             + as_type<float>(q.z << 16) * x1.x + as_type<float>(q.z & 0xffff0000u) * x1.y
             + as_type<float>(q.w << 16) * x1.z + as_type<float>(q.w & 0xffff0000u) * x1.w;
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        if (r < d.y) yb[ulong(t) * d.y + r] = acc;
        else ya[ulong(t) * d.y + r - d.y] = acc;
    }
}
