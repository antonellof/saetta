// DeepSeek-V4.1 dense weights in ggml's Q5_K and Q8_0 blocks: shared helpers of
// dsv41_dense.metal and dsv41_dense_mpp.metal (each is compiled after this file).
//
// Blocks, from ggml/src/ggml-common.h (llama.cpp 9197945, MIT, Copyright (c) 2023-2026 The ggml
// authors), along the input dimension of a row-major [out][in] matrix:
//   Q8_0: 32 values in 34 bytes: half d, int8 qs[32]; value = qs[i] * d.
//   Q5_K: 256 values in 176 bytes: half d, half dmin, scales[12] (eight 6-bit scales and mins,
//         get_scale_min_k4), qh[32] (high bits), qs[128] (low nibbles). Value i of 32-wide
//         sub-block j (c = j / 2, l = i): q = (qs[32 c + l] >> (4 (j % 2))) & 15, plus 16 when bit
//         j of qh[l] is set; value = (d * sc_j) * q - dmin * m_j.
// The exact values are ggml-quants.c dequantize_row_q5_K / dequantize_row_q8_0 with the products
// and the difference each rounded to f32 (no fused multiply-add): d41_*_exact below, under
// contract and reassociation off.
#include <metal_stdlib>
using namespace metal;

constant constexpr uint D41_Q8_BYTES = 34, D41_Q5_BYTES = 176;

// Scale and min of sub-block j (0..7) from the 12 scale bytes (ggml get_scale_min_k4).
inline uchar2 d41_scale_min(thread const uchar *q, uint j) {
    if (j < 4) return uchar2(q[j] & 63u, q[j + 4] & 63u);
    return uchar2((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4));
}

// The 12 scale bytes of the Q5_K block at b (16-byte aligned).
inline void d41_q5_scales(device const uchar *b, thread uchar *s) {
    device const uint *w = (device const uint *)(b + 4);
    const uchar4 a = as_type<uchar4>(w[0]), c = as_type<uchar4>(w[1]), e = as_type<uchar4>(w[2]);
    s[0] = a.x, s[1] = a.y, s[2] = a.z, s[3] = a.w, s[4] = c.x, s[5] = c.y, s[6] = c.z, s[7] = c.w;
    s[8] = e.x, s[9] = e.y, s[10] = e.z, s[11] = e.w;
}

// Four 5-bit codes as bytes: positions l0 .. l0+3 of chunk c (values 64 c + l0 .. of the block,
// sub-block 2 c) when hi is 0, of sub-block 2 c + 1 (values 64 c + 32 + l0 ..) when hi is 1, from
// the qs word qs[32 c + l0 ..] and the qh word qh[l0 ..].
inline uint d41_q5_codes(uint qsw, uint qhw, uint c, uint hi) {
    const uint lo = (qsw >> (4u * hi)) & 0x0F0F0F0Fu;
    return lo | (((qhw >> (2u * c + hi)) & 0x01010101u) << 4);
}

// Exact f32 values (ggml's) of codes q (4 bytes) with scale d * sc and min dmin * m.
inline float4 d41_q5_exact4(uint q, float d, float dmin, uchar2 sm) {
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
    const float d1 = d * float(sm.x), m1 = dmin * float(sm.y);
    const float4 qf = float4(as_type<uchar4>(q));
    return d1 * qf - m1;
}

// Exact f32 values of four Q8_0 codes (two little-endian ushort words) with scale d.
inline float4 d41_q8_exact4(ushort a, ushort b, float d) {
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
    const char4 q = as_type<char4>(uint(a) | (uint(b) << 16));
    return float4(q) * d;
}

// The 32-bit word at byte b (4-byte aligned) and the ushort at byte b (2-byte aligned).
inline uint d41_u32(device const uchar *b) { return *(device const uint *)b; }
inline ushort d41_u16(device const uchar *b) { return *(device const ushort *)b; }
inline float d41_h(device const uchar *b) { return float(*(device const half *)b); }
