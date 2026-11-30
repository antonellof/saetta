// Ternary Bonsai 2.5 27B (model_type prism_hadamard_qwen35): helpers shared by its kernels
// (bonsai.metal, bonsai_mpp.metal), written to be included before any kernel that fuses the
// rotation (RMSNorm, SwiGLU, gated norm in dense.metal).
//
// Weights: MLX affine 2-bit, group 128: codes U32 [out][in / 16], code of column 16 w + l at bits
// 2 l of word w (little-endian); scales F16 [out][in / 128]; biases = -scales in every module
// and code 3 never used, so w = scale * (q - 1), q in {0, 1, 2}: the biases tensor is never read.
// Tensors sit unaligned in the pack (byte offset 6 mod 16 in this pack): words are read as aligned
// words and funnel-shifted, scales are read as half at their (even) byte address.
//
// Rotation: each linear's input x is replaced by H_b(s * x) / sqrt(b), per block of b = 1024
// values, H_b the Sylvester (natural order) Walsh-Hadamard matrix, s the module's sign vector
// (+-1); the embedding's dequantized row r becomes s * H_b(r) / sqrt(b) (the inverse). One
// simdgroup holds one 1024-block, 32 values per lane, element j * 32 + lane in v[j] (coalesced
// loads); the butterflies run at strides 1, 2, ..., 512 in that order (simd_shuffle_xor for the
// lane bits, registers for the j bits), (a, b) -> (a + b, a - b) as mx.hadamard_transform does,
// and the 1/32 scale (exact) comes last. Signs as bit masks: bit l of word w set when
// s[32 w + l] = -1 (the block's 32 words, one per j: a broadcast load).
#include <metal_stdlib>
using namespace metal;

// Shapes, as function constants (src/bonsai.h BonsaiFc, same order). Unused ones are ignored.
constant uint BS_IN [[function_constant(0)]];  // input width of the matrix (a multiple of 1024)
constant uint BS_T [[function_constant(1)]];   // tokens per decode call, 1 .. 8
constant uint BS_R [[function_constant(2)]];   // rows per simdgroup of the decode matvec: 1, 2, 4, 8
constant uint BS_NSG [[function_constant(3)]]; // simdgroups per threadgroup of the decode matvec
constant uint BS_N0 [[function_constant(4)]];  // output rows of matrix 0 (1 and 2 share its input)
constant uint BS_N1 [[function_constant(5)]];  // 0 when absent
constant uint BS_N2 [[function_constant(6)]];  // 0 when absent

constant constexpr uint BS_BLOCK = 1024, BS_GROUP = 128;

// Word i of the 2-bit codes starting at byte pointer p (any alignment): aligned loads, funnel.
inline uint bs_word(device const uint *q, uint sh, uint i) {
    return sh == 0 ? q[i] : (q[i] >> (8 * sh)) | (q[i + 1] << (32 - 8 * sh));
}
// The aligned base and byte shift of a tensor at byte pointer p.
inline device const uint *bs_words(device const uchar *p, thread uint &sh) {
    const ulong a = (ulong)p;
    sh = uint(a & 3);
    return (device const uint *)(a - sh);
}

// ---- signed block Walsh-Hadamard transform, one 1024-block per simdgroup ---------------------

// v[j] = element j * 32 + lane of the block: H_1024 v / 32 in place.
inline void bh_wht1024(thread float *v, ushort lane) {
#pragma clang loop unroll(full)
    for (ushort m = 1; m < 32; m <<= 1) { // strides 1 .. 16: across lanes
        const bool hi = (lane & m) != 0;
#pragma clang loop unroll(full)
        for (int j = 0; j < 32; j++) {
            const float p = simd_shuffle_xor(v[j], m);
            v[j] = hi ? p - v[j] : v[j] + p;
        }
    }
#pragma clang loop unroll(full)
    for (int h = 1; h < 32; h <<= 1) { // strides 32 .. 512: within the lane
#pragma clang loop unroll(full)
        for (int j = 0; j < 32; j++)
            if ((j & h) == 0) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
    }
#pragma clang loop unroll(full)
    for (int j = 0; j < 32; j++) v[j] *= 0.03125f;
}

// v[j] *= s[j * 32 + lane], sw = the block's 32 sign words.
inline void bh_sign(thread float *v, device const uint *sw, ushort lane) {
#pragma clang loop unroll(full)
    for (int j = 0; j < 32; j++) v[j] = as_type<float>(as_type<uint>(v[j]) ^ (((sw[j] >> lane) & 1u) << 31));
}

// The 8 group-of-128 sums of a transformed block (group k = v[4k .. 4k + 3] over all lanes),
// in every lane.
inline void bh_gsum(thread const float *v, thread float *gs) {
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; k++) gs[k] = simd_sum((v[4 * k] + v[4 * k + 1]) + (v[4 * k + 2] + v[4 * k + 3]));
}

// The forward rotation of block b of a row: v = H(s * x) / 32 from x (the row's start).
inline void bh_forward(device const float *x, device const uint *signs, uint b, ushort lane, thread float *v) {
#pragma clang loop unroll(full)
    for (int j = 0; j < 32; j++) v[j] = x[b * BS_BLOCK + j * 32 + lane];
    bh_sign(v, signs + b * 32, lane);
    bh_wht1024(v, lane);
}
