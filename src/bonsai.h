// Ternary Bonsai 2.5 27B kernels (model_type prism_hadamard_qwen35): src/kernels/bonsai.metal
// (rotation, embedding gather, decode matvec, f16 dequantization, prompt matmul without tensor
// ops) and bonsai_mpp.metal (prompt matmul on the accelerators), both after bonsai_common.metal.
// Shapes are function constants (BonsaiFc). Here: the sources, the scalar references (f64), the
// sign-mask helper, and the microbench (`saetta qgen-bench`, SAETTA_QGEN_BENCH=bonsai alone).
//
// Format (the pack's config.json "modules", every one block 1024): codes U32 [out][in / 16],
// column 16 w + l at bits 2 l of word w; scales F16 [out][in / 128]; biases F16 = -scales (so
// w = scale * (q - 1), q in {0, 1, 2}). A linear's input is rotated, x' = H(s * x) / 32 per
// 1024-block (Sylvester order); the embedding row r is unrotated, e = s * H(r) / 32.
#ifndef SAETTA_BONSAI_H
#define SAETTA_BONSAI_H

#include "base.h"
#include "gpu.h"
#include "qgen.h"

#define BONSAI_BLOCK 1024
#define BONSAI_GROUP 128
#define BONSAI_MAX_T 8 // tokens per decode matvec call

// common + bonsai.metal, common + bonsai_mpp.metal (tensor ops), NUL terminated.
extern const char bonsai_src[];
extern const char bonsai_mpp_src[];
// bonsai_common.metal alone: the inline rotation helpers, for kernels that fuse it.
extern const char bonsai_common_src[];

// The function constants, in index order (bonsai_common.metal BS_*).
typedef struct {
    uint32_t in;    // input width
    uint32_t T;     // tokens of the decode matvec (1 .. 8)
    uint32_t R;     // rows per simdgroup of the decode matvec (1, 2, 4, 8); 0: bonsai_mvm
    uint32_t nsg;   // simdgroups per threadgroup of the decode matvec
    uint32_t n[3];  // output rows of up to three matrices sharing the input (0 = absent)
} BonsaiFc;
#define BONSAI_NFC 7

// The decode matvec's tiling for T tokens (R and simdgroups chosen by the microbench).
BonsaiFc bonsai_mv_fc(uint32_t in, uint32_t T, uint32_t n0, uint32_t n1, uint32_t n2);
// The decode kernel of fc: "bonsai_mv" (lanes over columns, R rows per simdgroup) or, R = 0,
// "bonsai_mvm" (simdgroup matrices, 64 rows per threadgroup); same buffers.
const char *bonsai_mv_kernel(const BonsaiFc *fc);
// Threadgroups and threads per threadgroup of its dispatch.
size_t bonsai_mv_groups(const BonsaiFc *fc);
size_t bonsai_mv_threads(const BonsaiFc *fc);
// The pipeline for kernel name of source with the constants of fc.
Err bonsai_pipeline(Gpu *g, const char *source, const char *name, const BonsaiFc *fc, sx_pipeline **out);

// Sign vector (+-1 floats) to bit words: bit l of word w set when s[32 w + l] < 0. n % 32 == 0.
void bonsai_sign_bits(const float *s, size_t n, uint32_t *bits);

// ---- scalar references -----------------------------------------------------------------------

// Code of column i of a row's packed bytes (the MLX bitstream: code j at bit 2 j, 4 per byte).
static inline uint32_t bonsai_code(const uint8_t *row, size_t i) { return (row[i / 4] >> (2 * (i % 4))) & 3u; }
// Element i of an F16 tensor at byte p (any alignment).
double bonsai_f16(const uint8_t *p, size_t i);
// Row `row` of a module dequantized in f64: q * scale + bias, bias from biases (as the oracle,
// tools/ref27.py deq) or -scale when biases is NULL. w, sc, bi point at the tensors' first byte.
void bonsai_ref_deq_row(const uint8_t *w, const uint8_t *sc, const uint8_t *bi, size_t in, size_t row, double *out);
// In place: the normalized Sylvester Walsh-Hadamard transform of each block of n values (n a
// power of two), butterflies at strides 1, 2, ..., n / 2, then / sqrt(n) (tools/ref27.py fwht).
void bonsai_ref_wht(double *v, size_t len, size_t block);
// out = H(s * x) / 32 per 1024-block (forward, a linear's input); len % 1024 == 0.
void bonsai_ref_rotate(const float *s, const double *x, size_t len, double *out);
// out = s * H(r) / 32 per 1024-block (inverse, the embedding row).
void bonsai_ref_unrotate(const float *s, const double *r, size_t len, double *out);
// y[r] = W[r] . xr (xr already rotated), rows [0, out), f64 accumulation, w = scale * (q - 1).
void bonsai_ref_matvec(const uint8_t *w, const uint8_t *sc, size_t in, size_t out, const double *xr, double *y);

// `saetta qgen-bench` part: the decode matvec at the 27B shapes (GB/s against B_gpu, docs/ceiling.md),
// the rotation and the embedding gather, and the prompt matmuls (TFLOP/s against F_f16).
Err bonsai_bench(QgenCtx *x, FILE *out);

#endif
