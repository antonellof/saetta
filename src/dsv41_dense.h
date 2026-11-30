// DeepSeek-V4.1 dense linears on ggml Q5_K / Q8_0 weights read in place from the GGUF pack
// (src/kernels/dsv41_dense_common.metal, dsv41_dense.metal, dsv41_dense_mpp.metal): pipelines
// and encode functions. Scalar references in dsv41_ref_dense.h.
//
// Why kernels of their own: the affine kernels' bf16 scales are exact for neither type, and an
// f32 affine copy costs 28 bytes per 32 weights against Q5_K's 22 (docs/decisions.md 2026-11-30,
// saetta_private).
//
// Decode (T <= DSV41_DENSE_SMALL_T): matvec passes of 1, 2, 4 or 8 tokens, each weight word read
// and decoded once per pass for all its tokens, f32 x, f32 accumulation and y. Prompt chunks:
// Y = Xh W^T with the weight tile decoded exactly and rounded to half, half inputs (convert once
// per input with dsv41_encode_to_half), f32 accumulation: on the tensor ops when the GPU has them,
// else (or with SAETTA_NO_ACCEL=1) on simdgroup matrices with the same products.
#ifndef SAETTA_DSV41_DENSE_H
#define SAETTA_DSV41_DENSE_H

#include "base.h"
#include "gpu.h"

extern const char dsv41_dense_src[];     // dsv41_dense_common.metal + dsv41_dense.metal
extern const char dsv41_dense_mpp_src[]; // dsv41_dense_common.metal + dsv41_dense_mpp.metal

#define DSV41_DENSE_SMALL_T 8u

// One weight [out][in] of ggml blocks along in: w bound at the tensor's first byte, which is
// 16-byte aligned. in % 256 == 0, out % 64 == 0.
typedef struct {
    sx_arg w;
    DType dtype; // DTYPE_Q5_K or DTYPE_Q8_0
    uint32_t out, in;
} Dsv41Lin;

// From a GGUF pack tensor ([out][in] in Hugging Face order). Errors: "Dsv41DenseType" (not Q5_K
// or Q8_0, or not rank 2), "Dsv41DenseShape" (in % 256, out % 64), "Dsv41DenseAlign" (not 16-byte
// aligned in its file).
Err dsv41_lin(const Gpu *g, const TensorInfo *t, Dsv41Lin *out);

typedef struct {
    sx_pipeline *mv[2][3][4]; // [Q8_0, Q5_K][single, dual, gate-up][pass of 1, 2, 4, 8 tokens]
    sx_pipeline *gather[2];
    sx_pipeline *to_half;
    sx_pipeline *mmp[2]; // prompt matmul on simdgroup matrices
    sx_pipeline *mm[2];  // prompt matmul on the tensor ops; NULL without them
} Dsv41DensePipes;

// Errors: "CompileFailed". The tensor-op kernels are left NULL when the GPU has none or
// SAETTA_NO_ACCEL=1 (gpu_pipeline's "AccelDisabled").
Err dsv41_dense_init(Gpu *g, Dsv41DensePipes *p);

// y[t][n] = W x[t] for t < T (any T, passes of up to 8). x f32 rows ldx floats apart (ldx % 4 ==
// 0, 16-byte aligned); rows n of group n / rpg read x[t][(n / rpg) in ..] (wo_a: rpg = out /
// groups, ldx = groups * in; else rpg = out); y rows ldy floats apart. rpg % 8 == 0.
void dsv41_encode_mv(const Dsv41DensePipes *p, sx_cmd *c, const Dsv41Lin *l, sx_arg x, uint32_t ldx, uint32_t rpg,
                     sx_arg y, uint32_t ldy, uint32_t T);
// Two weights of the same type and in on the same x in one dispatch (q_a and kv).
void dsv41_encode_mv_dual(const Dsv41DensePipes *p, sx_cmd *c, const Dsv41Lin *a, const Dsv41Lin *b, sx_arg x,
                          uint32_t ldx, sx_arg ya, uint32_t ldya, sx_arg yb, uint32_t ldyb, uint32_t T);
// h[t][n] = silu(min(g, lim)) * clamp(u, -lim, lim) with g = gate x[t], u = up x[t] (silu(g) u when
// lim <= 1e-6): the shared expert's gate and up with the clamped SwiGLU. Same type and shape.
void dsv41_encode_mv_gateup(const Dsv41DensePipes *p, sx_cmd *c, const Dsv41Lin *gate, const Dsv41Lin *up,
                            float lim, sx_arg x, uint32_t ldx, sx_arg h, uint32_t ldh, uint32_t T);

// y[t][k] = W[ids[t]][k], ggml's exact f32 values (token embeddings); ids int32 [T].
void dsv41_encode_gather(const Dsv41DensePipes *p, sx_cmd *c, const Dsv41Lin *l, sx_arg ids, sx_arg y, uint32_t ldy,
                         uint32_t T);

// xh[t][k] = half(x[t][k]) for k < K (xh rows K apart, x rows ldx apart).
void dsv41_encode_to_half(const Dsv41DensePipes *p, sx_cmd *c, sx_arg x, uint32_t ldx, sx_arg xh, uint32_t K,
                          uint32_t M);

// Y[m][n] = sum_k half(W[n][k]) xh[m][k], m < M: the prompt matmul, on the tensor ops when
// p->mm is set and plain is false, else on simdgroup matrices. xh half rows ldx apart (ldx % 4
// == 0), grouped by rpg as dsv41_encode_mv (rpg % 64 == 0); Y rows ldy floats apart.
void dsv41_encode_mm(const Dsv41DensePipes *p, sx_cmd *c, const Dsv41Lin *l, sx_arg xh, uint32_t ldx, uint32_t rpg,
                     sx_arg y, uint32_t ldy, uint32_t M, bool plain);

// The K-split the matvec takes for `rows` rows of in inputs: 1, 2 or 4 simdgroups per row tile.
uint32_t dsv41_mv_ks(uint32_t rows, uint32_t in);
// Forces that K-split for every later matvec (1, 2 or 4; 0 restores the choice by shape). For the
// tests and the bench; not thread safe.
void dsv41_dense_force_ks(uint32_t ks);

#endif
