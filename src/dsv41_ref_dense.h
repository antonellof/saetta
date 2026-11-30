// Scalar references of DeepSeek-V4.1's dense linears on ggml Q5_K / Q8_0 weights
// (src/kernels/dsv41_dense*.metal, host in dsv41_dense.h).
//
// Dequantization is ggml-quants.c dequantize_row_q5_K / dequantize_row_q8_0 (llama.cpp 9197945,
// MIT, Copyright (c) 2023-2026 The ggml authors) with each product and difference rounded to f32
// (this build's -ffp-contract=off; numpy and gguf-py, which the oracle tools/ref_dsv41.py matches
// bit for bit, round the same way). The linears accumulate in f64.
#ifndef SAETTA_DSV41_REF_DENSE_H
#define SAETTA_DSV41_REF_DENSE_H

#include "base.h"
#include "safetensors.h"

// Bytes of one row of `in` values of dtype (DTYPE_Q5_K or DTYPE_Q8_0; in a multiple of the block).
size_t dsv41_row_bytes(DType dtype, size_t in);

// The in values of one row (ggml's exact f32 values).
void dsv41_ref_dequant_row(DType dtype, const uint8_t *row, size_t in, float *out);

// y[t][n] = sum_k W[n][k] x[t][k] in f64 for t < T, rows n in [n_lo, n_hi); W [N][K] of dtype at
// w; rows of group n / rpg read x[t][(n / rpg) K + k] (rpg = N when ungrouped); x rows ldx floats
// apart, y rows ldy doubles apart. scratch: K floats.
void dsv41_ref_linear(DType dtype, const uint8_t *w, size_t N, size_t K, size_t rpg, const float *x, size_t ldx,
                      size_t T, size_t n_lo, size_t n_hi, double *y, size_t ldy, float *scratch);

// The same with the weights and inputs rounded to half first (the prompt matmuls' products:
// half(w) half(x), exact in f64).
void dsv41_ref_linear_half(DType dtype, const uint8_t *w, size_t N, size_t K, size_t rpg, const float *x, size_t ldx,
                           size_t T, size_t n_lo, size_t n_hi, double *y, size_t ldy, float *scratch);

// silu(min(g, lim)) * clamp(u, -lim, lim) in f64 (silu(g) u when lim <= 1e-6), ggml_swiglu_clamp
// as the oracle applies it.
double dsv41_ref_swiglu(double g, double u, double lim);

#endif
