// DeepSeek-V4.1-Flash routed experts: scalar reference of the IQ1_M, IQ2_XXS and IQ2_XS blocks and
// of the expert FFN (src/kernels/dsv41_moe.metal is checked against it by src/test/dsv41_moe.c).
//
// Dequantization is ggml's (llama.cpp ggml/src/ggml-quants.c dequantize_row_iq1_m,
// dequantize_row_iq2_xxs, dequantize_row_iq2_xs at 9197945, MIT, copyright the ggml authors), bit
// for bit: the same f32 operations in the same order, on the same grids
// (src/kernels/dsv41_iq_grids.metal).
//
// The FFN follows llama.cpp's DEEPSEEK41 graph (src/llama-graph.cpp build_moe_ffn): per selected
// expert e of a token, g = gate_e x and u = up_e x, h_e = silu(min(g, 10)) * clamp(u, -10, 10)
// (ggml_swiglu_clamp), d_e = down_e h_e, and the token's output y = sum over e in slot order of
// d_e * w_e (ggml_mul by the route weights after the down projection, then ggml_add of the slot
// views in order). The dot products here sum in f64 and round once to f32; the activation and the
// weighted sum are f32, as ggml computes them.
#ifndef SAETTA_DSV41_REF_IQ_H
#define SAETTA_DSV41_REF_IQ_H

#include "base.h"

// ggml type ids of the three expert formats.
enum { DSV41_IQ2_XXS = 16, DSV41_IQ2_XS = 17, DSV41_IQ1_M = 29 };

// Bytes per block of 256 weights (66, 74, 56); 0 for another type.
size_t dsv41_iq_block_bytes(uint32_t type);
// "iq1_m", "iq2_xxs", "iq2_xs", or NULL.
const char *dsv41_iq_name(uint32_t type);

// n weights (a multiple of 256) from n / 256 consecutive blocks of type.
void dsv41_iq_dequant(uint32_t type, const uint8_t *blocks, float *y, size_t n);

// One expert's three matrices (the expert's slice of each GGUF tensor): gate and up are
// [inter][dim] rows of dim / 256 blocks of gu_type, down [dim][inter] of dn_type.
typedef struct {
    const uint8_t *gate, *up, *down;
    uint32_t gu_type, dn_type;
} Dsv41Expert;

// h[inter] = silu(min(gate x, 10)) * clamp(up x, -10, 10), x [dim].
void dsv41_gate_up_ref(const Dsv41Expert *e, const float *x, float *h, size_t dim, size_t inter);
// d[dim] = down h, h [inter] (one expert, before its route weight).
void dsv41_down_ref(const Dsv41Expert *e, const float *h, float *d, size_t dim, size_t inter);
// The prompt matmul's products (src/kernels/dsv41_moe_mpp.metal, dsv41_moe.metal dsv41_pf_*): as
// the two above with every weight (ggml's f32 value) and every input rounded to half first, round
// to nearest even; the sums still in f64, rounded once to f32. h is not rounded (the kernels store
// it in half: compare in half ulps).
void dsv41_gate_up_ref_half(const Dsv41Expert *e, const float *x, float *h, size_t dim, size_t inter);
void dsv41_down_ref_half(const Dsv41Expert *e, const float *h, float *d, size_t dim, size_t inter);
// y[dim] = sum over k < n, in order, of d[k][i] * w[k], each product and each sum rounded to f32
// (starting from 0 + d[0] * w[0]).
void dsv41_wsum_ref(const float *const *d, const float *w, size_t n, float *y, size_t dim);

// Test and bench data: finds tensor name in a GGUF file (v3), giving its ggml type, its byte
// offset in the file and its size in bytes for the expert types above (0 for other types).
// Errors: "OpenFailed", "GgufBadFile", "GgufMissingTensor".
Err dsv41_gguf_find(const char *path, const char *name, uint32_t *type, uint64_t *offset, uint64_t *bytes);
// The same over the pack's shards 2 to 5 in $SAETTA_DSV41_GGUF (a directory), default
// <$SAETTA_MODELS or ~/Models>/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF/IQ2_XXS;
// the shard's path goes to path. False when no shard holds the tensor's bytes (absent, or a shard
// still being downloaded and shorter than offset + bytes).
bool dsv41_gguf_locate(const char *name, char *path, size_t cap, uint32_t *type, uint64_t *offset, uint64_t *bytes);

#endif
