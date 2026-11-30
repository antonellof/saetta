// DeepSeek-V4.1-Flash routed experts on the GPU (src/kernels/dsv41_moe.metal): decode and
// verification chunks of up to 8 tokens on the GGUF's IQ1_M, IQ2_XXS and IQ2_XS expert tensors,
// read in place. Scalar reference in dsv41_ref_iq.h.
//
// Dispatches, per chunk of T tokens with 6 (expert id, route weight) pairs per token; <type> is
// "iq1_m", "iq2_xxs" or "iq2_xs" (gate and up share one, down's may differ):
//   dsv41_gate_up_<type>[_t1] (gate, up, x, ids, h, T)   grid (DSV41_MOE_INTER / 8, 6 T), 64 threads
//   dsv41_down_<type>[_t1]    (down, h, ids, rw, y, T)   grid (DSV41_MOE_DIM / 16), 128 threads
// gate, up and down are the layer's three tensors bound at their first byte; x [T][dim] and y
// [T][dim] f32, ids [T][6] u32 (distinct within a token), rw [T][6] f32, h [6 T][inter] f32. The _t1
// kernels take T = 1 only; the others any T in 1..8 (each distinct expert of the chunk read once).
//   dsv41_dequant_<type>      (blocks, y, n)             grid (n / 8), 64 threads: ggml's weights
#ifndef SAETTA_DSV41_MOE_H
#define SAETTA_DSV41_MOE_H

#include "base.h"

// src/kernels/dsv41_iq_grids.metal + src/kernels/dsv41_moe.metal, NUL terminated.
extern const char dsv41_moe_src[];

// The shapes the kernels are compiled for (the pack's expert_feed_forward_length and
// embedding_length, top-6 routing, 192 kept experts).
#define DSV41_MOE_DIM 5120u
#define DSV41_MOE_INTER 2304u
#define DSV41_MOE_TOPK 6u
#define DSV41_MOE_MAXT 8u
#define DSV41_MOE_EXPERTS 192u

// Kernel names for a ggml type id (DSV41_IQ1_M, DSV41_IQ2_XXS, DSV41_IQ2_XS of dsv41_ref_iq.h):
// which is "gate_up", "down" or "dequant"; t1 picks the single-token variant. Writes NUL
// terminated into buf (cap >= 32); false for another type.
bool dsv41_moe_kernel(uint32_t type, const char *which, bool t1, char *buf, size_t cap);

// Bytes of one expert's matrix: gate or up (down false) or down, for type.
size_t dsv41_moe_expert_bytes(uint32_t type, bool down);

#endif
