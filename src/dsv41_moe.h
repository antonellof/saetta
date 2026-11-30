// DeepSeek-V4.1-Flash routed experts on the GPU (src/kernels/dsv41_iq_dec.metal, dsv41_moe.metal,
// dsv41_moe_mpp.metal) on the GGUF's IQ1_M, IQ2_XXS and IQ2_XS expert tensors, read in place.
// Scalar reference in dsv41_ref_iq.h.
//
// One call computes, for T tokens with 6 (expert id, route weight) pairs each,
//   y[t] = sum over k = 0..5, in slot order, of (down_e h) * rw[t][k],
//   h = silu(min(gate_e x[t], 10)) * clamp(up_e x[t], -10, 10), e = ids[t][k]
// (dsv41_moe_encode). By T:
//   T = 1        the decode kernels (dsv41_gate_up_<type>_t1, dsv41_down_<type>_t1), f32 throughout
//   T 2..32      expert-major chunk kernels, f32 throughout: each expert's weights are read and
//                decoded once for the (up to 4 per pass) tokens that chose it
//   T > 32       the prompt matmul: weights decoded exactly and rounded once to half in the tile,
//                half x and h, f32 sums and output; on the tensor ops when the GPU has them and
//                plain is false, else on simdgroup matrices
// The T > 1 paths route on the GPU: per expert its (token, slot) pairs in order and a compact
// table of non-empty tiles, dispatched indirectly (no host round trip).
//
// Kernel names for the tests: dsv41_moe_kernel.
#ifndef SAETTA_DSV41_MOE_H
#define SAETTA_DSV41_MOE_H

#include "base.h"
#include "gpu.h"

// src/kernels/dsv41_iq_grids.metal + dsv41_iq_dec.metal + dsv41_moe.metal, NUL terminated.
extern const char dsv41_moe_src[];
// src/kernels/dsv41_iq_grids.metal + dsv41_iq_dec.metal + dsv41_moe_mpp.metal (tensor ops).
extern const char dsv41_moe_mpp_src[];

// The shapes the kernels are compiled for (the pack's expert_feed_forward_length and
// embedding_length, top-6 routing, 192 kept experts).
#define DSV41_MOE_DIM 5120u
#define DSV41_MOE_INTER 2304u
#define DSV41_MOE_TOPK 6u
#define DSV41_MOE_EXPERTS 192u
// Largest T of the f32 chunk kernels; above it the prompt matmul.
#define DSV41_MOE_SMALL_T 32u
// Largest T of one call (the routing kernel's lists are [192][T]).
#define DSV41_MOE_MAX_T 4096u

// Kernel names for a ggml type id (DSV41_IQ1_M, DSV41_IQ2_XXS, DSV41_IQ2_XS of dsv41_ref_iq.h):
// which is "gate_up", "down" or "dequant"; t1 picks the single-token variant. Writes NUL
// terminated into buf (cap >= 32); false for another type.
bool dsv41_moe_kernel(uint32_t type, const char *which, bool t1, char *buf, size_t cap);

// Bytes of one expert's matrix: gate or up (down false) or down, for type.
size_t dsv41_moe_expert_bytes(uint32_t type, bool down);

// One layer's routed experts: the three tensors bound at their first byte (8-byte aligned), gate
// and up of gu_type, down of dn_type.
typedef struct {
    sx_arg gate, up, down;
    uint32_t gu_type, dn_type;
} Dsv41MoeW;

typedef struct {
    // [IQ1_M, IQ2_XXS, IQ2_XS]
    sx_pipeline *gu1[3], *dn1[3]; // T = 1
    sx_pipeline *gum[3], *dnm[3]; // T 2..32
    sx_pipeline *gup[3], *dnp[3]; // prompt matmul on simdgroup matrices
    sx_pipeline *gux[3], *dnx[3]; // prompt matmul on tensor ops; NULL without them
    sx_pipeline *route, *tiles, *combine, *to_half;
} Dsv41MoePipes;

// Compiles every kernel (all three types). The tensor-op kernels are left NULL when the GPU has
// none or SAETTA_NO_ACCEL=1. Errors: "CompileFailed".
Err dsv41_moe_init(Gpu *g, Dsv41MoePipes *p);

// Scratch bytes a call with T tokens needs (0 for T <= 1: the decode kernels take h from the
// caller, see below). T <= DSV41_MOE_MAX_T. Layout (each part 256-byte aligned):
//   T 2..32: lists [192][T] u32, cnt [192], tiles [192] uint4, grids [8] u32, h [6 T][2304] f32,
//            yd [6 T][5120] f32
//   T > 32:  the same with h half, tiles [min(6 T, 6 T / 32 + 192)], and xh [T][5120] half
//            (unused when the caller passes xh)
// About 5.7 MB at T = 32, 83 MB at 512, 331 MB at 2048, 662 MB at 4096 (yd is 503 MB of it).
size_t dsv41_moe_scratch_bytes(uint32_t T);

// Stages of a call, for the bench (dsv41_moe_encode_parts); encode runs all of them.
enum { DSV41_MOE_ROUTE = 1, DSV41_MOE_GATE_UP = 2, DSV41_MOE_DOWN = 4, DSV41_MOE_COMBINE = 8, DSV41_MOE_HALF = 16 };

// y [T][5120] f32 (overwritten) = the routed experts of x [T][5120] f32 for ids [T][6] u32
// (distinct within a token, each < 192) and rw [T][6] f32. Arrays 16-byte aligned, rows dense.
// xh: x already in half [T][5120] (used for T > 32 instead of converting x; pass {0} otherwise).
// scratch: a buffer of at least dsv41_moe_scratch_bytes(T) bytes from byte off (256-aligned),
// for T > 1; T = 1 needs h1, an f32 [6][2304] buffer argument (ignored for T > 1). plain: the
// simdgroup prompt matmul even when tensor ops exist. Encodes T = 1: 2 dispatches; T 2..32: 5;
// T > 32: 6 (or 5 with xh).
void dsv41_moe_encode(const Dsv41MoePipes *p, sx_cmd *c, const Dsv41MoeW *w, sx_arg x, sx_arg xh, sx_arg ids,
                      sx_arg rw, sx_arg y, uint32_t T, sx_buffer *scratch, size_t off, sx_arg h1, bool plain);
// The same with only the stages in parts (a DSV41_MOE_* mask), T > 1. The stages read what the
// earlier ones left in scratch.
void dsv41_moe_encode_parts(const Dsv41MoePipes *p, sx_cmd *c, const Dsv41MoeW *w, sx_arg x, sx_arg xh, sx_arg ids,
                            sx_arg rw, sx_arg y, uint32_t T, sx_buffer *scratch, size_t off, bool plain, unsigned parts);

// Scratch parts of a call with T tokens (byte offsets from off), for the tests.
typedef struct {
    size_t lists, cnt, tiles, grids, h, yd, xh, total;
} Dsv41MoeScratch;
Dsv41MoeScratch dsv41_moe_scratch(uint32_t T);

#endif
