// DeepSeek-V4.1-Flash attention side on the GPU (src/kernels/dsv41_attn.metal): window KV,
// compressor and index keys, indexer scores, top-k and candidate selection, sparse attention
// with the sink. Exact semantics and the scalar reference: src/dsv41_ref_attn.h. Every buffer
// is f32 unless stated.
//
// One layer, a chunk of T rows at positions pos0 .. pos0 + T - 1 (decode: T = 1), in order:
//   dsv41_kv           (kvx [T][512] wkv output, kv_norm [512], cs, kv [T][512], P)        T x 128
//   dsv41_rope_q       (q [T][64][512] wq_b output, in place, cs, P)                (8, T) x 256
//   kv source (layers 2, 8, 14, 20; P.ratio = 1 or 2):
//     dsv41_cmp_rR     (skv, ssc [T][512], state [2][512], comp_norm [512], indexer.attn_k
//                       BF16 [128][512], indexer.k_norm [128], cs, cache [rows][640], P)
//                      n_emit = (pos0 + T) / R - pos0 / R threadgroups of 256 (skip when 0)
//     dsv41_cmp_state  (skv, ssc, state, P), ratio 2 only, after dsv41_cmp_r2          2 x 256
//   index source (2, 8, 14, 20, 24, 28, 32, 36), when some row sees a compressed row:
//     dsv41_rope_iq    (iq [T][32][128] indexer.attn_q_b output, in place, cs, P)   (4, T) x 256
//     dsv41_idx_score  (cache, iq, iwx [T][32] indexer.proj output, mask, scores [T][ls], P;
//                       P.nmask = 0 at 2..20, the candidate source's mask words at 24..36)
//                                                              (ceil(nv_max / 32), T) x 128
//     candidate source (20): dsv41_blockmax (scores, bm [T][ls], P)  (ceil(nb_max / 256), T) x 256
//                            dsv41_cand (bm, mask [T][nmask], unused, P)               T x 1024
//     dsv41_topk       (scores, idx [T][cap], cnt [T], P)                              T x 1024
//   dsv41_attn_scores  (q, ring [128][512], kv, cache, idx, cnt, sc [T][64][640], P) (10, 4, T) x 128
//   dsv41_attn_pv      (sc, ring, kv, cache, idx, cnt, attn_sinks [64], cs, o [T][64][512], P)
//                                                                                (8, 4, T) x 128
//   dsv41_kv_store     (kv, ring, P)                                          min(T, 128) x 128
// Layers that are not a kv or index source pass their source's cache, idx and cnt. P.ratio = 0
// (layers 0, 1) attends to the window only (idx, cnt unread). nv(p) = (p + 1) / ratio rows are
// visible to the query at p; nb = ceil(nv / 8) candidate blocks; nmask >= ceil(nb_max / 32);
// ls >= nv_max (and >= nb_max); cap >= 512. The cs table holds positions from rope_pos0 to
// pos0 + T - 1 with rope_pos0 <= pos0 - 1 at a ratio-2 compressor (its first row may start
// there): yarn for compressed layers (P.ratio != 0), plain for ratio 0. Window rows before pos0
// come from the ring, the chunk's own from kv, so the ring is written after the attention.
// The indexer of a long chunk can be run on sub-blocks of rows (pos0 and the buffer offsets
// moved), to bound the scores scratch at rows x ls floats.
#ifndef SAETTA_DSV41_ATTN_H
#define SAETTA_DSV41_ATTN_H

#include <stdio.h>

#include "base.h"
#include "dsv41_ref_attn.h"
#include "qgen.h"

// src/kernels/dsv41_attn.metal, NUL terminated.
extern const char dsv41_attn_src[];

// The kernels' constant Dsv41AttnP.
typedef struct {
    uint32_t pos0;      // position of row 0
    uint32_t T;         // rows
    uint32_t rope_pos0; // position of row 0 of the cs table
    uint32_t ratio;     // 0 (window only), 1 or 2
    uint32_t ls;        // row stride of the indexer scores scratch (floats)
    uint32_t nmask;     // words per candidate mask row; dsv41_idx_score: 0 = no mask
    uint32_t cap;       // row stride of the index lists (entries)
    uint32_t pad;
} Dsv41AttnP;

// cs [n][32][2] floats: cos and sin of pos * freq_i (f64, rounded once) for positions pos0 ..
// pos0 + n - 1; yarn for the compressed layers.
void dsv41_rope_table(bool yarn, uint32_t pos0, size_t n, float *cs);

// The microbenchmark in `saetta qgen-bench` (SAETTA_QGEN_BENCH=dsv41 alone): one decode step
// (T = 1) of each layer kind at 4K, 32K and 128K tokens of context, GPU time per layer, the
// bytes each must read and their rate against B_gpu (docs/ceiling.md), and the sum over the
// 40 layers.
Err dsv41_attn_bench(QgenCtx *x, FILE *out);

#endif
