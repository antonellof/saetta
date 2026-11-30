// Scalar references for the DeepSeek-V4.1-Flash attention-side kernels
// (src/kernels/dsv41_attn.metal): the window KV row, RoPE of the query heads, the KV
// compressor with its index key, the indexer scores, the top-k and candidate selections and
// the sparse attention with the per-head sink, for one position at a time, in float64.
//
// Written from the semantics of llama.cpp's DEEPSEEK41 graph as tools/ref_dsv41.py (saetta's
// float64 oracle) states them: llama.cpp at 9197945, src/models/deepseek41.cpp
// build_attention41 and its compressor, indexer and candidate code, src/llama-kv-cache-dsv4.cpp,
// ggml rope_yarn (MIT, Copyright (c) 2023-2026 The ggml authors). No q head norm, no
// Hadamard, no FP8 or FP4 simulation: llama.cpp does none of them for this architecture.
//
// Inputs are the f32 values the kernels read (projection outputs, weights as f32 or BF16 bits);
// every intermediate is f64, so a kernel is compared against the exact value of its own inputs.
#ifndef SAETTA_DSV41_REF_ATTN_H
#define SAETTA_DSV41_REF_ATTN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    DSV41A_NH = 64,                     // query heads, one shared KV head (K = V)
    DSV41A_HD = 512,                    // head dim
    DSV41A_RD = 64,                     // rope dims, the last 64 of a head
    DSV41A_NPAIR = DSV41A_RD / 2,       // 32 rotation pairs (interleaved, ggml NORM mode)
    DSV41A_WIN = 128,                   // window: keys p - 127 .. p, ring of 128 slots
    DSV41A_IXH = 32,                    // indexer heads
    DSV41A_IXD = 128,                   // indexer head dim (rope on its last 64)
    DSV41A_ROW = DSV41A_HD + DSV41A_IXD, // compressed row: [latent 512 | index key 128]
    DSV41A_TOPK = 512,                  // indexer top-k
    DSV41A_CBS = 8,                     // candidate block size
    DSV41A_CTOPK = 2048,                // candidate blocks kept
    DSV41A_LMAX = DSV41A_WIN + DSV41A_TOPK, // longest key list of a query (640)
};
#define DSV41A_EPS 1e-20      // attention.layer_norm_rms_epsilon (f32 9.9999997e-21 in the GGUF)
#define DSV41A_RBASE 10000.0  // rope.freq_base, ratio-0 layers, no YaRN
#define DSV41A_CBASE 160000.0 // attention.compress_rope_freq_base, compressed layers, YaRN
#define DSV41A_YARN_FACTOR 16.0
#define DSV41A_YARN_ORIG 65536.0
#define DSV41A_YARN_BETA_FAST 32.0
#define DSV41A_YARN_BETA_SLOW 1.0

// Frequency of pair i (theta = pos * freq): base^(-2i/64), and with YaRN (compressed layers)
// times (1/16) (1 - ramp) + ramp, ramp = 1 - clamp((i - low) / max(0.001, high - low), 0, 1),
// (low, high) the truncated correction dims (15, 25). mscale is 1: attn_factor cancels
// YaRN's magnitude factor (llama.cpp models.h dsv4_rope_attn_factor).
void dsv41r_rope_freqs(bool yarn, double freqs[DSV41A_NPAIR]);
void dsv41r_yarn_corr(double *low, double *high);
// Rotates the 32 interleaved pairs of x[0..63] by pos * freq (inverse: the conjugate).
void dsv41r_rope(double *x, double pos, bool yarn, bool inverse);

// KV row: kv = rope(rms(x) * w) on the last 64 dims, at position pos. x [512] the wkv output.
void dsv41r_kv(const float *x, const float *w, uint32_t pos, bool yarn, double out[DSV41A_HD]);
// One compressed row from the ratio (1 or 2) state rows of positions j*ratio .. j*ratio +
// ratio - 1: kv[r], sc[r] [512] (compressor kv and gate outputs; sc unused at ratio 1).
// lat = rms(sum_r softmax_r(sc)[c] kv[r][c]) normw; ik = rms(ak . lat) knorm with ak BF16
// [128][512]; both roped at pos0 = j*ratio (yarn), lat on dims 448..511, ik on 64..127.
void dsv41r_cmp_row(const float *const *kv, const float *const *sc, uint32_t ratio, const float *normw,
                    const uint16_t *ak, const float *knorm, uint32_t pos0, double row[DSV41A_ROW]);
// Indexer scores of one query: iq [32][128] the attn_q_b output (roped here at pos, yarn), iwx
// [32] the proj output; ik row s at ik + s * stride (128 values). score[s] = sum_h relu(iq_h .
// ik_s) iwx_h / sqrt(128 * 32), s < nv.
void dsv41r_idx_scores(const float *iq, const float *iwx, uint32_t pos, const double *ik, size_t stride, size_t nv,
                       double *score);
// The k largest of the finite values s[0..n), ties to the lower index, in ascending index order;
// returns their count (min(k, finite values)).
size_t dsv41r_topk(const double *s, size_t n, size_t k, int32_t *out);
// Candidate stage of one query over its nv scores: nb = ceil(nv / 8) block maxima (the last
// block padded with -inf), the block of row nv - 1 pinned (+inf); keep[b] = 1 for the top 2048
// blocks (ties to the lower index), or every block when nb <= 2048.
void dsv41r_candidates(const double *score, size_t nv, uint8_t *keep);
// The same on f32 scores (the GPU's own, to check the selection kernels exactly).
size_t dsv41r_topk_f(const float *s, size_t n, size_t k, int32_t *out);
void dsv41r_candidates_f(const float *score, size_t nv, uint8_t *keep);

// Sparse attention of one query: q [64][512] the wq_b output (roped here at pos), keys[j] (512
// values) for the L keys, sink [64]. o_h = sum_j p_hj k_j / (sum_j p_hj + exp(sink_h - m)),
// p_hj = exp(q_h . k_j / sqrt(512) - m); then the conjugate rope on the last 64 dims of each
// head at pos. o [64][512].
void dsv41r_attn(const float *q, uint32_t pos, bool yarn, const double *const *keys, size_t L, const float *sink,
                 double *o);

#endif
