// Numerical tolerances for engine tests. Each value records the measurement behind it.
#ifndef SAETTA_TOLERANCES_H
#define SAETTA_TOLERANCES_H

// Quantized matvec, GPU against the scalar f64-accumulated reference, max error
// relative to the largest output. Measured 1.5e-6 (4-bit) and 1.7e-6 (8-bit) on
// layer 0 of the MLX pack, 2026-11-14; f32 summation order only.
#define TOL_QMATVEC_REL 1e-5f // f32

// Residual streams after each layer, engine (f32) against a numpy reference (f64), max error
// relative to the largest |value| of that vector. Measured 1.1e-6 to 5.9e-6 over the 48
// layers on the golden prompt, 2026-11-14 (CPU small ops, GPU f32 matvecs); about 8x headroom.
#define TOL_LAYER_REL 5e-5f // f32
// Logits at the dumped positions, same measure. Measured 1.2e-6.
#define TOL_LOGITS_REL 5e-5f // f32
// Greedy argmax may differ only where the reference's top-1 minus top-2 logit is below this.
#define TOL_ARGMAX_MARGIN 0.05 // f64

// Prefill matmul (qmm), GPU against the scalar f64 reference per token, max error relative
// to the largest output. Measured 1.8e-6 (4-bit, in 2560), 2.6e-6 (8-bit), 1.3e-5 on the
// 10240-wide hyper-connection inject (4 outputs; qmatvec 3.4e-6 there: qmm rounds each
// dequantized weight to f32 before the product), 2026-11-14.
#define TOL_QMM_REL 5e-5f // f32
// QSA indexer scores of prompt chunks from half pairs on the accelerators (ix_score_mma) against
// f64, relative to the sum of |q_e k_e| over the four heads: f32-level, as the f32 kernel.
#define TOL_IX_SCORE_REL 1e-6 // f64

// Accelerator prefill (half inputs to the 4-bit matmuls), against the numpy reference on the golden
// prompt. The gate is the output distribution: KL(ref || engine) of the last token, nats
// (measured 2.6e-5, 2026-11-15), plus equal top-1. The per-layer residual bound only catches
// gross bugs: half-precision drift grows with depth and peaks at layers 30-31 (measured 7.7e-2;
// layer 0 at 4.1e-4), the same layers where the exact path has its largest error.
#define TOL_PREFILL_FAST_KL 1e-3 // f64
// The f16-KV decode check of a dense or Ornith golden longer than this many tokens gates on the last
// KL (TOL_PREFILL_FAST_KL) and reports greedy flips instead of failing on them: on golden-ornith-35b-long
// one flip at position 5027 of 5214 (reference margin 0.0764) comes from the f16 KV rounding alone (the
// f32-KV decode matches 5214 of 5214, KL 5.3e-7). Shorter goldens and the exact checks stay strict.
#define TOL_F16_DECODE_ARGMAX_MAX_TOKENS 2048
#define TOL_PREFILL_FAST_LAYER_REL 0.2f // f32

// Batched decode (model_step_batch) against model_step, max |error| of a logits row relative to its
// largest |logit|, with the greedy argmax equal on every row (src/test/batch.c, which prints the
// basis below in each run). The batch rows run the kernels of a verification chunk, whose rows the
// speculative path already accepts in place of decode's. Measured on Qwen4-35B-A3B, 2026-12-05, 4
// conversations of 23 to 3,100 tokens, 128 greedy steps each: most rows differ by about 1e-5, but at
// some steps a 1e-5 difference in the recurrent state or KV grows to percents (and the state carries
// it on): verification chunks of 4 and 8 against model_step reached 0.0675 (accelerated path; 11 of
// 512 rows past 1e-3) and 0.149 (SAETTA_NO_ACCEL=1, whose prompt state differs; 140 rows past 1e-3);
// model_step continuing from a state the batch advanced 64 steps reached 0.144 against model_step
// throughout, with the same kernels. The batch: 0.0675 at most (B = 1 from the prompt's state:
// 3.7e-5), 0.149 with SAETTA_NO_ACCEL=1, argmax equal on all 1,792 rows in both. The bound is about
// 1.7x the verification chunks' largest; argmax equality is the sharp check (a lane reading another
// lane's rows changes the text at once).
#define TOL_BATCH_LOGITS_REL 0.25 // f64
// A batch row may pick another greedy token than model_step only at a near-tie: model_step's logit of
// its own pick less its logit of the batch's pick at most TOL_BATCH_ARGMAX_MARGIN (logits). Measured
// 2026-12-05 (Qwen4-35B-A3B, the same 4 conversations): one row of 512 changes pick, conversation 1 step
// 127, with model_step's top two 17.970 / 17.895 (margin 0.076); the verification chunks the speculative
// path accepts change pick on the same row (511 of 512 equal, the same 0.173 largest error). The bound
// is about 2.6x that margin; a lane reading another lane's rows moves logits by whole units.
#define TOL_BATCH_ARGMAX_MARGIN 0.2 // f32 logits

// Run-time LoRA (src/kernels/lora.metal: down t = A x, up y += scale * B t, f16 weights, f32
// accumulation), GPU against the scalar f64 reference, max error relative to the largest output.
// Measured 2026-11-20 on random f16 weights in [-1, 1): down 2.2e-7 (T <= 8, tree sum) and
// 4.7e-6 (lora_mm, in 17408 summed in one accumulator), up 5.3e-7; f32 summation order only.
// The same bound as TOL_QMM_REL (about 10x headroom on the matmul path).
#define TOL_LORA_REL 5e-5f // f32

// DeepSeek-V4-Flash mHC, norm and router kernels (src/kernels/dsv4_hc.metal) against the
// scalar references (src/dsv4_ref_hc.c) on random data, 2026-11-20 (src/test/dsv4_hc.c).
// Mixes (16384-wide f32 dot, 8 slices of tree sums) against f64, relative to the largest:
// measured 5.6e-7.
#define TOL_DSV4_MIX_REL 5e-6f // f32
// pre/post/comb from the GPU's own mixes, absolute (values in [0, 2]): measured 6.3e-8 (exp
// and divide ulps only, including the 1000x-scaled and peaked Sinkhorn inputs).
#define TOL_DSV4_SPLIT_ABS 1e-6f // f32
// The same from the f64 mixes, on the well-conditioned configurations: measured 1.3e-7.
#define TOL_DSV4_SPLIT_E2E_ABS 2e-6f // f32
// BF16 outputs (block input, norms, hc_post): each within one BF16 step of the reference,
// and at most this fraction not identical. Measured 2.4e-4 (one value in 4096, an f32 ulp of
// pre crossing a rounding boundary); 0 with identical inputs (hc_post, rmsnorm).
#define TOL_DSV4_BF16_FRAC 2e-3f // f32
// Router logits (BF16 weights, f32 x) against f64, and routing weights: measured 9.8e-8 and
// 1.4e-7 relative to the largest.
#define TOL_DSV4_ROUTER_REL 2e-6f // f32
// DeepSeek-V4-Flash routed experts (src/kernels/dsv4_moe.metal), GPU against src/dsv4_ref.c.
// The reference rounds g, u, h and each expert's down output to bf16 (and h to e4m3 after
// act_quant); a different f32 summation order breaks a rounding tie the other way now and then,
// which moves that value by one bf16 ulp (2^-7 relative at most). Each stage is checked on the
// GPU's own input (src/test/dsv4_moe.c), so one flip stays one flip:
// - STAGE_REL: max |error| relative to the largest |value| of the vector, for h and the summed
//   down output y: two bf16 ulps of the largest value (2^-6). Measured 2026-11-20, random FP4
//   experts, T = 1, 3, 8: 3.2e-3 (h), 1.9e-3 (y).
// - DIFF_FRAC: share of values not bit-identical. Measured 2.7e-3 (h at T = 1; most are values
//   below 2^-118 that the GPU flushes to zero, which quantize to the same e4m3 zero), 6e-4 (y).
// - E2E_REL: y end to end, where an e4m3 code of hq may also differ (2 of 135168 codes in the
//   measurement): measured 1.9e-3; bound 3e-2.
// act_quant (x and h) has no tolerance: it is bit-exact.
#define TOL_DSV4_STAGE_REL 0.015625 // f64
#define TOL_DSV4_DIFF_FRAC 1e-2     // f64
#define TOL_DSV4_E2E_REL 3e-2       // f64
// DeepSeek-V4.1-Flash routed experts (src/kernels/dsv41_moe.metal, IQ1_M / IQ2_XXS / IQ2_XS blocks),
// GPU against src/dsv41_ref_iq.c (f64 dot products): max |error| relative to the largest |value|
// of h and of the summed down output y (on the GPU's h, and end to end). f32 summation order only;
// the dequantization itself is bit-exact (no tolerance). Measured 2026-11-30 (src/test/dsv41_moe.c,
// T = 1, 3, 8): random blocks 1.7e-6 (h), 2.2e-7 (y), 3.9e-7 (end to end); the pack's experts of
// layers 0, 7, 10, 11, 17, 23, 38, 39 (all eight type combinations) at most 3.5e-7. About 6x headroom.
#define TOL_DSV41_MOE_REL 1e-5 // f64
// The same kernels' chunks of 2 to 32 tokens (f32 throughout) are held to TOL_DSV41_MOE_REL as well:
// measured 2026-11-30 at most 2.1e-6 (h, random blocks) and 3.8e-7 (the pack's eight combinations).
// The routed-expert prompt matmul (T > 32; src/kernels/dsv41_moe_mpp.metal on tensor ops and
// dsv41_moe.metal dsv41_pf_* on simdgroup matrices): weights decoded exactly and rounded once to
// half, half x, h stored in half, f32 sums. Measured 2026-11-30 (src/test/dsv41_moe.c, T = 33 and
// 200, random blocks and the pack's eight type combinations, both paths), max error relative to
// the largest |value| of each pair or token:
// h against the half products (f64 sums of half(w) half(x)): the rounding of h to half, at most
// 2^-11 = 4.9e-4; measured 4.7e-4. About 2x headroom.
#define TOL_DSV41_MOE_MM_H_REL 1e-3 // f64
// Per-pair down outputs and y on the GPU's own h against the same half products: f32 summation
// order only; tensor ops 1.5e-6, simdgroup 2.6e-6. The same bound as TOL_DSV41_DENSE_MM_REL (19x).
#define TOL_DSV41_MOE_MM_REL 5e-5 // f64
// y end to end against the exact f64 FFN (f32 x, ggml's f32 weights, f32 h): 9.0e-4 on random
// blocks, 7.4e-4 on the pack (h alone: 5.5e-3 random, 1.2e-3 pack). The same bound as
// TOL_DSV41_DENSE_MM_HALF_REL (about 5.5x headroom).
#define TOL_DSV41_MOE_MM_HALF_REL 5e-3 // f64
// DeepSeek-V4-Flash FP8 linears (src/kernels/dsv4_fp8.metal), GPU against the scalar
// reference on the same activation codes (act_quant is bit-exact), max error relative to the
// largest output. Products of e4m3 codes are exact in f32 and the scales are powers of two, so
// only the summation order differs. Measured 2026-11-20 on random
// weights at the model's shapes, T 1 to 512: 5.4e-7 (matvec and accelerator matmul), 2.6e-6
// (wo_a, f32 inputs of either sign); at most 14 units of 2^-24 sum |terms| per output. The
// same bound as TOL_QMM_REL (about 20x headroom).
#define TOL_DSV4_FP8_REL 5e-5f // f32
// DeepSeek-V4-Flash attention kernels (src/kernels/dsv4_attn.metal) against the scalar
// references (src/dsv4_ref_attn.c) on random data, 2026-11-20 (src/test/dsv4_attn.c). BF16
// outputs; the references sum in f64 where the kernels sum in f32 in another order, so a value
// can sit on the other side of a rounding boundary.
// Query tail (per-head norm, each op BF16, RoPE): every value within one BF16 step, at most this
// fraction not identical. Measured 0 (4 x 64 heads x 512 at 8 position/theta settings).
#define TOL_DSV4_ATTN_Q_FRAC 1e-3 // f64
// KV row (RMSNorm, RoPE, FP8 qdq of the nope dims): fraction not identical, and the largest
// difference relative to the largest value of its 64-block, one e4m3 step (2^-3) when a norm
// output flips across an FP8 rounding or scale boundary. Measured 0 and 0.
#define TOL_DSV4_ATTN_KV_FRAC 1e-3 // f64
#define TOL_DSV4_ATTN_KV_REL 0.125 // f64
// Sparse attention output o (after de-rotation), per row: the largest difference relative to
// the largest |o| of its head, and the fraction of BF16 values not identical. An f32 ulp of a
// score can flip one BF16-rounded probability (2^-8 of that key's weight) and an output
// rounding is one BF16 step (2^-8 relative at the head's max). Measured 5.9e-3 and 8.3e-3 over
// 23 cases (window only, HCA and CSA lists, chunks, logits up to about 180, sinks).
#define TOL_DSV4_ATTN_O_REL 1.5e-2 // f64
#define TOL_DSV4_ATTN_O_FRAC 3e-2 // f64
// RMS of (GPU - reference) over RMS of (plain f64 softmax - reference): the GPU must reproduce
// the blockwise BF16 probability rounding, not just softmax. Measured at most 0.20.
#define TOL_DSV4_ATTN_O_RMS_RATIO 0.5 // f64
// wo_a (BF16 grouped matvec, 4096-wide dots): every value within one BF16 step, at most this
// fraction not identical. Measured 2.4e-4.
#define TOL_DSV4_ATTN_WOA_FRAC 2e-3 // f64
// DeepSeek-V4-Flash indexer scores (src/kernels/dsv4_cmp.metal dsv4_idx_score), GPU against
// src/dsv4_ref_cmp.c. The q . k products run on 8x8 f32 simdgroup matrices, whose accumulation
// order and fusion are the hardware's; the reference sums the 128 products in order. Products
// of FP4 values with power-of-two block scales are exact and so is their sum while the terms
// span less than 2^24, so the two agree unless the scales of one query or key differ widely;
// then one bf16 rounding of q . k can move by one ulp (2^-8 relative), and the head sum by two
// ulps of the largest score at most: REL is 2^-7 of the largest |score|, FRAC the share of
// scores not equal. Measured 2026-11-20 on random keys and queries (positions 11, 4099, 199999;
// up to 3000 keys): 0 differing scores. The compressor kernels have no tolerance: they repeat
// the reference's operations in its order and are checked bit for bit.
#define TOL_DSV4_IDX_SCORE_REL 0.0078125 // f64
#define TOL_DSV4_IDX_SCORE_FRAC 1e-3     // f64
// DeepSeek-V4.1-Flash attention side (src/kernels/dsv41_attn.metal), f32 GPU against the
// float64 references (src/dsv41_ref_attn.c) on random data, 2026-11-30 (src/test/dsv41_attn.c).
// Each is the largest |GPU - reference| relative to the largest |reference| of its row or head;
// the references take the kernels' own f32 inputs, so this is the kernels' f32 arithmetic only.
// Window KV row (RMSNorm, RoPE) and the roped q and iq heads: measured 1.6e-7 (positions up to
// 1,048,007, rows of magnitude 1e-3 to 1e3).
#define TOL_DSV41_ROW_REL 1e-6f // f32
// Compressed rows [latent | index key] (gated pair softmax, two RMSNorms, the 512-wide BF16
// index-key matvec, RoPE), each part against its own largest value: measured 2.3e-7.
#define TOL_DSV41_CMP_REL 1e-6f // f32
// Indexer scores (q . k on 8x8 f32 simdgroup matrices, 32 relu terms), per query against the
// largest |score| of its unmasked rows: measured 1.15e-6.
#define TOL_DSV41_IDX_REL 5e-6f // f32
// Sparse attention output per head (512-wide f32 dots, softmax with the sink, values, inverse
// RoPE): measured 3.3e-6 over window-only, partial-window, ring-wrap, 8- and 130-row chunks and
// 0 to 512 selected rows.
#define TOL_DSV41_ATTN_REL 1.5e-5f // f32
// One layer that is its own kv and index source, ratio 1 and 2, 1,100 positions as prompt chunks
// and decode steps, against the float64 chain from the same projection outputs: measured 2.1e-6.
// A top-512 selection may differ from the reference's only by rows whose reference score is
// within TIE_REL x (largest |score|) of the 512th largest (an f32 near tie); measured: none.
#define TOL_DSV41_CHAIN_REL 1.5e-5f // f32
#define TOL_DSV41_TIE_REL 1e-5f     // f32
// DeepSeek-V4-Flash `saetta verify` (src/verify.c, verify_dsv4), engine against the numpy oracle
// (f64 except where the reference rounds). The model rounds to BF16 after nearly every op and
// quantizes every linear's input to FP8 (3 mantissa bits): an input one BF16 step off flips e4m3
// codes and moves a layer's output by up to about 1e-1, and a free run drifts over 43 layers
// (measured 2026-11-20 on the 24-token golden: layer 18 at 3.5e-1, KL 4.6e-2). So the gates are:
// - forced (golden with every position dumped; each layer from the reference's input streams):
//   max rel error of every layer's streams, worst logits KL(ref||engine), and every argmax
//   outside near ties equal. Measured 2026-11-20 with streamed experts: 24 tokens, worst layer
//   5.8e-2 (layer 18), KL 4.3e-3, argmax 24 of 24; the first 257 tokens of the long prompt,
//   worst layer 1.6e-1 (layer 15; router near ties: at one position rank 6 and 7 differ by
//   5.1e-4 and the engine's f32 sums pick the other expert, which alone moves that layer by
//   8e-2), median per layer 2e-3 to 5e-3, KL 2.2e-3, argmax 256 of 256; prefill streams
//   bit-identical to decode. A wiring error moves a layer by 1 or more.
#define TOL_DSV4_FORCE_LAYER_REL 0.25f // f32
#define TOL_DSV4_FORCE_KL 1e-2         // f64
// - functional (any golden, free run): share of greedy argmax equal to the reference's where its
//   top-1 minus top-2 margin is at least TOL_ARGMAX_MARGIN, gated on goldens with at least
//   TOL_DSV4_AGREE_MIN_POSITIONS such positions (printed only on smaller ones, where one miss in
//   23 is already 95.7%). The bound is what f32 arithmetic allows against the f64 oracle: the
//   oracle itself with its linears and experts in f32 agrees with the f64 oracle at 95.7% (244 of
//   255 on the first 257 tokens of the long prompt, misses at margins up to 1.71). Measured
//   2026-11-20: engine 97.7% on the long golden (2036 of 2083), 93.0% on those 257 tokens; forced
//   100%.
#define TOL_DSV4_ARGMAX_AGREE 0.95 // f64
#define TOL_DSV4_AGREE_MIN_POSITIONS 1000

// DeepSeek-V4.1-Flash `saetta verify` (src/verify.c, verify_dsv41), engine (f32, f32 KV rows)
// against the float64 oracle (tools/ref_dsv41.py in saetta_private). PROVISIONAL: from the first
// measurement (2026-11-30, branch dsv41-fwd), to revisit with the chunked prefill and the golden
// past 16,384 tokens.
// - forced (24-token golden, every layer on the oracle's input streams, lagged pre-mix and
//   experts): worst relative L2 of a layer's output streams 5.3e-7 at layers 0-38 and 5.8e-6 at
//   layer 39 (position 9: its FFN turns an input difference of 5e-7 into 6e-6, measured with the
//   oracle's own f64 FFN; conditioning, not a defect), so 5e-5; logits KL worst 1.1e-12, so 1e-9;
//   every argmax outside near ties equal. A wiring error moves a layer by 1e-2 or more.
#define TOL_DSV41_FORCE_LAYER_REL 5e-5f // f32
#define TOL_DSV41_FORCE_KL 1e-9         // f64
// - replay (every golden: the engine's own streams through every layer and token, on the oracle's
//   experts, so no router flips): worst relative L2 of a layer's streams at the dumped positions
//   and worst logits KL. Measured 1.8e-5 (24 tokens, layer 39 at position 9, as above) and 8.5e-6
//   (1,500 tokens), KL 9.2e-12 on both, so 1e-4 and 1e-9; every argmax outside near ties equal.
//   On the long golden this is the gate of the indexer's scores, the top-512 selection and the
//   window's wrap: injected faults (2026-11-30) fail it with 38 to 40 layers above the bound and KL
//   above 1e-9 (visible rows off by one either way: KL 5.8e-3 and 9.8e-1; 127 window keys instead
//   of 128: KL 2.5e-3). Top-512 ties taken from the higher index pass both goldens (no tie at the
//   512th score in them); the unit tests dsv41_attn_topk and dsv41_attn_cand catch that one.
#define TOL_DSV41_REPLAY_LAYER_REL 1e-4f // f32
#define TOL_DSV41_REPLAY_KL 1e-9         // f64
// - functional (free run on the engine's own experts, as served): greedy argmax agreement outside
//   near ties (TOL_ARGMAX_MARGIN), gated from TOL_DSV41_AGREE_MIN_POSITIONS such positions, and a
//   loose worst KL. Measured 1459 of 1459 on the 1,500-token golden (41 of 41 near ties; KL worst
//   9.2e-12), with 8 of 60,000 router sets different from the oracle's, all at margins under 1e-3
//   and none moving a dumped position. What one flip costs (injected, 2026-11-30): the 6th expert
//   swapped for the 7th at layer 15 of a dumped token (margin 8e-5) moves that token's layers
//   15-39 by 5e-3 to 1.4e-2 (KL 3.2e-9); at layer 1 of token 20 (margin 9e-4) it changes the
//   trajectory: 3,024 router sets differ after it, drift up to 9e-2 at later dumped positions,
//   KL 2.3e-2, argmax 1455 of 1459. So no drift gate here, KL at most 5e-2 (one early flip, with
//   2x), argmax 0.99.
#define TOL_DSV41_ARGMAX_AGREE 0.99 // f64
#define TOL_DSV41_AGREE_MIN_POSITIONS 1000
#define TOL_DSV41_FREE_KL 5e-2 // f64
// DeepSeek-V4.1 chunked prefill (src/dsv41.c prefill_chunks, verify_dsv41's chunk passes at
// 7, 100, 333 tokens and the model's chunk size): the prompt matmuls round inputs and weight
// tiles to half (TOL_DSV41_DENSE_MM_HALF_REL, TOL_DSV41_MOE_MM_HALF_REL), so a chunk agrees with
// decode steps within these bounds, not bit for bit. Measured (golden-dsv41-short / -long):
// forced, each layer on the oracle's inputs: layers 0-38 at most 3.6e-4, layer 39 6.8e-3 at
// position 9 (the position where the oracle's own FFN amplifies a small input difference 12x,
// TOL_DSV41_FORCE_LAYER_REL), logits KL 4.1e-8; replay (own streams, the oracle's experts):
// worst layer 7.1e-3 short (layer 39), 4.1e-3 long (layer 21 at position 1498), KL 4.9e-6 /
// 6.0e-6; against decode steps on the same experts: 7.1e-3 / 4.1e-3, KL 6.0e-6. Every chunk size
// gave the same numbers (rows are computed independently of the chunking). Bounds about 2x the
// worst layer and 3-5x the worst KL.
#define TOL_DSV41_PREFILL_FORCE_LAYER_REL 1.5e-2f  // f32
#define TOL_DSV41_PREFILL_FORCE_KL 2e-7            // f64
#define TOL_DSV41_PREFILL_REPLAY_LAYER_REL 1.5e-2f // f32
#define TOL_DSV41_PREFILL_REPLAY_KL 2e-5           // f64
#define TOL_DSV41_PREFILL_DEC_REL 1.5e-2f          // f32
#define TOL_DSV41_PREFILL_DEC_KL 2e-5              // f64

// Qwen3.8-27B prompt attention on the accelerators (src/kernels/dense_attn.metal attn_fl_6_q8),
// GPU against attn27_ref with the kernel's roundings mirrored (half q, each probability
// rounded to half after the running max of its key step; f64 otherwise), on
// random data (src/test/attn27.c). Per (token, head) row: the largest difference relative to
// the largest |value| of the row. A probability's f32 exp can round to the other half (2^-11
// relative), so this is a few half steps of P, not f32 order. Measured 2026-11-20: at most
// 1.9e-4 over 8 cases (chunks of 9 to 1024 tokens at pos0 0 to 9000, logits std up to about 8);
// against the exact f64 softmax 3.6e-3 (half q at the largest logits), where verify's prefill
// KL gate applies.
#define TOL_ATTN27_REL 1e-3 // f64
// The same kernel against the exact f64 softmax (no mirrored roundings): measured 3.6e-3,
// bounded so a wrong assumption shared by kernel and mirror still fails the test.
#define TOL_ATTN27_EXACT_REL 1e-2


// Inkling 2 Mini kernels (src/kernels/inkling_*.metal) against their scalar references (f32
// values, f64 sums) on random data: max |gpu - ref| / max |ref| per output. f32 sums of up to
// 2304 terms in a different order.
#define TOL_INK_KERNEL_REL 2e-5f // f32
// The f16-cache prompt attention (ink_attn_flash_mma: half Q, K, V and probabilities in the
// simdgroup matrix products, f32 sums) against the f64 reference on the rounded cache.
#define TOL_INK_ATTN_HALF_REL 2e-3f // f32 (measured 4.2e-4)
// Inkling verify: a router whose own top-8 differs from the oracle's where the oracle's 8th - 9th
// biased-score margin exceeds this is a bug, not rounding. f32 rounding of the 48 visits (hidden
// states within about 1e-5 of the oracle) moves router scores by up to about 2e-4: measured one
// flip at margin 1.75e-4 (8329-token golden, token 5392, 256-token prefill chunks, with the tiled
// prompt attention; the earlier kernel had none over 1e-4 at the same visit error); the measured
// near ties are 3e-7 to 1e-6. A golden flipping between 3e-4 and 1e-3 is a finding, not a reason
// to widen this.
#define TOL_INK_ROUTE_MARGIN 3e-4f // f32
// A rare flip above that margin is rounding on long goldens (state error grows with length: 7e-6 at
// 8K, 2.8e-5 at 36K, and the flips' margins with it): at most this many per run, and never above
// TOL_INK_ROUTE_MARGIN_MAX. A routing bug flips many pairs, so it still fails.
#define TOL_INK_ROUTE_RARE 2u
#define TOL_INK_ROUTE_MARGIN_MAX 1e-3f // f32
// The share of positions whose greedy argmax is skipped as a near tie (TOL_ARGMAX_MARGIN) may not
// exceed this (measured 3 of 8329, 0.04%).
#define TOL_INK_ARGMAX_SKIP_FRAC 0.005 // f64
// Own routing, at the dumped positions before the first position where any visit's router
// differs from the oracle's: the same per-visit bound as on the oracle's experts.
#define TOL_INK_OWN_LAYER_REL 5e-5f // f32
// Own routing after the first route that differs from the oracle's: the share of positions outside
// near ties whose greedy argmax equals the oracle's (measured 1814 of 1815 after a near-tie flip
// at token 992 of the 1815-token golden).
#define TOL_INK_OWN_ARGMAX_AGREE 0.99 // f64
// Accelerated prompt chunks (half activations) on the oracle's experts: the share of (visit,
// token) pairs whose router's own top-8 differs from the oracle's (half inputs move the router
// scores past near ties). Measured in 2048-token chunks (2026-11-27): golden-inkling 0.296% (f16
// KV) / 0.261% (f32 KV), golden-inkling-long 0.546% / 0.480%, golden-inkling-32k 0.490% / 0.391%;
// bound 5x the largest, so a regression that multiplies the flips fails.
#define TOL_INK_HALF_ROUTE_FRAC 0.0275 // f64

// Ornith-1.5 verify (src/ornith.h): a router whose own top-8 differs from the oracle's where the
// oracle's 8th - 9th softmax probability margin exceeds this is a bug, not rounding (probabilities
// of order 1e-2, f32 against f64 logits about 1e-6 apart; the 5214-token golden has 3.3% of its
// (layer, token) margins below 1e-5, down to 2e-10).
#define TOL_MOE_ROUTE_MARGIN 1e-4f // f32
// On its own routing, from position CH on: the share of greedy argmax equal to the oracle's outside
// near ties. A router
// near tie that f32 rounding flips changes every later token: on the 5214-token golden an f32 run
// of the oracle (its f32 mode) agrees with the f64 one at 95.8% (4929 of 5145), max
// KL 0.54; the engine at 99.2% (5162 of 5203), max KL 3.2e-3 (2026-11-26).
#define TOL_MOE_OWN_AGREE 0.95 // f64
// The same over the first prompt chunk's positions (below CH): the engine 99.58% on
// the long golden (97.85% from CH on), 100% on the 24-token goldens.
#define TOL_MOE_OWN_AGREE_FIRST 0.99 // f64
// The serving path (accelerator or half-tile prefill, f16 KV, its own experts): KL(ref || engine)
// of the last token. Measured 1.3e-2 on the long golden (a near-tie flip has moved the whole
// trajectory; the f32 oracle on its own routes 3.5e-4), 2e-8 to 1e-5 on the 24-token goldens.
#define TOL_MOE_OWN_LAST_KL 5e-2 // f64

// DeepSeek-V4.1 dense linears on ggml Q5_K / Q8_0 weights (src/kernels/dsv41_dense*.metal) against
// the scalar references (src/dsv41_ref_dense.c), max error relative to the largest output of each
// token (src/test/dsv41_dense.c; random blocks and the pack's tensors), measured 2026-11-30 on the
// M5 Max. Decode matvecs (T 1 to 11, every K-split and paired variant) against f64 on ggml's exact
// weights: f32 summation order only, 5.3e-7 on random blocks, 2.7e-7 on the pack (layer 2, engram_kv,
// the head). The same bound as TOL_QMATVEC_REL (about 20x headroom).
#define TOL_DSV41_DENSE_MV_REL 1e-5f // f32
// Prompt matmuls against the f64 sum of the same products half(w) half(x), exact in f32: f32
// summation order only; tensor ops 1.8e-6, simdgroup 3.6e-6 (attn_output_b, K 8192). The same bound
// as TOL_QMM_REL (about 14x headroom).
#define TOL_DSV41_DENSE_MM_REL 5e-5f // f32
// The same against the exact f64 linear, which adds the half rounding of weights and inputs:
// 6.5e-4 on random Q5_K blocks, 4.2e-4 on the pack (attn_q_b); about 8x headroom.
#define TOL_DSV41_DENSE_MM_HALF_REL 5e-3f // f32
// Ternary Bonsai 2.5 27B kernels (src/kernels/bonsai*.metal, src/test/bonsai.c), max error relative
// to the largest reference value, measured 2026-11-30 (random tensors and the pack's modules).
// The f64 reference transform against explicit Sylvester matrices (blocks 2 to 1024): 2.1e-16; the
// oracle's selftest uses the same 1e-14.
#define TOL_BONSAI_REF_WHT 1e-14 // f64
// GPU rotation (f32 butterflies) against H(s x) / 32 as an f64 matrix product: 1.1e-7, its group
// sums 2.0e-7; the embedding gather is exact (0) on random and real rows. About 10x headroom.
#define TOL_BONSAI_WHT_REL 2e-6 // f64
// Decode matvec, random, T = 1..8: lane kernel (bonsai_mv, every tiling) 3.1e-7, simdgroup-matrix
// kernel (bonsai_mvm, one f32 accumulator per output over the whole input) 3.2e-6; rotation + matvec
// on real modules against the oracle's lin() in f64: 3.3e-7. f32 summation order only.
#define TOL_BONSAI_MV_REL 2e-5 // f64
// Prompt matmuls against f64 on the half-rounded input: tensor ops 2.3e-6, simdgroup 4.1e-6 (real
// down_proj, in 17408). The weights are exact in half; the same bound as TOL_QMM_REL.
#define TOL_BONSAI_MM_REL 5e-5 // f64

#endif
