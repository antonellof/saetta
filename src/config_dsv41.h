// DeepSeek-V4.1-Flash-1017 (GGUF general.architecture deepseek41), compile-time constants
// written by hand from the GGUF metadata of ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF
// (revision 54229d3), the key each comes from beside it (prefix deepseek41.). src/dsv41.c checks
// every value against the pack's metadata at load (dsv41_check_meta), so a pack that differs is
// refused instead of run with the wrong shapes.
#ifndef SAETTA_CONFIG_DSV41_H
#define SAETTA_CONFIG_DSV41_H

#include <stddef.h>
#include <stdint.h>

#define CONFIG_MODEL_TYPE "deepseek41"                 // general.architecture
#define CONFIG_HIDDEN_SIZE ((size_t)5120)              // embedding_length
#define CONFIG_NUM_HIDDEN_LAYERS ((size_t)40)          // block_count
#define CONFIG_VOCAB_SIZE ((size_t)129280)             // output.weight rows (tokenizer.ggml.tokens)
#define CONFIG_NUM_ATTENTION_HEADS ((size_t)64)        // attention.head_count
#define CONFIG_HEAD_DIM ((size_t)512)                  // attention.key_length (= value_length; head_count_kv 1)
#define CONFIG_ROPE_DIM ((size_t)64)                   // rope.dimension_count
#define CONFIG_Q_LORA_RANK ((size_t)1280)              // attention.q_lora_rank
#define CONFIG_O_GROUPS ((size_t)8)                    // attention.output_group_count
#define CONFIG_O_LORA_RANK ((size_t)1024)              // attention.output_lora_rank
#define CONFIG_SLIDING_WINDOW ((size_t)128)            // attention.sliding_window
#define CONFIG_INDEX_N_HEADS ((size_t)32)              // attention.indexer.head_count
#define CONFIG_INDEX_HEAD_DIM ((size_t)128)            // attention.indexer.key_length
#define CONFIG_INDEX_TOPK ((size_t)512)                // attention.indexer.top_k
#define CONFIG_CAND_SOURCE ((size_t)20)                // attention.indexer.candidate_source_layer
#define CONFIG_CAND_TOPK ((size_t)2048)                // attention.indexer.candidate_top_k_blocks
#define CONFIG_CAND_BLOCK ((size_t)8)                  // attention.indexer.candidate_block_size
#define CONFIG_N_ROUTED_EXPERTS ((size_t)192)          // expert_count
#define CONFIG_NUM_EXPERTS_PER_TOK ((size_t)6)         // expert_used_count
#define CONFIG_MOE_INTERMEDIATE_SIZE ((size_t)2304)    // expert_feed_forward_length (shared expert too)
#define CONFIG_ROUTED_SCALING_FACTOR 1.5               // expert_weights_scale (expert_weights_norm true, gating func 4)
#define CONFIG_SWIGLU_LIMIT 10.0                       // swiglu_clamp_exp, swiglu_clamp_shexp (every layer)
#define CONFIG_HC_MULT ((size_t)4)                     // hyper_connection.count
#define CONFIG_HC_SINKHORN_ITERS ((size_t)20)          // hyper_connection.sinkhorn_iterations
#define CONFIG_HC_EPS 1e-6                             // hyper_connection.epsilon (f32 9.9999997e-07)
#define CONFIG_RMS_NORM_EPS 1e-20                      // attention.layer_norm_rms_epsilon (f32 9.9999997e-21)
#define CONFIG_MAX_POSITION_EMBEDDINGS ((size_t)1048576) // context_length
#define CONFIG_BOS_TOKEN_ID ((size_t)0)                // tokenizer.ggml.bos_token_id
#define CONFIG_EOS_TOKEN_ID ((size_t)1)                // tokenizer.ggml.eos_token_id
// Engram (ple.*): layers 1 and 14, n-grams of 2-4 tokens, 8 heads per order, rows of 256.
#define CONFIG_ENGRAM_NGRAM ((size_t)4)                // ple.ngram_size
#define CONFIG_ENGRAM_HEADS ((size_t)8)                // ple.heads_per_ngram
#define CONFIG_ENGRAM_DIM ((size_t)256)                // embedding_length_per_layer_input
#define CONFIG_ENGRAM_PAD ((size_t)2)                  // engram.pad_token_id
#define CONFIG_ENGRAM_MAP ((size_t)129280)             // engram.token_map length
// Compression ratio of each layer (attention.compress_ratios, the first block_count entries):
// 0 window only, 2 gated pairs, 1 one latent per token.
[[maybe_unused]] static const uint32_t config_compress_ratios[CONFIG_NUM_HIDDEN_LAYERS] = {
    0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
// attention.kv_source_layers, attention.indexer.source_layers, ple.layers
[[maybe_unused]] static const uint32_t config_kv_sources[4] = {2, 8, 14, 20};
[[maybe_unused]] static const uint32_t config_index_sources[8] = {2, 8, 14, 20, 24, 28, 32, 36};
[[maybe_unused]] static const uint32_t config_engram_layers[2] = {1, 14};

#endif
