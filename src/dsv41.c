// DeepSeek-V4.1-Flash-1017 (GGUF general.architecture deepseek41): the pack check, the loader,
// the decode forward pass (one token per step in one command buffer with no host stop: the
// router's choices stay on the GPU, the expert kernels read their ids from a buffer) and the
// chunked prefill (the prompt in chunks of up to SAETTA_DSV41_CHUNK tokens, every layer of a
// chunk in one command buffer, routed on the GPU; the prompt matmuls round their inputs and
// weight tiles to half, so a chunk is not bit-identical to decode steps: verify gates it).
//
// Semantics: llama.cpp's DEEPSEEK41 graph at 9197945 (MIT, Copyright (c) 2023-2026 The ggml
// authors), src/models/deepseek41.cpp, as saetta's float64 oracle states it (tools/ref_dsv41.py
// in saetta_private, the docstring's "Semantics"). Per token:
//   embedding (Q5_K row) copied to the 4 streams;
//   per layer l: Engram before layers 1 and 14 (rows hashed on the host from the token history,
//   read from the memory-mapped IQ4_NL table, dequantized on the CPU; engram_kv and the gate on
//   the GPU); the attention mixer (pre, post, comb) on the streams; the attention input is the
//   streams collapsed with the previous layer's FFN pre-mix (layer 0: stream 0), then attn_norm;
//   attention (q_a + kv, q_b, the window KV row, the compressor at a KV source, the indexer at an
//   index source, the candidate stage at layer 20 past 2048 blocks, sparse attention with the
//   sink, wo_a grouped, wo_b), post-mixed into the streams; the FFN mixer; the FFN input is the
//   streams collapsed with this layer's attention pre-mix, then ffn_norm; MoE (router, 6 routed
//   experts with the route weight after down, the shared expert), post-mixed;
//   the streams collapsed with the last FFN pre-mix, output_norm, the head (f32 logits).
// Every activation is f32; the KV rows and compressed rows too (the oracle's goldens are
// float64 rows; llama.cpp's f16 caches are not simulated).
//
// Sessions: conversations, restore points and checkpoints as the other models keep them (the
// "sessions" section below); a prompt that continues one restarts there and reads only its new
// tokens. Served with the tokenizer from the GGUF, the template in src/chat.c and DSML tool calls in
// src/toolcall.c. Not implemented: speculation, the state store (conversation state on the SSD).
#include "model.h"

#include <math.h>
#include <stdlib.h>

#include "config_dsv41.h"
#include "dsv41.h"
#define ARCH_PFX dsv41_
#include "model_rename.h"
#include "dsv41_attn.h"
#include "dsv41_dense.h"
#include "dsv41_moe.h"
#include "dsv41_ref_iq.h"
#include "dsv4_glue.h"
#include "gguf_pack.h"
#include "gpu.h"
#include "weights.h"

#define H CONFIG_HIDDEN_SIZE            // 5120
#define NLAYERS CONFIG_NUM_HIDDEN_LAYERS // 40
#define VOCAB CONFIG_VOCAB_SIZE
#define HC CONFIG_HC_MULT               // 4
#define HCW (HC * H)                    // 20480
#define NH CONFIG_NUM_ATTENTION_HEADS   // 64
#define HD CONFIG_HEAD_DIM              // 512
#define QL CONFIG_Q_LORA_RANK           // 1280
#define OG CONFIG_O_GROUPS              // 8
#define OL CONFIG_O_LORA_RANK           // 1024
#define WIN CONFIG_SLIDING_WINDOW       // 128
#define IXH CONFIG_INDEX_N_HEADS        // 32
#define IXD CONFIG_INDEX_HEAD_DIM       // 128
#define ITOPK CONFIG_INDEX_TOPK         // 512
#define NE CONFIG_N_ROUTED_EXPERTS      // 192
#define TOPK CONFIG_NUM_EXPERTS_PER_TOK // 6
#define FF CONFIG_MOE_INTERMEDIATE_SIZE // 2304
#define MIX ((2 + HC) * HC)             // 24
#define SLICES 8                        // d41_hc_mix slices
#define ROW (HD + IXD)                  // compressed row [latent 512 | index key 128]
#define NKV 4                           // KV sources
#define NIX 8                           // index sources
#define NENG 2                          // Engram layers
#define ECOLS ((CONFIG_ENGRAM_NGRAM - 1) * CONFIG_ENGRAM_HEADS) // 24 rows per token and layer
#define EIN (ECOLS * CONFIG_ENGRAM_DIM) // 6144
#define EOUT ((HC + 1) * H)             // 25600: 4 keys and a value
#define EROWB (CONFIG_ENGRAM_DIM / 32 * 18) // IQ4_NL bytes per Engram row (144)

static_assert(H == DSV41_MOE_DIM && FF == DSV41_MOE_INTER && TOPK == DSV41_MOE_TOPK && NE == DSV41_MOE_EXPERTS);
static_assert(NH == DSV41A_NH && HD == DSV41A_HD && WIN == DSV41A_WIN && IXH == DSV41A_IXH && IXD == DSV41A_IXD &&
              ITOPK == DSV41A_TOPK && CONFIG_CAND_TOPK == DSV41A_CTOPK && CONFIG_CAND_BLOCK == DSV41A_CBS);

static const uint32_t dsv41_eos[1] = {(uint32_t)CONFIG_EOS_TOKEN_ID};

const char dsv41_fwd_src[] = {
#embed "kernels/dsv41_fwd.metal"
    , 0};

// ---- pack check -------------------------------------------------------------------------

static size_t check_one(const Pack *pack, const char *name, DType dt, uint64_t d0, uint64_t d1, uint64_t d2, FILE *out) {
    const TensorInfo *t = pack_get(pack, str(name));
    if (!t) {
        fprintf(out, "  MISSING %s\n", name);
        return 1;
    }
    const uint32_t rank = d2 ? 3 : d1 ? 2 : 1;
    bool ok = t->rank == rank && t->shape[0] == d0 && (rank < 2 || t->shape[1] == d1) && (rank < 3 || t->shape[2] == d2);
    if (dt != DTYPE_COUNT && t->dtype != dt) ok = false;
    if (!ok) {
        fprintf(out, "  MISMATCH %s: %s rank %u [%llu, %llu, %llu], want rank %u [%llu, %llu, %llu]\n", name,
                dtype_name(t->dtype), t->rank, (unsigned long long)t->shape[0],
                (unsigned long long)(t->rank > 1 ? t->shape[1] : 0), (unsigned long long)(t->rank > 2 ? t->shape[2] : 0),
                rank, (unsigned long long)d0, (unsigned long long)d1, (unsigned long long)d2);
        return 1;
    }
    return 0;
}

static bool in_list(const uint32_t *v, size_t n, size_t x) {
    for (size_t i = 0; i < n; i++)
        if (v[i] == x) return true;
    return false;
}

// Metadata values the compile-time constants were written from (config_dsv41.h).
static size_t check_meta(const Pack *pack, FILE *out) {
    static const struct {
        const char *key;
        uint64_t want;
    } u[] = {
        {"deepseek41.block_count", NLAYERS},
        {"deepseek41.embedding_length", H},
        {"deepseek41.attention.head_count", NH},
        {"deepseek41.attention.head_count_kv", 1},
        {"deepseek41.attention.key_length", HD},
        {"deepseek41.attention.value_length", HD},
        {"deepseek41.rope.dimension_count", CONFIG_ROPE_DIM},
        {"deepseek41.attention.q_lora_rank", QL},
        {"deepseek41.attention.output_group_count", OG},
        {"deepseek41.attention.output_lora_rank", OL},
        {"deepseek41.attention.sliding_window", WIN},
        {"deepseek41.attention.indexer.head_count", IXH},
        {"deepseek41.attention.indexer.key_length", IXD},
        {"deepseek41.attention.indexer.top_k", ITOPK},
        {"deepseek41.attention.indexer.candidate_source_layer", CONFIG_CAND_SOURCE},
        {"deepseek41.attention.indexer.candidate_top_k_blocks", CONFIG_CAND_TOPK},
        {"deepseek41.attention.indexer.candidate_block_size", CONFIG_CAND_BLOCK},
        {"deepseek41.expert_count", NE},
        {"deepseek41.expert_used_count", TOPK},
        {"deepseek41.expert_feed_forward_length", FF},
        {"deepseek41.expert_gating_func", 4},
        {"deepseek41.expert_shared_count", 1},
        {"deepseek41.hash_layer_count", 0},
        {"deepseek41.hyper_connection.count", HC},
        {"deepseek41.hyper_connection.sinkhorn_iterations", CONFIG_HC_SINKHORN_ITERS},
        {"deepseek41.ple.ngram_size", CONFIG_ENGRAM_NGRAM},
        {"deepseek41.ple.heads_per_ngram", CONFIG_ENGRAM_HEADS},
        {"deepseek41.embedding_length_per_layer_input", CONFIG_ENGRAM_DIM},
        {"deepseek41.engram.pad_token_id", CONFIG_ENGRAM_PAD},
        {"tokenizer.ggml.eos_token_id", CONFIG_EOS_TOKEN_ID},
        {"deepseek41.rope.scaling.original_context_length", (uint64_t)DSV41A_YARN_ORIG},
        {"deepseek41.expert_weights_norm", 1},
        {"deepseek41.context_length", CONFIG_MAX_POSITION_EMBEDDINGS},
    };
    size_t bad = 0;
    for (size_t i = 0; i < COUNT(u); i++) {
        uint64_t v;
        if (!gguf_kv_u64(pack, u[i].key, &v) || v != u[i].want) {
            fprintf(out, "  METADATA %s: want %llu\n", u[i].key, (unsigned long long)u[i].want);
            bad++;
        }
    }
    static const struct {
        const char *key;
        double want;
    } f[] = {
        {"deepseek41.expert_weights_scale", CONFIG_ROUTED_SCALING_FACTOR},
        {"deepseek41.hyper_connection.epsilon", CONFIG_HC_EPS},
        {"deepseek41.attention.layer_norm_rms_epsilon", CONFIG_RMS_NORM_EPS},
        {"deepseek41.rope.freq_base", DSV41A_RBASE},
        {"deepseek41.attention.compress_rope_freq_base", DSV41A_CBASE},
        {"deepseek41.rope.scaling.factor", DSV41A_YARN_FACTOR},
        {"deepseek41.rope.scaling.yarn_beta_fast", DSV41A_YARN_BETA_FAST},
        {"deepseek41.rope.scaling.yarn_beta_slow", DSV41A_YARN_BETA_SLOW},
    };
    for (size_t i = 0; i < COUNT(f); i++) {
        float v;
        if (!gguf_kv_f32(pack, f[i].key, &v) || v != (float)f[i].want) {
            fprintf(out, "  METADATA %s: want %g\n", f[i].key, f[i].want);
            bad++;
        }
    }
    static const struct {
        const char *key;
        const uint32_t *v;
        size_t n;
    } arr[] = {
        {"deepseek41.attention.compress_ratios", config_compress_ratios, NLAYERS},
        {"deepseek41.attention.kv_source_layers", config_kv_sources, NKV},
        {"deepseek41.attention.indexer.source_layers", config_index_sources, NIX},
        {"deepseek41.ple.layers", config_engram_layers, NENG},
    };
    for (size_t i = 0; i < COUNT(arr); i++) {
        const GgufKv *kv = gguf_kv(pack, arr[i].key);
        bool ok = kv && gguf_arr_len(kv) >= arr[i].n && (i == 0 || gguf_arr_len(kv) == arr[i].n);
        for (size_t k = 0; ok && k < arr[i].n; k++) {
            int64_t x;
            ok = gguf_arr_i64(kv, k, &x) && x == (int64_t)arr[i].v[k];
        }
        if (!ok) {
            fprintf(out, "  METADATA %s differs from config_dsv41.h\n", arr[i].key);
            bad++;
        }
    }
    Str rt;
    if (!gguf_kv_str(pack, "deepseek41.rope.scaling.type", &rt) || !str_eqz(rt, "yarn")) {
        fprintf(out, "  METADATA deepseek41.rope.scaling.type: want yarn\n");
        bad++;
    }
    static const char *const clamps[2] = {"deepseek41.swiglu_clamp_exp", "deepseek41.swiglu_clamp_shexp"};
    for (size_t i = 0; i < 2; i++) {
        const GgufKv *kv = gguf_kv(pack, clamps[i]);
        bool ok = kv && gguf_arr_len(kv) >= NLAYERS;
        for (size_t k = 0; ok && k < NLAYERS; k++) {
            float x;
            ok = gguf_arr_f32(kv, k, &x) && x == (float)CONFIG_SWIGLU_LIMIT;
        }
        if (!ok) {
            fprintf(out, "  METADATA %s: want %g at every layer\n", clamps[i], CONFIG_SWIGLU_LIMIT);
            bad++;
        }
    }
    return bad;
}

size_t model_check_pack(Arena *a, const Pack *pack, FILE *out) {
    const DType B = DTYPE_BF16, F = DTYPE_F32, Q5 = DTYPE_Q5_K, Q8 = DTYPE_Q8_0, ANY = DTYPE_COUNT;
    size_t bad = check_meta(pack, out), n = 0;
    struct W {
        const char *name;
        DType dt;
        uint64_t d0, d1, d2;
    };
    const struct W top[] = {
        {"token_embd.weight", Q5, VOCAB, H, 0}, {"output.weight", Q5, VOCAB, H, 0}, {"output_norm.weight", F, H, 0, 0},
        {"per_layer_token_embd.weight", DTYPE_IQ4_NL, 0, CONFIG_ENGRAM_DIM, 0},
    };
    for (size_t i = 0; i < COUNT(top); i++, n++) {
        if (i == 3) { // rows: as many as the head offsets cover (checked at load)
            const TensorInfo *t = pack_get(pack, str(top[i].name));
            bool ok = t && t->dtype == DTYPE_IQ4_NL && t->rank == 2 && t->shape[1] == CONFIG_ENGRAM_DIM;
            if (!ok) fprintf(out, "  MISSING or MISMATCH %s\n", top[i].name);
            bad += !ok;
            continue;
        }
        bad += check_one(pack, top[i].name, top[i].dt, top[i].d0, top[i].d1, top[i].d2, out);
    }
    const struct W every[] = {
        {"attn_q_a.weight", Q8, QL, H, 0},        {"attn_q_a_norm.weight", F, QL, 0, 0},
        {"attn_q_b.weight", Q5, NH * HD, QL, 0},  {"attn_kv.weight", Q8, HD, H, 0},
        {"attn_kv_a_norm.weight", F, HD, 0, 0},   {"attn_sinks.weight", F, NH, 0, 0},
        {"attn_output_a.weight", Q5, OG * OL, NH * HD / OG, 0}, {"attn_output_b.weight", Q5, H, OG * OL, 0},
        {"attn_norm.weight", F, H, 0, 0},         {"ffn_norm.weight", F, H, 0, 0},
        {"ffn_gate_inp.weight", B, NE, H, 0},     {"exp_probs_b.bias", F, NE, 0, 0},
        {"ffn_gate_shexp.weight", Q5, FF, H, 0},  {"ffn_up_shexp.weight", Q5, FF, H, 0},
        {"ffn_down_shexp.weight", Q5, H, FF, 0},  {"ffn_gate_exps.weight", ANY, NE, FF, H},
        {"ffn_up_exps.weight", ANY, NE, FF, H},   {"ffn_down_exps.weight", ANY, NE, H, FF},
        {"hc_attn_fn.weight", F, MIX, HCW, 0},    {"hc_attn_base.weight", F, MIX, 0, 0},
        {"hc_attn_scale.weight", F, 3, 0, 0},     {"hc_ffn_fn.weight", F, MIX, HCW, 0},
        {"hc_ffn_base.weight", F, MIX, 0, 0},     {"hc_ffn_scale.weight", F, 3, 0, 0},
    };
    const struct W kvsrc[] = {
        {"attn_compressor_kv.weight", B, HD, H, 0}, {"attn_compressor_norm.weight", F, HD, 0, 0},
        {"indexer.attn_k.weight", B, IXD, HD, 0},   {"indexer.k_norm.weight", F, IXD, 0, 0},
    };
    const struct W ixsrc[] = {{"indexer.attn_q_b.weight", B, IXH * IXD, QL, 0}, {"indexer.proj.weight", B, IXH, H, 0}};
    const struct W gate[] = {{"attn_compressor_gate.weight", B, HD, H, 0}};
    const struct W eng[] = {{"engram_kv.weight", Q5, EOUT, EIN, 0}, {"engram_gate.weight", F, HC, H, 0}};
    for (size_t l = 0; l < NLAYERS; l++) {
        const struct W *sets[5] = {every, NULL, NULL, NULL, NULL};
        size_t cnt[5] = {COUNT(every), 0, 0, 0, 0};
        if (in_list(config_kv_sources, NKV, l)) sets[1] = kvsrc, cnt[1] = COUNT(kvsrc);
        if (in_list(config_index_sources, NIX, l)) sets[2] = ixsrc, cnt[2] = COUNT(ixsrc);
        if (in_list(config_kv_sources, NKV, l) && config_compress_ratios[l] == 2) sets[3] = gate, cnt[3] = COUNT(gate);
        if (in_list(config_engram_layers, NENG, l)) sets[4] = eng, cnt[4] = COUNT(eng);
        for (int s = 0; s < 5; s++)
            for (size_t i = 0; i < cnt[s]; i++, n++)
                bad += check_one(pack, arena_printf(a, "blk.%zu.%s", l, sets[s][i].name), sets[s][i].dt, sets[s][i].d0,
                                 sets[s][i].d1, sets[s][i].d2, out);
        // the routed experts: IQ1_M, IQ2_XXS or IQ2_XS, gate and up of one type
        const TensorInfo *g = pack_get(pack, str(arena_printf(a, "blk.%zu.ffn_gate_exps.weight", l)));
        const TensorInfo *u = pack_get(pack, str(arena_printf(a, "blk.%zu.ffn_up_exps.weight", l)));
        const TensorInfo *d = pack_get(pack, str(arena_printf(a, "blk.%zu.ffn_down_exps.weight", l)));
        const DType ok3[3] = {DTYPE_IQ1_M, DTYPE_IQ2_XXS, DTYPE_IQ2_XS};
        bool tg = false, td = false;
        for (int k = 0; k < 3; k++) {
            tg |= g && u && g->dtype == ok3[k] && u->dtype == g->dtype;
            td |= d && d->dtype == ok3[k];
        }
        if (!tg || !td) {
            fprintf(out, "  EXPERTS blk.%zu: types not IQ1_M / IQ2_XXS / IQ2_XS\n", l);
            bad++;
        }
    }
    fprintf(out, "tensors: %zu checked, %zu problems\n", n, bad);
    return bad;
}

// ---- model --------------------------------------------------------------------------------

// A BF16 matrix in the pack, for dsv4_bf16_mv: the binding and the byte shift.
typedef struct {
    sx_arg a;
    uint32_t shift, out, in;
} Mat;

typedef struct {
    uint32_t ratio;
    int kvs, ixs, eng;  // index of the layer's KV source (0..3), index source (0..7), Engram module; -1: none
    bool own_kv, own_ix; // the layer is that source
    Dsv41Lin q_a, kv, q_b, wo_a, wo_b, sh_gate, sh_up, sh_down, ekv;
    sx_arg attn_norm, ffn_norm, q_a_norm, kv_norm, sink, gate_bias, c_norm, k_norm, egate;
    sx_arg hca_fn, hca_base, hca_scale, hcf_fn, hcf_base, hcf_scale;
    sx_arg ak; // indexer.attn_k, BF16 [128][512] bound at its first byte
    Mat router, c_kv, c_gate, i_qb, i_proj;
    sx_arg ge, ue, de;           // routed experts, each tensor bound at its first byte
    sx_pipeline *p_gu, *p_dn;    // their kernels (T = 1)
    Dsv41MoeW mw;                // the same for dsv41_moe_encode (prefill chunks)
} L41;

typedef struct {
    sx_pipeline *mix, *split, *cnorm, *rms, *post, *router, *engram, *add, *copy, *bf16mv;
    sx_pipeline *kv, *rope_q, *rope_iq, *cmp1, *cmp2, *cst, *isc, *bmx, *cand, *topk, *asc, *apv, *store, *asc64, *apv64;
    sx_pipeline *moe[3][2]; // [IQ1_M, IQ2_XXS, IQ2_XS][gate_up, down], compiled for the types the pack uses
    sx_pipeline *mmf_bf, *mmf_f, *sumsq, *swiglu, *copy_rows; // prefill chunks
} Pipes;

// Prefill chunk scratch, `rows` tokens (the chunk size; f32 unless noted). The attention's q
// and scores, the Engram keys and the indexer scores run in sub-blocks of rows (CK_ATT, CK_ENG,
// CK_IDX_BYTES) to bound them.
#define CK_ATT 256u
#define CK_ENG 256u
#define CK_IDX_BYTES ((size_t)64 << 20)
#define CK_LG 256u // rows of logits per verify readback
#define CK_NMASK (((CONFIG_MAX_POSITION_EMBEDDINGS + DSV41A_CBS - 1) / DSV41A_CBS + 31) / 32 + 32)
typedef struct {
    uint32_t rows;
    sx_buffer *tok;                                 // [4 rows] i32: each token once per stream
    sx_buffer *st, *part;                           // [rows][4][5120], [rows][8][25]
    sx_buffer *apre, *apost, *acomb, *fpre, *fpost, *fcomb; // [rows][4], comb [rows][16]
    sx_buffer *xa, *xf, *f, *yr, *ys;               // [rows][5120]
    sx_buffer *ha, *hb, *hc;                        // half: [rows][32768], [rows][8192], [rows][2304]
    sx_buffer *qa, *qr, *kvx, *kvr, *skv, *ssc, *oa, *iq, *iwx; // [rows][1280 | 512 | 8192 | 4096 | 32]
    sx_buffer *q, *asc;                             // [CK_ATT][64][512], [CK_ATT][64][640]
    sx_buffer *isc, *ibm, *mask, *idx, *cnt;        // scores budget x 2, [rows][CK_NMASK] u32, [8][rows][512] u32, [8][rows] u32
    sx_buffer *rlog, *ids, *rw, *sg, *su;           // [rows][192], [rows][6] x 2, [rows][2304] x 2
    sx_buffer *erh[2], *ekv;                        // half [rows][2][6144] (double-buffered from the host), [CK_ENG][25600]
    sx_buffer *moe, *lg;                            // dsv41_moe_encode's scratch; verify's logits [CK_LG][vocab] (lazy)
    bool cand;                                      // the chunk's candidate stage ran at layer 20
} Chunk;

// SAETTA_DSV41_PROF=1 (diagnostic; adds a command buffer and a wait per part when set): each prefill
// chunk runs as one command buffer per part below, timed on the GPU, summed per layer and part and
// written to stderr after each prefill.
enum {
    PF_EMB, PF_ENGRAM, PF_MIXMM, PF_MIX, PF_NORM, PF_QKV, PF_CMPMM, PF_CMP, PF_IDXMM, PF_IDX, PF_QB, PF_ATT, PF_WO, PF_POST,
    PF_RTMM, PF_RT, PF_MOEROUTE, PF_MOEHALF, PF_MOEGU, PF_MOEDN, PF_MOECOMB, PF_SHARED, PF_HEAD, PF_N
};
static const char *const pf_names[PF_N] = {
    "embedding", "engram", "mix mmf", "mix split", "collapse+norm", "q_a+kv", "compressor mmf", "compressor", "indexer mmf",
    "indexer score+topk", "q_b+rope", "attention", "wo_a+wo_b", "post", "router mmf", "router select", "moe route",
    "moe half", "moe gate_up", "moe down", "moe combine", "shared expert", "head"};

struct Model {
    const ModelArch *arch; // first: model_api.c dispatches on it
    const Pack *pack;
    Gpu *g;
    Pipes p;
    Dsv41DensePipes dp;
    Dsv41MoePipes mp;
    Chunk ck;
    bool pf_steps; // SAETTA_DSV41_PREFILL=steps: prefill as successive decode steps (comparison)
    bool prof;     // SAETTA_DSV41_PROF
    bool no_prune; // SAETTA_DSV41_PRUNE=0: every row of every layer in a prefill chunk (comparison)
    double prof_s[NLAYERS + 1][PF_N]; // GPU seconds per layer (NLAYERS: embedding and head) and part
    L41 L[NLAYERS];
    Dsv41Lin emb, head;
    sx_arg out_norm;
    // Engram on the host: the compressed token map, the hash constants, the IQ4_NL table rows
    int32_t *tmap;
    uint64_t emult[NENG * CONFIG_ENGRAM_NGRAM], eprime[NENG * ECOLS], eoff[NENG * ECOLS];
    const uint8_t *etab;
    uint64_t etab_rows;
    // one token's scratch (f32 unless noted)
    sx_buffer *st;                                   // [4][5120] the streams
    sx_buffer *part, *apre, *apost, *acomb, *fpre, *fpost, *fcomb, *e0;
    sx_buffer *xa, *xf, *qa, *qr, *kvx, *kvr, *q, *skv, *ssc, *iq, *iwx, *o, *oa, *f;
    sx_buffer *rlog, *ids, *rw, *h, *yr, *hs, *ys, *erows, *ekv, *tok;
    sx_buffer *idx, *cnt, *asc; // index lists [8][512] u32, counts [8], attention scores [64][640]
    sx_buffer *dummy, *logits;
    // SAETTA_DSV41_FORCE=<golden dir> (verification): x_layers.f32 [T][40][4][5120] and hc_pre.f32
    // [T][40][4] of a golden that dumps every position; layer l > 0 of the token at t < force_n
    // starts from the oracle's streams and pre-mix of layer l - 1 (force_on).
    // SAETTA_DSV41_ROUTES=<golden dir> (or FORCE): routes.u8 [40][T][6]; every layer of the token at
    // t < routes_n uses the oracle's experts (replay_on), the weights its own scores of them.
    sx_buffer *fx, *fpre_g, *froutes;
    size_t force_n, routes_n;
    bool force_on, replay_on;
    // SAETTA_DSV41_DEBUG=<layer>:<pos>:<file> (diagnostic; breaks the per-token rule when set: a
    // file write in that step): the file opened at load, that layer's intermediates at that
    // position written to it after the step: streams in [20480], xa, attention f, streams after
    // the attention post [20480], xf, routed yr, shared ys, MoE f [5120 each], ids [6] u32, rw [6]
    sx_buffer *dbgb;
    long dbg_layer, dbg_pos;
    FILE *dbg_file;
};

// The per-session state: the base Session first (the engine sees only it). A conversation's own
// state lives in the base Session's conversation fields, which the server swaps between
// conversations (Conv, session_swap_conv):
//   kv:  the compressed rows of the 4 KV sources at capacity cap, one after the other
//        ([cap / ratio + 1][640] each, cache_off), append-only: a row is visible by position;
//   ixk: the window rings [40][128][512] (slot pos % 128), overwritten as the context moves on;
//   bk:  the ratio-2 compressor pair state of each KV source [4][2][512];
//   ck[0].gdn / .conv, pts[k].gdn / .conv: copies of ixk / bk at a restore point or checkpoint.
// The rest is scratch shared by the conversations, sized for max_cap.
typedef struct {
    Session s;
    sx_buffer *cs_plain, *cs_yarn; // rope tables [max_cap][32][2]
    sx_buffer *scores, *bm; // indexer scores and candidate block maxima [ls]
    sx_buffer *mask;        // candidate blocks [nmask] words
    uint32_t ls, nmask;
    uint32_t hist[CONFIG_ENGRAM_NGRAM - 1]; // the tokens at pos - 1, pos - 2, pos - 3 (0 before 0)
} DsSession;

static DsSession *dss(Session *s) { return (DsSession *)s; }

#define RING_BYTES ((size_t)NLAYERS * WIN * HD * 4)
#define CST_BYTES ((size_t)NKV * 2 * HD * 4)
// Rows of KV source i's compressed cache at capacity cap, its byte offset in Session.kv, and the
// bytes of all four.
static size_t cache_rows(size_t i, size_t cap) { return cap / config_compress_ratios[config_kv_sources[i]] + 1; }
static size_t cache_off(size_t i, size_t cap) {
    size_t o = 0;
    for (size_t j = 0; j < i; j++) o += cache_rows(j, cap) * ROW * 4;
    return o;
}
static size_t caches_bytes(size_t cap) { return cache_off(NKV, cap); }

static inline sx_arg B(sx_buffer *b) { return (sx_arg){b, 0, NULL, 0}; }
static inline sx_arg AT(sx_buffer *b, size_t off) { return (sx_arg){b, off, NULL, 0}; }
#define BYTES(v) gpu_bytes_arg(&(v), sizeof(v))
// KV source i's compressed cache, the window ring of layer l, the pair state of KV source i.
static sx_arg cache_at(const DsSession *d, size_t i) { return AT(d->s.kv, cache_off(i, d->s.cap)); }
static sx_arg ring_at(const DsSession *d, size_t l) { return AT(d->s.ixk, l * WIN * HD * 4); }
static sx_arg cst_at(const DsSession *d, size_t i) { return AT(d->s.bk, i * 2 * HD * 4); }
#define DISP(c, p, gx, gy, gz, th, ...)                                     \
    do {                                                                   \
        sx_arg a_[] = {__VA_ARGS__};                                       \
        sx_cmd_dispatch3((c), (p), a_, COUNT(a_), (gx), (gy), (gz), (th)); \
    } while (0)

// ---- load ---------------------------------------------------------------------------------

static Err tensor(const Model *m, const char *name, DType dt, sx_arg *out) {
    const TensorInfo *t = pack_get(m->pack, str(name));
    if (!t || (dt != DTYPE_COUNT && t->dtype != dt)) {
        dbg("model: %s missing or not %s\n", name, dt == DTYPE_COUNT ? "the expected type" : dtype_name(dt));
        return "MissingTensor";
    }
    uint32_t sh;
    *out = gpu_tensor_arg(m->g, t, &sh);
    if (sh) return "UnalignedTensor";
    return OK;
}

static Err lin(const Model *m, const char *name, Dsv41Lin *l) {
    const TensorInfo *t = pack_get(m->pack, str(name));
    if (!t) return "MissingTensor";
    return dsv41_lin(m->g, t, l);
}

static Err mat(const Model *m, const char *name, Mat *w) {
    const TensorInfo *t = pack_get(m->pack, str(name));
    if (!t || t->dtype != DTYPE_BF16 || t->rank != 2) return "MissingTensor";
    w->a = gpu_tensor_arg(m->g, t, &w->shift);
    if (w->shift % 4) return "UnalignedTensor"; // dsv4_bf16_mv reads 32-bit words
    w->out = (uint32_t)t->shape[0];
    w->in = (uint32_t)t->shape[1];
    return OK;
}

static int index_of(const uint32_t *v, size_t n, size_t x) {
    for (size_t i = 0; i < n; i++)
        if (v[i] == x) return (int)i;
    return -1;
}

// The ggml type id of an expert tensor's dtype (dsv41_ref_iq.h).
static uint32_t iq_type(DType d) {
    return d == DTYPE_IQ1_M ? DSV41_IQ1_M : d == DTYPE_IQ2_XXS ? DSV41_IQ2_XXS : d == DTYPE_IQ2_XS ? DSV41_IQ2_XS : 0;
}

static Err moe_pipe(Model *m, DType d, const char *which, sx_pipeline **out) {
    sx_pipeline *(*cache)[2] = m->p.moe;
    const uint32_t ty = iq_type(d);
    const int ti = ty == DSV41_IQ1_M ? 0 : ty == DSV41_IQ2_XXS ? 1 : 2, wi = which[0] == 'd';
    if (!ty) return "Dsv41ExpertType";
    if (!cache[ti][wi]) {
        char nm[48];
        if (!dsv41_moe_kernel(ty, which, true, nm, sizeof nm)) return "Dsv41ExpertType";
        TRY(gpu_pipeline(m->g, dsv41_moe_src, nm, &cache[ti][wi]));
    }
    *out = cache[ti][wi];
    return OK;
}

static Err load_layer(Arena *a, Model *m, size_t l) {
    L41 *L = &m->L[l];
    const DType F = DTYPE_F32;
#define N(s) arena_printf(a, "blk.%zu.%s", l, s)
    L->ratio = config_compress_ratios[l];
    L->kvs = L->ixs = -1;
    // each compressed layer reads the latest KV and index source at or before it
    if (L->ratio)
        for (int i = 0; i < NKV; i++)
            if (config_kv_sources[i] <= l) L->kvs = i;
    if (L->ratio)
        for (int i = 0; i < NIX; i++)
            if (config_index_sources[i] <= l) L->ixs = i;
    if (L->ratio && (L->kvs < 0 || L->ixs < 0 || config_compress_ratios[config_kv_sources[L->kvs]] != L->ratio ||
                     config_compress_ratios[config_index_sources[L->ixs]] != L->ratio))
        return "Dsv41Sources";
    L->own_kv = L->ratio && config_kv_sources[L->kvs] == l;
    L->own_ix = L->ratio && config_index_sources[L->ixs] == l;
    L->eng = index_of(config_engram_layers, NENG, l);
    TRY(lin(m, N("attn_q_a.weight"), &L->q_a));
    TRY(lin(m, N("attn_kv.weight"), &L->kv));
    TRY(lin(m, N("attn_q_b.weight"), &L->q_b));
    TRY(lin(m, N("attn_output_a.weight"), &L->wo_a));
    TRY(lin(m, N("attn_output_b.weight"), &L->wo_b));
    TRY(lin(m, N("ffn_gate_shexp.weight"), &L->sh_gate));
    TRY(lin(m, N("ffn_up_shexp.weight"), &L->sh_up));
    TRY(lin(m, N("ffn_down_shexp.weight"), &L->sh_down));
    if (L->q_a.dtype != L->kv.dtype || L->sh_gate.dtype != L->sh_up.dtype) return "Dsv41DenseType";
    TRY(tensor(m, N("attn_norm.weight"), F, &L->attn_norm));
    TRY(tensor(m, N("ffn_norm.weight"), F, &L->ffn_norm));
    TRY(tensor(m, N("attn_q_a_norm.weight"), F, &L->q_a_norm));
    TRY(tensor(m, N("attn_kv_a_norm.weight"), F, &L->kv_norm));
    TRY(tensor(m, N("attn_sinks.weight"), F, &L->sink));
    TRY(tensor(m, N("exp_probs_b.bias"), F, &L->gate_bias));
    TRY(tensor(m, N("hc_attn_fn.weight"), F, &L->hca_fn));
    TRY(tensor(m, N("hc_attn_base.weight"), F, &L->hca_base));
    TRY(tensor(m, N("hc_attn_scale.weight"), F, &L->hca_scale));
    TRY(tensor(m, N("hc_ffn_fn.weight"), F, &L->hcf_fn));
    TRY(tensor(m, N("hc_ffn_base.weight"), F, &L->hcf_base));
    TRY(tensor(m, N("hc_ffn_scale.weight"), F, &L->hcf_scale));
    TRY(mat(m, N("ffn_gate_inp.weight"), &L->router));
    if (L->own_kv) {
        TRY(mat(m, N("attn_compressor_kv.weight"), &L->c_kv));
        if (L->ratio == 2) TRY(mat(m, N("attn_compressor_gate.weight"), &L->c_gate));
        TRY(tensor(m, N("attn_compressor_norm.weight"), F, &L->c_norm));
        TRY(tensor(m, N("indexer.attn_k.weight"), DTYPE_BF16, &L->ak));
        TRY(tensor(m, N("indexer.k_norm.weight"), F, &L->k_norm));
    }
    if (L->own_ix) {
        TRY(mat(m, N("indexer.attn_q_b.weight"), &L->i_qb));
        TRY(mat(m, N("indexer.proj.weight"), &L->i_proj));
    }
    if (L->eng >= 0) {
        TRY(lin(m, N("engram_kv.weight"), &L->ekv));
        TRY(tensor(m, N("engram_gate.weight"), F, &L->egate));
    }
    const TensorInfo *g = pack_get(m->pack, str(N("ffn_gate_exps.weight")));
    const TensorInfo *d = pack_get(m->pack, str(N("ffn_down_exps.weight")));
    if (!g || !d) return "MissingTensor";
    TRY(tensor(m, N("ffn_gate_exps.weight"), g->dtype, &L->ge));
    TRY(tensor(m, N("ffn_up_exps.weight"), g->dtype, &L->ue));
    TRY(tensor(m, N("ffn_down_exps.weight"), d->dtype, &L->de));
    TRY(moe_pipe(m, g->dtype, "gate_up", &L->p_gu));
    TRY(moe_pipe(m, d->dtype, "down", &L->p_dn));
    L->mw = (Dsv41MoeW){L->ge, L->ue, L->de, iq_type(g->dtype), iq_type(d->dtype)};
#undef N
    return OK;
}

static Err load_pipes(Gpu *g, Pipes *p) {
    const char *fw = dsv41_fwd_src, *at = dsv41_attn_src;
    TRY(gpu_pipeline(g, fw, "d41_hc_mix", &p->mix));
    TRY(gpu_pipeline(g, fw, "d41_hc_split", &p->split));
    TRY(gpu_pipeline(g, fw, "d41_collapse_norm", &p->cnorm));
    TRY(gpu_pipeline(g, fw, "d41_rmsnorm", &p->rms));
    TRY(gpu_pipeline(g, fw, "d41_hc_post", &p->post));
    TRY(gpu_pipeline(g, fw, "d41_router", &p->router));
    TRY(gpu_pipeline(g, fw, "d41_engram", &p->engram));
    TRY(gpu_pipeline(g, fw, "d41_add", &p->add));
    TRY(gpu_pipeline(g, fw, "d41_copy", &p->copy));
    TRY(gpu_pipeline(g, dsv4_glue_src, "dsv4_bf16_mv", &p->bf16mv));
    TRY(gpu_pipeline(g, at, "dsv41_kv", &p->kv));
    TRY(gpu_pipeline(g, at, "dsv41_rope_q", &p->rope_q));
    TRY(gpu_pipeline(g, at, "dsv41_rope_iq", &p->rope_iq));
    TRY(gpu_pipeline(g, at, "dsv41_cmp_r1", &p->cmp1));
    TRY(gpu_pipeline(g, at, "dsv41_cmp_r2", &p->cmp2));
    TRY(gpu_pipeline(g, at, "dsv41_cmp_state", &p->cst));
    TRY(gpu_pipeline(g, at, "dsv41_idx_score", &p->isc));
    TRY(gpu_pipeline(g, at, "dsv41_blockmax", &p->bmx));
    TRY(gpu_pipeline(g, at, "dsv41_cand", &p->cand));
    TRY(gpu_pipeline(g, at, "dsv41_topk", &p->topk));
    TRY(gpu_pipeline(g, at, "dsv41_attn_scores", &p->asc));
    TRY(gpu_pipeline(g, at, "dsv41_attn_pv", &p->apv));
    TRY(gpu_pipeline(g, at, "dsv41_kv_store", &p->store));
    TRY(gpu_pipeline(g, at, "dsv41_attn_scores64", &p->asc64));
    TRY(gpu_pipeline(g, at, "dsv41_attn_pv64", &p->apv64));
    TRY(gpu_pipeline(g, fw, "d41_mmf_bf16", &p->mmf_bf));
    TRY(gpu_pipeline(g, fw, "d41_mmf_f32", &p->mmf_f));
    TRY(gpu_pipeline(g, fw, "d41_hc_sumsq", &p->sumsq));
    TRY(gpu_pipeline(g, fw, "d41_swiglu_h", &p->swiglu));
    TRY(gpu_pipeline(g, fw, "d41_copy_rows", &p->copy_rows));
    TRY(gpu_require_threads(p->topk, 1024));
    TRY(gpu_require_threads(p->cand, 1024));
    TRY(gpu_require_threads(p->asc64, 512));
    TRY(gpu_require_threads(p->apv64, 512));
    return OK;
}

// The prefill chunk scratch for SAETTA_DSV41_CHUNK tokens (default D41_CHUNK).
#define D41_CHUNK 4096u
static Err load_chunk(Model *m) {
    Chunk *k = &m->ck;
    const char *ev = getenv("SAETTA_DSV41_CHUNK");
    const unsigned long rows = ev && *ev ? strtoul(ev, NULL, 10) : D41_CHUNK;
    if (rows < 1 || rows > DSV41_MOE_MAX_T) return "BadChunkSize";
    const char *pf = getenv("SAETTA_DSV41_PREFILL");
    m->pf_steps = pf && strcmp(pf, "steps") == 0;
    const char *pr = getenv("SAETTA_DSV41_PROF");
    m->prof = pr && *pr && strcmp(pr, "0") != 0;
    const char *pn = getenv("SAETTA_DSV41_PRUNE");
    m->no_prune = pn && strcmp(pn, "0") == 0;
    const size_t R = rows;
    k->rows = (uint32_t)rows;
    struct {
        sx_buffer **b;
        size_t bytes;
    } bs[] = {
        {&k->tok, R * HC * 4},          {&k->st, R * HCW * 4},         {&k->part, R * SLICES * (MIX + 1) * 4},
        {&k->apre, R * 16},             {&k->apost, R * 16},           {&k->acomb, R * 64},
        {&k->fpre, R * 16},             {&k->fpost, R * 16},           {&k->fcomb, R * 64},
        {&k->xa, R * H * 4},            {&k->xf, R * H * 4},           {&k->f, R * H * 4},
        {&k->yr, R * H * 4},            {&k->ys, R * H * 4},           {&k->ha, R * NH * HD * 2},
        {&k->hb, R * OG * OL * 2},      {&k->hc, R * FF * 2},          {&k->qa, R * QL * 4},
        {&k->qr, R * QL * 4},           {&k->kvx, R * HD * 4},         {&k->kvr, R * HD * 4},
        {&k->skv, R * HD * 4},          {&k->ssc, R * HD * 4},         {&k->oa, R * OG * OL * 4},
        {&k->iq, R * IXH * IXD * 4},    {&k->iwx, R * IXH * 4},        {&k->q, (size_t)CK_ATT * NH * HD * 4},
        {&k->asc, (size_t)CK_ATT * NH * DSV41A_LMAX * 4}, {&k->isc, CK_IDX_BYTES}, {&k->ibm, CK_IDX_BYTES},
        {&k->mask, R * CK_NMASK * 4},   {&k->idx, NIX * R * ITOPK * 4}, {&k->cnt, NIX * R * 4},
        {&k->rlog, R * NE * 4},         {&k->ids, R * TOPK * 4},       {&k->rw, R * TOPK * 4},
        {&k->sg, R * FF * 4},           {&k->su, R * FF * 4},          {&k->erh[0], R * NENG * EIN * 2},
        {&k->erh[1], R * NENG * EIN * 2}, {&k->ekv, (size_t)CK_ENG * EOUT * 4},
        // the scratch of every chunk length up to rows (the T <= 32 kernels keep h in f32)
        {&k->moe, MAX(MAX(dsv41_moe_scratch_bytes((uint32_t)R), dsv41_moe_scratch_bytes((uint32_t)MIN(R, (size_t)DSV41_MOE_SMALL_T))),
                      (size_t)256)},
    };
    size_t total = 0;
    for (size_t i = 0; i < COUNT(bs); i++) {
        TRY(gpu_new_buffer(m->g, bs[i].bytes, bs[i].b));
        total += bs[i].bytes;
    }
    dbg("model: prefill chunks of up to %u tokens, %.2f GB of scratch\n", k->rows, (double)total / 1e9);
    return OK;
}

static Err load_scratch(Model *m) {
    struct {
        sx_buffer **b;
        size_t bytes;
    } bs[] = {
        {&m->st, HCW * 4},       {&m->part, SLICES * (MIX + 1) * 4}, {&m->apre, 16},       {&m->apost, 16},
        {&m->acomb, 64},         {&m->fpre, 16},                     {&m->fpost, 16},      {&m->fcomb, 64},
        {&m->e0, 16},            {&m->xa, H * 4},                    {&m->xf, H * 4},      {&m->qa, QL * 4},
        {&m->qr, QL * 4},        {&m->kvx, HD * 4},                  {&m->kvr, HD * 4},    {&m->q, NH * HD * 4},
        {&m->skv, HD * 4},       {&m->ssc, HD * 4},                  {&m->iq, IXH * IXD * 4}, {&m->iwx, IXH * 4},
        {&m->o, NH * HD * 4},    {&m->oa, OG * OL * 4},              {&m->f, H * 4},       {&m->rlog, NE * 4},
        {&m->ids, NLAYERS * 32}, {&m->rw, NLAYERS * 32},             {&m->h, TOPK * FF * 4}, {&m->yr, H * 4},
        {&m->hs, FF * 4},        {&m->ys, H * 4},                    {&m->erows, NENG * EIN * 4}, {&m->ekv, EOUT * 4},
        {&m->tok, 16},           {&m->idx, NIX * ITOPK * 4},         {&m->cnt, NIX * 4},   {&m->asc, NH * DSV41A_LMAX * 4},
        {&m->dummy, 1u << 16},   {&m->logits, VOCAB * 4},
    };
    for (size_t i = 0; i < COUNT(bs); i++) TRY(gpu_new_buffer(m->g, bs[i].bytes, bs[i].b));
    gpu_floats(m->e0)[0] = 1.0f; // the attention input of layer 0: stream 0
    return OK;
}

static Err load_engram(Arena *a, Model *m) {
    const Pack *pack = m->pack;
    m->tmap = ARENA_ARRAY(a, int32_t, CONFIG_ENGRAM_MAP);
    if (!m->tmap) return "OutOfMemory";
    const GgufKv *tm = gguf_kv(pack, "deepseek41.engram.token_map");
    if (!tm || !gguf_arr_copy(tm, GGUF_I32, m->tmap, CONFIG_ENGRAM_MAP)) return "Dsv41EngramMeta";
    const GgufKv *mu = gguf_kv(pack, "deepseek41.ple.layer_multipliers");
    const GgufKv *pr = gguf_kv(pack, "deepseek41.ple.head_vocab_sizes");
    const GgufKv *of = gguf_kv(pack, "deepseek41.ple.head_offsets");
    if (!mu || !pr || !of || gguf_arr_len(mu) != COUNT(m->emult) || gguf_arr_len(pr) != COUNT(m->eprime) ||
        gguf_arr_len(of) != COUNT(m->eoff))
        return "Dsv41EngramMeta";
    int64_t maxtok = 0;
    for (size_t i = 0; i < CONFIG_ENGRAM_MAP; i++) maxtok = MAX(maxtok, (int64_t)m->tmap[i]);
    for (size_t i = 0; i < COUNT(m->emult); i++) {
        int64_t v;
        if (!gguf_arr_i64(mu, i, &v) || v <= 0) return "Dsv41EngramMeta";
        m->emult[i] = (uint64_t)v;
        // products token * multiplier stay below 2^63 (the oracle asserts it): uint64 and int64 agree
        if ((unsigned __int128)maxtok * (uint64_t)v >= ((unsigned __int128)1 << 63)) return "Dsv41EngramMeta";
    }
    for (size_t i = 0; i < COUNT(m->eprime); i++) {
        int64_t p, o;
        if (!gguf_arr_i64(pr, i, &p) || !gguf_arr_i64(of, i, &o) || p <= 0 || o < 0) return "Dsv41EngramMeta";
        m->eprime[i] = (uint64_t)p;
        m->eoff[i] = (uint64_t)o;
    }
    const TensorInfo *t = pack_get(pack, S("per_layer_token_embd.weight"));
    if (!t || t->dtype != DTYPE_IQ4_NL || t->rank != 2 || t->shape[1] != CONFIG_ENGRAM_DIM) return "MissingTensor";
    m->etab = pack_data(pack, t);
    m->etab_rows = t->shape[0];
    // every head's bucket range inside the table, the ranges in order (the oracle asserts they tile
    // it): a row id is offset + hash % prime, so this bounds every read of the table
    for (size_t i = 0; i < COUNT(m->eoff); i++) {
        if (m->eoff[i] > m->etab_rows || m->eprime[i] > m->etab_rows - m->eoff[i]) return "Dsv41EngramMeta";
        if (i && m->eoff[i] < m->eoff[i - 1] + m->eprime[i - 1]) return "Dsv41EngramMeta";
    }
    return OK;
}

// SAETTA_DSV41_ROUTES=<golden dir>: the oracle's experts of every token (routes.u8 [40][n][6]) into
// froutes [n][40][8].
static Err load_routes(Model *m, const char *dir) {
    char *rb;
    size_t rl;
    char path[1024];
    snprintf(path, sizeof path, "%s/routes.u8", dir);
    TRY(read_file(path, (size_t)1 << 30, &rb, &rl));
    const size_t n = rl / (NLAYERS * TOPK);
    Err e = n == 0 || rl != n * NLAYERS * TOPK ? "GoldenSizeMismatch" : OK;
    if (!e) e = gpu_new_buffer(m->g, n * NLAYERS * 32, &m->froutes);
    if (!e) {
        uint32_t *r = sx_buffer_contents(m->froutes);
        const uint8_t *src = (const uint8_t *)rb;
        for (size_t l = 0; l < NLAYERS; l++)
            for (size_t t = 0; t < n; t++)
                for (size_t k = 0; k < TOPK; k++) {
                    if (src[(l * n + t) * TOPK + k] >= NE) e = "BadExpertId";
                    r[(t * NLAYERS + l) * 8 + k] = src[(l * n + t) * TOPK + k];
                }
        m->routes_n = n;
    }
    free(rb);
    return e;
}

// SAETTA_DSV41_FORCE=<golden dir>: the oracle's streams and pre-mixes (see Model); its routes too.
static Err load_force(Model *m, const char *dir) {
    char *xb, *pb;
    size_t xl, pl;
    char path[1024];
    snprintf(path, sizeof path, "%s/x_layers.f32", dir);
    TRY(read_file(path, (size_t)1 << 33, &xb, &xl));
    snprintf(path, sizeof path, "%s/hc_pre.f32", dir);
    Err e = read_file(path, (size_t)1 << 30, &pb, &pl);
    if (e) {
        free(xb);
        return e;
    }
    const size_t n = xl / (NLAYERS * HCW * 4);
    if (n == 0 || xl != n * NLAYERS * HCW * 4 || pl != n * NLAYERS * HC * 4) e = "GoldenSizeMismatch";
    if (!e && !m->froutes) e = load_routes(m, dir);
    if (!e && m->routes_n != n) e = "GoldenSizeMismatch";
    if (!e) e = gpu_new_buffer(m->g, xl, &m->fx);
    if (!e) e = gpu_new_buffer(m->g, n * NLAYERS * 16, &m->fpre_g);
    if (!e) {
        memcpy(sx_buffer_contents(m->fx), xb, xl);
        memcpy(sx_buffer_contents(m->fpre_g), pb, pl);
        m->force_n = n;
    }
    free(xb);
    free(pb);
    return e;
}

Err model_load(Arena *a, const Pack *pack, Gpu *g, Model **out) {
    if (!pack->gguf) return "BadPack";
    FILE *devnull = fopen("/dev/null", "w");
    size_t bad = model_check_pack(a, pack, devnull ? devnull : stderr);
    if (devnull) fclose(devnull);
    if (bad) {
        (void)model_check_pack(a, pack, stderr);
        return "BadPack";
    }
    if (g->segs) return "Streamed"; // this pack runs resident
    Model *m = ARENA_NEW(a, Model);
    if (!m) return "OutOfMemory";
    memset(m, 0, sizeof *m);
    m->arch = &dsv41_arch;
    m->pack = pack;
    m->g = g;
    TRY(load_pipes(g, &m->p));
    TRY(dsv41_dense_init(g, &m->dp));
    TRY(dsv41_moe_init(g, &m->mp));
    for (size_t l = 0; l < NLAYERS; l++) TRY(load_layer(a, m, l));
    TRY(lin(m, "token_embd.weight", &m->emb));
    TRY(lin(m, "output.weight", &m->head));
    TRY(tensor(m, "output_norm.weight", DTYPE_F32, &m->out_norm));
    TRY(load_engram(a, m));
    TRY(load_scratch(m));
    TRY(load_chunk(m));
    const char *dd = getenv("SAETTA_DSV41_DEBUG");
    if (dd && *dd) {
        char *e1, *e2;
        m->dbg_layer = strtol(dd, &e1, 10);
        m->dbg_pos = *e1 == ':' ? strtol(e1 + 1, &e2, 10) : -1;
        m->dbg_file = *e1 == ':' && *e2 == ':' ? fopen(e2 + 1, "wb") : NULL;
        if (*e1 == ':' && *e2 == ':' && !m->dbg_file) return "OpenFailed";
        if (m->dbg_file) TRY(gpu_new_buffer(g, (2 * HCW + 6 * H + 16 + TOPK * FF) * 4, &m->dbgb));
    }
    const char *rd = getenv("SAETTA_DSV41_ROUTES");
    if (rd && *rd) {
        TRY(load_routes(m, rd));
        m->replay_on = true;
    }
    const char *fd = getenv("SAETTA_DSV41_FORCE");
    if (fd && *fd) {
        TRY(load_force(m, fd));
        m->force_on = m->replay_on = true;
        dbg("model: SAETTA_DSV41_FORCE: the oracle's layer inputs and experts from %s for the first %zu positions\n", fd,
            m->force_n);
    }
    dbg("model: DeepSeek-V4.1-Flash, resident; Engram table of %llu rows read on the host\n",
        (unsigned long long)m->etab_rows);
    *out = m;
    return OK;
}

// ---- Engram on the host ---------------------------------------------------------------------

// IQ4_NL's 16 levels (ggml-common.h kvalues_iq4nl, llama.cpp 9197945, MIT, the ggml authors).
static const int8_t iq4nl_levels[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// One table row (256 values, 8 blocks of 32: f16 d, 16 bytes of nibbles) as ggml's
// dequantize_row_iq4_nl: y[j] = d * level[q[j] & 15], y[j + 16] = d * level[q[j] >> 4].
static void iq4nl_row(const uint8_t *row, float *y) {
    for (size_t b = 0; b < CONFIG_ENGRAM_DIM / 32; b++) {
        const uint8_t *blk = row + b * 18;
        _Float16 dh;
        memcpy(&dh, blk, 2);
        const float d = (float)dh;
        for (size_t j = 0; j < 16; j++) {
            y[b * 32 + j] = d * (float)iq4nl_levels[blk[2 + j] & 15];
            y[b * 32 + j + 16] = d * (float)iq4nl_levels[blk[2 + j] >> 4];
        }
    }
}

// The compressed id of a token, -1 when it has none (out of the map).
static int64_t eng_cid(const Model *m, int64_t t) {
    return t < 0 || t >= (int64_t)CONFIG_ENGRAM_MAP ? -1 : (int64_t)m->tmap[t];
}

// Row ids of Engram module e for the token with the history hist (hist[s - 1] = the token at pos -
// s, valid for s <= pos): llama.cpp's build_engram ids (D41:240-278, tools/ref_dsv41.py
// engram_ids).
static void engram_ids(const Model *m, size_t e, uint32_t token, const uint32_t *hist, size_t pos, uint64_t ids[ECOLS]) {
    const int64_t pad = (int64_t)m->tmap[CONFIG_ENGRAM_PAD];
    const uint64_t *mult = m->emult + e * CONFIG_ENGRAM_NGRAM;
    const uint64_t *prime = m->eprime + e * ECOLS, *off = m->eoff + e * ECOLS;
    uint64_t toks[CONFIG_ENGRAM_NGRAM];
    int64_t ch = eng_cid(m, token);
    bool blocked = ch == -1;
    toks[0] = (uint64_t)(blocked ? pad : ch);
    for (size_t s = 1; s < CONFIG_ENGRAM_NGRAM; s++) {
        ch = s > pos ? -1 : eng_cid(m, hist[s - 1]);
        blocked = blocked || ch == -1;
        toks[s] = (uint64_t)(blocked ? pad : ch);
    }
    uint64_t rolling = toks[0] * mult[0];
    for (size_t o = 1; o < CONFIG_ENGRAM_NGRAM; o++) {
        rolling ^= toks[o] * mult[o];
        for (size_t h = 0; h < CONFIG_ENGRAM_HEADS; h++) {
            const size_t col = (o - 1) * CONFIG_ENGRAM_HEADS + h;
            ids[col] = rolling % prime[col] + off[col];
        }
    }
}

// Both modules' 24 rows of the token, dequantized into m->erows [2][6144] (page faults on the
// mapped table are the per-token path's allowed exception).
static void engram_rows(Model *m, uint32_t token, const uint32_t *hist, size_t pos) {
    float *y = gpu_floats(m->erows);
    for (size_t e = 0; e < NENG; e++) {
        uint64_t ids[ECOLS];
        engram_ids(m, e, token, hist, pos, ids);
        for (size_t c = 0; c < ECOLS; c++) iq4nl_row(m->etab + ids[c] * EROWB, y + e * EIN + c * CONFIG_ENGRAM_DIM);
    }
}

// ---- encoding -----------------------------------------------------------------------------

static void enc_bf16(Model *m, sx_cmd *c, const Mat *w, sx_buffer *x, sx_buffer *y) {
    Dsv4GlueMvP p = {w->in, w->out, w->shift, 0};
    DISP(c, m->p.bf16mv, (w->out + 7) / 8, 1, 1, 256, w->a, B(x), B(y), BYTES(p));
}
static void enc_mv(Model *m, sx_cmd *c, const Dsv41Lin *l, sx_buffer *x, sx_buffer *y) {
    dsv41_encode_mv(&m->dp, c, l, B(x), l->in, l->out, B(y), l->out, 1);
}
// The mixer of one sublayer: pre, post, comb from the streams.
static void enc_mixer(Model *m, sx_cmd *c, sx_arg fn, sx_arg scale, sx_arg base, sx_buffer *pre, sx_buffer *post,
                      sx_buffer *comb) {
    DISP(c, m->p.mix, MIX, SLICES, 1, 128, fn, B(m->st), B(m->part));
    DISP(c, m->p.split, 1, 1, 1, 32, B(m->part), scale, base, B(pre), B(post), B(comb));
}
static void enc_cnorm(Model *m, sx_cmd *c, sx_buffer *w, sx_arg nw, sx_buffer *y) {
    uint32_t wst = HC;
    DISP(c, m->p.cnorm, 1, 1, 1, 256, B(m->st), B(w), nw, B(y), gpu_u32_arg(&wst));
}
static void enc_post(Model *m, sx_cmd *c, sx_buffer *post, sx_buffer *comb) {
    DISP(c, m->p.post, H / 4 / 256, 1, 1, 256, B(m->f), B(m->st), B(post), B(comb), B(m->st));
}
static void enc_copy(Model *m, sx_cmd *c, sx_arg src, sx_arg dst, uint32_t nfloats) {
    uint32_t n4 = nfloats / 4;
    DISP(c, m->p.copy, (n4 + 255) / 256, 1, 1, 256, src, dst, gpu_u32_arg(&n4));
}

// Attention of layer l for the token at pos, from xa (the normed input) to f.
static void enc_attn(Model *m, DsSession *d, sx_cmd *c, size_t l, uint32_t pos) {
    const L41 *L = &m->L[l];
    const uint32_t R = L->ratio;
    const uint32_t nv = R ? (pos + 1) / R : 0;
    const sx_arg cs = B(R ? d->cs_yarn : d->cs_plain);
    Dsv41AttnP P = {pos, 1, 0, R, d->ls, 0, ITOPK, 0};
    // q_a and kv on the same input, q_a's norm, q_b; the KV row and the q rope
    dsv41_encode_mv_dual(&m->dp, c, &L->q_a, &L->kv, B(m->xa), H, B(m->qa), QL, B(m->kvx), HD, 1);
    uint32_t nq = QL;
    DISP(c, m->p.rms, 1, 1, 1, 256, B(m->qa), L->q_a_norm, B(m->qr), gpu_u32_arg(&nq));
    enc_mv(m, c, &L->q_b, m->qr, m->q);
    DISP(c, m->p.kv, 1, 1, 1, 128, B(m->kvx), L->kv_norm, cs, B(m->kvr), BYTES(P));
    DISP(c, m->p.rope_q, NH / 8, 1, 1, 256, B(m->q), cs, BYTES(P));
    sx_arg cache = B(m->dummy), idx = B(m->dummy), cnt = B(m->dummy);
    if (R) {
        cache = cache_at(d, (size_t)L->kvs);
        idx = AT(m->idx, (size_t)L->ixs * ITOPK * 4);
        cnt = AT(m->cnt, (size_t)L->ixs * 4);
    }
    if (L->own_kv) {
        // the compressor on the attention input: a row when the token completes its group
        enc_bf16(m, c, &L->c_kv, m->xa, m->skv);
        if (R == 2) enc_bf16(m, c, &L->c_gate, m->xa, m->ssc);
        const uint32_t ne = (pos + 1) / R - pos / R;
        const sx_arg st = cst_at(d, (size_t)L->kvs);
        if (ne)
            DISP(c, R == 1 ? m->p.cmp1 : m->p.cmp2, ne, 1, 1, 256, B(m->skv), B(m->ssc), st, L->c_norm, L->ak, L->k_norm, cs,
                 cache, BYTES(P));
        if (R == 2) DISP(c, m->p.cst, 2, 1, 1, 256, B(m->skv), B(m->ssc), st, BYTES(P));
    }
    if (L->own_ix && nv > 0) {
        enc_bf16(m, c, &L->i_qb, m->qr, m->iq);
        DISP(c, m->p.rope_iq, IXH / 8, 1, 1, 256, B(m->iq), cs, BYTES(P));
        enc_bf16(m, c, &L->i_proj, m->xa, m->iwx);
        const uint32_t nb = (nv + DSV41A_CBS - 1) / DSV41A_CBS;
        // the candidate stage acts only when the query sees more than 2048 blocks
        const bool cand = nb > DSV41A_CTOPK;
        Dsv41AttnP Pi = P;
        Pi.nmask = cand && l > CONFIG_CAND_SOURCE ? d->nmask : 0;
        DISP(c, m->p.isc, (nv + 31) / 32, 1, 1, 128, cache, B(m->iq), B(m->iwx), B(d->mask), B(d->scores), BYTES(Pi));
        if (cand && l == CONFIG_CAND_SOURCE) {
            Dsv41AttnP Pc = P;
            Pc.nmask = d->nmask;
            DISP(c, m->p.bmx, (nb + 255) / 256, 1, 1, 256, B(d->scores), B(d->bm), BYTES(Pc));
            DISP(c, m->p.cand, 1, 1, 1, 1024, B(d->bm), B(d->mask), B(m->dummy), BYTES(Pc));
        }
        DISP(c, m->p.topk, 1, 1, 1, 1024, B(d->scores), idx, cnt, BYTES(P));
    }
    // sparse attention over [window | selected rows] with the sink, then the window write
    const sx_arg ring = ring_at(d, l);
    DISP(c, m->p.asc, DSV41A_LMAX / 64, NH / 16, 1, 128, B(m->q), ring, B(m->kvr), cache, idx, cnt, B(m->asc), BYTES(P));
    DISP(c, m->p.apv, HD / 64, NH / 16, 1, 128, B(m->asc), ring, B(m->kvr), cache, idx, cnt, L->sink, cs, B(m->o), BYTES(P));
    DISP(c, m->p.store, 1, 1, 1, 128, B(m->kvr), ring, BYTES(P));
    // 8 groups of 8 heads through wo_a, then wo_b
    dsv41_encode_mv(&m->dp, c, &L->wo_a, B(m->o), NH * HD, OL, B(m->oa), OG * OL, 1);
    enc_mv(m, c, &L->wo_b, m->oa, m->f);
}

// MoE of layer l on xf, into f: router, routed experts, shared expert.
static void enc_moe(Model *m, sx_cmd *c, size_t l, uint32_t pos, bool forced) {
    const L41 *L = &m->L[l];
    enc_bf16(m, c, &L->router, m->xf, m->rlog);
    const sx_arg ids = AT(m->ids, l * 32), rw = AT(m->rw, l * 32);
    struct {
        uint32_t forced, ldo, ldf;
    } rp = {forced, 8, 0};
    const sx_arg fids = forced ? AT(m->froutes, ((size_t)pos * NLAYERS + l) * 32) : B(m->dummy);
    DISP(c, m->p.router, 1, 1, 1, NE, B(m->rlog), L->gate_bias, fids, ids, rw, BYTES(rp));
    uint32_t T = 1;
    DISP(c, L->p_gu, FF / 8, TOPK, 1, 64, L->ge, L->ue, B(m->xf), ids, B(m->h), gpu_u32_arg(&T));
    DISP(c, L->p_dn, H / 16, 1, 1, 128, L->de, B(m->h), ids, rw, B(m->yr), gpu_u32_arg(&T));
    dsv41_encode_mv_gateup(&m->dp, c, &L->sh_gate, &L->sh_up, (float)CONFIG_SWIGLU_LIMIT, B(m->xf), H, B(m->hs), FF, 1);
    enc_mv(m, c, &L->sh_down, m->hs, m->ys);
    uint32_t n = H;
    DISP(c, m->p.add, H / 256, 1, 1, 256, B(m->yr), B(m->ys), B(m->f), gpu_u32_arg(&n));
}

// Before the live state moves (a step or a prefill writes the rings, the pair state and the rows at
// the position): ck[1], the reply's end, has no copy of its own and holds only while it is the live
// state, so it stops holding now, before the first write, whether the call then finishes or fails
// (a failed request saves nothing, and a later swap or retry must not take the half-written state
// for it). ck[0] keeps its copy and stays below the position.
static void leave_reply_end(Session *s) {
    if (s->ck[1].tokens.len) s->ck[1].tokens.len = 0;
}

// One token at s->pos, one command buffer. trace: the streams after each layer l go to row
// (l * tstride + trow) of it ([.][20480] floats).
static Err step(Model *m, Session *s, uint32_t token, sx_buffer *trace, size_t trow, size_t tstride) {
    DsSession *d = dss(s);
    const size_t pos = s->pos;
    if (pos >= s->cap) return "ContextFull";
    if (token >= VOCAB) return "BadToken";
    const bool forced = m->force_on && m->fx && pos < m->force_n;
    const bool replay = m->replay_on && m->froutes && pos < m->routes_n;
    leave_reply_end(s);
    // host inputs: the token (4 copies: one embedding row per stream), the Engram rows, the
    // index-list counts of sources that see no compressed row yet
    int32_t *tk = sx_buffer_contents(m->tok);
    for (size_t k = 0; k < HC; k++) tk[k] = (int32_t)token;
    engram_rows(m, token, d->hist, pos);
    memset(sx_buffer_contents(m->cnt), 0, NIX * 4);
    sx_cmd *c = sx_cmd_begin(m->g->dev);
    if (!c) return "GpuFailed";
    dsv41_encode_gather(&m->dp, c, &m->emb, B(m->tok), B(m->st), H, HC);
    for (size_t l = 0; l < NLAYERS; l++) {
        const L41 *L = &m->L[l];
        if (forced && l > 0) {
            enc_copy(m, c, AT(m->fx, (pos * NLAYERS + l - 1) * HCW * 4), B(m->st), HCW);
            enc_copy(m, c, AT(m->fpre_g, (pos * NLAYERS + l - 1) * 16), B(m->fpre), 4);
        }
        if (L->eng >= 0) {
            dsv41_encode_mv(&m->dp, c, &L->ekv, AT(m->erows, (size_t)L->eng * EIN * 4), EIN, EOUT, B(m->ekv), EOUT, 1);
            DISP(c, m->p.engram, HC, 1, 1, 256, B(m->st), B(m->ekv), L->egate);
        }
        const bool dbg = m->dbgb && (long)l == m->dbg_layer && (long)pos == m->dbg_pos;
        if (dbg) enc_copy(m, c, B(m->st), AT(m->dbgb, 0), HCW);
        enc_mixer(m, c, L->hca_fn, L->hca_scale, L->hca_base, m->apre, m->apost, m->acomb);
        enc_cnorm(m, c, l == 0 ? m->e0 : m->fpre, L->attn_norm, m->xa);
        enc_attn(m, d, c, l, (uint32_t)pos);
        if (dbg) enc_copy(m, c, B(m->xa), AT(m->dbgb, HCW * 4), H);
        if (dbg) enc_copy(m, c, B(m->f), AT(m->dbgb, (HCW + H) * 4), H);
        enc_post(m, c, m->apost, m->acomb);
        if (dbg) enc_copy(m, c, B(m->st), AT(m->dbgb, (HCW + 2 * H) * 4), HCW);
        enc_mixer(m, c, L->hcf_fn, L->hcf_scale, L->hcf_base, m->fpre, m->fpost, m->fcomb);
        enc_cnorm(m, c, m->apre, L->ffn_norm, m->xf);
        enc_moe(m, c, l, (uint32_t)pos, replay);
        if (dbg) {
            enc_copy(m, c, B(m->xf), AT(m->dbgb, (2 * HCW + 2 * H) * 4), H);
            enc_copy(m, c, B(m->yr), AT(m->dbgb, (2 * HCW + 3 * H) * 4), H);
            enc_copy(m, c, B(m->ys), AT(m->dbgb, (2 * HCW + 4 * H) * 4), H);
            enc_copy(m, c, B(m->f), AT(m->dbgb, (2 * HCW + 5 * H) * 4), H);
            enc_copy(m, c, AT(m->ids, l * 32), AT(m->dbgb, (2 * HCW + 6 * H) * 4), 8);
            enc_copy(m, c, AT(m->rw, l * 32), AT(m->dbgb, (2 * HCW + 6 * H + 8) * 4), 8);
            enc_copy(m, c, B(m->h), AT(m->dbgb, (2 * HCW + 6 * H + 16) * 4), TOPK * FF);
        }
        enc_post(m, c, m->fpost, m->fcomb);
        if (trace) enc_copy(m, c, B(m->st), AT(trace, (l * tstride + trow) * HCW * 4), HCW);
    }
    enc_cnorm(m, c, m->fpre, m->out_norm, m->xa);
    enc_mv(m, c, &m->head, m->xa, m->logits);
    sx_cmd_commit(c);
    char err[512];
    if (sx_cmd_wait(c, err, sizeof err) != 0) {
        dbg("command buffer: %s\n", err);
        return "GpuFailed";
    }
    // diagnostic only: this write (a syscall in step) breaks the per-token rule, and happens only
    // with SAETTA_DSV41_DEBUG set, at the one position it names
    if (m->dbgb && (long)pos == m->dbg_pos) {
        fwrite(sx_buffer_contents(m->dbgb), 1, sx_buffer_length(m->dbgb), m->dbg_file);
        fflush(m->dbg_file);
    }
    for (size_t k = CONFIG_ENGRAM_NGRAM - 2; k > 0; k--) d->hist[k] = d->hist[k - 1];
    d->hist[0] = token;
    s->pos = pos + 1;
    return OK;
}

Err model_step(Model *m, Session *s, uint32_t token, float **logits) {
    TRY(step(m, s, token, s->trace ? s->trace_buf : NULL, 0, 1));
    if (s->trace) memcpy(s->trace, gpu_floats(s->trace_buf), s->trace_len * sizeof(float));
    *logits = gpu_floats(m->logits);
    return OK;
}

// ---- prefill chunks -------------------------------------------------------------------------
//
// A chunk of T tokens at positions pos0 .. pos0 + T - 1 runs every layer for all its rows in one
// command buffer, with the decode step's semantics row by row: the same kernels on T rows (the
// attention side's chunk forms, the mixer, norms, router and Engram gate with a row index), the
// window ring and the compressed caches written as T decode steps would leave them (the ratio-2
// pair state carried across chunks), the routes chosen on the GPU (dsv41_moe_encode's expert
// lists). The dense linears run as prompt matmuls with half inputs and half weight tiles (f32
// sums), the BF16 router, compressor and indexer projections and the mixer's mixes as an f32
// tiled matmul (d41_mmf), so the rows agree with decode within the tolerances verify gates
// (TOL_DSV41_PREFILL_*), not bit for bit. The Engram rows of the chunk are read and dequantized
// on the host (page faults on the mapped table) while the GPU runs the previous chunk. Layers after
// the last KV source run only the rows the chunk's end needs (prune_rows), unless a caller reads
// every row (verify).

// The constant D41MmfP of d41_mmf_*.
typedef struct {
    uint32_t zk, N, M, ldw, ldx, ldy, zy, shift;
} D41MmfP;

// y[z zy + m ldy + n] = sum over the K / Z inputs of slice z of W[n][k] x[m][k] (W rows ldw apart,
// BF16 when bf else f32, `shift` bytes after w).
static void mmf(Model *m, sx_cmd *c, bool bf, sx_arg w, uint32_t shift, uint32_t N, uint32_t ldw, uint32_t K, sx_arg x,
                uint32_t ldx, sx_arg y, uint32_t ldy, uint32_t M, uint32_t Z, uint32_t zy) {
    D41MmfP P = {K / Z, N, M, ldw, ldx, ldy, zy, shift};
    DISP(c, bf ? m->p.mmf_bf : m->p.mmf_f, (N + 31) / 32, (M + 31) / 32, Z, 128, w, x, y, BYTES(P));
}
// y [M][out] = W x for a BF16 matrix, x rows ldx floats apart.
static void mmb(Model *m, sx_cmd *c, const Mat *w, sx_arg x, uint32_t ldx, sx_arg y, uint32_t M) {
    mmf(m, c, true, w->a, w->shift, w->out, w->in, w->in, x, ldx, y, w->out, M, 1, 0);
}
// The prompt matmul of a Q5_K / Q8_0 linear on half rows xh (ldx apart; grouped by rpg).
static void mmq(Model *m, sx_cmd *c, const Dsv41Lin *l, sx_arg xh, uint32_t ldx, uint32_t rpg, sx_arg y, uint32_t ldy,
                uint32_t M) {
    dsv41_encode_mm(&m->dp, c, l, xh, ldx, rpg, y, ldy, M, false);
}
static void to_half(Model *m, sx_cmd *c, sx_arg x, uint32_t ldx, sx_arg xh, uint32_t K, uint32_t M) {
    dsv41_encode_to_half(&m->dp, c, x, ldx, xh, K, M);
}
// T rows of n4 float4: dst row t at dst + t dst4, from src + t src4.
static void copy_rows(Model *m, sx_cmd *c, sx_arg src, sx_arg dst, uint32_t n4, uint32_t src4, uint32_t dst4, uint32_t T) {
    const uint32_t p[4] = {n4, src4, dst4, 0};
    DISP(c, m->p.copy_rows, (n4 + 255) / 256, T, 1, 256, src, dst, gpu_bytes_arg(p, sizeof p));
}

// SAETTA_DSV41_PROF: the work encoded in c since the last cut, timed as part `part` of layer l;
// the command buffer to encode the next part into (c itself when not profiling).
static sx_cmd *pcut(Model *m, sx_cmd *c, size_t l, int part) {
    if (!m->prof) return c;
    double t = 0;
    char err[512];
    if (sx_cmd_finish_timed(c, &t, err, sizeof err) != 0) dbg("dsv41 prof: %s\n", err);
    m->prof_s[l][part] += t;
    return sx_cmd_begin(m->g->dev);
}
#define CUT(l, part) (c = pcut(m, c, (l), (part)))

// Row s of a chunk buffer whose rows are `bytes` apart.
#define ROWS(b, bytes) AT((b), (size_t)s * (bytes))

// The mixer of one sublayer on rows s .. T - 1 of streams.
static sx_cmd *c_mixer(Model *m, sx_cmd *c, size_t l, uint32_t s, uint32_t T, sx_arg fn, sx_arg scale, sx_arg base,
                       sx_buffer *pre, sx_buffer *post, sx_buffer *comb) {
    Chunk *k = &m->ck;
    const uint32_t n = T - s;
    const sx_arg st = ROWS(k->st, HCW * 4), part = ROWS(k->part, SLICES * (MIX + 1) * 4);
    mmf(m, c, false, fn, 0, MIX, HCW, HCW, st, HCW, part, SLICES * (MIX + 1), n, SLICES, MIX + 1);
    CUT(l, PF_MIXMM);
    DISP(c, m->p.sumsq, SLICES, n, 1, 256, st, part);
    DISP(c, m->p.split, n, 1, 1, 32, part, scale, base, ROWS(pre, 16), ROWS(post, 16), ROWS(comb, 64));
    CUT(l, PF_MIX);
    return c;
}
// w: the pre-mix rows (wst floats apart; 0: one row for all)
static void c_cnorm(Model *m, sx_cmd *c, uint32_t s, uint32_t T, sx_arg w, uint32_t wst, sx_arg nw, sx_buffer *y) {
    w.offset += (size_t)s * wst * 4;
    DISP(c, m->p.cnorm, T - s, 1, 1, 256, ROWS(m->ck.st, HCW * 4), w, nw, ROWS(y, H * 4), gpu_u32_arg(&wst));
}
static void c_post(Model *m, sx_cmd *c, uint32_t s, uint32_t T, sx_buffer *post, sx_buffer *comb) {
    Chunk *k = &m->ck;
    DISP(c, m->p.post, H / 4 / 256, T - s, 1, 256, ROWS(k->f, H * 4), ROWS(k->st, HCW * 4), ROWS(post, 16), ROWS(comb, 64),
         ROWS(k->st, HCW * 4));
}

// Attention of layer l, from xa to f: the window KV rows of rows si .. T - 1 (and the compressor,
// which needs si = 0), the queries and outputs of rows so .. T - 1 (so >= si). Rows si .. so - 1
// are only keys for the queries after them: the last WIN of them go to the ring before the first
// query, which reads them there as earlier positions (the window reaches WIN - 1 back).
static sx_cmd *c_attn(Model *m, DsSession *d, sx_cmd *c, size_t l, uint32_t pos0, uint32_t si, uint32_t so, uint32_t T) {
    Chunk *k = &m->ck;
    const L41 *L = &m->L[l];
    const uint32_t R = L->ratio, rows = k->rows, ni = T - si, no = T - so;
    const uint32_t nvmax = R ? (pos0 + T) / R : 0; // visible rows of the chunk's last query
    const sx_arg cs = B(R ? d->cs_yarn : d->cs_plain);
    const Dsv41AttnP P = {pos0, T, 0, R, 0, 0, ITOPK, 0}, Pk = {pos0 + si, ni, 0, R, 0, 0, ITOPK, 0};
    // q_a and kv on half(xa), q_a's norm; the KV rows (rope at each row's position)
    uint32_t s = si;
    to_half(m, c, ROWS(k->xa, H * 4), H, ROWS(k->hb, H * 2), H, ni);
    mmq(m, c, &L->kv, ROWS(k->hb, H * 2), H, HD, ROWS(k->kvx, HD * 4), HD, ni);
    DISP(c, m->p.kv, ni, 1, 1, 128, ROWS(k->kvx, HD * 4), L->kv_norm, cs, ROWS(k->kvr, HD * 4), BYTES(Pk));
    s = so;
    mmq(m, c, &L->q_a, ROWS(k->hb, H * 2), H, QL, ROWS(k->qa, QL * 4), QL, no);
    uint32_t nq = QL;
    DISP(c, m->p.rms, no, 1, 1, 256, ROWS(k->qa, QL * 4), L->q_a_norm, ROWS(k->qr, QL * 4), gpu_u32_arg(&nq));
    CUT(l, PF_QKV);
    sx_arg cache = B(m->dummy), idx0 = B(m->dummy), cnt0 = B(m->dummy);
    if (R) cache = cache_at(d, (size_t)L->kvs);
    const size_t ixrow = R ? (size_t)L->ixs * rows : 0; // this layer's index lists start at row ixrow
    if (L->own_kv) {
        // the compressor: every row a token of the chunk completes, the pair state for the next
        mmb(m, c, &L->c_kv, B(k->xa), H, B(k->skv), T);
        if (R == 2) mmb(m, c, &L->c_gate, B(k->xa), H, B(k->ssc), T);
        CUT(l, PF_CMPMM);
        const uint32_t ne = (pos0 + T) / R - pos0 / R;
        const sx_arg st = cst_at(d, (size_t)L->kvs);
        if (ne)
            DISP(c, R == 1 ? m->p.cmp1 : m->p.cmp2, ne, 1, 1, 256, B(k->skv), B(k->ssc), st, L->c_norm, L->ak, L->k_norm, cs,
                 cache, BYTES(P));
        if (R == 2) DISP(c, m->p.cst, 2, 1, 1, 256, B(k->skv), B(k->ssc), st, BYTES(P));
        CUT(l, PF_CMP);
    }
    if (L->own_ix && nvmax > 0) {
        const Dsv41AttnP Pq = {pos0 + so, no, 0, R, 0, 0, ITOPK, 0};
        mmb(m, c, &L->i_qb, ROWS(k->qr, QL * 4), QL, ROWS(k->iq, IXH * IXD * 4), no);
        DISP(c, m->p.rope_iq, IXH / 8, no, 1, 256, ROWS(k->iq, IXH * IXD * 4), cs, BYTES(Pq));
        mmb(m, c, &L->i_proj, ROWS(k->xa, H * 4), H, ROWS(k->iwx, IXH * 4), no);
        CUT(l, PF_IDXMM);
        // the candidate stage acts on a query that sees more than 2048 blocks; a query with fewer
        // gets every block (its mask selects all), as decode skipping it
        const uint32_t nbmax = (nvmax + DSV41A_CBS - 1) / DSV41A_CBS;
        if (l == CONFIG_CAND_SOURCE) k->cand = nbmax > DSV41A_CTOPK;
        const bool cand_here = l == CONFIG_CAND_SOURCE && k->cand;
        const uint32_t ls = (uint32_t)ALIGN_UP((size_t)nvmax, 64);
        const uint32_t ti = (uint32_t)MAX((size_t)1, MIN((size_t)no, CK_IDX_BYTES / ((size_t)ls * 4)));
        for (uint32_t r0 = so; r0 < T; r0 += ti) {
            const uint32_t tn = MIN(ti, T - r0);
            const uint32_t nvs = (pos0 + r0 + tn) / R;
            Dsv41AttnP Pi = {pos0 + r0, tn, 0, R, ls, k->cand && l > CONFIG_CAND_SOURCE ? d->nmask : 0, ITOPK, 0};
            const sx_arg mrow = AT(k->mask, (size_t)r0 * d->nmask * 4);
            if (nvs > 0)
                DISP(c, m->p.isc, (nvs + 31) / 32, tn, 1, 128, cache, AT(k->iq, (size_t)r0 * IXH * IXD * 4),
                     AT(k->iwx, (size_t)r0 * IXH * 4), mrow, B(k->isc), BYTES(Pi));
            if (cand_here) {
                Dsv41AttnP Pc = Pi;
                Pc.nmask = d->nmask;
                const uint32_t nbs = (nvs + DSV41A_CBS - 1) / DSV41A_CBS;
                if (nbs > 0) DISP(c, m->p.bmx, (nbs + 255) / 256, tn, 1, 256, B(k->isc), B(k->ibm), BYTES(Pc));
                DISP(c, m->p.cand, tn, 1, 1, 1024, B(k->ibm), mrow, B(m->dummy), BYTES(Pc));
            }
            DISP(c, m->p.topk, tn, 1, 1, 1024, B(k->isc), AT(k->idx, (ixrow + r0) * ITOPK * 4), AT(k->cnt, (ixrow + r0) * 4),
                 BYTES(Pi));
        }
        CUT(l, PF_IDX);
    }
    const sx_arg ring = ring_at(d, l);
    // the key-only rows into the ring (the last WIN of them)
    if (so > si) {
        const Dsv41AttnP Ps = {pos0 + si, so - si, 0, R, 0, 0, ITOPK, 0};
        DISP(c, m->p.store, MIN(so - si, WIN), 1, 1, 128, AT(k->kvr, (size_t)si * HD * 4), ring, BYTES(Ps));
    }
    // q_b, then the sparse attention in sub-blocks of rows (q, its scores and o bounded), each
    // writing its window rows to the ring for the next (a decode step's order, CK_ATT rows at a time)
    to_half(m, c, ROWS(k->qr, QL * 4), QL, ROWS(k->hb, QL * 2), QL, no);
    for (uint32_t r0 = so; r0 < T; r0 += CK_ATT) {
        const uint32_t tn = MIN(CK_ATT, T - r0);
        const Dsv41AttnP Pa = {pos0 + r0, tn, 0, R, 0, 0, ITOPK, 0};
        mmq(m, c, &L->q_b, AT(k->hb, (size_t)r0 * QL * 2), QL, NH * HD, B(k->q), NH * HD, tn);
        DISP(c, m->p.rope_q, NH / 8, tn, 1, 256, B(k->q), cs, BYTES(Pa));
        CUT(l, PF_QB);
        if (R) {
            idx0 = AT(k->idx, (ixrow + r0) * ITOPK * 4);
            cnt0 = AT(k->cnt, (ixrow + r0) * 4);
        }
        const sx_arg kvc = AT(k->kvr, (size_t)r0 * HD * 4);
        DISP(c, m->p.asc64, DSV41A_LMAX / 64, 1, tn, 512, B(k->q), ring, kvc, cache, idx0, cnt0, B(k->asc), BYTES(Pa));
        // o into q's buffer (the scores no longer read q)
        DISP(c, m->p.apv64, HD / 64, 1, tn, 512, B(k->asc), ring, kvc, cache, idx0, cnt0, L->sink, cs, B(k->q), BYTES(Pa));
        DISP(c, m->p.store, MIN(tn, WIN), 1, 1, 128, kvc, ring, BYTES(Pa));
        to_half(m, c, B(k->q), NH * HD, AT(k->ha, (size_t)r0 * NH * HD * 2), NH * HD, tn);
        CUT(l, PF_ATT);
    }
    // 8 groups of 8 heads through wo_a, then wo_b
    mmq(m, c, &L->wo_a, ROWS(k->ha, NH * HD * 2), NH * HD, OL, ROWS(k->oa, OG * OL * 4), OG * OL, no);
    to_half(m, c, ROWS(k->oa, OG * OL * 4), OG * OL, ROWS(k->hb, OG * OL * 2), OG * OL, no);
    mmq(m, c, &L->wo_b, ROWS(k->hb, OG * OL * 2), OG * OL, H, ROWS(k->f, H * 4), H, no);
    CUT(l, PF_WO);
    return c;
}

// MoE of layer l for rows s .. T - 1 of the chunk, from xf to f.
static sx_cmd *c_moe(Model *m, sx_cmd *c, size_t l, uint32_t pos0, uint32_t s, uint32_t T, bool replay) {
    Chunk *k = &m->ck;
    const L41 *L = &m->L[l];
    const uint32_t n = T - s;
    const sx_arg xf = ROWS(k->xf, H * 4), hb = ROWS(k->hb, H * 2), ids = ROWS(k->ids, TOPK * 4), rw = ROWS(k->rw, TOPK * 4);
    const sx_arg yr = ROWS(k->yr, H * 4), ys = ROWS(k->ys, H * 4);
    mmb(m, c, &L->router, xf, H, ROWS(k->rlog, NE * 4), n);
    CUT(l, PF_RTMM);
    struct {
        uint32_t forced, ldo, ldf;
    } rp = {replay, TOPK, NLAYERS * 8};
    const sx_arg fids = replay ? AT(m->froutes, ((size_t)(pos0 + s) * NLAYERS + l) * 32) : B(m->dummy);
    DISP(c, m->p.router, n, 1, 1, NE, ROWS(k->rlog, NE * 4), L->gate_bias, fids, ids, rw, BYTES(rp));
    CUT(l, PF_RT);
    to_half(m, c, xf, H, hb, H, n);
    CUT(l, PF_MOEHALF);
    const sx_arg none = {0}, xh = n > DSV41_MOE_SMALL_T ? hb : none;
    if (m->prof && n > 1) {
        static const unsigned parts[] = {DSV41_MOE_ROUTE, DSV41_MOE_GATE_UP, DSV41_MOE_DOWN, DSV41_MOE_COMBINE};
        static const int pp[] = {PF_MOEROUTE, PF_MOEGU, PF_MOEDN, PF_MOECOMB};
        for (size_t i = 0; i < COUNT(parts); i++) {
            dsv41_moe_encode_parts(&m->mp, c, &L->mw, xf, xh, ids, rw, yr, n, k->moe, 0, false, parts[i]);
            CUT(l, pp[i]);
        }
    } else {
        dsv41_moe_encode(&m->mp, c, &L->mw, xf, xh, ids, rw, yr, n, k->moe, 0, B(m->h), false);
        CUT(l, PF_MOEGU);
    }
    mmq(m, c, &L->sh_gate, hb, H, FF, ROWS(k->sg, FF * 4), FF, n);
    mmq(m, c, &L->sh_up, hb, H, FF, ROWS(k->su, FF * 4), FF, n);
    float lim = (float)CONFIG_SWIGLU_LIMIT;
    uint32_t sp[2] = {FF, 0};
    memcpy(&sp[1], &lim, 4);
    DISP(c, m->p.swiglu, (FF + 255) / 256, n, 1, 256, ROWS(k->sg, FF * 4), ROWS(k->su, FF * 4), ROWS(k->hc, FF * 2),
         gpu_bytes_arg(sp, sizeof sp));
    mmq(m, c, &L->sh_down, ROWS(k->hc, FF * 2), FF, H, ys, H, n);
    uint32_t nf = n * H;
    DISP(c, m->p.add, (nf + 255) / 256, 1, 1, 256, yr, ys, ROWS(k->f, H * 4), gpu_u32_arg(&nf));
    CUT(l, PF_SHARED);
    return c;
}

// Where a prefill writes besides the session: model_prefill's trace [layers][tn][20480] (row =
// offset in the call), verify's streams at positions cpos into cbuf [ncpos][layers][20480] and
// every position's logits (cb), the server's hook after each chunk.
typedef struct {
    sx_buffer *trace;
    size_t tn;
    const size_t *cpos;
    size_t ncpos;
    sx_buffer *cbuf;
    Dsv41LogitsCb cb;
    void *ctx;
    const PrefillHook *hook;
    bool exact; // chunks of exactly `chunk` tokens (the last shorter), not equal ones
} PfOut;

// Decoder-suffix pruning: the rows of a chunk of T that enter layer l (l = NLAYERS: the rows the
// chunk's end needs from the last layer). The last KV source (layer 20) writes every row's
// compressed row, so it and the layers before it run every row; a later layer keeps nothing per
// row but its window ring, so the chunk's end needs from it only its last WIN rows' keys (the ring
// the next chunk or decode step reads) and, through its window, the last WIN - 1 rows before each
// row a later layer needs: WIN + (NLAYERS - 1 - l) (WIN - 1) rows enter layer l > 20 (2414 at layer
// 21, 128 at 39). Every row computed is the same bits as in an unpruned chunk: a row of a chunk of
// more than DSV41_MOE_SMALL_T tokens computes the same bits wherever the chunk starts (chunk_len),
// and every layer here keeps at least min(T, WIN) rows. The last layer's output needs only the last
// row, but keeps WIN rows to stay on the same kernels. The technique is ds4's (antirez/ds4, MIT,
// b3f5018, ds4.c ds41_decoder_prepare: the shrinking decoder suffix, the previous 127 inputs as
// keys only); the row counts here also keep every window ring exact.
static uint32_t prune_rows(size_t l, uint32_t T, bool prune) {
    const size_t last_kv = config_kv_sources[NKV - 1];
    if (!prune || l <= last_kv) return T;
    const size_t n = WIN + (NLAYERS - MIN(l, (size_t)NLAYERS - 1) - 1) * (WIN - 1);
    return (uint32_t)MIN(n, (size_t)T);
}

// One chunk: rows i0 .. i0 + T - 1 of the call, at positions pos0 ..; Engram rows in erh[eb];
// the last row's logits into m->logits.
static sx_cmd *enc_chunk(Model *m, DsSession *d, sx_cmd *c, uint32_t pos0, uint32_t T, int eb, const PfOut *o, size_t i0) {
    Chunk *k = &m->ck;
    const bool forced = m->force_on && m->fx && pos0 + T <= m->force_n;
    const bool replay = m->replay_on && m->froutes && pos0 + T <= m->routes_n;
    // every row of every layer when a caller reads them (verify's traces, streams and logits)
    const bool prune = !m->no_prune && !forced && !(o && (o->trace || o->cbuf || o->cb));
    dsv41_encode_gather(&m->dp, c, &m->emb, B(k->tok), B(k->st), H, HC * T);
    CUT(NLAYERS, PF_EMB);
    k->cand = false;
    for (size_t l = 0; l < NLAYERS; l++) {
        const L41 *L = &m->L[l];
        if (forced && l > 0) {
            copy_rows(m, c, AT(m->fx, ((size_t)pos0 * NLAYERS + l - 1) * HCW * 4), B(k->st), HCW / 4, NLAYERS * HCW / 4, HCW / 4, T);
            copy_rows(m, c, AT(m->fpre_g, ((size_t)pos0 * NLAYERS + l - 1) * 16), B(k->fpre), 1, NLAYERS, 1, T);
        }
        if (L->eng >= 0)
            for (uint32_t r0 = 0; r0 < T; r0 += CK_ENG) {
                const uint32_t tn = MIN(CK_ENG, T - r0);
                mmq(m, c, &L->ekv, AT(k->erh[eb], ((size_t)r0 * NENG + (size_t)L->eng) * EIN * 2), NENG * EIN, EOUT, B(k->ekv),
                    EOUT, tn);
                DISP(c, m->p.engram, HC, tn, 1, 256, AT(k->st, (size_t)r0 * HCW * 4), B(k->ekv), L->egate);
            }
        if (L->eng >= 0) CUT(l, PF_ENGRAM);
        // rows si .. T - 1 enter the layer, rows so .. T - 1 leave it (prune_rows)
        const uint32_t si = T - prune_rows(l, T, prune), so = T - prune_rows(l + 1, T, prune);
        c = c_mixer(m, c, l, si, T, L->hca_fn, L->hca_scale, L->hca_base, k->apre, k->apost, k->acomb);
        if (l == 0) c_cnorm(m, c, si, T, B(m->e0), 0, L->attn_norm, k->xa);
        else c_cnorm(m, c, si, T, B(k->fpre), HC, L->attn_norm, k->xa);
        CUT(l, PF_NORM);
        c = c_attn(m, d, c, l, pos0, si, so, T);
        c_post(m, c, so, T, k->apost, k->acomb);
        CUT(l, PF_POST);
        c = c_mixer(m, c, l, so, T, L->hcf_fn, L->hcf_scale, L->hcf_base, k->fpre, k->fpost, k->fcomb);
        c_cnorm(m, c, so, T, B(k->apre), HC, L->ffn_norm, k->xf);
        CUT(l, PF_NORM);
        c = c_moe(m, c, l, pos0, so, T, replay);
        c_post(m, c, so, T, k->fpost, k->fcomb);
        CUT(l, PF_POST);
        if (o && o->trace) enc_copy(m, c, B(k->st), AT(o->trace, ((size_t)l * o->tn + i0) * HCW * 4), T * HCW);
        for (size_t j = 0; o && o->cbuf && j < o->ncpos; j++)
            if (o->cpos[j] >= pos0 && o->cpos[j] < (size_t)pos0 + T)
                enc_copy(m, c, AT(k->st, (o->cpos[j] - pos0) * HCW * 4), AT(o->cbuf, (j * NLAYERS + l) * HCW * 4), HCW);
    }
    // the last row's logits, as a decode step (f32 matvec)
    DISP(c, m->p.cnorm, 1, 1, 1, 256, AT(k->st, (size_t)(T - 1) * HCW * 4), AT(k->fpre, (size_t)(T - 1) * 16), m->out_norm,
         B(m->xa), gpu_u32_arg(&(uint32_t){0}));
    enc_mv(m, c, &m->head, m->xa, m->logits);
    CUT(NLAYERS, PF_HEAD);
    return c;
}

// One IQ4_NL table row as half (each value d * level rounded once, as the GPU's conversion of
// the f32 row would).
static void iq4nl_row_h(const uint8_t *row, _Float16 *y) {
    for (size_t b = 0; b < CONFIG_ENGRAM_DIM / 32; b++) {
        const uint8_t *blk = row + b * 18;
        _Float16 dh;
        memcpy(&dh, blk, 2);
        const float d = (float)dh;
        for (size_t j = 0; j < 16; j++) {
            y[b * 32 + j] = (_Float16)(d * (float)iq4nl_levels[blk[2 + j] & 15]);
            y[b * 32 + j + 16] = (_Float16)(d * (float)iq4nl_levels[blk[2 + j] >> 4]);
        }
    }
}

// Both modules' Engram rows of the call's tokens i0 .. i0 + T - 1 (positions from pos_start + i0)
// into dst [T][2][6144] half; hist0: the tokens before the call (hist0[s - 1] at pos_start - s).
static void engram_chunk(const Model *m, _Float16 *dst, const uint32_t *tokens, size_t i0, size_t T, size_t pos_start,
                         const uint32_t *hist0) {
    for (size_t t = 0; t < T; t++) {
        const size_t gi = i0 + t;
        uint32_t hist[CONFIG_ENGRAM_NGRAM - 1];
        for (size_t s = 1; s < CONFIG_ENGRAM_NGRAM; s++) hist[s - 1] = gi >= s ? tokens[gi - s] : hist0[s - 1 - gi];
        for (size_t e = 0; e < NENG; e++) {
            uint64_t ids[ECOLS];
            engram_ids(m, e, tokens[gi], hist, pos_start + gi, ids);
            for (size_t c = 0; c < ECOLS; c++)
                iq4nl_row_h(m->etab + ids[c] * EROWB, dst + (t * NENG + e) * EIN + c * CONFIG_ENGRAM_DIM);
        }
    }
}

// Every position's logits of the chunk just run (its final streams and pre-mixes are still in the
// chunk scratch), CK_LG rows per readback, to o->cb. Verify only (allocates its buffer once).
static Err chunk_logits(Model *m, uint32_t pos0, uint32_t T, const PfOut *o) {
    Chunk *k = &m->ck;
    if (!k->lg) TRY(gpu_new_buffer(m->g, (size_t)CK_LG * VOCAB * 4, &k->lg));
    for (uint32_t r0 = 0; r0 < T; r0 += CK_LG) {
        const uint32_t tn = MIN(CK_LG, T - r0);
        sx_cmd *c = sx_cmd_begin(m->g->dev);
        if (!c) return "GpuFailed";
        uint32_t wst = HC;
        DISP(c, m->p.cnorm, tn, 1, 1, 256, AT(k->st, (size_t)r0 * HCW * 4), AT(k->fpre, (size_t)r0 * 16), m->out_norm, B(k->xa),
             gpu_u32_arg(&wst));
        dsv41_encode_mv(&m->dp, c, &m->head, B(k->xa), H, VOCAB, B(k->lg), VOCAB, tn);
        sx_cmd_commit(c);
        char err[512];
        if (sx_cmd_wait(c, err, sizeof err) != 0) {
            dbg("command buffer: %s\n", err);
            return "GpuFailed";
        }
        TRY(o->cb(o->ctx, pos0 + r0, tn, gpu_floats(k->lg)));
    }
    return OK;
}

// The length of the chunk at offset i of a prefill of n tokens from position pos0: exact chunks of
// `chunk` tokens (the last shorter: verify); else each segment between the hook's cuts (absolute
// positions, where the server keeps checkpoints) in the fewest chunks of at most `chunk` tokens, of
// equal size. A row computes the same bits in any chunk of more than DSV41_MOE_SMALL_T tokens,
// wherever it starts and ends (src/test/dsv41_sess.c), so where the cuts fall changes no row while
// every segment is longer than that (ModelInfo.point_tail).
static size_t chunk_len(const PfOut *o, size_t pos0, size_t n, size_t chunk, size_t i) {
    if (o && o->exact) return MIN(chunk, n - i);
    size_t a = 0, b = n;
    const PrefillHook *h = o ? o->hook : NULL;
    for (size_t k = 0; h && k < h->ncuts; k++) {
        size_t c = h->cuts[k];
        if (c <= pos0 || c >= pos0 + n) continue;
        c -= pos0;
        if (c <= i) a = c;
        else {
            b = c;
            break;
        }
    }
    const size_t len = b - a, nch = (len + chunk - 1) / chunk, per = (len + nch - 1) / nch;
    return MIN(per, b - i);
}

// SAETTA_DSV41_PROF: the GPU time of the prefill just run per part (layers 0-20, 21-39, all) and
// per layer, then cleared.
static void prof_report(Model *m, size_t n) {
    double tot = 0, lay[NLAYERS + 1] = {0};
    for (size_t l = 0; l <= NLAYERS; l++)
        for (int p = 0; p < PF_N; p++) lay[l] += m->prof_s[l][p], tot += m->prof_s[l][p];
    dbg("dsv41 prof: %zu tokens, GPU %.1f ms (%.1f tok/s at GPU time)\n", n, tot * 1e3, (double)n / tot);
    dbg("dsv41 prof: %-20s %9s %9s %9s %6s\n", "part", "l0-20 ms", "l21-39 ms", "all ms", "share");
    for (int p = 0; p < PF_N; p++) {
        double a = 0, b = 0;
        for (size_t l = 0; l <= NLAYERS; l++) *(l <= 20 || l == NLAYERS ? &a : &b) += m->prof_s[l][p];
        dbg("dsv41 prof: %-20s %9.1f %9.1f %9.1f %5.1f%%\n", pf_names[p], a * 1e3, b * 1e3, (a + b) * 1e3, 100 * (a + b) / tot);
    }
    for (size_t l = 0; l <= NLAYERS; l++) dbg("dsv41 prof: layer %2zu %.1f ms\n", l, lay[l] * 1e3);
    memset(m->prof_s, 0, sizeof m->prof_s);
}

static Err prefill_chunks(Model *m, Session *s, const uint32_t *tokens, size_t n, size_t chunk, const PfOut *o,
                          float **logits) {
    DsSession *d = dss(s);
    Chunk *k = &m->ck;
    if (n == 0) return "EmptyPrompt";
    chunk = MIN(MAX(chunk, (size_t)1), (size_t)k->rows);
    const size_t pos_start = s->pos;
    if (pos_start + n > s->cap) return "ContextFull";
    if (d->nmask > CK_NMASK) return "ContextTooLarge";
    for (size_t i = 0; i < n; i++)
        if (tokens[i] >= VOCAB) return "BadToken";
    leave_reply_end(s);
    uint32_t hist0[CONFIG_ENGRAM_NGRAM - 1];
    memcpy(hist0, d->hist, sizeof hist0);
    engram_chunk(m, sx_buffer_contents(k->erh[0]), tokens, 0, chunk_len(o, pos_start, n, chunk, 0), pos_start, hist0);
    for (size_t i = 0, ci = 0; i < n; ci++) {
        const size_t T = chunk_len(o, pos_start, n, chunk, i);
        const uint32_t pos0 = (uint32_t)(pos_start + i);
        const int eb = (int)(ci % 2);
        int32_t *tk = sx_buffer_contents(k->tok);
        for (size_t t = 0; t < T; t++)
            for (size_t h = 0; h < HC; h++) tk[t * HC + h] = (int32_t)tokens[i + t];
        // index lists of sources that see no compressed row in this chunk stay empty
        memset(sx_buffer_contents(k->cnt), 0, (size_t)NIX * k->rows * 4);
        sx_cmd *c = sx_cmd_begin(m->g->dev);
        if (!c) return "GpuFailed";
        const uint64_t tc = now_ns();
        c = enc_chunk(m, d, c, pos0, (uint32_t)T, eb, o, i);
        sx_cmd_commit(c);
        // the next chunk's Engram rows while the GPU runs this one
        if (i + T < n)
            engram_chunk(m, sx_buffer_contents(k->erh[1 - eb]), tokens, i + T, chunk_len(o, pos_start, n, chunk, i + T), pos_start,
                         hist0);
        char err[512];
        if (sx_cmd_wait(c, err, sizeof err) != 0) {
            dbg("command buffer: %s\n", err);
            return "GpuFailed";
        }
        s->pos = pos0 + T;
        if (m->prof) dbg("dsv41 prof: chunk at %u, %zu tokens, %.1f ms wall\n", pos0, T, (double)(now_ns() - tc) / 1e6);
        if (o && o->cb) TRY(chunk_logits(m, pos0, (uint32_t)T, o));
        i += T;
        if (o && o->hook && o->hook->chunk_done) TRY(o->hook->chunk_done(o->hook->ctx, s->pos));
    }
    // the Engram history: the last three tokens read
    for (size_t j = 0; j < CONFIG_ENGRAM_NGRAM - 1; j++) d->hist[j] = j < n ? tokens[n - 1 - j] : hist0[j - n];
    *logits = gpu_floats(m->logits);
    if (m->prof) prof_report(m, n);
    return OK;
}

// trace [layers][n][20480] (verify). One token (the server's last prompt token) runs as a decode
// step.
Err model_prefill(Model *m, Session *s, const uint32_t *tokens, size_t n, sx_buffer *trace, float **logits) {
    if (m->pf_steps || n == 1) {
        for (size_t t = 0; t < n; t++) TRY(step(m, s, tokens[t], trace, t, n));
        *logits = gpu_floats(m->logits);
        return OK;
    }
    const PfOut o = {.trace = trace, .tn = n};
    return prefill_chunks(m, s, tokens, n, m->ck.rows, &o, logits);
}

Err model_prefill_with(Model *m, Session *s, const uint32_t *tokens, size_t n, sx_buffer *trace, const PrefillHook *hook,
                       float **logits) {
    if (m->pf_steps || n == 1) {
        TRY(model_prefill(m, s, tokens, n, trace, logits));
        if (hook && hook->chunk_done) TRY(hook->chunk_done(hook->ctx, s->pos));
        return OK;
    }
    const PfOut o = {.trace = trace, .tn = n, .hook = hook};
    return prefill_chunks(m, s, tokens, n, m->ck.rows, &o, logits);
}

Err dsv41_prefill_verify(Model *m, Session *s, const uint32_t *tokens, size_t n, size_t chunk, const size_t *cpos,
                         size_t ncpos, sx_buffer *cbuf, Dsv41LogitsCb cb, void *ctx) {
    if (m->arch != &dsv41_arch) return "NotDeepSeekV41";
    const PfOut o = {.cpos = cpos, .ncpos = ncpos, .cbuf = cbuf, .cb = cb, .ctx = ctx, .exact = true};
    float *lg;
    return prefill_chunks(m, s, tokens, n, chunk, &o, &lg);
}

size_t dsv41_chunk_rows(const Model *m) { return m->arch == &dsv41_arch ? m->ck.rows : 0; }
void dsv41_set_prune(Model *m, bool on) {
    if (m->arch == &dsv41_arch) m->no_prune = !on;
}

void model_prof_init(void) {}
void model_prof_reset(void) {}
void model_prof_report(size_t tokens) { (void)tokens; }

size_t dsv41_force_positions(const Model *m) { return m->arch == &dsv41_arch ? m->force_n : 0; }
size_t dsv41_route_positions(const Model *m) { return m->arch == &dsv41_arch ? m->routes_n : 0; }
void dsv41_set_mode(Model *m, bool force, bool replay) {
    if (m->arch != &dsv41_arch) return;
    m->force_on = force && m->fx;
    m->replay_on = replay && m->froutes;
}

void dsv41_last_routes(const Model *m, uint32_t out[NLAYERS * TOPK]) {
    const uint32_t *ids = sx_buffer_contents(m->ids);
    for (size_t l = 0; l < NLAYERS; l++)
        for (size_t k = 0; k < TOPK; k++) out[l * TOPK + k] = ids[l * 8 + k];
}

// ---- sessions -----------------------------------------------------------------------------
//
// The state after position p (what a read of the tokens [0, p) leaves): the compressed caches' rows
// below p (positional, never rewritten below the live position), the window rings and the ratio-2
// pair state (overwritten as the context moves on: kept by copy at a restore point ck[0] and at each
// checkpoint), the Engram history (the last three tokens, taken from the tokens again on a restore).
// A read restarted at p then computes what a read from 0 computes for the same tokens, bit for bit,
// when its chunks have more than DSV41_MOE_SMALL_T tokens (src/test/dsv41_sess.c; the server keeps
// that many before a checkpoint and after it, ModelInfo.point_tail).

// The Engram history after the tokens toks[0..n).
static void set_hist(DsSession *d, const uint32_t *toks, size_t n) {
    for (size_t j = 0; j < CONFIG_ENGRAM_NGRAM - 1; j++) d->hist[j] = j < n ? toks[n - 1 - j] : 0;
}

static void reset_state(DsSession *d) {
    memset(sx_buffer_contents(d->s.bk), 0, sx_buffer_length(d->s.bk));
    memset(sx_buffer_contents(d->s.ixk), 0, sx_buffer_length(d->s.ixk));
    memset(d->hist, 0, sizeof d->hist);
}

// The buffers of a conversation (Conv's kv, ixk, bk) and of its restore point ck[0]'s copy.
static Err new_conv_bufs(Gpu *g, size_t cap, sx_buffer **kv, sx_buffer **ring, sx_buffer **cst, Ckpt *ck0) {
    TRY(gpu_new_buffer(g, caches_bytes(cap), kv));
    TRY(gpu_new_buffer(g, RING_BYTES, ring));
    TRY(gpu_new_buffer(g, CST_BYTES, cst));
    TRY(gpu_new_buffer(g, RING_BYTES, &ck0->gdn));
    TRY(gpu_new_buffer(g, CST_BYTES, &ck0->conv));
    return OK;
}

// The conversation's buffers hold cap tokens (session_grow up to max_cap); the rope tables and the
// indexer's scratch are sized for max_cap. Every row is f32 (kv_half has no effect).
Err session_create_cap(Gpu *g, bool kv_half, size_t cap, size_t max_cap, Session **out) {
    (void)kv_half;
    max_cap = ALIGN_UP(MAX(max_cap, (size_t)WIN), 256);
    cap = ALIGN_UP(MIN(MAX(cap, (size_t)WIN), max_cap), 4);
    DsSession *d = xcalloc(1, sizeof *d);
    Session *s = &d->s;
    s->arch = &dsv41_arch;
    s->cap = cap;
    s->max_cap = max_cap;
    s->roll = SESSION_NO_ROLL;
    s->dev = g->dev;
    TRY(new_conv_bufs(g, cap, &s->kv, &s->ixk, &s->bk, &s->ck[0]));
    d->ls = (uint32_t)ALIGN_UP(max_cap + 64, 64);
    const size_t nb = (max_cap + DSV41A_CBS - 1) / DSV41A_CBS;
    d->nmask = (uint32_t)ALIGN_UP((nb + 31) / 32, 32);
    TRY(gpu_new_buffer(g, (size_t)d->ls * 4, &d->scores));
    TRY(gpu_new_buffer(g, (size_t)d->ls * 4, &d->bm));
    TRY(gpu_new_buffer(g, (size_t)d->nmask * 4, &d->mask));
    TRY(gpu_new_buffer(g, max_cap * DSV41A_NPAIR * 8, &d->cs_plain));
    TRY(gpu_new_buffer(g, max_cap * DSV41A_NPAIR * 8, &d->cs_yarn));
    dsv41_rope_table(false, 0, max_cap, gpu_floats(d->cs_plain));
    dsv41_rope_table(true, 0, max_cap, gpu_floats(d->cs_yarn));
    TRY(gpu_new_buffer(g, NLAYERS * HCW * 4, &s->trace_buf));
    reset_state(d);
    *out = s;
    return OK;
}

Err session_create_kv(Gpu *g, bool kv_half, Session **out) {
    size_t cap;
    TRY(session_ctx_parse(getenv("SAETTA_CTX"), CONFIG_MAX_POSITION_EMBEDDINGS, &cap));
    return session_create_cap(g, kv_half, cap, cap, out);
}
Err session_create(Gpu *g, Session **out) { return session_create_kv(g, false, out); }

void session_reset(Session *s) {
    s->pos = 0;
    s->roll = SESSION_NO_ROLL;
    for (int k = 0; k < 2; k++) s->ck[k].tokens.len = 0;
    reset_state(dss(s));
}

size_t session_kv_elem(const Session *s) { (void)s; return 4; }
// The bytes that grow with the capacity: the compressed caches (6,400 bytes per token).
size_t session_kv_bytes(const Session *s, size_t cap) { (void)s; return caches_bytes(cap); }
// With the rings and pair state, and their copy at ck[0] (a checkpoint holds the same copy:
// session_point_bytes, 10.5 MB).
size_t session_conv_bytes(const Session *s, size_t cap) { return session_kv_bytes(s, cap) + 2 * (RING_BYTES + CST_BYTES); }

// Each cache's rows of kv (capacity old_cap) into a new buffer of capacity cap (rows: at most
// `rows` of the first; the others' as many of theirs as the position needs).
static void copy_caches(uint8_t *dst, size_t dcap, const uint8_t *src, size_t scap, size_t n) {
    for (size_t i = 0; i < NKV; i++) {
        const size_t rows = MIN(n / config_compress_ratios[config_kv_sources[i]] + 1, MIN(cache_rows(i, dcap), cache_rows(i, scap)));
        memcpy(dst + cache_off(i, dcap), src + cache_off(i, scap), rows * ROW * 4);
    }
}

// The caches' rows below the live position copied into new buffers of capacity cap (the peak holds
// both: session_conv_bytes doubled in the server's fit).
Err session_grow(Session *s, Gpu *g, size_t cap) {
    if (!(cap >= s->cap && cap <= s->max_cap && cap % 4 == 0)) die("session_grow: bad capacity %zu\n", cap);
    if (cap == s->cap) return OK;
    sx_buffer *nb;
    TRY(gpu_new_buffer(g, caches_bytes(cap), &nb));
    // every row a restore point or checkpoint may still need lies below the longest of them, which
    // the copy of the whole old capacity covers
    copy_caches(sx_buffer_contents(nb), cap, sx_buffer_contents(s->kv), s->cap, s->cap);
    sx_buffer_release(s->kv);
    s->kv = nb;
    s->cap = cap;
    return OK;
}

// The rings and pair state copied between the live session and a copy of them (rings, cst: a
// restore point's or a checkpoint's buffers; save: true copies the live ones into it).
static void state_copy_bufs(Session *s, sx_buffer *rings, sx_buffer *cst, bool save) {
    const size_t len[2] = {RING_BYTES, CST_BYTES};
    sx_buffer *live[2] = {s->ixk, s->bk}, *copy[2] = {rings, cst};
    sx_copy ops[2];
    for (int i = 0; i < 2; i++) ops[i] = save ? (sx_copy){live[i], 0, copy[i], 0, len[i]} : (sx_copy){copy[i], 0, live[i], 0, len[i]};
    char err[256];
    if (s->dev && sx_copy_sync(s->dev, ops, 2, err, sizeof err) == 0) return;
    for (int i = 0; i < 2; i++) memcpy(sx_buffer_contents(ops[i].dst), sx_buffer_contents(ops[i].src), len[i]);
}

// After the live state moved on: a restore point stays usable while it is the live state, and ck[0]
// with its copy of the rings and pair state while it lies below it (the cache rows under it stay).
static void keep_ckpts(Session *s) {
    for (int k = 0; k < 2; k++) {
        const size_t n = s->ck[k].tokens.len;
        if (n != s->pos && !(k == 0 && s->ck[0].gdn && n < s->pos)) s->ck[k].tokens.len = 0;
    }
}

// Restore points at the live state, in slot `slot`: ck[0] with its copy of the rings and pair state
// (ck[1] cleared: it lies past it); ck[1], the reply's end, is the live state itself and keeps
// ck[0] below it.
Err session_save_checkpoint(Session *s, const uint32_t *toks, size_t n) { return session_save_checkpoint_at(s, 0, toks, n); }
Err session_save_checkpoint_at(Session *s, size_t slot, const uint32_t *toks, size_t n) {
    if (n != s->pos) die("session_save_checkpoint_at: %zu tokens at position %zu\n", n, s->pos);
    VecU32 *v = &s->ck[slot].tokens;
    v->len = 0;
    vec_reserve(v, n);
    if (n) memcpy(v->ptr, toks, n * sizeof(uint32_t));
    v->len = n;
    s->ck[slot].has_next = false;
    if (slot == 0) {
        s->ck[1].tokens.len = 0;
        state_copy_bufs(s, s->ck[0].gdn, s->ck[0].conv, true);
    } else if (s->ck[0].tokens.len > n) {
        s->ck[0].tokens.len = 0;
    }
    return OK;
}
// The restore point a prompt extends: the live state (ck[1], or ck[0] while nothing ran after it),
// or ck[0] through its copy.
size_t session_reusable(Session *s, const uint32_t *prompt, size_t n) {
    Reusable r = session_reusable_in(s->ck, prompt, n);
    if (r.n == 0 || (s->ck[r.pick].tokens.len != s->pos && r.pick != 0)) return 0;
    s->ck_pick = r.pick;
    return r.n;
}
// Continues the live state, or goes back to ck[0]: its copy of the rings and pair state back in
// place, ck[1] dropped (the prompt read from here replaces the rows past it). The Engram history
// from the restore point's tokens (the live one may be another conversation's after a swap).
void session_restore(Session *s) {
    Ckpt *k = &s->ck[s->ck_pick];
    if (k->tokens.len != s->pos || s->ck_pick == 0) {
        if (s->ck_pick != 0) die("session_restore: restore point is not the live state\n");
        state_copy_bufs(s, s->ck[0].gdn, s->ck[0].conv, false);
        s->ck[1].tokens.len = 0;
        s->pos = k->tokens.len;
        s->roll = SESSION_NO_ROLL;
    }
    set_hist(dss(s), k->tokens.ptr, k->tokens.len);
}

Err session_new_conv(const Session *s, Gpu *g, size_t cap, Conv *out) {
    (void)s;
    Conv cv = {0};
    cv.cap = cap;
    TRY(new_conv_bufs(g, cap, &cv.kv, &cv.ixk, &cv.bk, &cv.ck[0]));
    *out = cv;
    return OK;
}
Err session_conv_shrink(const Session *s, Gpu *g, Conv *cv, size_t cap) {
    (void)s;
    sx_buffer *nb;
    TRY(gpu_new_buffer(g, caches_bytes(cap), &nb));
    sx_buffer_release(cv->kv);
    cv->kv = nb;
    cv->cap = cap;
    for (int k = 0; k < 2; k++) cv->ck[k].tokens.len = 0;
    cv->ptoks.len = 0;
    // an emptied conversation gives its checkpoints' memory back too
    for (int k = 0; k < PT_MAX; k++) {
        if (cv->pts[k].gdn) {
            sx_buffer_release(cv->pts[k].gdn);
            sx_buffer_release(cv->pts[k].conv);
        }
        cv->pts[k] = (Point){0};
    }
    return OK;
}
#define SWAP(T, a, b) do { T t_ = (a); (a) = (b); (b) = t_; } while (0)
// The held conversation's position is its longest restore point's length: ck[1] when it is there
// (the live state), else ck[0], whose restore copies its rings and pair state back (the live ones
// may lie past it); a conversation without one starts over (every request restores or resets).
void session_swap_conv(Session *s, Conv *cv) {
    SWAP(size_t, s->cap, cv->cap);
    SWAP(sx_buffer *, s->kv, cv->kv);
    SWAP(sx_buffer *, s->ixk, cv->ixk);
    SWAP(sx_buffer *, s->bk, cv->bk);
    for (int i = 0; i < 2; i++) SWAP(Ckpt, s->ck[i], cv->ck[i]);
    for (int i = 0; i < PT_MAX; i++) SWAP(Point, s->pts[i], cv->pts[i]);
    SWAP(VecU32, s->ptoks, cv->ptoks);
    const Ckpt *k = &s->ck[s->ck[1].tokens.len > s->ck[0].tokens.len ? 1 : 0];
    s->pos = k->tokens.len;
    s->roll = SESSION_NO_ROLL;
    set_hist(dss(s), k->tokens.ptr, k->tokens.len);
}

// FNV-1a over what the state after s->pos tokens holds (tests: a restarted session against a fresh
// read): the position, the Engram history, every complete compressed row below it, the ring slots of
// the last min(pos, 128) positions, and the ratio-2 pair state while a pair is open (pos odd).
static uint64_t fnv(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = p;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}
uint64_t dsv41_state_hash(const Session *s) {
    if (s->arch != &dsv41_arch) return 0;
    const DsSession *d = (const DsSession *)s;
    uint64_t h = fnv(1469598103934665603ull, &s->pos, sizeof s->pos);
    h = fnv(h, d->hist, sizeof d->hist);
    const uint8_t *kv = sx_buffer_contents(s->kv), *ring = sx_buffer_contents(s->ixk), *cst = sx_buffer_contents(s->bk);
    for (size_t i = 0; i < NKV; i++) {
        const size_t R = config_compress_ratios[config_kv_sources[i]];
        h = fnv(h, kv + cache_off(i, s->cap), s->pos / R * ROW * 4);
        if (R == 2 && s->pos % 2) h = fnv(h, cst + i * 2 * HD * 4, 2 * HD * 4);
    }
    for (size_t l = 0; l < NLAYERS; l++)
        for (size_t p = s->pos > WIN ? s->pos - WIN : 0; p < s->pos; p++) h = fnv(h, ring + ((l * WIN + p % WIN) * HD) * 4, HD * 4);
    return h;
}

bool session_roll_to(Session *s, size_t p, const uint32_t *toks) { (void)s, (void)p, (void)toks; return false; }

// Checkpoints at message boundaries (the server's cuts): the rings and pair state at a position, in
// a point's gdn (rings) and conv (pair state) buffers; the cache rows below it are positional, as
// for ck[0].
static Err new_point_bufs(Gpu *g, Point *pt) {
    Point np = {0};
    TRY(gpu_new_buffer(g, RING_BYTES, &np.gdn));
    Err err = gpu_new_buffer(g, CST_BYTES, &np.conv);
    if (err) {
        sx_buffer_release(np.gdn);
        return err;
    }
    *pt = np;
    return OK;
}
static void vec_put(VecU32 *v, const uint32_t *p, size_t n) {
    v->len = 0;
    vec_reserve(v, n);
    if (n) memcpy(v->ptr, p, n * sizeof(uint32_t));
    v->len = n;
}
Err session_save_point(Session *s, Gpu *g, const uint32_t *toks, size_t n, bool may_alloc) {
    if (!(n == s->pos && n > 0)) die("session_save_point: %zu tokens at position %zu\n", n, s->pos);
    session_keep_points(s, n);
    int k = session_point_slot(s->pts, n, may_alloc);
    if (k < 0) return OK;
    Point *pt = &s->pts[k];
    if (pt->gdn == NULL) TRY(new_point_bufs(g, pt));
    pt->valid = false;
    state_copy_bufs(s, pt->gdn, pt->conv, true);
    pt->pos = n;
    pt->start = false;
    pt->valid = true;
    vec_put(&s->ptoks, toks, n + 1);
    return OK;
}
// The live state at point pt's position n (toks: at least the n tokens before it); a restore point
// that is neither there nor ck[0] with its copy below n no longer holds.
static void start_at(Session *s, const Point *pt, size_t n, const uint32_t *toks) {
    state_copy_bufs(s, pt->gdn, pt->conv, false);
    s->pos = n;
    s->roll = SESSION_NO_ROLL;
    set_hist(dss(s), toks, n);
    keep_ckpts(s);
}
void session_start_at_own_point(Session *s, size_t n) {
    int k = session_point_at(s->pts, n);
    if (k < 0 || s->ptoks.len < n) die("session_start_at_own_point: no checkpoint at %zu\n", n);
    start_at(s, &s->pts[k], n, s->ptoks.ptr);
    session_keep_points(s, n);
}
Err session_start_from(Session *s, Gpu *g, const Conv *src, size_t n, size_t alloc_max) {
    int k = session_point_at(src->pts, n);
    if (k < 0 || src->ptoks.len < n) die("session_start_from: no checkpoint at %zu\n", n);
    // its rows below n become src's: no restore point of its own holds for them any more
    for (int i = 0; i < 2; i++) s->ck[i].tokens.len = 0;
    if (!(n <= s->cap && n <= src->cap)) die("session_start_from: position %zu past capacity\n", n);
    copy_caches(sx_buffer_contents(s->kv), s->cap, sx_buffer_contents(src->kv), src->cap, n);
    start_at(s, &src->pts[k], n, src->ptoks.ptr);
    // src's valid points up to n, so this one can be shared from in turn (at most alloc_max in new
    // buffers; an allocation that fails leaves none valid)
    for (size_t i = 0; i < PT_MAX; i++) s->pts[i].valid = false;
    s->ptoks.len = 0;
    size_t allocs = 0;
    for (size_t i = 0; i < PT_MAX; i++) {
        const Point *sp = &src->pts[i];
        if (sp->gdn == NULL || !sp->valid || sp->pos > n) continue;
        Point *dp = &s->pts[i];
        if (dp->gdn == NULL) {
            if (allocs >= alloc_max) continue;
            Err err = new_point_bufs(g, dp);
            if (err) {
                for (size_t j = 0; j < PT_MAX; j++) s->pts[j].valid = false;
                return err;
            }
            allocs++;
        }
        const size_t len[2] = {RING_BYTES, CST_BYTES};
        sx_copy ops[2] = {{sp->gdn, 0, dp->gdn, 0, len[0]}, {sp->conv, 0, dp->conv, 0, len[1]}};
        char err[256];
        if (!(s->dev && sx_copy_sync(s->dev, ops, 2, err, sizeof err) == 0))
            for (int j = 0; j < 2; j++) memcpy(sx_buffer_contents(ops[j].dst), sx_buffer_contents(ops[j].src), len[j]);
        dp->pos = sp->pos;
        dp->start = sp->start;
        dp->valid = true;
    }
    vec_put(&s->ptoks, src->ptoks.ptr, MIN(src->ptoks.len, n + 1));
    return OK;
}
void session_push_history(Session *s, uint32_t token) { (void)s, (void)token; }
// Not yet: the state store (Saetta Code's conversation state on the SSD) needs a layout of these
// buffers; it reports StateUnsupported for this model.
bool session_state_layout(const Session *s, size_t slot, size_t n, StLayout *out) { (void)s, (void)slot, (void)n, (void)out; return false; }

// ---- not implemented ----------------------------------------------------------------------

#define NI "NotImplemented"
bool model_has_mtp(const Model *m) { (void)m; return false; }
bool model_fast_prefill(const Model *m) { (void)m; return false; }
bool model_fast_prefill_available(const Model *m) { (void)m; return false; }
void model_set_fast_prefill(Model *m, bool on) { (void)m, (void)on; }
Err model_verify_chunk(Model *m, Session *s, const uint32_t *toks, size_t n, float **logits) {
    (void)m, (void)s, (void)toks, (void)n, (void)logits;
    return NI;
}
Err model_spec_greedy(Model *m, Session *s, uint32_t x, const uint32_t *drafts, size_t nd, SpecResult *out) {
    (void)m, (void)s, (void)x, (void)drafts, (void)nd, (void)out;
    return NI;
}
Err model_spec_verify(Model *m, Session *s, uint32_t x, const uint32_t *drafts, size_t nd, SpecPick pick, void *ctx,
                      SpecResult *out) {
    (void)m, (void)s, (void)x, (void)drafts, (void)nd, (void)pick, (void)ctx, (void)out;
    return NI;
}
Err model_draft_mtp(Model *m, Session *s, uint32_t x, size_t k, uint32_t *out, size_t *nd) {
    (void)m, (void)s, (void)x, (void)k, (void)out;
    *nd = 0;
    return OK;
}
Err model_lora_load(Arena *a, Model *m, const char *name, const char *dir) { (void)a, (void)m, (void)name, (void)dir; return NI; }
int model_lora_find(const Model *m, const char *name) { (void)m, (void)name; return -1; }
void model_lora_select(Model *m, int idx) { (void)m, (void)idx; }
int model_lora_selected(const Model *m) { (void)m; return -1; }
size_t model_lora_count(const Model *m) { (void)m; return 0; }
const char *model_lora_name(const Model *m, size_t i) { (void)m, (void)i; return NULL; }

const ModelArch dsv41_arch = MODEL_ARCH_TABLE({
    .model_type = CONFIG_MODEL_TYPE,
    .id = "deepseek-v4.1-flash",
    .name = "DeepSeek-V4.1-Flash",
    .layers = NLAYERS,
    .width = HCW,
    .vocab = VOCAB,
    .hidden = H,
    .eos = dsv41_eos,
    .n_eos = 1,
    .max_positions = CONFIG_MAX_POSITION_EMBEDDINGS,
    .no_spec = true,
    .chat = CHAT_DSV41,
    // the effort ISTA-DASLab measured this pack at (its README); the template's own default is 75
    .chat_kwargs = "{\"reasoning_effort\": 50}",
    .point_tail = DSV41_MOE_SMALL_T + 1,
});
