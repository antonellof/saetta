// DeepSeek-V4.1-Flash-1017 (GGUF general.architecture deepseek41): the pack check, the loader
// and the decode forward pass, one token per step in one command buffer with no host stop (the
// router's choices stay on the GPU: the expert kernels read their ids from a buffer). Prefill
// runs the prompt as successive decode steps.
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
// Not implemented: chunked prefill, speculation, sessions beyond one conversation and prefix reuse
// (docs/deepseek-v41.md steps 4 and 7, saetta_private). Served (tokenizer from the GGUF, the
// template in src/chat.c, DSML tool calls in src/toolcall.c) with each request read from the start.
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
} L41;

typedef struct {
    sx_pipeline *mix, *split, *cnorm, *rms, *post, *router, *engram, *add, *copy, *bf16mv;
    sx_pipeline *kv, *rope_q, *rope_iq, *cmp1, *cmp2, *cst, *isc, *bmx, *cand, *topk, *asc, *apv, *store;
    sx_pipeline *moe[3][2]; // [IQ1_M, IQ2_XXS, IQ2_XS][gate_up, down], compiled for the types the pack uses
} Pipes;

struct Model {
    const ModelArch *arch; // first: model_api.c dispatches on it
    const Pack *pack;
    Gpu *g;
    Pipes p;
    Dsv41DensePipes dp;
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

// The per-session state: the base Session first (the engine sees only it).
typedef struct {
    Session s;
    sx_buffer *ring;        // [40][128][512] window rows
    sx_buffer *cache[NKV];  // compressed rows of each KV source [cap / ratio + 1][640]
    sx_buffer *cst;         // compressor pair state of each KV source [4][2][512]
    sx_buffer *cs_plain, *cs_yarn; // rope tables [cap][32][2]
    sx_buffer *scores, *bm; // indexer scores and candidate block maxima [ls]
    sx_buffer *mask;        // candidate blocks [nmask] words
    uint32_t ls, nmask;
    uint32_t hist[CONFIG_ENGRAM_NGRAM - 1]; // the tokens at pos - 1, pos - 2, pos - 3
} DsSession;

static DsSession *dss(Session *s) { return (DsSession *)s; }

static inline sx_arg B(sx_buffer *b) { return (sx_arg){b, 0, NULL, 0}; }
static inline sx_arg AT(sx_buffer *b, size_t off) { return (sx_arg){b, off, NULL, 0}; }
#define BYTES(v) gpu_bytes_arg(&(v), sizeof(v))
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
    TRY(gpu_require_threads(p->topk, 1024));
    TRY(gpu_require_threads(p->cand, 1024));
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
    for (size_t l = 0; l < NLAYERS; l++) TRY(load_layer(a, m, l));
    TRY(lin(m, "token_embd.weight", &m->emb));
    TRY(lin(m, "output.weight", &m->head));
    TRY(tensor(m, "output_norm.weight", DTYPE_F32, &m->out_norm));
    TRY(load_engram(a, m));
    TRY(load_scratch(m));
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
    DISP(c, m->p.cnorm, 1, 1, 1, 256, B(m->st), B(w), nw, B(y));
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
        cache = B(d->cache[L->kvs]);
        idx = AT(m->idx, (size_t)L->ixs * ITOPK * 4);
        cnt = AT(m->cnt, (size_t)L->ixs * 4);
    }
    if (L->own_kv) {
        // the compressor on the attention input: a row when the token completes its group
        enc_bf16(m, c, &L->c_kv, m->xa, m->skv);
        if (R == 2) enc_bf16(m, c, &L->c_gate, m->xa, m->ssc);
        const uint32_t ne = (pos + 1) / R - pos / R;
        const sx_arg st = AT(d->cst, (size_t)L->kvs * 2 * HD * 4);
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
    const sx_arg ring = AT(d->ring, l * WIN * HD * 4);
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
        uint32_t forced;
    } rp = {forced};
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

// One token at s->pos, one command buffer. trace: the streams after each layer l go to row
// (l * tstride + trow) of it ([.][20480] floats).
static Err step(Model *m, Session *s, uint32_t token, sx_buffer *trace, size_t trow, size_t tstride) {
    DsSession *d = dss(s);
    const size_t pos = s->pos;
    if (pos >= s->cap) return "ContextFull";
    if (token >= VOCAB) return "BadToken";
    const bool forced = m->force_on && m->fx && pos < m->force_n;
    const bool replay = m->replay_on && m->froutes && pos < m->routes_n;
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

// Prefill as successive decode steps (the decode path's semantics); trace [layers][n][20480].
Err model_prefill(Model *m, Session *s, const uint32_t *tokens, size_t n, sx_buffer *trace, float **logits) {
    for (size_t t = 0; t < n; t++) TRY(step(m, s, tokens[t], trace, t, n));
    *logits = gpu_floats(m->logits);
    return OK;
}

Err model_prefill_with(Model *m, Session *s, const uint32_t *tokens, size_t n, sx_buffer *trace, const PrefillHook *hook,
                       float **logits) {
    TRY(model_prefill(m, s, tokens, n, trace, logits));
    if (hook && hook->chunk_done) TRY(hook->chunk_done(hook->ctx, s->pos));
    return OK;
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

static void reset_state(DsSession *d) {
    memset(sx_buffer_contents(d->cst), 0, sx_buffer_length(d->cst));
    memset(sx_buffer_contents(d->ring), 0, sx_buffer_length(d->ring));
    memset(d->hist, 0, sizeof d->hist);
}

Err session_create_cap(Gpu *g, bool kv_half, size_t cap, size_t max_cap, Session **out) {
    (void)kv_half;
    cap = MAX(cap, max_cap);
    cap = ALIGN_UP(MAX(cap, (size_t)WIN), 256);
    DsSession *d = xcalloc(1, sizeof *d);
    Session *s = &d->s;
    s->arch = &dsv41_arch;
    s->cap = s->max_cap = cap;
    s->roll = SESSION_NO_ROLL;
    TRY(gpu_new_buffer(g, NLAYERS * WIN * HD * 4, &d->ring));
    for (size_t i = 0; i < NKV; i++)
        TRY(gpu_new_buffer(g, (cap / config_compress_ratios[config_kv_sources[i]] + 1) * ROW * 4, &d->cache[i]));
    TRY(gpu_new_buffer(g, NKV * 2 * HD * 4, &d->cst));
    d->ls = (uint32_t)ALIGN_UP(cap + 64, 64);
    const size_t nb = (cap + DSV41A_CBS - 1) / DSV41A_CBS;
    d->nmask = (uint32_t)ALIGN_UP((nb + 31) / 32, 32);
    TRY(gpu_new_buffer(g, (size_t)d->ls * 4, &d->scores));
    TRY(gpu_new_buffer(g, (size_t)d->ls * 4, &d->bm));
    TRY(gpu_new_buffer(g, (size_t)d->nmask * 4, &d->mask));
    TRY(gpu_new_buffer(g, cap * DSV41A_NPAIR * 8, &d->cs_plain));
    TRY(gpu_new_buffer(g, cap * DSV41A_NPAIR * 8, &d->cs_yarn));
    dsv41_rope_table(false, 0, cap, gpu_floats(d->cs_plain));
    dsv41_rope_table(true, 0, cap, gpu_floats(d->cs_yarn));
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
    reset_state(dss(s));
}

// ---- not implemented yet -------------------------------------------------------------------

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
size_t session_kv_elem(const Session *s) { (void)s; return 4; }
size_t session_kv_bytes(const Session *s, size_t cap) { (void)s, (void)cap; return 0; }
Err session_grow(Session *s, Gpu *g, size_t cap) { (void)g; return cap <= s->cap ? OK : NI; }
// No restore points yet (docs/deepseek-v41.md step 7): the server's saves keep nothing, and as
// session_reusable finds nothing to continue, every request starts over (session_reset).
Err session_save_checkpoint(Session *s, const uint32_t *toks, size_t n) { (void)s, (void)toks, (void)n; return OK; }
Err session_save_checkpoint_at(Session *s, size_t slot, const uint32_t *toks, size_t n) {
    (void)s, (void)slot, (void)toks, (void)n;
    return OK;
}
size_t session_reusable(Session *s, const uint32_t *prompt, size_t n) { (void)s, (void)prompt, (void)n; return 0; }
size_t session_conv_bytes(const Session *s, size_t cap) { (void)s, (void)cap; return 0; }
Err session_new_conv(const Session *s, Gpu *g, size_t cap, Conv *out) { (void)s, (void)g, (void)cap, (void)out; return NI; }
Err session_conv_shrink(const Session *s, Gpu *g, Conv *cv, size_t cap) { (void)s, (void)g, (void)cv, (void)cap; return NI; }
void session_swap_conv(Session *s, Conv *cv) { (void)s, (void)cv; }
bool session_roll_to(Session *s, size_t p, const uint32_t *toks) { (void)s, (void)p, (void)toks; return false; }
Err session_save_point(Session *s, Gpu *g, const uint32_t *toks, size_t n, bool may_alloc) {
    (void)s, (void)g, (void)toks, (void)n, (void)may_alloc;
    return NI;
}
void session_start_at_own_point(Session *s, size_t n) { (void)s, (void)n; }
Err session_start_from(Session *s, Gpu *g, const Conv *src, size_t n, size_t alloc_max) {
    (void)s, (void)g, (void)src, (void)n, (void)alloc_max;
    return NI;
}
void session_restore(Session *s) { (void)s; }
void session_push_history(Session *s, uint32_t token) { (void)s, (void)token; }
bool session_state_layout(const Session *s, size_t slot, size_t n, StLayout *out) { (void)s, (void)slot, (void)n, (void)out; return false; }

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
});
