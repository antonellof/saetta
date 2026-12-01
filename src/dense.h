// Qwen3.8-27B internals (src/dense.c), compiled against src/config_27b.h. Only dense.c
// includes this; the public API is model.h's. Pre-norm decoder with plain residuals: 64 layers,
// three Gated DeltaNet blocks then one gated attention block, each followed by a dense SwiGLU
// MLP.
// The same decoder with a MoE FFN (Ornith-1.5, model_type qwen3_5_moe: softmax top-k router,
// SwiGLU experts, a sigmoid-gated shared expert) is dense.c compiled again by a wrapper per size
// (src/ornith35b.c, src/ornith122b.c), which defines before including dense.c:
//   DENSE_CONFIG  its generated header (CONFIG_MOE 1)
//   ARCH_PFX, DENSE_ARCH  the API prefix and the exported ModelArch
//   DENSE_ID, DENSE_NAME  ModelInfo id and name
//   DENSE_QH, DENSE_ATTN_FULL, DENSE_ATTN_FULL_H  query heads per kv head and the attn_full
//     kernels of that width (src/kernels/dense.metal)
//   DENSE_ATTN_FAST 0  the 27B's 24-over-4-head prompt attention kernels (accelerator and
//     simdgroup) do not apply
// Ternary Bonsai 2.5 27B (model_type prism_hadamard_qwen35, docs in src/bonsai.h) is the 27B
// compiled again (src/bonsai27b.c) against src/config_bonsai.h, whose CONFIG_HADAMARD 1 routes every
// packed linear through the 2-bit kernels of src/bonsai.h on a rotated input (the Bz state below).
#ifndef SAETTA_DENSE_H
#define SAETTA_DENSE_H

#ifndef DENSE_CONFIG
#define DENSE_CONFIG "config_27b.h"
#endif
#include DENSE_CONFIG
#ifndef CONFIG_MOE
#define CONFIG_MOE 0
#endif
#ifndef CONFIG_HADAMARD
#define CONFIG_HADAMARD 0
#endif
#ifndef DENSE_QH
#define DENSE_QH 6
#define DENSE_ATTN_FULL "attn_full_6"
#define DENSE_ATTN_FULL_H "attn_full_6h"
#endif
#ifndef DENSE_ATTN_FAST
#define DENSE_ATTN_FAST 1
#endif
#include "model.h"
#include "model_arch.h"

// Residual width: one stream of hidden_size (Flash-Next has 4); verify's golden shapes use it.
#define HCW CONFIG_HIDDEN_SIZE

#include "attn_sg.h"
#include "lora.h"
#if CONFIG_HADAMARD
#include "bonsai.h"
#endif

typedef struct {
    size_t off;
    float *s;
    size_t n;
} Vec;

typedef struct {
    sx_buffer *buf;
    size_t used;
} Params;

typedef struct {
    size_t slot;
    Linear qkv, z, a, b, out;
    Vec conv; // [CONV][KCONV]
    Vec a_log, dt_bias;
    Vec norm; // [DV]
} Gdn;

typedef struct {
    size_t slot;
    Linear q, k, v, o;
    Vec q_norm, k_norm;
} Attn;

typedef struct {
    Linear gate, up, down;
} Mlp;

// The MoE FFN (CONFIG_MOE): router (num_experts rows) and shared-expert gate, shared expert
// sg / su / sd, routed experts eg / eu / ed stacked [experts][out][in]; ne: the router's rows.
typedef struct {
    uint32_t ne;
    Linear router, shared_gate, sg, su, sd, eg, eu, ed;
} Moe;

typedef struct {
    Vec in_norm, post_norm; // plain RMSNorm weights (the pack stores 1 + w)
    Gdn *gdn;               // NULL unless a GDN layer
    Attn *attn;             // NULL unless an attention layer
#if CONFIG_MOE
    Moe moe;
#else
    Mlp mlp;
#endif
} Layer;

// The MTP draft head (V27:67-190): x = fc([rms_e(embed(t)) | rms_h(h)]), one gated-attention
// decoder layer with its own KV plane (slot n_attn), then norm and the shared lm_head; its
// output after norm is the next draft's h (as vLLM's drafter).
typedef struct {
    Linear fc;            // [H][2H], input columns [embedding | hidden]
    Vec n_e, n_h, norm;   // pre_fc_norm_embedding, pre_fc_norm_hidden, mtp.norm
    Layer layer;          // layer.attn->slot == n_attn
} Mtp;

#define MODEL_PIPES(X)                                                                                         \
    X(q4, "qmatvec_4_32") X(q8, "qmatvec_8_64") X(qmv4_l8, "qmv4_l8") X(qmv4_l256, "qmv4_l256")                   \
    X(qmv_multi_l8, "qmv_multi_l8") X(qmv_multi_l32, "qmv_multi_l32") X(qmv_multi_l256, "qmv_multi_l256")          \
    X(mv_bf16, "mv_bf16") X(rmsnorm, "rmsnorm") X(add_rmsnorm, "add_rmsnorm") X(gdn_conv, "gdn_conv")               \
    X(gdn_conv_norm, "gdn_conv_norm") X(gdn_qknorm, "gdn_qknorm") X(gdn_step, "gdn_step")                          \
    X(gdn_gnorm, "gdn_gnorm_silu") X(rope, "rope") X(copy_f32, "copy_f32") X(copy_rows, "copy_rows")               \
    X(copy_rows_h, "copy_rows_h") X(swiglu, "swiglu") X(swiglu_h, "swiglu_h") X(attn_full, DENSE_ATTN_FULL)                \
    X(attn_full_h, DENSE_ATTN_FULL_H) X(attn_merge, "attn_merge") X(mm4, "qmm_4_32") X(mm8, "qmm_8_64") MOE_PIPES(X)

// The MoE kernels (src/kernels/decode.metal, qmatvec.metal, qmm.metal), as src/model.c uses them.
#if CONFIG_MOE
#define MOE_PIPES(X)                                                                                         \
    X(moe_topk, "moe_topk") X(moe_combine, "moe_combine") X(moe_group, "moe_group") X(gather_rows, "gather_rows") \
    X(gather_rows_h, "gather_rows_h") X(moe_combine_g, "moe_combine_g") X(qmv8_router_sg, "qmv8_router_sg")        \
    X(qmv_gate_up, "qmv_gate_up") X(qe4, "qmatvec_expert_4_32") X(mmg4, "qmm_grouped_4_32")                       \
    X(moe_topk_fixed, "moe_topk_fixed")
#else
#define MOE_PIPES(X)
#endif

typedef struct {
#define MODEL_PIPE_FIELD(f, k) sx_pipeline *f;
    MODEL_PIPES(MODEL_PIPE_FIELD)
#undef MODEL_PIPE_FIELD
} Pipes;

// Prompt matmuls on the neural accelerators (half inputs), src/kernels/qmm_mpp.metal; NULL
// fields when a kernel does not compile.
// attn_q6h / attn_fl: prompt-chunk attention (src/kernels/dense_attn.metal), NULL when it does
// not compile or SAETTA_ATTN27_SIMD is set (then attn_full_6h serves every chunk); attn_qb is
// the query tokens per threadgroup of attn_fl.
typedef struct {
    sx_pipeline *dense, *to_half, *dq, *mmh, *dq_bf16;
    sx_pipeline *attn_q6h, *attn_fl;
    uint32_t attn_qb;
    sx_pipeline *grouped; // MoE: grouped 4-bit group-32 expert matmul (qmmh_g_4_32), else NULL
} Mpp;

// Run-time (bits, group) kernels (src/qgen.h): the 27B packs are 4-bit group 64 and 8-bit
// group 64, outside the 4/32 templated paths.
typedef struct {
    sx_pipeline *mv;
    sx_pipeline *multi[3]; // lanes 8, 32, 256
    sx_pipeline *rows1[MODEL_SMALL + 1];
    sx_pipeline *rows[MODEL_SMALL + 1];
    sx_pipeline *qmm;
    sx_pipeline *dq, *qmmh; // NULL when they do not compile
    // MoE (CONFIG_MOE): routed expert matvec, gate + up + SwiGLU per slot, grouped matmuls
    sx_pipeline *expert, *gate_up, *qmm_grouped, *qmmh_g; // qmmh_g NULL when it does not compile
} Gen;

// A LoRA adapter (PEFT format) applied at run time: per target linear y += scale * B (A x).
// Linears sharing an input form one group: their A rows concatenated ([rt][in], rt = n * r) and
// their B matrices applied to slices of t = A x. Groups per layer: q/k/v, o, gate/up, down.
// A and B are f16 in one GPU buffer (byte offsets).
enum { LORA_QKV, LORA_O, LORA_GU, LORA_DOWN, LORA_NGROUPS };
typedef struct {
    bool on;
    uint32_t in, rt, n;
    size_t a;
    struct {
        size_t b;
        uint32_t out, r0;
        uint32_t slot; // the member's output in the group: q 0, k 1, v 2; gate 0, up 1
    } up[3];
} LoraGroup;

typedef struct {
    const char *name;
    sx_buffer *buf;
    float scale;
    uint32_t r;
    LoraGroup g[CONFIG_NUM_HIDDEN_LAYERS][LORA_NGROUPS];
} Adapter;

#define MODEL_MAX_LORA 8

#if CONFIG_HADAMARD
// Ternary Bonsai (src/bonsai.h): the matrices grouped by shared input (BZ_*: the decode matvec
// takes a set in one dispatch), the input widths (BZ_W*), and per set the decode matvec for 1 to
// KMAX tokens and, per member, the f16 dequantization (accelerators) or the half-tile matmul (no
// tensor ops); the fused kernels of src/kernels/bonsai_dense.metal per width; the sign masks per
// width; GDN in_proj_b / in_proj_a as bf16 ([gdn layers][2 NV][H], b first); the token ids of the
// embedding gather; mode: the decode matvec's rotated input in f32 (0) or rounded to half (1).
enum { BZ_GDN, BZ_ATTN, BZ_MLP, BZ_LM, BZ_OUT, BZ_DOWN, BZ_NSET };
enum { BZ_W_H, BZ_W_VD, BZ_W_FFN, BZ_NW };
typedef struct {
    sx_pipeline *mv[BZ_NSET][KMAX + 1];
    sx_pipeline *dq[BZ_NSET][3];
    sx_pipeline *mmp[BZ_NSET][3];
    sx_pipeline *rot[BZ_NW], *add_norm, *swiglu, *gnorm, *embed, *ab;
    sx_buffer *signs;
    size_t sign_off[BZ_NW]; // words
    sx_buffer *ab_w, *ids;
    uint32_t mode;
    bool mvm; // SAETTA_BONSAI_MVM=1: bonsai_mvm from 6 rows (bonsai_mv_fc), else the lane kernel
} Bz;
#endif


typedef struct {
    Model *m;
    sx_cmd *cmd;
    bool failed;
    bool xh_set;
    sx_buffer *xh_buf;
    size_t xh_off, xh_n;
} Enc;

struct Model {
    const ModelArch *arch; // first: model_api.c dispatches on it
    Gen *gen;
    const Pack *pack;
    Gpu *g;
    Pipes p;
    Mpp *mpp;
    sx_pipeline *rows_p[2][MODEL_SMALL + 1];
    sx_pipeline *rows1_p[2][MODEL_SMALL + 1];
    // Prompt matmuls on the accelerators in half precision; off with SAETTA_PREFILL_F32=1.
    bool fast_prefill;
    // GPUs without tensor ops (mpp NULL): prompt matmuls on half tiles (src/kernels/qmm_plain.metal,
    // qmmp_rows output rows per threadgroup); qmmp NULL with SAETTA_QMMP=off. plain_half: they
    // serve the prompt chunks (off with SAETTA_PREFILL_F32=1; verify turns it off for the exact
    // path, as fast_prefill).
    sx_pipeline *qmmp;
    sx_pipeline *qmmp_g; // MoE: the grouped expert form of qmmp
    uint32_t qmmp_rows;
    bool plain_half;
    // Prompt-chunk attention without tensor ops (src/attn_sg.h) for the plain path; dir NULL
    // when it does not load or with SAETTA_ATTN_SG_OLD=1 (attn_full_6h then serves every chunk).
    AttnSg27 sg27;
    Layer *layers; // num_hidden_layers
    Vec final_norm;
    Linear embed, lm_head;
    Params params;
    sx_buffer *scratch, *bscratch, *logits;
    sx_buffer *vlogits; // [KMAX][vocab], verification chunks
    Mtp *mtp;           // NULL without the head (no mtp.fc in the pack, or SAETTA_MTP=0)
    // MTP: trunk outputs after the final norm ([CH + 1][H]: row 0 the one before the
    // current chunk, then the chunk's rows) and the draft logits.
    sx_buffer *mtp_hid, *mtp_logits;
    // LoRA adapters (model_lora_load) and the one the next passes apply (-1: none).
    LoraPipes lp;
    bool lp_ok;
    Adapter lora[MODEL_MAX_LORA];
    size_t n_lora;
    int lora_on;
    sx_buffer *stage;   // [CH][H] chunk embeddings, written by the host
    // MoE, verify only (src/ornith.h): the reference's routes [layers][routes_n][8] (u8) and their
    // margins [layers][routes_n], loaded with SAETTA_DENSE_ROUTES=<golden dir>; routes_on: the
    // routers take them (moe_topk_fixed); route_cnt: own top-k differences (clear, near ties)
    sx_buffer *routes, *margins, *route_cnt;
    size_t routes_n;
    bool routes_on;
#if CONFIG_HADAMARD
    Bz *bz;
#endif
};

#endif
