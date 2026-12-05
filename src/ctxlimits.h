// Context capacity limits shared by the sessions (src/model.h, session_ctx_parse) and
// `saetta start --ctx` (src/launch.c, which cannot include model.h: its Session type clashes).
#ifndef SAETTA_CTXLIMITS_H
#define SAETTA_CTXLIMITS_H

// Default capacity, the multiple a capacity is rounded down to (session_grow wants a multiple
// of the indexer block, 4; DeepSeek-V4-Flash's compressed rows come every 128 tokens), and the
// smallest one accepted.
enum { SESSION_CTX_DEFAULT = 32768, SESSION_CTX_ALIGN = 128, SESSION_CTX_MIN = 1024 };
// max_position_embeddings of both Qwen models (config_flash.h, config_27b.h check it): the
// largest capacity `saetta start` accepts; the sessions use the loaded model's own value.
#define SESSION_CTX_QWEN_MAX ((size_t)262144)
// Qwen4-35B-A3B's max_position_embeddings (config_qwen4_35b.h).
#define SESSION_CTX_QWEN4_MAX ((size_t)1048576)
// Inkling 2 Mini's model_max_length (config_inkling.h): its sessions' and `saetta start`'s limit
// for an Inkling pack.
#define SESSION_CTX_INKLING_MAX ((size_t)1048576)
// DeepSeek-V4.1-Flash's context_length (config_dsv41.h): the same for a DeepSeek-V4.1 pack.
#define SESSION_CTX_DSV41_MAX ((size_t)1048576)
// The context `saetta start` and Saetta Code ask for when --ctx and SAETTA_CTX are not given
// (download_default_ctx): the 1M models (Qwen4-35B-A3B, Inkling 2 Mini, DeepSeek-V4.1-Flash) their
// full context, the others 204800; the server lowers it to what this Mac's memory holds.
#define SESSION_CTX_START ((size_t)204800)
// Bound on a request's max_tokens (any context is smaller).
#define SESSION_CTX_MAX ((size_t)1 << 30)

#endif
