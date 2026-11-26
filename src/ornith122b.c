// Ornith-1.5-122B (ornith-ai, MIT; model_type qwen3_5_moe): src/dense.c compiled against
// src/config_ornith122b.h with the MoE FFN (dense.h lists what this wrapper defines). 48 layers,
// 32 query heads over 2 kv heads, 256 experts top 8 of width 1024 plus a shared expert of 1024.
#define DENSE_CONFIG "config_ornith122b.h"
#define ARCH_PFX ornith122b_
#define DENSE_ARCH ornith122b_arch
#define DENSE_ID "ornith-1.5-122b"
#define DENSE_NAME "Ornith-1.5-122B"
#define DENSE_QH 16
#define DENSE_ATTN_FULL "attn_full_16"
#define DENSE_ATTN_FULL_H "attn_full_16h"
#define DENSE_ATTN_FAST 0
#define DENSE_CHAT CHAT_QWEN35_PY
#include "dense.c"
