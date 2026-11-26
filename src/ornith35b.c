// Ornith-1.5-35B-A3B (ornith-ai, MIT; model_type qwen3_5_moe): src/dense.c compiled against
// src/config_ornith35b.h with the MoE FFN (dense.h lists what this wrapper defines). 40 layers,
// 16 query heads over 2 kv heads, 256 experts top 8 of width 512 plus a shared expert of 512.
#define DENSE_CONFIG "config_ornith35b.h"
#define ARCH_PFX ornith35b_
#define DENSE_ARCH ornith35b_arch
#define DENSE_ID "ornith-1.5-35b-a3b"
#define DENSE_NAME "Ornith-1.5-35B-A3B"
#define DENSE_QH 8
#define DENSE_ATTN_FULL "attn_full_8"
#define DENSE_ATTN_FULL_H "attn_full_8h"
#define DENSE_ATTN_FAST 0
#define DENSE_CHAT CHAT_QWEN35
#include "dense.c"
