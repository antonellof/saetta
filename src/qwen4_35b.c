// Qwen4-35B-A3B (Qwen, Apache-2.0; model_type qwen4_moe, text_config qwen4_moe_text): the
// Qwen3.8-Flash-Next architecture at smaller sizes, src/model.c compiled against
// src/config_qwen4_35b.h. 40 layers, hidden 2048, 16 query heads over 2 kv heads, 32 GDN value
// heads, 256 experts top 8 of width 512 plus a shared expert of 512, hc lowrank 256.
#define FLASH_CONFIG "config_qwen4_35b.h"
#define ARCH_PFX qwen4_35b_
#define FLASH_ARCH qwen4_35b_arch
#define FLASH_ID "qwen4-35b-a3b"
#define FLASH_NAME "Qwen4-35B-A3B"
#define FLASH_CHAT CHAT_QWEN4
#define FLASH_CTX_MAX SESSION_CTX_QWEN4_MAX
#include "model.c"
