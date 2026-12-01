// Ternary Bonsai 2.5 27B (prism-ml, Apache-2.0; model_type prism_hadamard_qwen35): Qwen3.8-27B
// trained to ternary weights, stored as MLX affine 2-bit in a signed block Hadamard basis.
// src/dense.c compiled against src/config_bonsai.h (CONFIG_HADAMARD 1: every packed linear on
// the kernels of src/bonsai.h, see dense.h); 64 layers as the 27B, the stock Qwen3.8 template.
#define DENSE_CONFIG "config_bonsai.h"
#define ARCH_PFX bonsai27b_
#define DENSE_ARCH bonsai27b_arch
#define DENSE_ID "ternary-bonsai-2.5-27b"
#define DENSE_NAME "Ternary-Bonsai-2.5-27B"
#include "dense.c"
