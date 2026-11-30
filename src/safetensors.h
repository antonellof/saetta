// Safetensors header parsing over a memory-mapped file.
// Layout: u64 little-endian header length, JSON header, then raw tensor data.
// The JSON maps tensor name -> {dtype, shape, data_offsets: [begin, end]},
// offsets relative to the end of the header.
#ifndef SAETTA_SAFETENSORS_H
#define SAETTA_SAFETENSORS_H

#include "base.h"

// Order and names as the Zig enum (dtype_name gives the tag name, e.g. "bf16").
// F8_E4M3 (e4m3fn), F8_E8M0 (power-of-two scales) and I8 (here: two FP4 e2m1 values per byte)
// are DeepSeek-V4's formats. The ones after DTYPE_I8 are ggml's block types, found only in GGUF
// packs (src/gguf_pack.h): a tensor is whole blocks of dtype_block_elems values along its last
// (innermost) dimension, dtype_block_bytes bytes each.
typedef enum {
    DTYPE_BF16, DTYPE_F16, DTYPE_F32, DTYPE_U32, DTYPE_I64, DTYPE_U8, DTYPE_I32, DTYPE_F8_E4M3, DTYPE_F8_E8M0, DTYPE_I8,
    DTYPE_Q8_0, DTYPE_Q4_K, DTYPE_Q5_K, DTYPE_Q6_K, DTYPE_IQ2_XXS, DTYPE_IQ2_XS, DTYPE_IQ4_NL, DTYPE_IQ1_M,
} DType;
#define DTYPE_COUNT 18
#define DTYPE_SAFETENSORS_COUNT 10 // the types a safetensors header may name (BF16 .. I8)

// "BF16", "F16", "F32", "U32", "I64", "U8", "I32", "F8_E4M3", "F8_E8M0", "I8"; false for any other
// string (the block types included: safetensors has none).
bool dtype_from_string(Str s, DType *out);
size_t dtype_size(DType d);   // bytes per element; 0 for the block types
const char *dtype_name(DType d); // lowercase tag name: "bf16", "f16", ..., "q5_k", "iq2_xxs"
// Values and bytes per block: 1 and dtype_size for the element types; for the block types (from
// ggml-common.h) Q8_0 32 values in 34 bytes, Q4_K 256/144, Q5_K 256/176, Q6_K 256/210, IQ2_XXS
// 256/66, IQ2_XS 256/74, IQ4_NL 32/18, IQ1_M 256/56.
size_t dtype_block_elems(DType d);
size_t dtype_block_bytes(DType d);

#define SAFETENSORS_MAX_RANK 5 // the vision patch embedding is rank 5

typedef struct {
    DType dtype;
    uint8_t rank;
    uint64_t shape[SAFETENSORS_MAX_RANK]; // unused dims are 1 (0 in quantized tensors built at load)
    uint64_t offset; // absolute byte offset of the tensor data within the file
    uint64_t nbytes;
    uint16_t file;   // index of the file in the pack
} TensorInfo;

// Product of the first rank dims.
static inline uint64_t tensor_numel(const TensorInfo *t) {
    uint64_t n = 1;
    for (uint8_t i = 0; i < t->rank; i++) n *= t->shape[i];
    return n;
}

// Parses the header of a safetensors file mapped at bytes[0..len), adding every tensor to
// out (name -> TensorInfo *, both allocated in the arena; an existing name is replaced).
// Errors: "TooShort", "BadHeader", "BadTensor", "UnknownDType", "SizeMismatch".
Err safetensors_parse(Arena *a, const uint8_t *bytes, size_t len, uint16_t file_index, StrMap *out);

#endif
