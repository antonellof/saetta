// GGUF packs read in place: a directory of llama.cpp split shards (<prefix>-0000i-of-0000N.gguf)
// or one .gguf file opens as a Pack (weights.h), every shard mapped once and never copied, like
// the MLX packs. pack_open takes this path when the directory has no
// model.safetensors.index.json.
//
// Where the shards are: in the directory itself, else in its one subdirectory that holds split
// shards (a repository with the quantization in a folder, as ISTA-DASLab's
// DeepSeek-V4.1-Flash GSQ-RCO packs: <repo>/IQ2_XXS/*.gguf). A missing last shard is taken
// from the one *Engram*.gguf file beside the shards or in their parent (those packs ship their
// shard 6 once for every build; a symlink in the shard folder works as well). File names in
// Pack.files are relative to Pack.dir, so path_join(dir, name) opens them.
//
// Tensors: named as in the GGUF (blk.N.attn_kv.weight, ...), shape in Hugging Face order (GGUF
// ne[] reversed: shape[rank - 1] = ne[0], the innermost), dtype from the ggml type (F32, F16,
// BF16, I32, I64 and the block types of safetensors.h; another type refuses the pack with
// "GgufUnsupportedType"), offset absolute in its shard as for safetensors.
//
// Host tables: a shard holding only tensors the CPU reads a row at a time (DeepSeek-V4.1's Engram
// table per_layer_token_embd.weight, 110.6 GB of IQ4_NL) is marked MappedFile.host: gpu_init
// does not wrap it for the GPU, fit_pack_bytes does not count it, gpu_warm does not touch it.
// Its pages are clean file pages read on demand (as Flash-Next's n-gram table).
//
// Metadata: the key-value pairs of the first shard (where llama.cpp writes them all), read in
// place through the gguf_kv* functions below. The model is general.architecture (model_api.c
// picks the ModelArch whose model_type equals it, hidden size from <arch>.embedding_length).
// Formats from llama.cpp 9197945 (MIT, the ggml authors): ggml/include/gguf.h, ggml/src/gguf.cpp
// (file layout, split.* keys), ggml/src/ggml-common.h (block sizes), src/llama-model-loader.cpp
// (split shards).
#ifndef SAETTA_GGUF_PACK_H
#define SAETTA_GGUF_PACK_H

#include "base.h"
#include "weights.h"

// GGUF metadata value types (gguf.h enum gguf_type).
enum {
    GGUF_U8 = 0, GGUF_I8 = 1, GGUF_U16 = 2, GGUF_I16 = 3, GGUF_U32 = 4, GGUF_I32 = 5, GGUF_F32 = 6, GGUF_BOOL = 7,
    GGUF_STRING = 8, GGUF_ARRAY = 9, GGUF_U64 = 10, GGUF_I64 = 11, GGUF_F64 = 12,
};

typedef struct {
    Str key;
    uint32_t type;      // GGUF_*
    uint32_t etype;     // arrays: the element type (never GGUF_ARRAY)
    uint64_t n;         // arrays: elements; strings: bytes; scalars: 1
    const uint8_t *val; // in the mapped shard: the scalar, the string's bytes, the first element
                        // (for string arrays, the first string's u64 length); not aligned
} GgufKv;

struct GgufMeta {
    GgufKv *kv;
    size_t nkv;
    StrMap index;     // key -> GgufKv *
    uint64_t *data0;  // per pack file: offset of its data section (tensor offsets are relative to it in the GGUF)
};

// Opens the GGUF pack in dir (see above). Errors: "MapFailed" (no shard found, or one cannot be
// mapped), "GgufAmbiguous" (several shard sets or folders), "GgufMissingShard", "GgufBadFile"
// (layout, split keys, sizes, a tensor past its file's end, a name twice),
// "GgufUnsupportedType".
Err gguf_pack_open(Arena *a, const char *dir, Pack *out);

// general.architecture and <arch>.embedding_length (0 when absent) of the GGUF pack in dir,
// from its first shard alone (model_info_dir without opening the pack). Errors: as
// gguf_pack_open, "GgufNoArchitecture".
Err gguf_pack_arch(Arena *a, const char *dir, const char **arch, uint64_t *hidden);

// The metadata alone of the GGUF pack in dir: its first shard mapped (and kept mapped), no tensors
// (the tokenizer of `saetta tokenize` without mapping the weights). Errors: as gguf_pack_arch.
Err gguf_pack_meta(Arena *a, const char *dir, Pack *out);

// The pair key of p's metadata; NULL when absent or p is not a GGUF pack.
const GgufKv *gguf_kv(const Pack *p, const char *key);
// Scalars, converted: an integer or bool (non-negative for _u64), a float (f32, or f64 rounded
// to f32), a string (in place). False when absent or of another kind.
bool gguf_kv_u64(const Pack *p, const char *key, uint64_t *out);
bool gguf_kv_i64(const Pack *p, const char *key, int64_t *out);
bool gguf_kv_f32(const Pack *p, const char *key, float *out);
bool gguf_kv_str(const Pack *p, const char *key, Str *out);
// Arrays: element count (0 for a non-array), element i of an integer array (any width, bool
// included) or a float array; false out of range or of another kind.
uint64_t gguf_arr_len(const GgufKv *kv);
bool gguf_arr_i64(const GgufKv *kv, uint64_t i, int64_t *out);
bool gguf_arr_f32(const GgufKv *kv, uint64_t i, float *out);
// The whole array copied to dst (n elements of etype; DeepSeek-V4.1's engram.token_map i32[129280]),
// false when the array's element type or length differ.
bool gguf_arr_copy(const GgufKv *kv, uint32_t etype, void *dst, uint64_t n);
// A string array (tokenizer.ggml.tokens, .merges) as n Str pointing into the mapped shard.
// Errors: "GgufBadType".
Err gguf_arr_strs(Arena *a, const GgufKv *kv, Str **out, size_t *n);

// Offset of the data section of pack file `file` (tensor offsets in the GGUF are relative to it).
static inline uint64_t gguf_data_offset(const Pack *p, size_t file) { return p->gguf->data0[file]; }

#endif
