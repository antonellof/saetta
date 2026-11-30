// Byte-level BPE tokenizer for the Qwen models and Inkling 2, read from the pack's tokenizer.json,
// and for DeepSeek-V4.1, read from its GGUF metadata (tokenizer.ggml.*).
// Adapted from sushi src/tokenizer.zig (MIT, Copyright (c) 2026 Theinruj Toranavikrai, David Dalcu; d5e876e):
// the hand-written pre-tokenizer state machine and the heap BPE with versioned
// candidates. Narrowed to the two grammars these models use (Qwen's split regex, and
// o200k for Inkling 2), recognized at load from the tokenizer.json regex, and with
// generated Unicode classes (src/unicode.h). DeepSeek's grammar (llama.cpp pre-tokenizer
// "joyai-llm", the same three Split steps as the official tokenizer.json of deepseek-ai
// DeepSeek-V4.1-Flash-1017 08c8657) is written out the same way. NFC normalization (tokenizer.json
// `normalizer`, Qwen only) goes through Foundation, only for text that has a non-ASCII
// byte. `ignore_merges` (Inkling 2): a piece that is a vocab token is that token.
#ifndef SAETTA_TOKENIZER_H
#define SAETTA_TOKENIZER_H

#include "base.h"
#include "weights.h"

// An added token (tokenizer.json added_tokens): its literal text and id.
typedef struct {
    Str text;
    uint32_t id;
} Special;

typedef enum { PRE_QWEN, PRE_O200K, PRE_DEEPSEEK } PreTokenizer;

typedef struct {
    PreTokenizer pre;
    bool nfc;              // normalizer NFC
    bool ignore_merges;    // model.ignore_merges
    StrMap vocab;          // token text -> id (value is the id cast to a pointer)
    // "left right" -> rank. Byte-level tokens never contain a space (it maps to U+0120).
    StrMap merges;
    size_t max_merge_key;
    Str *id_text;          // id -> token text ("" for unused ids)
    size_t n_ids;
    Special *specials;     // grouped by first byte, longest first in each group (stable)
    size_t n_specials;
    uint32_t sp_first[257]; // specials whose text starts with byte b: [sp_first[b], sp_first[b + 1])
    uint8_t *special_id;    // [n_ids]: 1 for an added token's id
    uint32_t byte_cp[256]; // byte -> code point (GPT-2 table)
    int16_t cp_byte[512];  // code point -> byte, -1 when the code point is not in the table
} Tokenizer;

// Loads <dir>/tokenizer.json into t; a GGUF pack's directory (no tokenizer.json) from the
// metadata of its first shard (tokenizer_from_gguf). Strings and tables live in the arena (the
// two maps are malloc'd and live as long as the process). Errors: file errors, "BadTokenizer",
// "UnsupportedPreTokenizer", "UnsupportedNormalizer", "UnsupportedModel", JSON errors.
Err tokenizer_load(Arena *a, const char *dir, Tokenizer *t);
// From a GGUF pack's tokenizer.ggml.* keys (model gpt2, pre "joyai-llm" or "deepseek-v3"): tokens
// of type normal (1) are the BPE vocabulary, control (3) and user-defined (4) ones the added tokens,
// matched literally in text as the tokenizers library matches added tokens. No BOS or EOS is added
// (DeepSeek-V4.1: add_bos_token and add_eos_token false; the chat template writes the BOS). The
// strings stay in the mapped shard. Errors: "BadTokenizer", "UnsupportedPreTokenizer",
// "UnsupportedModel".
Err tokenizer_from_gguf(Arena *a, const Pack *p, Tokenizer *t);
// Same from the bytes of a tokenizer.json (they must outlive t).
Err tokenizer_from_json(Arena *a, Str bytes, Tokenizer *t);

// Id of a special or vocab token whose text is exactly `text`; false when none.
bool tokenizer_token_id(const Tokenizer *t, Str text, uint32_t *id);

// Appends the ids of `text` to out; added tokens written literally in text become their
// ids. Error: "TokenNotInVocab".
Err tokenizer_encode(const Tokenizer *t, Str text, VecU32 *out);
// Text without added tokens: pre-tokenize, map bytes to code points, BPE each piece.
Err tokenizer_encode_text(const Tokenizer *t, Str raw, VecU32 *out);

// Appends the bytes of token `id` to out (nothing for an id out of range).
void tokenizer_decode_append(const Tokenizer *t, uint32_t id, Buf *out);
// The same into out (room for cap bytes, no allocation): the length, cap + 1 when the token is
// longer (out then holds its first cap bytes), 0 for an id out of range.
size_t tokenizer_token_bytes(const Tokenizer *t, uint32_t id, char *out, size_t cap);

// End of the pre-tokenizer piece that starts at byte i < s.len, for Qwen's regex, for o200k and
// for DeepSeek's three splits (i at a piece start: 0 or a previous piece's end; exposed for tests).
size_t tokenizer_next_piece(Str s, size_t i);
size_t tokenizer_next_piece_o200k(Str s, size_t i);
size_t tokenizer_next_piece_deepseek(Str s, size_t i);

#endif
