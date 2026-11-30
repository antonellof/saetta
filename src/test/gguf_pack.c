// GGUF packs read in place (src/gguf_pack.h): a synthetic split pack written here (shards in a
// subfolder, the last shard an Engram file in the parent, every metadata kind), and
// DeepSeek-V4.1-Flash GSQ-RCO Coder when it is on disk (SAETTA_DSV41_PACK, default
// ~/Models/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF): its 1043 tensors against the
// pack's published tensor table (name, ggml type, ne, bytes, offset in the data section, shard),
// held here as a count and an order-free hash of the table's lines; SAETTA_DSV41_TSV=<tensors.tsv>
// compares line by line instead. SAETTA_GGUF_EXACT=1 adds gguf_dense_affine_exact: whether every
// Q8_0 and Q5_K group of that pack is an MLX affine group (q * scale + bias, scale and bias in
// bf16, f16 or f32) with the values ggml's dequantize_row_q8_0 / q5_K give, bit for bit.
#include <dirent.h>
#include <math.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../fit.h"
#include "../gguf_pack.h"
#include "../test.h"
#include "../weights.h"

// ---- a synthetic pack -------------------------------------------------------------------------

static void w32(Buf *b, uint32_t v) { buf_add(b, &v, 4); }
static void w64(Buf *b, uint64_t v) { buf_add(b, &v, 8); }
static void wstr(Buf *b, const char *s) {
    w64(b, strlen(s));
    buf_adds(b, s);
}
static void kv_head(Buf *b, const char *k, uint32_t t) {
    wstr(b, k);
    w32(b, t);
}
static void kv_u32(Buf *b, const char *k, uint32_t v) {
    kv_head(b, k, GGUF_U32);
    w32(b, v);
}
static void kv_u16(Buf *b, const char *k, uint16_t v) {
    kv_head(b, k, GGUF_U16);
    buf_add(b, &v, 2);
}

typedef struct {
    const char *name;
    uint32_t nd;
    uint64_t ne[4];
    uint32_t type; // ggml type
    uint64_t nbytes;
} TSpec;

// One GGUF file: header, the pairs written by kvs (count nkv), the tensors (data byte j of
// tensor i is (i * 31 + j) & 255), alignment 32.
static bool write_gguf(const char *path, const Buf *kvs, uint64_t nkv, const TSpec *t, size_t nt) {
    Buf b = {0};
    buf_adds(&b, "GGUF");
    w32(&b, 3);
    w64(&b, nt);
    w64(&b, nkv);
    buf_add(&b, kvs->ptr, kvs->len);
    uint64_t off = 0;
    for (size_t i = 0; i < nt; i++) {
        wstr(&b, t[i].name);
        w32(&b, t[i].nd);
        for (uint32_t d = 0; d < t[i].nd; d++) w64(&b, t[i].ne[d]);
        w32(&b, t[i].type);
        w64(&b, off);
        off = ALIGN_UP(off + t[i].nbytes, 32);
    }
    while (b.len % 32) buf_addc(&b, 0);
    for (size_t i = 0; i < nt; i++) {
        for (uint64_t j = 0; j < t[i].nbytes; j++) buf_addc(&b, (char)((i * 31 + j) & 255));
        while (b.len % 32) buf_addc(&b, 0);
    }
    bool ok = write_file(path, b.ptr, b.len) == OK;
    buf_free(&b);
    return ok;
}

static const TSpec shard1_t[] = {{"token_embd.weight", 2, {256, 3}, 13, 3 * 176}};
static const TSpec shard2_t[] = {
    {"blk.0.attn_kv.weight", 2, {64, 5}, 8, 5 * 2 * 34},
    {"blk.0.ffn_gate_exps.weight", 3, {256, 2, 3}, 29, 6 * 56},
    {"blk.0.ffn_down_exps.weight", 3, {256, 2, 3}, 16, 6 * 66},
    {"blk.0.ffn_up_exps.weight", 3, {256, 2, 3}, 17, 6 * 74},
    {"blk.0.attn_norm.weight", 1, {7}, 0, 28},
    {"blk.0.ffn_gate_inp.weight", 2, {4, 3}, 30, 24},
};
static const TSpec shard3_t[] = {{"per_layer_token_embd.weight", 2, {64, 10}, 20, 10 * 2 * 18}};

static void split_keys(Buf *b, uint16_t no, uint32_t total) {
    kv_u16(b, "split.no", no);
    kv_u16(b, "split.count", 3);
    kv_head(b, "split.tensors.count", GGUF_I32);
    w32(b, total);
}

// The metadata of shard 1: one pair of each kind.
static uint64_t meta_kvs(Buf *b) {
    kv_head(b, "general.architecture", GGUF_STRING);
    wstr(b, "testarch");
    kv_u32(b, "testarch.embedding_length", 4096);
    kv_head(b, "testarch.neg", GGUF_I32);
    w32(b, (uint32_t)-5);
    kv_head(b, "testarch.big", GGUF_U64);
    w64(b, 76632096046245ull);
    kv_head(b, "testarch.eps", GGUF_F32);
    float eps = 1e-20f;
    buf_add(b, &eps, 4);
    kv_head(b, "testarch.f64", GGUF_F64);
    double d = 0.5;
    buf_add(b, &d, 8);
    kv_head(b, "testarch.flag", GGUF_BOOL);
    buf_addc(b, 1);
    kv_head(b, "testarch.ratios", GGUF_ARRAY);
    w32(b, GGUF_I32);
    w64(b, 3);
    w32(b, 0), w32(b, 2), w32(b, (uint32_t)-1);
    kv_head(b, "testarch.mult", GGUF_ARRAY);
    w32(b, GGUF_U64);
    w64(b, 2);
    w64(b, 76632096046245ull), w64(b, UINT64_MAX);
    kv_head(b, "testarch.clamp", GGUF_ARRAY);
    w32(b, GGUF_F32);
    w64(b, 2);
    float c[2] = {10.0f, -2.5f};
    buf_add(b, c, 8);
    kv_head(b, "tokenizer.ggml.tokens", GGUF_ARRAY);
    w32(b, GGUF_STRING);
    w64(b, 3);
    wstr(b, "a"), wstr(b, ""), wstr(b, "<|end|>");
    return 11;
}

static char *tmp_root(void) {
    const char *t = getenv("TMPDIR");
    char *d = xmalloc(4096);
    snprintf(d, 4096, "%s/saetta-gguf-XXXXXX", t && *t ? t : "/tmp");
    return mkdtemp(d);
}

// root/repo/Q/m-0000{1,2}-of-00003.gguf and root/repo/m-Engram.gguf (shard 3).
static bool make_pack(Arena *a, const char *root, uint32_t bad_type) {
    const char *repo = path_join(a, root, "repo"), *q = path_join(a, repo, "Q");
    if (mkdir_p(q)) return false;
    Buf k1 = {0}, k2 = {0}, k3 = {0};
    uint64_t n1 = meta_kvs(&k1);
    split_keys(&k1, 0, 8);
    split_keys(&k2, 1, 8);
    split_keys(&k3, 2, 8);
    TSpec t2[COUNT(shard2_t)];
    memcpy(t2, shard2_t, sizeof t2);
    if (bad_type) t2[0].type = bad_type;
    bool ok = write_gguf(path_join(a, q, "m-00001-of-00003.gguf"), &k1, n1 + 3, shard1_t, COUNT(shard1_t)) &&
              write_gguf(path_join(a, q, "m-00002-of-00003.gguf"), &k2, 3, t2, COUNT(t2)) &&
              write_gguf(path_join(a, repo, "m-Engram.gguf"), &k3, 3, shard3_t, COUNT(shard3_t));
    buf_free(&k1);
    buf_free(&k2);
    buf_free(&k3);
    return ok;
}

static void rm_tree(const char *path) {
    DIR *d = opendir(path);
    if (d) {
        for (struct dirent *de; (de = readdir(d)) != NULL;) {
            if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
            char p[4096];
            snprintf(p, sizeof p, "%s/%s", path, de->d_name);
            rm_tree(p);
        }
        closedir(d);
        rmdir(path);
    } else {
        unlink(path);
    }
}

static void check_synthetic(int *failed_, Arena *a, const char *dir) {
    Pack p;
    EXPECT_OK(pack_open(a, dir, &p));
    EXPECT(p.gguf != NULL);
    EXPECT_EQ(p.nfiles, 3);
    EXPECT_EQ(p.tensors.len, 8);
    EXPECT(!p.files[0].host && !p.files[1].host && p.files[2].host);
    EXPECT(strstr(p.files[2].name, "m-Engram.gguf") != NULL);
    EXPECT_EQ(fit_pack_bytes(&p), p.files[0].len + p.files[1].len);
    // types, HF-order shapes, sizes, absolute offsets and the bytes there
    static const struct { const char *name; DType dt; uint8_t rank; uint64_t shape[3]; size_t file, idx; } want[] = {
        {"token_embd.weight", DTYPE_Q5_K, 2, {3, 256}, 0, 0},
        {"blk.0.attn_kv.weight", DTYPE_Q8_0, 2, {5, 64}, 1, 0},
        {"blk.0.ffn_gate_exps.weight", DTYPE_IQ1_M, 3, {3, 2, 256}, 1, 1},
        {"blk.0.ffn_down_exps.weight", DTYPE_IQ2_XXS, 3, {3, 2, 256}, 1, 2},
        {"blk.0.ffn_up_exps.weight", DTYPE_IQ2_XS, 3, {3, 2, 256}, 1, 3},
        {"blk.0.attn_norm.weight", DTYPE_F32, 1, {7}, 1, 4},
        {"blk.0.ffn_gate_inp.weight", DTYPE_BF16, 2, {3, 4}, 1, 5},
        {"per_layer_token_embd.weight", DTYPE_IQ4_NL, 2, {10, 64}, 2, 0},
    };
    for (size_t i = 0; i < COUNT(want); i++) {
        const TensorInfo *t = pack_get(&p, str(want[i].name));
        EXPECT(t != NULL);
        EXPECT_EQ(t->dtype, want[i].dt);
        EXPECT_EQ(t->rank, want[i].rank);
        for (uint8_t d = 0; d < t->rank; d++) EXPECT_EQ(t->shape[d], want[i].shape[d]);
        EXPECT_EQ(t->file, want[i].file);
        const TSpec *ts = want[i].file == 0 ? shard1_t : want[i].file == 1 ? shard2_t : shard3_t;
        EXPECT_EQ(t->nbytes, ts[want[i].idx].nbytes);
        uint64_t rel = 0;
        for (size_t k = 0; k < want[i].idx; k++) rel = ALIGN_UP(rel + ts[k].nbytes, 32);
        EXPECT_EQ(t->offset, gguf_data_offset(&p, t->file) + rel);
        const uint8_t *b = pack_data(&p, t);
        EXPECT_EQ(b[0], (want[i].idx * 31) & 255);
        EXPECT_EQ(b[t->nbytes - 1], (want[i].idx * 31 + t->nbytes - 1) & 255);
    }
    // metadata
    Str s;
    uint64_t u;
    int64_t i64;
    float f;
    EXPECT(gguf_kv_str(&p, "general.architecture", &s));
    EXPECT_STR(s, S("testarch"));
    EXPECT(gguf_kv_u64(&p, "testarch.embedding_length", &u));
    EXPECT_EQ(u, 4096);
    EXPECT(!gguf_kv_u64(&p, "testarch.neg", &u));
    EXPECT(gguf_kv_i64(&p, "testarch.neg", &i64));
    EXPECT_EQ(i64, -5);
    EXPECT(gguf_kv_u64(&p, "testarch.big", &u));
    EXPECT(u == 76632096046245ull);
    EXPECT(gguf_kv_f32(&p, "testarch.eps", &f) && f == 1e-20f);
    EXPECT(gguf_kv_f32(&p, "testarch.f64", &f) && f == 0.5f);
    EXPECT(gguf_kv_u64(&p, "testarch.flag", &u) && u == 1);
    EXPECT(gguf_kv_u64(&p, "split.count", &u) && u == 3);
    EXPECT(!gguf_kv_f32(&p, "testarch.big", &f));
    EXPECT(!gguf_kv_str(&p, "testarch.big", &s));
    EXPECT(gguf_kv(&p, "missing") == NULL);
    const GgufKv *r = gguf_kv(&p, "testarch.ratios");
    EXPECT_EQ(gguf_arr_len(r), 3);
    EXPECT(gguf_arr_i64(r, 2, &i64) && i64 == -1);
    EXPECT(!gguf_arr_i64(r, 3, &i64));
    int32_t r32[3];
    EXPECT(gguf_arr_copy(r, GGUF_I32, r32, 3) && r32[0] == 0 && r32[1] == 2 && r32[2] == -1);
    EXPECT(!gguf_arr_copy(r, GGUF_U32, r32, 3));
    const GgufKv *m = gguf_kv(&p, "testarch.mult");
    EXPECT(gguf_arr_i64(m, 0, &i64) && i64 == 76632096046245ll);
    EXPECT(gguf_arr_i64(m, 1, &i64) && (uint64_t)i64 == UINT64_MAX);
    const GgufKv *c = gguf_kv(&p, "testarch.clamp");
    EXPECT(gguf_arr_f32(c, 1, &f) && f == -2.5f);
    EXPECT(!gguf_arr_f32(r, 0, &f));
    Str *toks;
    size_t nt;
    EXPECT_OK(gguf_arr_strs(a, gguf_kv(&p, "tokenizer.ggml.tokens"), &toks, &nt));
    EXPECT_EQ(nt, 3);
    EXPECT_STR(toks[0], S("a"));
    EXPECT_STR(toks[1], S(""));
    EXPECT_STR(toks[2], S("<|end|>"));
    EXPECT_ERR(gguf_arr_strs(a, r, &toks, &nt), "GgufBadType");
    pack_close(&p);
    const char *arch;
    EXPECT_OK(gguf_pack_arch(a, dir, &arch, &u));
    EXPECT(!strcmp(arch, "testarch") && u == 4096);
}

TEST(gguf_pack_synthetic) {
    Arena a = {0};
    char *root = tmp_root();
    EXPECT(root != NULL);
    bool made = make_pack(&a, root, 0);
    const char *repo = path_join(&a, root, "repo");
    if (made) {
        // the repository folder (shards in its subfolder, the Engram file beside it) and the
        // shard folder itself (the Engram file in its parent)
        check_synthetic(failed_, &a, repo);
        if (!*failed_) check_synthetic(failed_, &a, path_join(&a, repo, "Q"));
        // a missing middle shard; a type saetta does not read (Q4_0); shards out of order
        if (!*failed_) {
            Pack p;
            const char *s2 = path_join(&a, repo, "Q/m-00002-of-00003.gguf"), *s9 = path_join(&a, repo, "Q/x.bin");
            rename(s2, s9);
            Err e = pack_open(&a, repo, &p);
            rename(s9, s2);
            if (!e || strcmp(e, "GgufMissingShard") != 0) {
                dbg("missing shard gave %s\n", e ? e : "success");
                *failed_ = 1;
            }
        }
        if (!*failed_) {
            rm_tree(repo);
            Pack p;
            Err e = make_pack(&a, root, 2) ? pack_open(&a, repo, &p) : "MakeFailed";
            if (!e || strcmp(e, "GgufUnsupportedType") != 0) {
                dbg("Q4_0 tensor gave %s\n", e ? e : "success");
                *failed_ = 1;
            }
        }
        if (!*failed_) {
            const char *s1 = path_join(&a, repo, "Q/m-00001-of-00003.gguf"), *s2 = path_join(&a, repo, "Q/m-00002-of-00003.gguf");
            const char *t = path_join(&a, repo, "Q/t");
            rm_tree(repo);
            Pack p;
            Err e = make_pack(&a, root, 0) ? OK : "MakeFailed";
            if (!e) {
                rename(s1, t), rename(s2, s1), rename(t, s2);
                e = pack_open(&a, repo, &p);
            }
            if (!e || strcmp(e, "GgufBadFile") != 0) {
                dbg("swapped shards gave %s\n", e ? e : "success");
                *failed_ = 1;
            }
        }
    }
    rm_tree(root);
    free(root);
    arena_reset(&a);
    EXPECT(made);
}

// ---- DeepSeek-V4.1-Flash GSQ-RCO Coder --------------------------------------------------------

static const char *dsv41_dir(Arena *a) {
    const char *d = getenv("SAETTA_DSV41_PACK");
    if (!d) d = path_join(a, env_or("HOME", "/"), "Models/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF");
    struct stat st;
    return stat(d, &st) == 0 && S_ISDIR(st.st_mode) ? d : NULL;
}

// One line of the table as tools wrote it: name, type, ne joined by x, bytes, offset in the data
// section, shard index from 0.
static void table_line(Buf *b, Str name, const Pack *p, const TensorInfo *t) {
    b->len = 0;
    buf_printf(b, "%.*s\t%s\t", (int)name.len, name.ptr, dtype_name(t->dtype));
    for (int d = t->rank - 1; d >= 0; d--) buf_printf(b, "%llu%s", (unsigned long long)t->shape[d], d ? "x" : "");
    buf_printf(b, "\t%llu\t%llu\t%u\n", (unsigned long long)t->nbytes,
               (unsigned long long)(t->offset - gguf_data_offset(p, t->file)), (unsigned)t->file);
}

static uint64_t fnv1a(const char *s, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) h = (h ^ (uint8_t)s[i]) * 0x100000001b3ull;
    return h;
}

// The tsv's lines in table_line's form (type lower case, shard as an index), compared one by one.
static void compare_tsv(int *failed_, Arena *a, const Pack *p, const char *tsv) {
    char *text;
    size_t len;
    EXPECT_OK(read_file(tsv, 1u << 24, &text, &len));
    Str all = str_n(text, len);
    size_t pos = (size_t)str_find_char(all, '\n', 0) + 1, lines = 0;
    Buf mine = {0}, theirs = {0};
    while (pos < len) {
        ptrdiff_t nl = str_find_char(all, '\n', pos);
        Str line = str_sub(all, pos, nl < 0 ? len : (size_t)nl);
        pos = nl < 0 ? len : (size_t)nl + 1;
        Str f[6];
        size_t k = 0, at = 0;
        for (; k < 6; k++) {
            ptrdiff_t tab = str_find_char(line, '\t', at);
            f[k] = str_sub(line, at, tab < 0 || k == 5 ? line.len : (size_t)tab);
            at = tab < 0 ? line.len : (size_t)tab + 1;
        }
        unsigned shard = 5; // the Engram file
        ptrdiff_t of = str_find(f[5], S("-of-"), 0);
        if (of >= 5) shard = (unsigned)atoi(str_z(a, str_sub(f[5], (size_t)of - 5, (size_t)of))) - 1;
        theirs.len = 0;
        buf_printf(&theirs, "%.*s\t", (int)f[0].len, f[0].ptr);
        for (size_t i = 0; i < f[1].len; i++) buf_addc(&theirs, (char)(f[1].ptr[i] | (f[1].ptr[i] >= 'A' && f[1].ptr[i] <= 'Z' ? 0x20 : 0)));
        buf_printf(&theirs, "\t%.*s\t%.*s\t%.*s\t%u\n", (int)f[2].len, f[2].ptr, (int)f[3].len, f[3].ptr, (int)f[4].len, f[4].ptr, shard);
        const TensorInfo *t = pack_get(p, f[0]);
        if (!t) {
            dbg("missing: %.*s\n", (int)f[0].len, f[0].ptr);
            *failed_ = 1;
            break;
        }
        table_line(&mine, f[0], p, t);
        if (!str_eq(buf_str(&mine), buf_str(&theirs))) {
            dbg("pack:  %.*stable: %.*s", (int)mine.len, mine.ptr, (int)theirs.len, theirs.ptr);
            *failed_ = 1;
            break;
        }
        lines++;
    }
    buf_free(&mine);
    buf_free(&theirs);
    free(text);
    if (*failed_) return;
    EXPECT_EQ(lines, p->tensors.len);
}

TEST(gguf_pack_dsv41) {
    Arena a = {0};
    const char *dir = dsv41_dir(&a);
    if (!dir) {
        arena_reset(&a);
        SKIP("no DeepSeek-V4.1-Flash GSQ-RCO Coder pack (SAETTA_DSV41_PACK)");
    }
    Pack p;
    Err e = pack_open(&a, dir, &p);
    if (e) {
        arena_reset(&a);
        EXPECT_OK(e);
    }
    // the table: 1043 tensors, hash of its lines (tools: the sum of FNV-1a 64 of each line)
    Buf line = {0};
    uint64_t sum = 0, by_type[DTYPE_COUNT] = {0};
    Str k;
    void *v;
    for (size_t it = 0; strmap_next(&p.tensors, &it, &k, &v);) {
        const TensorInfo *t = v;
        table_line(&line, k, &p, t);
        sum += fnv1a(line.ptr, line.len);
        by_type[t->dtype] += t->nbytes;
    }
    buf_free(&line);
    const char *tsv = getenv("SAETTA_DSV41_TSV");
    if (tsv) compare_tsv(failed_, &a, &p, tsv);
    if (!*failed_) {
        EXPECT_EQ(p.tensors.len, 1043);
        EXPECT(sum == 0xb99a1a8beff237f7ull);
        // bytes per type as the pack's README gives them (rounded there)
        EXPECT_EQ(by_type[DTYPE_IQ1_M], 29727129600ull);
        EXPECT_EQ(by_type[DTYPE_IQ2_XXS], 24524881920ull);
        EXPECT_EQ(by_type[DTYPE_IQ2_XS], 11784683520ull);
        EXPECT_EQ(by_type[DTYPE_Q5_K], 5329223680ull);
        EXPECT_EQ(by_type[DTYPE_Q8_0], 389939200ull);
        EXPECT_EQ(by_type[DTYPE_BF16], 202375168ull);
        EXPECT_EQ(by_type[DTYPE_F32], 159486400ull);
        EXPECT_EQ(by_type[DTYPE_IQ4_NL], 110595290400ull);
    }
    // the Engram file (shard 6) is host only and out of the resident bytes: 72.1 GB stay
    if (!*failed_) {
        EXPECT_EQ(p.nfiles, 6);
        for (size_t i = 0; i < 5; i++) EXPECT(!p.files[i].host);
        EXPECT(p.files[5].host);
        EXPECT_EQ(pack_get(&p, S("per_layer_token_embd.weight"))->file, 5);
        uint64_t res = fit_pack_bytes(&p);
        EXPECT(res < 73000000000ull && res > 72000000000ull);
        EXPECT_EQ(fit_pack_paged_bytes(&p), 0);
    }
    // metadata of each kind the model reads
    if (!*failed_) {
        Str s;
        uint64_t u;
        int64_t i64;
        float f;
        EXPECT(gguf_kv_str(&p, "general.architecture", &s));
        EXPECT_STR(s, S("deepseek41"));
        EXPECT(gguf_kv_u64(&p, "deepseek41.block_count", &u) && u == 40);
        EXPECT(gguf_kv_u64(&p, "deepseek41.embedding_length", &u) && u == 5120);
        EXPECT(gguf_kv_i64(&p, "deepseek41.attention.indexer.candidate_source_layer", &i64) && i64 == 20);
        EXPECT(gguf_kv_f32(&p, "deepseek41.attention.layer_norm_rms_epsilon", &f) && f == 1e-20f);
        EXPECT(gguf_kv_f32(&p, "deepseek41.expert_weights_scale", &f) && f == 1.5f);
        EXPECT(gguf_kv_u64(&p, "deepseek41.expert_weights_norm", &u) && u == 1);
        const GgufKv *cr = gguf_kv(&p, "deepseek41.attention.compress_ratios");
        EXPECT_EQ(gguf_arr_len(cr), 43);
        EXPECT(gguf_arr_i64(cr, 2, &i64) && i64 == 2);
        EXPECT(gguf_arr_i64(cr, 20, &i64) && i64 == 1);
        const GgufKv *lm = gguf_kv(&p, "deepseek41.ple.layer_multipliers");
        EXPECT_EQ(gguf_arr_len(lm), 8);
        EXPECT(gguf_arr_i64(lm, 0, &i64) && i64 == 76632096046245ll);
        const GgufKv *hv = gguf_kv(&p, "deepseek41.ple.head_vocab_sizes");
        int64_t vsum = 0;
        for (uint64_t i = 0; i < gguf_arr_len(hv); i++) {
            EXPECT(gguf_arr_i64(hv, i, &i64));
            vsum += i64;
        }
        EXPECT_EQ(vsum, 768022850); // the Engram table's rows
        const GgufKv *sw = gguf_kv(&p, "deepseek41.swiglu_clamp_exp");
        EXPECT(gguf_arr_len(sw) == 40 && gguf_arr_f32(sw, 39, &f) && f == 10.0f);
        int32_t *map = xmalloc(129280 * 4);
        bool ok = gguf_arr_copy(gguf_kv(&p, "deepseek41.engram.token_map"), GGUF_I32, map, 129280);
        int64_t msum = 0;
        for (size_t i = 0; ok && i < 129280; i++) msum += map[i];
        int32_t last = map[129279];
        free(map);
        EXPECT(ok);
        EXPECT_EQ(msum, 5395231328ll);
        EXPECT_EQ(last, 99091);
        Str *toks, *merges;
        size_t nt, nm;
        EXPECT_OK(gguf_arr_strs(&a, gguf_kv(&p, "tokenizer.ggml.tokens"), &toks, &nt));
        EXPECT_OK(gguf_arr_strs(&a, gguf_kv(&p, "tokenizer.ggml.merges"), &merges, &nm));
        EXPECT_EQ(nt, 129280);
        EXPECT_EQ(nm, 127741);
        EXPECT_STR(toks[129279], S("<|place_holder_mm_span_0442|>"));
        EXPECT_STR(merges[0], S("\xc4\xa0 t"));
        EXPECT(gguf_kv_str(&p, "tokenizer.chat_template", &s) && s.len == 18509);
        const char *arch;
        EXPECT_OK(gguf_pack_arch(&a, dir, &arch, &u));
        EXPECT(!strcmp(arch, "deepseek41") && u == 5120);
    }
    pack_close(&p);
    arena_reset(&a);
}

// ---- Q8_0 and Q5_K as MLX affine groups -------------------------------------------------------

static float h2f(const uint8_t *p) {
    _Float16 h;
    memcpy(&h, p, 2);
    return (float)h;
}
static float bf2f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
// x rounded to the scale type: 0 bf16, 1 f16, 2 f32
static float round_to(float x, int kind) {
    if (kind == 0) return bf2f(weights_to_bf16(x));
    if (kind == 1) return (float)(_Float16)x;
    return x;
}

typedef struct {
    uint64_t groups, bad[3], bad_tensors[3];
    double max_err[3], max_steps[3]; // largest |affine - ggml|, and over the group's step d * sc
    double sq_err[3], sq_val;        // sums of squares: the error's, the values'
} Exact;

static void k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) { // get_scale_min_k4
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

// One group: ggml's values y[32] (dequantize_row_*), its affine form (unsigned q, scale, bias in
// f32); counts whether each scale type gives y back.
static void group_check(const float *y, const uint8_t *q, float s, float b, float step, Exact *x, bool bad[3]) {
    x->groups++;
    for (int l = 0; l < 32; l++) x->sq_val += (double)y[l] * y[l];
    for (int kind = 0; kind < 3; kind++) {
        float sr = round_to(s, kind), br = round_to(b, kind);
        bool ok = true;
        for (int l = 0; l < 32; l++) {
            float v = (float)q[l] * sr + br; // -ffp-contract=off: a product, then a sum
            if (v != y[l]) {
                ok = false;
                double err = fabs((double)v - (double)y[l]);
                x->sq_err[kind] += err * err;
                if (err > x->max_err[kind]) x->max_err[kind] = err;
                if (step > 0 && err / step > x->max_steps[kind]) x->max_steps[kind] = err / step;
            }
        }
        if (!ok) {
            x->bad[kind]++;
            bad[kind] = true;
        }
    }
}

static void exact_q8_0(const uint8_t *blk, uint64_t nblk, Exact *x, bool bad[3]) {
    for (uint64_t k = 0; k < nblk; k++, blk += 34) {
        float d = h2f(blk), y[32];
        uint8_t q[32];
        for (int l = 0; l < 32; l++) {
            int8_t v = (int8_t)blk[2 + l];
            y[l] = d * (float)v;
            q[l] = (uint8_t)(v + 128);
        }
        group_check(y, q, d, -128.0f * d, fabsf(d), x, bad);
    }
}

static void exact_q5_k(const uint8_t *blk, uint64_t nblk, Exact *x, bool bad[3]) {
    for (uint64_t k = 0; k < nblk; k++, blk += 176) {
        float d = h2f(blk), dmin = h2f(blk + 2);
        const uint8_t *sc = blk + 4, *qh = blk + 16, *ql = blk + 48;
        for (int j = 0; j < 4; j++)
            for (int h = 0; h < 2; h++) {
                int is = 2 * j + h;
                uint8_t s, m;
                k4(is, sc, &s, &m);
                float d1 = d * s, m1 = dmin * m, y[32];
                uint8_t q[32];
                for (int l = 0; l < 32; l++) {
                    uint8_t v = (uint8_t)((h ? ql[32 * j + l] >> 4 : ql[32 * j + l] & 0xF) + (qh[l] & (1u << is) ? 16 : 0));
                    q[l] = v;
                    y[l] = d1 * (float)v - m1;
                }
                group_check(y, q, d1, -m1, fabsf(d1), x, bad);
            }
    }
}

TEST(gguf_dense_affine_exact) {
    const char *on = getenv("SAETTA_GGUF_EXACT");
    if (!on || !strcmp(on, "0")) SKIP("SAETTA_GGUF_EXACT=1 runs it (reads 5.7 GB)");
    Arena a = {0};
    const char *dir = dsv41_dir(&a);
    if (!dir) {
        arena_reset(&a);
        SKIP("no DeepSeek-V4.1-Flash GSQ-RCO Coder pack (SAETTA_DSV41_PACK)");
    }
    Pack p;
    EXPECT_OK(pack_open(&a, dir, &p));
    Exact ex[2] = {0}; // Q8_0, Q5_K
    uint64_t ntensors[2] = {0};
    Str k;
    void *v;
    for (size_t it = 0; strmap_next(&p.tensors, &it, &k, &v);) {
        const TensorInfo *t = v;
        if (t->dtype != DTYPE_Q8_0 && t->dtype != DTYPE_Q5_K) continue;
        int w = t->dtype == DTYPE_Q5_K;
        bool bad[3] = {false, false, false};
        uint64_t nblk = t->nbytes / dtype_block_bytes(t->dtype);
        if (w) exact_q5_k(pack_data(&p, t), nblk, &ex[1], bad);
        else exact_q8_0(pack_data(&p, t), nblk, &ex[0], bad);
        ntensors[w]++;
        for (int kind = 0; kind < 3; kind++) ex[w].bad_tensors[kind] += bad[kind];
    }
    static const char *const kinds[3] = {"bf16", "f16", "f32"};
    for (int w = 0; w < 2; w++)
        for (int kind = 0; kind < 3; kind++)
            dbg("  %s as affine groups of 32, %s scale and bias: %llu of %llu tensors, %llu of %llu groups not exact; "
                "largest error %.3g (%.3g of a step), RMS error %.3g of the RMS weight\n",
                w ? "Q5_K" : "Q8_0", kinds[kind], (unsigned long long)ex[w].bad_tensors[kind], (unsigned long long)ntensors[w],
                (unsigned long long)ex[w].bad[kind], (unsigned long long)ex[w].groups, ex[w].max_err[kind], ex[w].max_steps[kind],
                ex[w].sq_val > 0 ? sqrt(ex[w].sq_err[kind] / ex[w].sq_val) : 0.0);
    pack_close(&p);
    arena_reset(&a);
    EXPECT_EQ(ntensors[0], 80);
    EXPECT_EQ(ntensors[1], 244);
    // f16 holds Q8_0's d and -128 d exactly; f32 holds Q5_K's d * sc and dmin * m (ggml's own
    // f32 products) exactly
    EXPECT_EQ(ex[0].bad[1], 0);
    EXPECT_EQ(ex[1].bad[2], 0);
}
