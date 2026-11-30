// GGUF packs read in place (see gguf_pack.h). Formats from llama.cpp 9197945 (MIT, the ggml
// authors): ggml/include/gguf.h and ggml/src/gguf.cpp (header, key-value pairs, tensor infos,
// general.alignment, split.no / split.count / split.tensors.count), ggml/src/ggml-common.h
// (block sizes), ggml/include/ggml.h (enum ggml_type).
#include "gguf_pack.h"

#include <dirent.h>
#include <stdlib.h>
#include <sys/stat.h>

#include "metal/shim.h"

// ---- one shard's header -----------------------------------------------------------------------

typedef struct {
    const uint8_t *p, *end;
    bool bad;
} Rd;

static uint64_t rd_n(Rd *r, size_t n) {
    if (r->bad || (size_t)(r->end - r->p) < n) {
        r->bad = true;
        return 0;
    }
    uint64_t v = 0;
    memcpy(&v, r->p, n); // little-endian host
    r->p += n;
    return v;
}

static Str rd_str(Rd *r) {
    uint64_t n = rd_n(r, 8);
    if (r->bad || (uint64_t)(r->end - r->p) < n) {
        r->bad = true;
        return str_n("", 0);
    }
    Str s = str_n((const char *)r->p, (size_t)n);
    r->p += n;
    return s;
}

// Bytes of a scalar of type t; 0 for strings, arrays and unknown types.
static size_t scalar_size(uint32_t t) {
    static const uint8_t sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    return t < 13 ? sz[t] : 0;
}

// Reads one value of type t into kv (pointers into the map). Arrays of arrays are refused (no
// GGUF writer makes them; no recursion on crafted files).
static void rd_value(Rd *r, uint32_t t, GgufKv *kv) {
    kv->type = t;
    kv->etype = 0;
    if (t == GGUF_STRING) {
        Str s = rd_str(r);
        kv->val = (const uint8_t *)s.ptr;
        kv->n = s.len;
        return;
    }
    if (t == GGUF_ARRAY) {
        uint32_t et = (uint32_t)rd_n(r, 4);
        uint64_t n = rd_n(r, 8);
        kv->etype = et;
        kv->n = n;
        kv->val = r->p;
        if (et == GGUF_STRING) {
            for (uint64_t i = 0; i < n && !r->bad; i++) rd_str(r);
            return;
        }
        size_t es = scalar_size(et);
        uint64_t bytes;
        if (es == 0 || __builtin_mul_overflow(n, (uint64_t)es, &bytes) || (uint64_t)(r->end - r->p) < bytes) {
            r->bad = true;
            return;
        }
        r->p += bytes;
        return;
    }
    size_t es = scalar_size(t);
    if (es == 0 || (size_t)(r->end - r->p) < es) {
        r->bad = true;
        return;
    }
    kv->val = r->p;
    kv->n = 1;
    r->p += es;
}

// The integer value of a scalar of integer type t at p (bool counts as 0 / 1).
static bool int_at(uint32_t t, const uint8_t *p, int64_t *out, bool *neg_u64) {
    *neg_u64 = false;
    switch (t) {
    case GGUF_U8: case GGUF_BOOL: *out = p[0]; return true;
    case GGUF_I8: *out = (int8_t)p[0]; return true;
    case GGUF_U16: { uint16_t v; memcpy(&v, p, 2); *out = v; return true; }
    case GGUF_I16: { int16_t v; memcpy(&v, p, 2); *out = v; return true; }
    case GGUF_U32: { uint32_t v; memcpy(&v, p, 4); *out = v; return true; }
    case GGUF_I32: { int32_t v; memcpy(&v, p, 4); *out = v; return true; }
    case GGUF_U64: {
        uint64_t v;
        memcpy(&v, p, 8);
        *out = (int64_t)v;
        *neg_u64 = v > (uint64_t)INT64_MAX; // read back as u64 by the caller
        return true;
    }
    case GGUF_I64: { int64_t v; memcpy(&v, p, 8); *out = v; return true; }
    default: return false;
    }
}

static bool float_at(uint32_t t, const uint8_t *p, float *out) {
    if (t == GGUF_F32) {
        memcpy(out, p, 4);
        return true;
    }
    if (t == GGUF_F64) {
        double d;
        memcpy(&d, p, 8);
        *out = (float)d;
        return true;
    }
    return false;
}

// ggml_type -> DType (ggml.h: F32 0, F16 1, Q8_0 8, Q4_K 12, Q5_K 13, Q6_K 14, IQ2_XXS 16,
// IQ2_XS 17, IQ4_NL 20, I32 26, I64 27, IQ1_M 29, BF16 30).
static bool dtype_of_ggml(uint32_t t, DType *out) {
    switch (t) {
    case 0: *out = DTYPE_F32; return true;
    case 1: *out = DTYPE_F16; return true;
    case 8: *out = DTYPE_Q8_0; return true;
    case 12: *out = DTYPE_Q4_K; return true;
    case 13: *out = DTYPE_Q5_K; return true;
    case 14: *out = DTYPE_Q6_K; return true;
    case 16: *out = DTYPE_IQ2_XXS; return true;
    case 17: *out = DTYPE_IQ2_XS; return true;
    case 20: *out = DTYPE_IQ4_NL; return true;
    case 26: *out = DTYPE_I32; return true;
    case 27: *out = DTYPE_I64; return true;
    case 29: *out = DTYPE_IQ1_M; return true;
    case 30: *out = DTYPE_BF16; return true;
    default: return false;
    }
}

typedef struct {
    GgufKv *kv; // every pair, when asked for
    size_t nkv;
    int64_t split_no, split_count, split_tensors; // -1 when absent
    uint64_t ntensors;
    uint64_t data0;
    const uint8_t *tinfo; // the first tensor info
} Shard;

// Parses the header of a mapped GGUF file: the pairs (kept in the arena when keep), the split
// keys, the alignment and where the data section starts.
static Err parse_header(Arena *a, const uint8_t *map, size_t len, bool keep, Shard *sh) {
    *sh = (Shard){.split_no = -1, .split_count = -1, .split_tensors = -1};
    if (len < 24 || memcmp(map, "GGUF", 4) != 0) return "GgufBadFile";
    Rd r = {map + 4, map + len, false};
    uint32_t ver = (uint32_t)rd_n(&r, 4);
    if (ver < 2) return "GgufBadFile";
    uint64_t nt = rd_n(&r, 8), nkv = rd_n(&r, 8);
    if (nt > 1000000 || nkv > 1000000) return "GgufBadFile";
    uint64_t align = 32;
    GgufKv *kvs = keep ? ARENA_ARRAY(a, GgufKv, nkv ? nkv : 1) : NULL;
    for (uint64_t i = 0; i < nkv && !r.bad; i++) {
        GgufKv kv = {0};
        kv.key = rd_str(&r);
        uint32_t t = (uint32_t)rd_n(&r, 4);
        rd_value(&r, t, &kv);
        if (r.bad) break;
        int64_t iv;
        bool big;
        bool isint = kv.type != GGUF_ARRAY && kv.type != GGUF_STRING && int_at(kv.type, kv.val, &iv, &big) && !big;
        if (isint && str_eqz(kv.key, "general.alignment")) align = (uint64_t)iv;
        else if (isint && str_eqz(kv.key, "split.no")) sh->split_no = iv;
        else if (isint && str_eqz(kv.key, "split.count")) sh->split_count = iv;
        else if (isint && str_eqz(kv.key, "split.tensors.count")) sh->split_tensors = iv;
        if (keep) kvs[i] = kv;
    }
    if (r.bad || align == 0 || align > 4096 || (align & (align - 1)) != 0) return "GgufBadFile";
    sh->kv = kvs;
    sh->nkv = keep ? (size_t)nkv : 0;
    sh->ntensors = nt;
    sh->tinfo = r.p;
    // skip the tensor infos to find the data section
    for (uint64_t i = 0; i < nt && !r.bad; i++) {
        rd_str(&r);
        uint32_t nd = (uint32_t)rd_n(&r, 4);
        if (nd == 0 || nd > 4) r.bad = true;
        for (uint32_t d = 0; d < nd && !r.bad; d++) rd_n(&r, 8);
        rd_n(&r, 4);
        rd_n(&r, 8);
    }
    if (r.bad) return "GgufBadFile";
    sh->data0 = ALIGN_UP((uint64_t)(r.p - map), align);
    if (sh->data0 > len && nt > 0) return "GgufBadFile";
    return OK;
}

// ---- finding the shards -----------------------------------------------------------------------

// name is <prefix>-NNNNN-of-MMMMM.gguf: its prefix length, i and N.
static bool split_name(const char *name, size_t *plen, unsigned *i, unsigned *n) {
    size_t len = strlen(name);
    // "-00001-of-00006.gguf" is 20 characters
    if (len <= 20 || strcmp(name + len - 5, ".gguf") != 0) return false;
    const char *s = name + len - 20;
    if (s[0] != '-' || memcmp(s + 6, "-of-", 4) != 0) return false;
    unsigned a = 0, b = 0;
    for (int k = 1; k <= 5; k++) {
        if (s[k] < '0' || s[k] > '9' || s[k + 9] < '0' || s[k + 9] > '9') return false;
        a = a * 10 + (unsigned)(s[k] - '0');
        b = b * 10 + (unsigned)(s[k + 9] - '0');
    }
    if (a == 0 || b == 0 || a > b) return false;
    *plen = len - 20;
    *i = a;
    *n = b;
    return true;
}

static bool is_dir(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

static bool ends_gguf(const char *name) {
    size_t n = strlen(name);
    return n > 5 && strcmp(name + n - 5, ".gguf") == 0 && name[0] != '.';
}

// The split shards of folder `sub` (relative to dir, "" for dir itself): their common prefix
// and count (0 when none; "GgufAmbiguous" when two sets differ), and its single .gguf file
// that is not a shard (*single, NULL when none or several).
static Err scan_folder(Arena *a, const char *dir, const char *sub, const char **prefix, unsigned *count,
                       const char **single, const char **engram) {
    *prefix = NULL, *count = 0, *single = NULL, *engram = NULL;
    const char *path = *sub ? path_join(a, dir, sub) : dir;
    DIR *d = opendir(path);
    if (!d) return OK;
    size_t nplain = 0, nengram = 0;
    Err e = OK;
    for (struct dirent *de; (de = readdir(d)) != NULL;) {
        if (!ends_gguf(de->d_name)) continue;
        size_t plen;
        unsigned i, n;
        if (split_name(de->d_name, &plen, &i, &n)) {
            if (!*prefix) {
                *prefix = arena_strndup(a, de->d_name, plen);
                *count = n;
            } else if (strlen(*prefix) != plen || memcmp(*prefix, de->d_name, plen) != 0 || *count != n) {
                e = "GgufAmbiguous";
            }
            continue;
        }
        nplain++;
        *single = nplain == 1 ? arena_strdup(a, de->d_name) : NULL;
        if (strstr(de->d_name, "Engram")) {
            nengram++;
            *engram = nengram == 1 ? arena_strdup(a, de->d_name) : NULL;
        }
    }
    closedir(d);
    return e;
}

typedef struct {
    const char **names; // relative to dir
    size_t n;
} ShardList;

static Err find_shards(Arena *a, const char *dir, ShardList *out) {
    const char *prefix, *single, *engram;
    unsigned count;
    TRY(scan_folder(a, dir, "", &prefix, &count, &single, &engram));
    const char *sub = "";
    const char *eng_here = engram; // an Engram file in dir: the parent of a shard subfolder
    if (!prefix) {
        // the one subfolder with split shards
        DIR *d = opendir(dir);
        if (!d) return "MapFailed";
        const char *found = NULL;
        Err e = OK;
        for (struct dirent *de; (de = readdir(d)) != NULL;) {
            if (de->d_name[0] == '.') continue;
            const char *p = path_join(a, dir, de->d_name);
            if (!is_dir(p)) continue;
            const char *pf, *sg, *en;
            unsigned c;
            Err se = scan_folder(a, dir, de->d_name, &pf, &c, &sg, &en);
            if (se) e = se;
            if (!pf) continue;
            if (found) e = "GgufAmbiguous";
            found = arena_strdup(a, de->d_name);
            prefix = pf, count = c;
        }
        closedir(d);
        if (e) return e;
        if (!found) {
            if (!single) return "MapFailed";
            // one plain .gguf file
            out->names = ARENA_ARRAY(a, const char *, 1);
            out->names[0] = single;
            out->n = 1;
            return OK;
        }
        sub = found;
    }
    out->names = ARENA_ARRAY(a, const char *, count);
    out->n = count;
    for (unsigned i = 1; i <= count; i++) {
        const char *name = arena_printf(a, "%s-%05u-of-%05u.gguf", prefix, i, count);
        const char *rel = *sub ? path_join(a, sub, name) : name;
        if (file_exists(path_join(a, dir, rel))) {
            out->names[i - 1] = rel;
            continue;
        }
        if (i != count) return "GgufMissingShard";
        // the last shard as the one *Engram*.gguf beside the shards or in their parent
        const char *pf, *sg, *en = NULL;
        unsigned c;
        if (*sub) {
            TRY(scan_folder(a, dir, sub, &pf, &c, &sg, &en));
            if (en) rel = path_join(a, sub, en);
            else if (eng_here) rel = eng_here;
        } else {
            if (engram) rel = engram;
            else {
                TRY(scan_folder(a, dir, "..", &pf, &c, &sg, &en));
                if (en) rel = path_join(a, "..", en);
            }
        }
        if (!file_exists(path_join(a, dir, rel))) return "GgufMissingShard";
        out->names[i - 1] = rel;
    }
    return OK;
}

// ---- the pack ---------------------------------------------------------------------------------

// Tensors the CPU reads a row at a time: a shard of only these is a host file.
static bool host_table(Str name) { return str_eqz(name, "per_layer_token_embd.weight"); }

static void unmap_all(MappedFile *f, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (f[i].bytes) sx_unmap_file(f[i].bytes, f[i].len);
}

// Adds the tensors of shard `file` (header sh) to p->tensors.
static Err add_tensors(Arena *a, Pack *p, size_t file, const Shard *sh, bool *all_host) {
    const MappedFile *f = &p->files[file];
    Rd r = {sh->tinfo, f->bytes + f->len, false};
    *all_host = sh->ntensors > 0;
    for (uint64_t k = 0; k < sh->ntensors; k++) {
        Str name = rd_str(&r);
        uint32_t nd = (uint32_t)rd_n(&r, 4);
        uint64_t ne[4] = {1, 1, 1, 1};
        for (uint32_t d = 0; d < nd; d++) ne[d] = rd_n(&r, 8);
        uint32_t gt = (uint32_t)rd_n(&r, 4);
        uint64_t off = rd_n(&r, 8);
        if (r.bad) return "GgufBadFile";
        DType dt;
        if (!dtype_of_ggml(gt, &dt)) {
            dbg("gguf: %.*s has ggml type %u, which saetta does not read\n", (int)name.len, name.ptr, gt);
            return "GgufUnsupportedType";
        }
        TensorInfo t = {.dtype = dt, .rank = (uint8_t)nd, .shape = {1, 1, 1, 1, 1}, .file = (uint16_t)file};
        uint64_t rows = 1, nbytes, abs, stop;
        for (uint32_t d = 0; d < nd; d++) {
            if (ne[d] == 0) return "GgufBadFile";
            t.shape[nd - 1 - d] = ne[d];
            if (d > 0 && __builtin_mul_overflow(rows, ne[d], &rows)) return "GgufBadFile";
        }
        size_t be = dtype_block_elems(dt), bb = dtype_block_bytes(dt);
        if (ne[0] % be != 0) return "GgufBadFile";
        if (__builtin_mul_overflow(rows, ne[0] / be * bb, &nbytes)) return "GgufBadFile";
        if (__builtin_add_overflow(sh->data0, off, &abs) || __builtin_add_overflow(abs, nbytes, &stop) || stop > f->len)
            return "GgufBadFile";
        t.offset = abs;
        t.nbytes = nbytes;
        if (strmap_has(&p->tensors, name)) return "GgufBadFile";
        char *nm = arena_strndup(a, name.ptr, name.len);
        strmap_put(&p->tensors, str_n(nm, name.len), arena_dup(a, &t, sizeof t));
        if (!host_table(name)) *all_host = false;
    }
    return OK;
}

Err gguf_pack_open(Arena *a, const char *dir, Pack *out) {
    ShardList sl;
    TRY(find_shards(a, dir, &sl));
    Pack pack = {.dir = dir, .nfiles = sl.n};
    pack.files = ARENA_ARRAY(a, MappedFile, sl.n);
    GgufMeta *meta = ARENA_NEW(a, GgufMeta);
    meta->data0 = ARENA_ARRAY(a, uint64_t, sl.n);
    Err e = OK;
    int64_t declared = -1; // split.tensors.count
    for (size_t i = 0; i < sl.n && !e; i++) {
        size_t len;
        const uint8_t *bytes = sx_map_file(path_join(a, dir, sl.names[i]), &len);
        if (!bytes) {
            e = "MapFailed";
            break;
        }
        pack.files[i] = (MappedFile){.name = sl.names[i], .bytes = bytes, .len = len};
        Shard sh;
        e = parse_header(a, bytes, len, i == 0, &sh);
        if (e) break;
        // split keys: every shard of a split pack names its place; a single file has none
        if (sl.n > 1 && (sh.split_count != (int64_t)sl.n || sh.split_no != (int64_t)i)) {
            dbg("gguf: %s is not shard %zu of %zu\n", sl.names[i], i + 1, sl.n);
            e = "GgufBadFile";
            break;
        }
        if (i == 0) {
            meta->kv = sh.kv;
            meta->nkv = sh.nkv;
            for (size_t k = 0; k < sh.nkv; k++) strmap_put(&meta->index, sh.kv[k].key, &sh.kv[k]);
            declared = sh.split_tensors;
        }
        meta->data0[i] = sh.data0;
        bool host;
        e = add_tensors(a, &pack, i, &sh, &host);
        pack.files[i].host = host;
    }
    if (!e && declared >= 0 && declared != (int64_t)pack.tensors.len) {
        dbg("gguf: %zu tensors in the shards, the pack declares %lld\n", pack.tensors.len, (long long)declared);
        e = "GgufBadFile";
    }
    if (e) {
        unmap_all(pack.files, sl.n);
        strmap_free(&pack.tensors);
        strmap_free(&meta->index);
        return e;
    }
    pack.gguf = meta;
    *out = pack;
    return OK;
}

Err gguf_pack_arch(Arena *a, const char *dir, const char **arch, uint64_t *hidden) {
    ShardList sl;
    TRY(find_shards(a, dir, &sl));
    size_t len;
    const uint8_t *bytes = sx_map_file(path_join(a, dir, sl.names[0]), &len);
    if (!bytes) return "MapFailed";
    Shard sh;
    Err e = parse_header(a, bytes, len, true, &sh);
    *arch = NULL;
    *hidden = 0;
    for (size_t k = 0; !e && k < sh.nkv; k++)
        if (str_eqz(sh.kv[k].key, "general.architecture") && sh.kv[k].type == GGUF_STRING)
            *arch = arena_strndup(a, (const char *)sh.kv[k].val, sh.kv[k].n);
    if (!e && *arch) {
        const char *key = arena_printf(a, "%s.embedding_length", *arch);
        for (size_t k = 0; k < sh.nkv; k++) {
            int64_t v;
            bool big;
            if (str_eqz(sh.kv[k].key, key) && sh.kv[k].type != GGUF_ARRAY && sh.kv[k].type != GGUF_STRING &&
                int_at(sh.kv[k].type, sh.kv[k].val, &v, &big) && v >= 0 && !big)
                *hidden = (uint64_t)v;
        }
    }
    sx_unmap_file(bytes, len);
    if (!e && !*arch) e = "GgufNoArchitecture";
    return e;
}

Err gguf_pack_meta(Arena *a, const char *dir, Pack *out) {
    ShardList sl;
    TRY(find_shards(a, dir, &sl));
    size_t len;
    const uint8_t *bytes = sx_map_file(path_join(a, dir, sl.names[0]), &len);
    if (!bytes) return "MapFailed";
    Shard sh;
    Err e = parse_header(a, bytes, len, true, &sh);
    if (e) {
        sx_unmap_file(bytes, len);
        return e;
    }
    GgufMeta *meta = ARENA_NEW(a, GgufMeta);
    meta->kv = sh.kv;
    meta->nkv = sh.nkv;
    for (size_t k = 0; k < sh.nkv; k++) strmap_put(&meta->index, sh.kv[k].key, &sh.kv[k]);
    meta->data0 = ARENA_ARRAY(a, uint64_t, 1);
    meta->data0[0] = sh.data0;
    *out = (Pack){.dir = dir, .nfiles = 1, .gguf = meta};
    out->files = ARENA_ARRAY(a, MappedFile, 1);
    out->files[0] = (MappedFile){.name = sl.names[0], .bytes = bytes, .len = len};
    return OK;
}

// ---- metadata ---------------------------------------------------------------------------------

const GgufKv *gguf_kv(const Pack *p, const char *key) {
    if (!p->gguf) return NULL;
    void **v = strmap_get(&p->gguf->index, str(key));
    return v ? *v : NULL;
}

bool gguf_kv_i64(const Pack *p, const char *key, int64_t *out) {
    const GgufKv *kv = gguf_kv(p, key);
    bool big;
    if (!kv || kv->type == GGUF_ARRAY || kv->type == GGUF_STRING) return false;
    return int_at(kv->type, kv->val, out, &big) && !big;
}

bool gguf_kv_u64(const Pack *p, const char *key, uint64_t *out) {
    const GgufKv *kv = gguf_kv(p, key);
    int64_t v;
    bool big;
    if (!kv || kv->type == GGUF_ARRAY || kv->type == GGUF_STRING || !int_at(kv->type, kv->val, &v, &big)) return false;
    if (!big && v < 0) return false;
    *out = (uint64_t)v;
    return true;
}

bool gguf_kv_f32(const Pack *p, const char *key, float *out) {
    const GgufKv *kv = gguf_kv(p, key);
    return kv && kv->type != GGUF_ARRAY && float_at(kv->type, kv->val, out);
}

bool gguf_kv_str(const Pack *p, const char *key, Str *out) {
    const GgufKv *kv = gguf_kv(p, key);
    if (!kv || kv->type != GGUF_STRING) return false;
    *out = str_n((const char *)kv->val, (size_t)kv->n);
    return true;
}

uint64_t gguf_arr_len(const GgufKv *kv) { return kv && kv->type == GGUF_ARRAY ? kv->n : 0; }

bool gguf_arr_i64(const GgufKv *kv, uint64_t i, int64_t *out) {
    if (!kv || kv->type != GGUF_ARRAY || i >= kv->n || kv->etype == GGUF_STRING) return false;
    size_t es = scalar_size(kv->etype);
    bool big;
    // a u64 above INT64_MAX reads as its bit pattern (the caller asked for an integer)
    return es && int_at(kv->etype, kv->val + i * es, out, &big);
}

bool gguf_arr_f32(const GgufKv *kv, uint64_t i, float *out) {
    if (!kv || kv->type != GGUF_ARRAY || i >= kv->n) return false;
    size_t es = scalar_size(kv->etype);
    return es && float_at(kv->etype, kv->val + i * es, out);
}

bool gguf_arr_copy(const GgufKv *kv, uint32_t etype, void *dst, uint64_t n) {
    if (!kv || kv->type != GGUF_ARRAY || kv->etype != etype || kv->n != n || etype == GGUF_STRING) return false;
    memcpy(dst, kv->val, (size_t)(n * scalar_size(etype)));
    return true;
}

Err gguf_arr_strs(Arena *a, const GgufKv *kv, Str **out, size_t *n) {
    if (!kv || kv->type != GGUF_ARRAY || kv->etype != GGUF_STRING) return "GgufBadType";
    Str *s = ARENA_ARRAY(a, Str, kv->n ? kv->n : 1);
    // the pair was walked whole when the header was read: every length is in bounds
    const uint8_t *p = kv->val;
    for (uint64_t i = 0; i < kv->n; i++) {
        uint64_t len;
        memcpy(&len, p, 8);
        s[i] = str_n((const char *)p + 8, (size_t)len);
        p += 8 + len;
    }
    *out = s;
    *n = (size_t)kv->n;
    return OK;
}
