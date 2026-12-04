// The model pack (see weights.h).
#include "weights.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <unistd.h>

#include "config_flash.h" // the compiled-in fallback table: the Flash-Next pack's
#include "gguf_pack.h"
#include "json.h"
#include "metal/shim.h"

static Err map_whole(const char *path, const uint8_t **ptr, size_t *len) {
    const void *p = sx_map_file(path, len);
    if (!p) return "MapFailed";
    *ptr = p;
    return OK;
}

static bool num_get(const JValue *o, const char *k, uint32_t *out) {
    const JValue *v = json_get(o, k);
    if (!v || v->kind != J_INTEGER) return false;
    *out = (uint32_t)v->i;
    return true;
}

static Err load_quant(Pack *p, Arena *a) {
    const char *path = path_join(a, p->dir, "config.json");
    const uint8_t *bytes;
    size_t len;
    if (map_whole(path, &bytes, &len)) return OK;
    JValue *root;
    Err e = json_parse(a, str_n((const char *)bytes, len), true, &root);
    if (e) {
        sx_unmap_file(bytes, len);
        return e;
    }
    const JValue *q = json_get(root, "quantization");
    if (q && q->kind == J_OBJECT) {
        uint32_t b, g;
        if (num_get(q, "bits", &b) && num_get(q, "group_size", &g)) {
            p->has_quant_default = true;
            p->quant_default = (Quant){b, g};
        }
        for (size_t i = 0; i < q->obj.len; i++) {
            const JMember *m = &q->obj.items[i];
            if (m->val->kind != J_OBJECT) continue;
            if (num_get(m->val, "bits", &b) && num_get(m->val, "group_size", &g)) {
                Quant *qq = ARENA_NEW(a, Quant);
                *qq = (Quant){b, g};
                char *k = arena_strndup(a, m->key.ptr, m->key.len);
                strmap_put(&p->quant, str_n(k, m->key.len), qq);
            }
        }
    }
    sx_unmap_file(bytes, len);
    return OK;
}

static Err pack_open_shards(Arena *a, const char *dir, VecStr *shards, Pack *out);

// A pack without an MTP head and a file mtp.safetensors beside its shards, written by saetta
// download (download.c fetch_mtp: the mtp.* tensors of another conversion of the same model, such
// as Qwen4-35B-A3B's from its -oQ4e-mtp pack, with "format": "mlx" and the quantization of its
// modules, a JSON object as config.json's, in the header metadata): the file joins the pack as one
// more shard, each module quantized as its own entry says, else as the object's bits and
// group_size. Any other file of that name (Inkling 2 Mini's DSpark drafter, which inkling.c reads
// itself) is left alone, and a sidecar that does not parse, or holds a tensor not under mtp., is
// skipped with a warning: the model loads without it. Never fails.
static void sidecar_skip(const char *path, const uint8_t *bytes, size_t len, const char *why) {
    dbg("pack: %s ignored (%s); run saetta download again to replace it\n", path, why);
    sx_unmap_file(bytes, len);
}

static Err add_mtp_sidecar(Arena *a, Pack *p) {
    if (pack_get(p, S("mtp.fc_embedding.weight")) != NULL || p->nfiles >= UINT16_MAX) return OK;
    const char *path = path_join(a, p->dir, "mtp.safetensors");
    if (!file_exists(path)) return OK;
    const uint8_t *bytes;
    size_t len;
    if (map_whole(path, &bytes, &len)) return OK;
    uint64_t hlen = 0;
    if (len >= 8) memcpy(&hlen, bytes, 8);
    JValue *root = NULL, *q = NULL;
    if (len < 8 || hlen > len - 8 || json_parse(a, str_n((const char *)bytes + 8, hlen), true, &root) || !json_is(root, J_OBJECT)) {
        sidecar_skip(path, bytes, len, "not a safetensors file");
        return OK;
    }
    const JValue *meta = json_get(root, "__metadata__");
    const char *fmt = json_is(meta, J_OBJECT) ? json_str(json_get(meta, "format")) : NULL;
    const char *qs = json_is(meta, J_OBJECT) ? json_str(json_get(meta, "quantization")) : NULL;
    if (!fmt || strcmp(fmt, "mlx") != 0 || !qs) {
        sx_unmap_file(bytes, len); // not a sidecar (no quantization metadata): someone else's file
        return OK;
    }
    if (json_parse(a, str(qs), true, &q) || !json_is(q, J_OBJECT)) {
        sidecar_skip(path, bytes, len, "bad quantization metadata");
        return OK;
    }
    StrMap ts = {0};
    if (safetensors_parse(a, bytes, len, (uint16_t)p->nfiles, &ts)) {
        strmap_free(&ts);
        sidecar_skip(path, bytes, len, "bad header");
        return OK;
    }
    Str k;
    void *v;
    for (size_t it = 0; strmap_next(&ts, &it, &k, &v);)
        if (!str_starts(k, S("mtp."))) {
            strmap_free(&ts);
            sidecar_skip(path, bytes, len, "a tensor outside mtp.");
            return OK;
        }
    uint32_t db = 0, dg = 0;
    const bool hasd = num_get(q, "bits", &db) && num_get(q, "group_size", &dg);
    StrMap qm = {0};
    for (size_t it = 0; strmap_next(&ts, &it, &k, &v);) {
        if (!str_ends(k, S(".scales"))) continue;
        const Str mod = str_n(k.ptr, k.len - 7);
        const char *mz = arena_strndup(a, mod.ptr, mod.len);
        const JValue *ent = json_get(q, mz);
        uint32_t b = db, g = dg;
        bool ok = hasd;
        if (json_is(ent, J_OBJECT)) ok = num_get(ent, "bits", &b) && num_get(ent, "group_size", &g);
        if (!ok) {
            strmap_free(&ts);
            strmap_free(&qm);
            sidecar_skip(path, bytes, len, "a module without quantization");
            return OK;
        }
        Quant *qq = ARENA_NEW(a, Quant);
        *qq = (Quant){b, g};
        strmap_put(&qm, str_n(mz, mod.len), qq);
    }
    MappedFile *f = ARENA_ARRAY(a, MappedFile, p->nfiles + 1);
    if (p->nfiles) memcpy(f, p->files, p->nfiles * sizeof *f);
    f[p->nfiles] = (MappedFile){.name = "mtp.safetensors", .bytes = bytes, .len = len};
    p->files = f;
    p->nfiles++;
    for (size_t it = 0; strmap_next(&ts, &it, &k, &v);) strmap_put(&p->tensors, k, v);
    for (size_t it = 0; strmap_next(&qm, &it, &k, &v);) strmap_put(&p->quant, k, v);
    strmap_free(&ts);
    strmap_free(&qm);
    const char *src = json_str(json_get(meta, "source"));
    dbg("pack: MTP head from %s (%s)\n", path, src ? src : "source not named");
    return OK;
}

Err pack_open(Arena *a, const char *dir, Pack *out) {
    const char *index_path = path_join(a, dir, "model.safetensors.index.json");
    if (!file_exists(index_path)) {
        if (!file_exists(path_join(a, dir, "model.safetensors"))) return gguf_pack_open(a, dir, out);
        // one model.safetensors without an index (Ternary Bonsai's pack): a pack of that one shard
        VecStr one = {0};
        vec_push(&one, S("model.safetensors"));
        return pack_open_shards(a, dir, &one, out);
    }
    const uint8_t *index;
    size_t index_len;
    TRY(map_whole(index_path, &index, &index_len));
    JValue *root;
    Err e = json_parse(a, str_n((const char *)index, index_len), true, &root);
    if (e) {
        sx_unmap_file(index, index_len);
        return e;
    }
    const JValue *wmap = json_get(root, "weight_map");
    if (!wmap || wmap->kind != J_OBJECT) {
        sx_unmap_file(index, index_len);
        return "BadIndex";
    }
    // shard names in order of first appearance
    StrMap seen = {0};
    VecStr names = {0};
    for (size_t i = 0; i < wmap->obj.len; i++) {
        const JValue *v = wmap->obj.items[i].val;
        if (v->kind != J_STRING) {
            strmap_free(&seen);
            vec_free(&names);
            sx_unmap_file(index, index_len);
            return "BadIndex";
        }
        if (strmap_has(&seen, v->s)) continue;
        Str s = str_n(arena_strndup(a, v->s.ptr, v->s.len), v->s.len);
        strmap_put(&seen, s, NULL);
        vec_push(&names, s);
    }
    strmap_free(&seen);
    sx_unmap_file(index, index_len);
    return pack_open_shards(a, dir, &names, out);
}

// The pack of the safetensors shards names (in dir, file index = position; freed here).
static Err pack_open_shards(Arena *a, const char *dir, VecStr *shards, Pack *out) {
    VecStr names = *shards;
    Err e = OK;
    Pack pack = {.dir = dir, .nfiles = names.len};
    pack.files = ARENA_ARRAY(a, MappedFile, names.len ? names.len : 1);
    for (size_t i = 0; i < names.len; i++) {
        const char *path = path_join(a, dir, names.ptr[i].ptr);
        const uint8_t *bytes;
        size_t len;
        e = map_whole(path, &bytes, &len);
        if (!e) {
            pack.files[i] = (MappedFile){.name = names.ptr[i].ptr, .bytes = bytes, .len = len};
            e = safetensors_parse(a, bytes, len, (uint16_t)i, &pack.tensors);
        }
        if (e) {
            vec_free(&names);
            return e;
        }
    }
    vec_free(&names);
    TRY(load_quant(&pack, a));
    TRY(add_mtp_sidecar(a, &pack));
    *out = pack;
    return OK;
}

void pack_close(Pack *p) {
    // a pre-read still running writes p->preread when it ends
    while (__atomic_load_n(&p->preread, __ATOMIC_ACQUIRE) == 1) usleep(10000);
    for (size_t i = 0; i < p->nfiles; i++) sx_unmap_file(p->files[i].bytes, p->files[i].len);
}

// ---- background pre-read (pack_preread_start) ----

#define PREREAD_PIECE ((size_t)8 << 20)
#define PREREAD_THREADS 4

typedef struct {
    int fd;
    uint64_t off, len;
} PrPiece;

typedef struct {
    Pack *p;
    int *fds;
    size_t nfds;
    PrPiece *pieces;
    size_t npieces;
    atomic_size_t next;
    atomic_uint_fast64_t bytes;
} PrJob;

static void *preread_worker(void *arg) {
    PrJob *j = arg;
    uint8_t *buf = malloc(PREREAD_PIECE);
    if (!buf) return NULL;
    for (;;) {
        size_t i = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed);
        if (i >= j->npieces) break;
        const PrPiece *pc = &j->pieces[i];
        uint64_t done = 0;
        while (done < pc->len) {
            ssize_t r = pread(pc->fd, buf, (size_t)(pc->len - done), (off_t)(pc->off + done));
            if (r <= 0) {
                if (r < 0 && errno == EINTR) continue;
                break;
            }
            done += (uint64_t)r;
        }
        atomic_fetch_add_explicit(&j->bytes, done, memory_order_relaxed);
    }
    free(buf);
    return NULL;
}

static void *preread_main(void *arg) {
    PrJob *j = arg;
    uint64_t t0 = now_ns();
    pthread_t th[PREREAD_THREADS];
    size_t started = 0;
    for (size_t i = 0; i < PREREAD_THREADS; i++)
        if (pthread_create(&th[started], NULL, preread_worker, j) == 0) started++;
    if (started == 0) preread_worker(j);
    for (size_t i = 0; i < started; i++) pthread_join(th[i], NULL);
    double secs = (double)(now_ns() - t0) * 1e-9;
    uint64_t bytes = atomic_load(&j->bytes);
    dbg("pack: %.1f GB of row-read tables pre-read in %.1f s\n", (double)bytes / 1e9, secs);
    for (size_t i = 0; i < j->nfds; i++)
        if (j->fds[i] >= 0) close(j->fds[i]);
    __atomic_store_n(&j->p->preread, 2, __ATOMIC_RELEASE);
    free(j->fds);
    free(j->pieces);
    free(j);
    return NULL;
}

bool pack_preread_start(Pack *p, const char *substr) {
    if (__atomic_load_n(&p->preread, __ATOMIC_ACQUIRE) != 0) return false;
    size_t slen = strlen(substr), npieces = 0, cap = 0;
    PrPiece *pieces = NULL;
    int *fds = malloc((p->nfiles ? p->nfiles : 1) * sizeof *fds);
    if (!fds) return false;
    for (size_t i = 0; i < p->nfiles; i++) fds[i] = -1;
    Str key;
    void *val;
    for (size_t it = 0; strmap_next(&p->tensors, &it, &key, &val);) {
        if (str_find(key, str_n(substr, slen), 0) < 0) continue;
        const TensorInfo *t = val;
        if (fds[t->file] < 0) {
            char path[4096];
            snprintf(path, sizeof path, "%s/%s", p->dir, p->files[t->file].name);
            fds[t->file] = open(path, O_RDONLY);
            if (fds[t->file] < 0) continue;
        }
        for (uint64_t o = 0; o < t->nbytes; o += PREREAD_PIECE) {
            if (npieces == cap) {
                cap = cap ? cap * 2 : 256;
                PrPiece *np = realloc(pieces, cap * sizeof *np);
                if (!np) {
                    free(pieces);
                    for (size_t k = 0; k < p->nfiles; k++)
                        if (fds[k] >= 0) close(fds[k]);
                    free(fds);
                    return false;
                }
                pieces = np;
            }
            uint64_t len = t->nbytes - o < PREREAD_PIECE ? t->nbytes - o : PREREAD_PIECE;
            pieces[npieces++] = (PrPiece){fds[t->file], t->offset + o, len};
        }
    }
    PrJob *j = npieces ? calloc(1, sizeof *j) : NULL;
    if (!j) {
        free(pieces);
        for (size_t k = 0; k < p->nfiles; k++)
            if (fds[k] >= 0) close(fds[k]);
        free(fds);
        return false;
    }
    j->p = p, j->fds = fds, j->nfds = p->nfiles, j->pieces = pieces, j->npieces = npieces;
    __atomic_store_n(&p->preread, 1, __ATOMIC_RELEASE);
    pthread_t th;
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
    bool ok = pthread_create(&th, &at, preread_main, j) == 0;
    pthread_attr_destroy(&at);
    if (!ok) {
        __atomic_store_n(&p->preread, 0, __ATOMIC_RELEASE);
        for (size_t k = 0; k < p->nfiles; k++)
            if (fds[k] >= 0) close(fds[k]);
        free(fds);
        free(pieces);
        free(j);
    }
    return ok;
}

Quant pack_quant_of(const Pack *p, Str module) {
    void **q = strmap_get(&p->quant, module);
    if (q) return *(const Quant *)*q;
    if (p->has_quant_default) return p->quant_default;
    return weights_quant_for(module);
}

const TensorInfo *pack_get(const Pack *p, Str name) {
    void **v = strmap_get(&p->tensors, name);
    return v ? *v : NULL;
}

static const TensorInfo *get_suffixed(const Pack *p, char *buf, size_t cap, Str module, const char *suffix, Err *err) {
    int n = snprintf(buf, cap, "%.*s.%s", (int)module.len, module.ptr, suffix);
    if (n < 0 || (size_t)n >= cap) {
        *err = "NoSpaceLeft";
        return NULL;
    }
    const TensorInfo *t = pack_get(p, str_n(buf, (size_t)n));
    if (!t) *err = "MissingTensor";
    return t;
}

Err pack_linear(const Pack *p, Str module, Linear *out) {
    Quant q = pack_quant_of(p, module);
    char buf[1024];
    Err e = OK;
    const TensorInfo *w = get_suffixed(p, buf, sizeof buf, module, "weight", &e);
    if (!w) return e;
    const TensorInfo *s = get_suffixed(p, buf, sizeof buf, module, "scales", &e);
    if (!s) return e;
    const TensorInfo *b = get_suffixed(p, buf, sizeof buf, module, "biases", &e);
    if (!b) return e;
    if (w->dtype != DTYPE_U32 || w->rank < 2) return "BadQuantShape";
    uint64_t o = w->shape[w->rank - 2];
    uint64_t in = w->shape[w->rank - 1] * 32 / q.bits;
    if (s->rank < 2) return "BadQuantShape";
    if (s->shape[s->rank - 1] * q.group_size != in || s->shape[s->rank - 2] != o) return "BadQuantShape";
    if (b->nbytes != s->nbytes) return "BadQuantShape";
    *out = (Linear){.weight = *w, .scales = *s, .biases = *b, .bits = q.bits, .group_size = q.group_size,
                    .out_features = o, .in_features = in};
    return OK;
}

Quant weights_quant_for(Str module) {
    for (size_t i = 0; i < CONFIG_N_QUANT_OVERRIDES; i++) {
        const QuantOverride *o = &config_quant_overrides[i];
        if (str_ends(module, str(o->suffix))) return (Quant){o->bits, o->group_size};
    }
    return (Quant){CONFIG_QUANT_BITS, CONFIG_QUANT_GROUP_SIZE};
}

static inline float bf16_bits(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t rd16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static inline void wr16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static inline void wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); } // little-endian host

static TensorInfo tensor2(DType dt, uint64_t a, uint64_t b, uint64_t off, uint64_t nbytes, uint16_t file) {
    return (TensorInfo){.dtype = dt, .rank = 2, .shape = {a, b, 0, 0, 0}, .offset = off, .nbytes = nbytes, .file = file};
}

Quantized weights_quantize(const uint8_t *src, uint64_t out, uint64_t in, uint32_t bits, uint32_t group,
                           uint8_t *dst, uint64_t at, uint16_t file) {
    uint64_t groups = in / group;
    uint64_t wbytes = out * in * bits / 8;
    uint64_t sbytes = out * groups * 2;
    uint64_t w_off = at;
    uint64_t s_off = ALIGN_UP(w_off + wbytes, 16);
    uint64_t b_off = ALIGN_UP(s_off + sbytes, 16);
    uint32_t per = 32 / bits;
    float qmax = (float)((1u << bits) - 1);
    float v[64];
    for (uint64_t r = 0; r < out; r++)
        for (uint64_t g = 0; g < groups; g++) {
            float lo = INFINITY, hi = -INFINITY;
            for (uint32_t j = 0; j < group; j++) {
                uint64_t i = r * in + g * group + j;
                v[j] = bf16_bits(rd16(src + i * 2));
                lo = fminf(lo, v[j]);
                hi = fmaxf(hi, v[j]);
            }
            uint16_t sb = weights_to_bf16((hi - lo) / qmax);
            uint16_t bb = weights_to_bf16(lo);
            float sc = bf16_bits(sb), bi = bf16_bits(bb);
            wr16(dst + s_off + (r * groups + g) * 2, sb);
            wr16(dst + b_off + (r * groups + g) * 2, bb);
            for (uint32_t wi = 0; wi < group / per; wi++) {
                uint32_t word = 0;
                for (uint32_t j = 0; j < per; j++) {
                    float q = sc > 0 ? roundf((v[wi * per + j] - bi) / sc) : 0;
                    uint32_t qi = (uint32_t)fmaxf(0, fminf(q, qmax)); // std.math.clamp
                    word |= qi << (bits * j);
                }
                wr32(dst + w_off + (r * in + g * group) * bits / 8 + wi * 4, word);
            }
        }
    Quantized res = {
        .lin = {.weight = tensor2(DTYPE_U32, out, in * bits / 32, w_off, wbytes, file),
                .scales = tensor2(DTYPE_BF16, out, groups, s_off, sbytes, file),
                .biases = tensor2(DTYPE_BF16, out, groups, b_off, sbytes, file),
                .bits = bits, .group_size = group, .out_features = out, .in_features = in},
        .used = b_off + sbytes - at,
    };
    return res;
}
