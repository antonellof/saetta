// DeepSeek-V4.1-Flash routed experts, scalar reference (see dsv41_ref_iq.h).
//
// The dequantization functions follow llama.cpp ggml/src/ggml-quants.c (dequantize_row_iq2_xxs,
// dequantize_row_iq2_xs, dequantize_row_iq1_m), MIT, copyright the ggml authors, commit 9197945.
#include "dsv41_ref_iq.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kernels/dsv41_iq_grids.metal"

static inline float f16(uint16_t bits) {
    _Float16 h;
    memcpy(&h, &bits, 2);
    return (float)h;
}
static inline uint16_t rd16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
// ggml's ksigns_iq2xs: the 7 stored sign bits and their parity as bit 7.
static inline uint8_t ksigns(uint32_t s7) { return (uint8_t)(s7 | ((uint32_t)(__builtin_popcount(s7) & 1) << 7)); }

size_t dsv41_iq_block_bytes(uint32_t type) {
    switch (type) {
    case DSV41_IQ2_XXS: return 66;
    case DSV41_IQ2_XS: return 74;
    case DSV41_IQ1_M: return 56;
    default: return 0;
    }
}

const char *dsv41_iq_name(uint32_t type) {
    switch (type) {
    case DSV41_IQ2_XXS: return "iq2_xxs";
    case DSV41_IQ2_XS: return "iq2_xs";
    case DSV41_IQ1_M: return "iq1_m";
    default: return NULL;
    }
}

// block_iq2_xxs: d (f16), qs[32] (u16). Per 32 weights, 8 bytes: 4 grid indices, then 4 x 7 sign
// bits and a 4-bit scale in the top bits of the second u32.
static void dq_iq2_xxs(const uint8_t *b, float *y) {
    const float d = f16(rd16(b));
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint8_t *q = b + 2 + 8 * ib32;
        const uint32_t a1 = (uint32_t)q[4] | (uint32_t)q[5] << 8 | (uint32_t)q[6] << 16 | (uint32_t)q[7] << 24;
        const float db = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid = dsv41_iq2xxs_grid[q[l]];
            const uint8_t signs = ksigns((a1 >> 7 * l) & 127);
            for (int j = 0; j < 8; ++j)
                y[j] = db * (float)(uint8_t)(grid >> 8 * j) * (signs & (1u << j) ? -1.f : 1.f);
            y += 8;
        }
    }
}

// block_iq2_xs: d (f16), qs[32] (u16: 9-bit grid index, 7 sign bits), scales[8] (two 4-bit scales
// per 32 weights, one per 16).
static void dq_iq2_xs(const uint8_t *b, float *y) {
    const float d = f16(rd16(b));
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint8_t sc = b[66 + ib32];
        const float db[2] = {d * (0.5f + (float)(sc & 0xf)) * 0.25f, d * (0.5f + (float)(sc >> 4)) * 0.25f};
        for (int l = 0; l < 4; ++l) {
            const uint16_t q = rd16(b + 2 + 2 * (4 * ib32 + l));
            const uint64_t grid = dsv41_iq2xs_grid[q & 511];
            const uint8_t signs = ksigns(q >> 9);
            for (int j = 0; j < 8; ++j)
                y[j] = db[l / 2] * (float)(uint8_t)(grid >> 8 * j) * (signs & (1u << j) ? -1.f : 1.f);
            y += 8;
        }
    }
}

// ggml's iq1s_grid value of element j of entry idx (-1, 0 or 1), from the GPU form of the table.
static inline int iq1s_val(uint32_t idx, int j) {
    const uint32_t g = dsv41_iq1s_grid[idx];
    return (int)((g >> (8 * (j & 3) + 4 * (j >> 2))) & 0xf) - 1;
}

// block_iq1_m: qs[32] (low 8 bits of the grid indices), qh[16] (3 high index bits and a delta
// sign per 8 weights), scales[8] (as 4 u16: 3-bit scales per 16 weights, and the block's f16
// scale in the top nibbles).
static void dq_iq1_m(const uint8_t *b, float *y) {
    const uint8_t *qs = b, *qh = b + 32;
    uint16_t sc[4];
    for (int i = 0; i < 4; i++) sc[i] = rd16(b + 48 + 2 * i);
    const uint16_t s16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    const float d = f16(s16);
    for (int ib = 0; ib < 8; ++ib) {
        const float dl1 = d * (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
        const float dl2 = d * (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
        const uint32_t idx[4] = {qs[0] | ((qh[0] << 8) & 0x700u), qs[1] | ((qh[0] << 4) & 0x700u),
                                 qs[2] | ((qh[1] << 8) & 0x700u), qs[3] | ((qh[1] << 4) & 0x700u)};
        const float delta[4] = {qh[0] & 0x08 ? -0.125f : 0.125f, qh[0] & 0x80 ? -0.125f : 0.125f,
                                qh[1] & 0x08 ? -0.125f : 0.125f, qh[1] & 0x80 ? -0.125f : 0.125f};
        for (int l = 0; l < 4; ++l) {
            const float dl = l < 2 ? dl1 : dl2;
            for (int j = 0; j < 8; ++j) y[j] = dl * ((float)iq1s_val(idx[l], j) + delta[l]);
            y += 8;
        }
        qs += 4;
        qh += 2;
    }
}

void dsv41_iq_dequant(uint32_t type, const uint8_t *blocks, float *y, size_t n) {
    const size_t bb = dsv41_iq_block_bytes(type);
    for (size_t i = 0; i < n / 256; i++) {
        const uint8_t *b = blocks + i * bb;
        if (type == DSV41_IQ2_XXS) dq_iq2_xxs(b, y + i * 256);
        else if (type == DSV41_IQ2_XS) dq_iq2_xs(b, y + i * 256);
        else if (type == DSV41_IQ1_M) dq_iq1_m(b, y + i * 256);
    }
}

// rows of [k] weights: out[r] = f32(sum in f64 of w[r][i] x[i]); hf: every weight and every x
// rounded to half first (the prompt matmul's operands)
static float to_half(float v) { return (float)(_Float16)v; }

static void matvec(uint32_t type, const uint8_t *w, const float *x, float *out, size_t rows, size_t k, bool hf) {
    const size_t rb = k / 256 * dsv41_iq_block_bytes(type);
    float *row = malloc(k * sizeof(float)), *xs = malloc(k * sizeof(float));
    if (!row || !xs) abort();
    for (size_t i = 0; i < k; i++) xs[i] = hf ? to_half(x[i]) : x[i];
    for (size_t r = 0; r < rows; r++) {
        dsv41_iq_dequant(type, w + r * rb, row, k);
        double s = 0;
        for (size_t i = 0; i < k; i++) s += (double)(hf ? to_half(row[i]) : row[i]) * (double)xs[i];
        out[r] = (float)s;
    }
    free(row), free(xs);
}

static void gate_up(const Dsv41Expert *e, const float *x, float *h, size_t dim, size_t inter, bool hf) {
    float *g = malloc(inter * sizeof(float)), *u = malloc(inter * sizeof(float));
    if (!g || !u) abort();
    matvec(e->gu_type, e->gate, x, g, inter, dim, hf);
    matvec(e->gu_type, e->up, x, u, inter, dim, hf);
    for (size_t i = 0; i < inter; i++) {
        const float gate = fminf(g[i], 10.0f);
        const float up = fminf(fmaxf(u[i], -10.0f), 10.0f);
        h[i] = gate / (1.f + expf(-gate)) * up;
    }
    free(g), free(u);
}

void dsv41_gate_up_ref(const Dsv41Expert *e, const float *x, float *h, size_t dim, size_t inter) {
    gate_up(e, x, h, dim, inter, false);
}

void dsv41_gate_up_ref_half(const Dsv41Expert *e, const float *x, float *h, size_t dim, size_t inter) {
    gate_up(e, x, h, dim, inter, true);
}

void dsv41_down_ref_half(const Dsv41Expert *e, const float *h, float *d, size_t dim, size_t inter) {
    matvec(e->dn_type, e->down, h, d, dim, inter, true);
}

void dsv41_down_ref(const Dsv41Expert *e, const float *h, float *d, size_t dim, size_t inter) {
    matvec(e->dn_type, e->down, h, d, dim, inter, false);
}

void dsv41_wsum_ref(const float *const *d, const float *w, size_t n, float *y, size_t dim) {
    for (size_t i = 0; i < dim; i++) {
        float s = 0.0f;
        for (size_t k = 0; k < n; k++) {
            const float t = d[k][i] * w[k];
            s = s + t;
        }
        y[i] = s;
    }
}

// ---- GGUF tensor lookup (tests and bench) --------------------------------------------------

static bool rd(FILE *f, void *p, size_t n) { return fread(p, 1, n, f) == n; }

// Skips one metadata value of GGUF type t; reads general.alignment into *align when key matches.
static bool skip_val(FILE *f, uint32_t t, bool is_align, uint64_t *align) {
    static const uint8_t sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t == 8) { // string
        uint64_t n;
        return rd(f, &n, 8) && fseeko(f, (off_t)n, SEEK_CUR) == 0;
    }
    if (t == 9) { // array
        uint32_t et;
        uint64_t n;
        if (!rd(f, &et, 4) || !rd(f, &n, 8)) return false;
        if (et == 8) {
            for (uint64_t i = 0; i < n; i++)
                if (!skip_val(f, 8, false, NULL)) return false;
            return true;
        }
        if (et > 12 || et == 9 || sz[et] == 0) return false;
        return fseeko(f, (off_t)(n * sz[et]), SEEK_CUR) == 0;
    }
    if (t > 12) return false;
    if (is_align && t == 4) {
        uint32_t a;
        if (!rd(f, &a, 4)) return false;
        *align = a;
        return true;
    }
    return fseeko(f, sz[t], SEEK_CUR) == 0;
}

Err dsv41_gguf_find(const char *path, const char *name, uint32_t *type, uint64_t *offset, uint64_t *bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) return "OpenFailed";
    Err err = "GgufBadFile";
    char magic[4];
    uint32_t ver;
    uint64_t nt, nkv, align = 32;
    char key[256];
    bool found = false;
    uint64_t f_off = 0, f_bytes = 0;
    uint32_t f_type = 0;
    if (!rd(f, magic, 4) || memcmp(magic, "GGUF", 4) != 0 || !rd(f, &ver, 4) || ver != 3 || !rd(f, &nt, 8) || !rd(f, &nkv, 8))
        goto done;
    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t kl;
        uint32_t t;
        if (!rd(f, &kl, 8) || kl >= sizeof key || !rd(f, key, kl)) goto done;
        key[kl] = 0;
        if (!rd(f, &t, 4) || !skip_val(f, t, strcmp(key, "general.alignment") == 0, &align)) goto done;
    }
    const size_t nlen = strlen(name);
    for (uint64_t i = 0; i < nt; i++) {
        uint64_t kl, dims[4] = {1, 1, 1, 1}, off;
        uint32_t nd, t;
        if (!rd(f, &kl, 8) || kl >= sizeof key || !rd(f, key, kl) || !rd(f, &nd, 4) || nd > 4) goto done;
        key[kl] = 0;
        for (uint32_t d = 0; d < nd; d++)
            if (!rd(f, &dims[d], 8)) goto done;
        if (!rd(f, &t, 4) || !rd(f, &off, 8)) goto done;
        if (!found && kl == nlen && memcmp(key, name, nlen) == 0) {
            found = true;
            f_type = t;
            f_off = off;
            const size_t bb = dsv41_iq_block_bytes(t);
            f_bytes = bb ? dims[0] / 256 * bb * dims[1] * dims[2] * dims[3] : 0;
        }
    }
    if (!found) {
        err = "GgufMissingTensor";
        goto done;
    }
    const uint64_t data = ALIGN_UP((uint64_t)ftello(f), align);
    *type = f_type;
    *offset = data + f_off;
    *bytes = f_bytes;
    err = OK;
done:
    fclose(f);
    return err;
}

bool dsv41_gguf_locate(const char *name, char *path, size_t cap, uint32_t *type, uint64_t *offset, uint64_t *bytes) {
    char dir[1024];
    const char *d = getenv("SAETTA_DSV41_GGUF");
    if (d && *d) snprintf(dir, sizeof dir, "%s", d);
    else {
        const char *m = getenv("SAETTA_MODELS"), *home = getenv("HOME");
        if (m && *m) snprintf(dir, sizeof dir, "%s", m);
        else snprintf(dir, sizeof dir, "%s/Models", home ? home : ".");
        const size_t l = strlen(dir);
        snprintf(dir + l, sizeof dir - l, "/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF/IQ2_XXS");
    }
    for (int s = 2; s <= 5; s++) {
        snprintf(path, cap, "%s/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-%05d-of-00006.gguf", dir, s);
        if (dsv41_gguf_find(path, name, type, offset, bytes) != OK) continue;
        FILE *f = fopen(path, "rb");
        if (!f) return false;
        const bool whole = fseeko(f, 0, SEEK_END) == 0 && (uint64_t)ftello(f) >= *offset + *bytes;
        fclose(f);
        return whole && *bytes > 0;
    }
    return false;
}
