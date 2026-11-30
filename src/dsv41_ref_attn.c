// Scalar references for the DeepSeek-V4.1-Flash attention-side kernels (see dsv41_ref_attn.h).
// Adapted from llama.cpp at 9197945 (MIT, Copyright (c) 2023-2026 The ggml authors) through
// the semantics of tools/ref_dsv41.py: src/models/deepseek41.cpp build_attention41,
// src/llama-kv-cache-dsv4.cpp, ggml-cpu ops.cpp rope_yarn.
#include "dsv41_ref_attn.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static double bf16_val(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float v;
    memcpy(&v, &u, 4);
    return v;
}

void dsv41r_yarn_corr(double *low, double *high) {
    // ggml_rope_yarn_corr_dims, truncated (ggml_rope_ext leaves the op's param 3 at 0)
    const double n = DSV41A_RD, base = DSV41A_CBASE, orig = DSV41A_YARN_ORIG;
    const double lo = n * log(orig / (DSV41A_YARN_BETA_FAST * 2 * M_PI)) / (2 * log(base));
    const double hi = n * log(orig / (DSV41A_YARN_BETA_SLOW * 2 * M_PI)) / (2 * log(base));
    *low = fmax(0.0, floor(lo));
    *high = fmin(n - 1, ceil(hi));
}

void dsv41r_rope_freqs(bool yarn, double freqs[DSV41A_NPAIR]) {
    const double base = yarn ? DSV41A_CBASE : DSV41A_RBASE;
    double low = 0, high = 0;
    if (yarn) dsv41r_yarn_corr(&low, &high);
    for (int i = 0; i < DSV41A_NPAIR; i++) {
        const double f = pow(base, -2.0 * i / DSV41A_RD);
        if (!yarn) {
            freqs[i] = f;
            continue;
        }
        const double ramp = 1.0 - fmin(fmax((i - low) / fmax(0.001, high - low), 0.0), 1.0);
        freqs[i] = (1.0 / DSV41A_YARN_FACTOR) * f * (1.0 - ramp) + f * ramp;
    }
}

void dsv41r_rope(double *x, double pos, bool yarn, bool inverse) {
    double f[DSV41A_NPAIR];
    dsv41r_rope_freqs(yarn, f);
    for (int i = 0; i < DSV41A_NPAIR; i++) {
        const double th = pos * f[i], c = cos(th), s = inverse ? -sin(th) : sin(th);
        const double a = x[2 * i], b = x[2 * i + 1];
        x[2 * i] = a * c - b * s;
        x[2 * i + 1] = a * s + b * c;
    }
}

// x / sqrt(mean(x^2) + eps) * w, in place on n f64 values.
static void rms(double *x, size_t n, const float *w) {
    double s = 0;
    for (size_t i = 0; i < n; i++) s += x[i] * x[i];
    const double r = 1.0 / sqrt(s / (double)n + DSV41A_EPS);
    for (size_t i = 0; i < n; i++) x[i] = x[i] * r * (w ? (double)w[i] : 1.0);
}

void dsv41r_kv(const float *x, const float *w, uint32_t pos, bool yarn, double out[DSV41A_HD]) {
    for (int i = 0; i < DSV41A_HD; i++) out[i] = x[i];
    rms(out, DSV41A_HD, w);
    dsv41r_rope(out + DSV41A_HD - DSV41A_RD, pos, yarn, false);
}

void dsv41r_cmp_row(const float *const *kv, const float *const *sc, uint32_t ratio, const float *normw,
                    const uint16_t *ak, const float *knorm, uint32_t pos0, double row[DSV41A_ROW]) {
    double *lat = row, *ik = row + DSV41A_HD;
    for (int c = 0; c < DSV41A_HD; c++) {
        if (ratio == 1) {
            lat[c] = kv[0][c];
            continue;
        }
        double m = -INFINITY, z = 0, v = 0;
        for (uint32_t r = 0; r < ratio; r++) m = fmax(m, (double)sc[r][c]);
        for (uint32_t r = 0; r < ratio; r++) z += exp(sc[r][c] - m);
        for (uint32_t r = 0; r < ratio; r++) v += exp(sc[r][c] - m) / z * kv[r][c];
        lat[c] = v;
    }
    rms(lat, DSV41A_HD, normw);
    for (int o = 0; o < DSV41A_IXD; o++) {
        double s = 0;
        for (int c = 0; c < DSV41A_HD; c++) s += bf16_val(ak[(size_t)o * DSV41A_HD + c]) * lat[c];
        ik[o] = s;
    }
    rms(ik, DSV41A_IXD, knorm);
    dsv41r_rope(ik + DSV41A_IXD - DSV41A_RD, pos0, true, false);
    dsv41r_rope(lat + DSV41A_HD - DSV41A_RD, pos0, true, false);
}

void dsv41r_idx_scores(const float *iq, const float *iwx, uint32_t pos, const double *ik, size_t stride, size_t nv,
                       double *score) {
    double q[DSV41A_IXH][DSV41A_IXD];
    for (int h = 0; h < DSV41A_IXH; h++) {
        for (int d = 0; d < DSV41A_IXD; d++) q[h][d] = iq[h * DSV41A_IXD + d];
        dsv41r_rope(q[h] + DSV41A_IXD - DSV41A_RD, pos, true, false);
    }
    const double ws = 1.0 / sqrt((double)DSV41A_IXD * DSV41A_IXH);
    for (size_t s = 0; s < nv; s++) {
        const double *k = ik + s * stride;
        double acc = 0;
        for (int h = 0; h < DSV41A_IXH; h++) {
            double d = 0;
            for (int i = 0; i < DSV41A_IXD; i++) d += q[h][i] * k[i];
            acc += fmax(d, 0.0) * (iwx[h] * ws);
        }
        score[s] = acc;
    }
}

// ---- selection --------------------------------------------------------------------------

typedef struct {
    double v;
    int32_t i;
} Ent;

static int by_value_then_index(const void *a, const void *b) {
    const Ent *x = a, *y = b;
    if (x->v != y->v) return x->v > y->v ? -1 : 1;
    return x->i < y->i ? -1 : x->i > y->i;
}
static int by_index(const void *a, const void *b) {
    const int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return x < y ? -1 : x > y;
}

// topk_low over the finite values (the oracle's select: -inf marks a masked row).
static size_t topk_ent(Ent *e, size_t n, size_t k, int32_t *out) {
    size_t m = 0;
    for (size_t i = 0; i < n; i++)
        if (isfinite(e[i].v) || e[i].v == INFINITY) e[m++] = e[i];
    qsort(e, m, sizeof *e, by_value_then_index);
    const size_t c = m < k ? m : k;
    for (size_t i = 0; i < c; i++) out[i] = e[i].i;
    qsort(out, c, sizeof *out, by_index);
    return c;
}

size_t dsv41r_topk(const double *s, size_t n, size_t k, int32_t *out) {
    Ent *e = malloc((n ? n : 1) * sizeof *e);
    for (size_t i = 0; i < n; i++) e[i] = (Ent){s[i], (int32_t)i};
    const size_t c = topk_ent(e, n, k, out);
    free(e);
    return c;
}
size_t dsv41r_topk_f(const float *s, size_t n, size_t k, int32_t *out) {
    Ent *e = malloc((n ? n : 1) * sizeof *e);
    for (size_t i = 0; i < n; i++) e[i] = (Ent){s[i], (int32_t)i};
    const size_t c = topk_ent(e, n, k, out);
    free(e);
    return c;
}

static void candidates(const double *score, const float *scoref, size_t nv, uint8_t *keep) {
    const size_t nb = (nv + DSV41A_CBS - 1) / DSV41A_CBS;
    if (nb <= DSV41A_CTOPK) {
        memset(keep, 1, nb);
        return;
    }
    double *bm = malloc(nb * sizeof *bm);
    for (size_t b = 0; b < nb; b++) {
        double m = -INFINITY;
        for (size_t j = b * DSV41A_CBS; j < (b + 1) * DSV41A_CBS && j < nv; j++)
            m = fmax(m, score ? score[j] : (double)scoref[j]);
        bm[b] = m;
    }
    bm[(nv - 1) / DSV41A_CBS] = INFINITY;
    int32_t *sel = malloc(DSV41A_CTOPK * sizeof *sel);
    const size_t c = dsv41r_topk(bm, nb, DSV41A_CTOPK, sel);
    memset(keep, 0, nb);
    for (size_t i = 0; i < c; i++) keep[sel[i]] = 1;
    free(sel);
    free(bm);
}
void dsv41r_candidates(const double *score, size_t nv, uint8_t *keep) { candidates(score, NULL, nv, keep); }
void dsv41r_candidates_f(const float *score, size_t nv, uint8_t *keep) { candidates(NULL, score, nv, keep); }

// ---- attention --------------------------------------------------------------------------

void dsv41r_attn(const float *q, uint32_t pos, bool yarn, const double *const *keys, size_t L, const float *sink,
                 double *o) {
    const double scale = 1.0 / sqrt((double)DSV41A_HD);
    double *qh = malloc(DSV41A_HD * sizeof *qh), *s = malloc((L ? L : 1) * sizeof *s);
    for (int h = 0; h < DSV41A_NH; h++) {
        for (int d = 0; d < DSV41A_HD; d++) qh[d] = q[(size_t)h * DSV41A_HD + d];
        dsv41r_rope(qh + DSV41A_HD - DSV41A_RD, pos, yarn, false);
        double m = sink[h];
        for (size_t j = 0; j < L; j++) {
            double d = 0;
            for (int i = 0; i < DSV41A_HD; i++) d += qh[i] * keys[j][i];
            s[j] = d * scale;
            m = fmax(m, s[j]);
        }
        double den = exp(sink[h] - m);
        double *oh = o + (size_t)h * DSV41A_HD;
        for (int i = 0; i < DSV41A_HD; i++) oh[i] = 0;
        for (size_t j = 0; j < L; j++) {
            const double p = exp(s[j] - m);
            den += p;
            for (int i = 0; i < DSV41A_HD; i++) oh[i] += p * keys[j][i];
        }
        for (int i = 0; i < DSV41A_HD; i++) oh[i] /= den;
        dsv41r_rope(oh + DSV41A_HD - DSV41A_RD, pos, yarn, true);
    }
    free(qh);
    free(s);
}
