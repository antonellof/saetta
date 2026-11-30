// Ternary Bonsai 2.5 27B kernels: sources, scalar references and microbench (see bonsai.h).
#include "bonsai.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

const char bonsai_src[] = {
#embed "kernels/bonsai_common.metal"
    , '\n',
#embed "kernels/bonsai.metal"
    , 0};
const char bonsai_mpp_src[] = {
#embed "kernels/bonsai_common.metal"
    , '\n',
#embed "kernels/bonsai_mpp.metal"
    , 0};
const char bonsai_common_src[] = {
#embed "kernels/bonsai_common.metal"
    , 0};
static const char qmm_mpp_src_b[] = {
#embed "kernels/qmm_mpp.metal"
    , 0};

BonsaiFc bonsai_mv_fc(uint32_t in, uint32_t T, uint32_t n0, uint32_t n1, uint32_t n2) {
    // measured 2026-11-30 (qgen-bench, all 27B matrices of a step): the lane kernel at R = 4 for
    // T = 1, 2, 4 (18.4, 22.4, 34.0 ms; R = 2: 36.8 at T = 4; R = 8 slower at every T; 2 or 4
    // simdgroups equal), bonsai_mvm at T = 8 (69.7 ms, flat in T, against 112 for the lane kernel).
    // T = 5 .. 7 unmeasured: the switch sits where the lane kernel's time crosses 70 ms by interpolation.
    if (T >= 6) return (BonsaiFc){in, T, 0, 4, {n0, n1, n2}};
    return (BonsaiFc){in, T, 4, 2, {n0, n1, n2}};
}

const char *bonsai_mv_kernel(const BonsaiFc *fc) { return fc->R ? "bonsai_mv" : "bonsai_mvm"; }
size_t bonsai_mv_threads(const BonsaiFc *fc) { return fc->R ? 32 * (size_t)fc->nsg : 128; }

size_t bonsai_mv_groups(const BonsaiFc *fc) {
    const size_t rpt = fc->R ? (size_t)fc->R * fc->nsg : 64;
    size_t n = 0;
    for (int k = 0; k < 3; k++) n += (fc->n[k] + rpt - 1) / rpt;
    return n;
}

Err bonsai_pipeline(Gpu *g, const char *source, const char *name, const BonsaiFc *fc, sx_pipeline **out) {
    const uint32_t v[BONSAI_NFC] = {fc->in, fc->T, fc->R, fc->nsg, fc->n[0], fc->n[1], fc->n[2]};
    return gpu_pipeline_fc(g, source, name, v, BONSAI_NFC, out);
}

void bonsai_sign_bits(const float *s, size_t n, uint32_t *bits) {
    for (size_t w = 0; w < n / 32; w++) {
        uint32_t b = 0;
        for (size_t l = 0; l < 32; l++)
            if (s[32 * w + l] < 0) b |= 1u << l;
        bits[w] = b;
    }
}

// ---- scalar references -----------------------------------------------------------------------

double bonsai_f16(const uint8_t *p, size_t i) {
    _Float16 h;
    memcpy(&h, p + 2 * i, 2);
    return (double)h;
}

void bonsai_ref_deq_row(const uint8_t *w, const uint8_t *sc, const uint8_t *bi, size_t in, size_t row, double *out) {
    const uint8_t *wr = w + row * (in / 4);
    const size_t groups = in / BONSAI_GROUP;
    for (size_t i = 0; i < in; i++) {
        const size_t g = row * groups + i / BONSAI_GROUP;
        const double s = bonsai_f16(sc, g), b = bi ? bonsai_f16(bi, g) : -s;
        out[i] = (double)bonsai_code(wr, i) * s + b;
    }
}

void bonsai_ref_wht(double *v, size_t len, size_t block) {
    for (size_t b0 = 0; b0 < len; b0 += block) {
        double *y = v + b0;
        for (size_t h = 1; h < block; h *= 2)
            for (size_t i = 0; i < block; i += 2 * h)
                for (size_t j = i; j < i + h; j++) {
                    const double a = y[j], b = y[j + h];
                    y[j] = a + b;
                    y[j + h] = a - b;
                }
        const double sc = 1.0 / sqrt((double)block);
        for (size_t i = 0; i < block; i++) y[i] *= sc;
    }
}

void bonsai_ref_rotate(const float *s, const double *x, size_t len, double *out) {
    for (size_t i = 0; i < len; i++) out[i] = (double)s[i] * x[i];
    bonsai_ref_wht(out, len, BONSAI_BLOCK);
}

void bonsai_ref_unrotate(const float *s, const double *r, size_t len, double *out) {
    memcpy(out, r, len * sizeof *out);
    bonsai_ref_wht(out, len, BONSAI_BLOCK);
    for (size_t i = 0; i < len; i++) out[i] *= (double)s[i];
}

void bonsai_ref_matvec(const uint8_t *w, const uint8_t *sc, size_t in, size_t out, const double *xr, double *y) {
    const size_t groups = in / BONSAI_GROUP;
    for (size_t r = 0; r < out; r++) {
        const uint8_t *wr = w + r * (in / 4);
        double acc = 0;
        for (size_t g = 0; g < groups; g++) {
            double d = 0;
            for (size_t i = g * BONSAI_GROUP; i < (g + 1) * BONSAI_GROUP; i++) d += ((double)bonsai_code(wr, i) - 1.0) * xr[i];
            acc += bonsai_f16(sc, r * groups + g) * d;
        }
        y[r] = acc;
    }
}

// ---- microbench --------------------------------------------------------------------------------

static const char *fx(char *buf, size_t cap, double x, int prec) {
    fmt_fixed(buf, cap, x, prec);
    return buf;
}
#define FX(x, prec) fx((char[64]){0}, 64, (x), (prec))

#define B_GPU 509.0  // GB/s, docs/ceiling.md B_gpu (gpu-bw median)
#define F_F16 63.4   // TFLOP/s, docs/ceiling.md F_f16 (matmul2d f16)
#define SHIFT 6      // the pack's tensors sit at byte offset 6 mod 16

typedef struct {
    sx_buffer *w, *s; // codes and scales, at byte offset SHIFT
    size_t out, in;
} BMat;

static size_t bmat_wbytes(size_t out, size_t in) { return out * in / 4; }
static size_t bmat_sbytes(size_t out, size_t in) { return out * (in / BONSAI_GROUP) * 2; }

// Random ternary codes and f16 scales of either sign around 0.01.
static Err bmat_new(QgenCtx *x, size_t out, size_t in, BMat *m) {
    *m = (BMat){.out = out, .in = in};
    const size_t wb = bmat_wbytes(out, in), sb = bmat_sbytes(out, in);
    TRY(gpu_new_buffer(&x->g, wb + SHIFT + 64, &m->w));
    Err e = gpu_new_buffer(&x->g, sb + SHIFT + 64, &m->s);
    if (e) {
        sx_buffer_release(m->w);
        return e;
    }
    uint8_t *w = (uint8_t *)sx_buffer_contents(m->w) + SHIFT;
    qgen_prng_bytes(&x->rng, w, wb);
    for (size_t i = 0; i < wb; i++) { // code 3 -> 1 (ternary)
        uint8_t b = w[i], o = 0;
        for (int j = 0; j < 4; j++) {
            uint8_t c = (b >> (2 * j)) & 3;
            o |= (uint8_t)((c == 3 ? 1 : c) << (2 * j));
        }
        w[i] = o;
    }
    _Float16 *s = (_Float16 *)((uint8_t *)sx_buffer_contents(m->s) + SHIFT);
    for (size_t i = 0; i < sb / 2; i++) {
        const float f = (0.5f + qgen_prng_float(&x->rng)) * 0.01f;
        s[i] = (_Float16)(qgen_prng_boolean(&x->rng) ? f : -f);
    }
    return OK;
}

static void bmat_free(BMat *m) {
    if (m->w) sx_buffer_release(m->w);
    if (m->s) sx_buffer_release(m->s);
    *m = (BMat){0};
}

typedef void (*run_fn)(const void *ctx, sx_cmd *cmd);

// GPU seconds of one command buffer running run: about 0.3 s of warm-up, then the best of 20.
static Err timed(Gpu *g, const void *ctx, run_fn run, double *best_out) {
    double warm = 0;
    char err[256];
    while (warm < 0.3) {
        sx_cmd *cmd = sx_cmd_begin(g->dev);
        if (!cmd) return "DispatchFailed";
        for (int i = 0; i < 4; i++) run(ctx, cmd);
        double secs = 0;
        if (sx_cmd_finish_timed(cmd, &secs, err, sizeof err) != 0) return "DispatchFailed";
        warm += secs;
    }
    double best = INFINITY;
    for (int i = 0; i < 20; i++) {
        sx_cmd *cmd = sx_cmd_begin(g->dev);
        if (!cmd) return "DispatchFailed";
        run(ctx, cmd);
        double secs = 0;
        if (sx_cmd_finish_timed(cmd, &secs, err, sizeof err) != 0) return "DispatchFailed";
        best = fmin(best, secs);
    }
    *best_out = best;
    return OK;
}

// Decode matvec: copies sets of up to three matrices (one set per copy), each dispatch reading
// another copy, so the total exceeds the system cache as the 64 layers of a token do.
enum { MAXCOPY = 48 };
typedef struct {
    sx_pipeline *p;
    BMat (*m)[3];
    size_t nm, ncopy;
    sx_buffer *x, *xs, *y[3];
    const BonsaiFc *fc;
} MvRun;

static void mv_run(const void *ctx, sx_cmd *cmd) {
    const MvRun *r = ctx;
    static const uint32_t sh[6] = {SHIFT, SHIFT, SHIFT, SHIFT, SHIFT, SHIFT};
    for (size_t c = 0; c < r->ncopy; c++) {
        sx_arg a[12];
        for (size_t k = 0; k < 3; k++) {
            const BMat *m = &r->m[c][k < r->nm ? k : 0];
            a[2 * k] = gpu_buf_arg(m->w);
            a[2 * k + 1] = gpu_buf_arg(m->s);
            a[8 + k] = gpu_buf_arg(r->y[k]);
        }
        a[6] = gpu_buf_arg(r->x);
        a[7] = gpu_buf_arg(r->xs);
        a[11] = gpu_bytes_arg(sh, sizeof sh);
        sx_cmd_dispatch(cmd, r->p, a, 12, bonsai_mv_groups(r->fc), 1, bonsai_mv_threads(r->fc));
    }
}

typedef struct {
    sx_pipeline *p;
    sx_buffer *x, *sg, *y, *gs;
    size_t blocks, T;
    bool half_out;
} HadRun;

static void had_run(const void *ctx, sx_cmd *cmd) {
    const HadRun *r = ctx;
    sx_arg a[4] = {gpu_buf_arg(r->x), gpu_buf_arg(r->sg), gpu_buf_arg(r->y), gpu_buf_arg(r->gs)};
    sx_cmd_dispatch(cmd, r->p, a, r->half_out ? 3 : 4, r->blocks, r->T, 32);
}

typedef struct {
    sx_pipeline *p;
    const BMat *m;
    sx_buffer *ids, *sg, *y;
    size_t T;
} EmbRun;

static void emb_run(const void *ctx, sx_cmd *cmd) {
    const EmbRun *r = ctx;
    static const uint32_t sh[2] = {SHIFT, SHIFT};
    sx_arg a[6] = {gpu_buf_arg(r->m->w), gpu_buf_arg(r->m->s), gpu_buf_arg(r->ids), gpu_buf_arg(r->sg), gpu_buf_arg(r->y),
                   gpu_bytes_arg(sh, sizeof sh)};
    sx_cmd_dispatch(cmd, r->p, a, 6, 5120 / BONSAI_BLOCK, r->T, 32);
}

typedef struct {
    sx_pipeline *p, *dq, *mmh;
    const BMat *m;
    sx_buffer *x, *y, *wh;
    uint32_t M;
    int kind; // 0 bonsai_mmh, 1 bonsai_dq_f16 + mmh_dense, 2 bonsai_mmp
} MmRun;

static void mm_run(const void *ctx, sx_cmd *cmd) {
    const MmRun *r = ctx;
    static const uint32_t sh[2] = {SHIFT, SHIFT};
    const size_t N = r->m->out, K = r->m->in;
    if (r->kind == 0) {
        sx_arg a[6] = {gpu_buf_arg(r->m->w), gpu_buf_arg(r->m->s), gpu_buf_arg(r->x), gpu_buf_arg(r->y), gpu_u32_arg(&r->M),
                       gpu_bytes_arg(sh, sizeof sh)};
        sx_cmd_dispatch(cmd, r->p, a, 6, (N + 63) / 64, (r->M + 63) / 64, 128);
    } else if (r->kind == 1) {
        sx_arg a[4] = {gpu_buf_arg(r->m->w), gpu_buf_arg(r->m->s), gpu_buf_arg(r->wh), gpu_bytes_arg(sh, sizeof sh)};
        sx_cmd_dispatch(cmd, r->dq, a, 4, (N * K / 16 + 255) / 256, 1, 256);
        const uint32_t d[3] = {(uint32_t)K, (uint32_t)N, r->M};
        sx_arg b[4] = {gpu_buf_arg(r->x), gpu_buf_arg(r->wh), gpu_buf_arg(r->y), gpu_bytes_arg(d, sizeof d)};
        sx_cmd_dispatch(cmd, r->mmh, b, 4, (N + 31) / 32, (r->M + 63) / 64, 32);
    } else {
        sx_arg a[6] = {gpu_buf_arg(r->m->w), gpu_buf_arg(r->m->s), gpu_buf_arg(r->x), gpu_buf_arg(r->y), gpu_u32_arg(&r->M),
                       gpu_bytes_arg(sh, sizeof sh)};
        sx_cmd_dispatch(cmd, r->p, a, 6, (N + 63) / 64, (r->M + 31) / 32, 128);
    }
}

static Err mv_bench(QgenCtx *x, FILE *out) {
    static const struct {
        const char *what;
        uint32_t in, n[3];
    } sets[] = {
        {"attn q|k|v", 5120, {12288, 1024, 1024}}, {"attn o", 6144, {5120, 0, 0}},
        {"gdn qkv|z", 5120, {10240, 6144, 0}},     {"gdn out", 6144, {5120, 0, 0}},
        {"mlp gate|up", 5120, {17408, 17408, 0}},  {"mlp down", 17408, {5120, 0, 0}},
        {"lm_head", 5120, {248320, 0, 0}},
    };
    // SAETTA_BONSAI_MV=R,NSG overrides the tiling (the sweep that picked bonsai_mv_fc's; R = 0: bonsai_mvm)
    uint32_t oR = 0, oS = 0;
    const char *ov = getenv("SAETTA_BONSAI_MV");
    if (ov) sscanf(ov, "%u,%u", &oR, &oS);
    sx_buffer *xb, *xsb, *yb[3];
    TRY(qgen_ctx_floats(x, BONSAI_MAX_T * 17408, -1, 1, &xb));
    TRY(qgen_ctx_floats(x, BONSAI_MAX_T * 17408 / BONSAI_GROUP, -4, 4, &xsb));
    for (int k = 0; k < 3; k++) TRY(gpu_new_buffer(&x->g, (size_t)BONSAI_MAX_T * 248320 * 4, &yb[k]));
    double tok_s[4] = {0}; // per-token time of the 64 layers + lm_head, T = 1, 2, 4, 8
    static const uint32_t Ts[4] = {1, 2, 4, 8};
    for (size_t si = 0; si < COUNT(sets); si++) {
        size_t nm = 0, bytes = 0;
        for (int k = 0; k < 3; k++)
            if (sets[si].n[k]) nm++, bytes += bmat_wbytes(sets[si].n[k], sets[si].in) + bmat_sbytes(sets[si].n[k], sets[si].in);
        size_t ncopy = (768u << 20) / bytes + 1;
        if (ncopy > MAXCOPY) ncopy = MAXCOPY;
        BMat (*m)[3] = calloc(ncopy, sizeof *m);
        if (!m) return "OutOfMemory";
        Err e = OK;
        for (size_t c = 0; c < ncopy && !e; c++)
            for (size_t k = 0; k < nm && !e; k++) e = bmat_new(x, sets[si].n[k], sets[si].in, &m[c][k]);
        // per token: attention sets x16, GDN sets x48, MLP x64, lm_head x1
        const double per_tok = si < 2 ? 16 : si < 4 ? 48 : si < 6 ? 64 : 1;
        for (size_t ti = 0; ti < 4 && !e; ti++) {
            double best = INFINITY;
            // the default tiling, then (T > 1) the other kernel: the summary takes the faster
            for (int v = 0; v < (ov || Ts[ti] == 1 ? 1 : 2) && !e; v++) {
                BonsaiFc fc = bonsai_mv_fc(sets[si].in, Ts[ti], sets[si].n[0], sets[si].n[1], sets[si].n[2]);
                if (ov) fc.R = oR;
                if (oS) fc.nsg = oS;
                if (v == 1) fc.R = fc.R ? 0 : 4, fc.nsg = fc.R ? 2 : 4;
                sx_pipeline *p;
                e = bonsai_pipeline(&x->g, bonsai_src, bonsai_mv_kernel(&fc), &fc, &p);
                if (e) break;
                MvRun r = {p, m, nm, ncopy, xb, xsb, {yb[0], yb[1], yb[2]}, &fc};
                double s;
                e = timed(&x->g, &r, mv_run, &s);
                sx_pipeline_release(p);
                if (e) break;
                const double per = s / (double)ncopy, gbs = (double)bytes / per / 1e9;
                best = fmin(best, per);
                fprintf(out, "bonsai mv %-12s in %5u T=%u %-10s R=%u sg=%u %8s us  %6s GB/s  %5s%% of B_gpu  %6s us/token\n",
                        sets[si].what, sets[si].in, Ts[ti], bonsai_mv_kernel(&fc), fc.R, fc.nsg, FX(per * 1e6, 1), FX(gbs, 1),
                        FX(100 * gbs / B_GPU, 0), FX(per * 1e6 / Ts[ti], 1));
                fflush(out);
            }
            tok_s[ti] += best * per_tok;
        }
        for (size_t c = 0; c < ncopy; c++)
            for (size_t k = 0; k < nm; k++) bmat_free(&m[c][k]);
        free(m);
        TRY(e);
    }
    const double tok_bytes = 16.0 * (5120.0 * 14336 + 6144.0 * 5120) + 48.0 * (5120.0 * 16384 + 6144.0 * 5120) +
                             64.0 * (3 * 5120.0 * 17408) + 5120.0 * 248320;
    const double tb = tok_bytes * (0.25 + 2.0 / BONSAI_GROUP);
    for (size_t ti = 0; ti < 4; ti++)
        fprintf(out, "bonsai mv all matrices of a step (64 layers + lm_head) T=%u: %s ms (%s ms/token), %s GB/s; bound %s ms at B_gpu\n",
                Ts[ti], FX(tok_s[ti] * 1e3, 2), FX(tok_s[ti] * 1e3 / Ts[ti], 2), FX(tb / tok_s[ti] / 1e9, 1),
                FX(tb / (B_GPU * 1e9) * 1e3, 2));
    for (int k = 0; k < 3; k++) sx_buffer_release(yb[k]);
    sx_buffer_release(xb);
    sx_buffer_release(xsb);
    return OK;
}

static Err had_bench(QgenCtx *x, FILE *out) {
    static const uint32_t ins[3] = {5120, 6144, 17408};
    static const uint32_t Ts[3] = {1, 8, 2048};
    sx_buffer *xb, *yb, *gs, *sg;
    TRY(qgen_ctx_floats(x, 2048 * 17408, -1, 1, &xb));
    TRY(gpu_new_buffer(&x->g, 2048 * 17408 * 4, &yb));
    TRY(gpu_new_buffer(&x->g, 2048 * 17408 / BONSAI_GROUP * 4, &gs));
    TRY(gpu_new_buffer(&x->g, 17408 / 8, &sg));
    qgen_prng_bytes(&x->rng, sx_buffer_contents(sg), 17408 / 8);
    for (size_t ii = 0; ii < 3; ii++)
        for (int hf = 0; hf < 2; hf++) {
            BonsaiFc fc = {ins[ii], 1, 1, 1, {0, 0, 0}};
            sx_pipeline *p;
            TRY(bonsai_pipeline(&x->g, bonsai_src, hf ? "bonsai_had_h" : "bonsai_had", &fc, &p));
            for (size_t ti = 0; ti < 3; ti++) {
                if (!hf && ti == 2) continue;
                if (hf && ti < 2) continue;
                HadRun r = {p, xb, sg, yb, gs, ins[ii] / BONSAI_BLOCK, Ts[ti], hf != 0};
                double s;
                TRY(timed(&x->g, &r, had_run, &s));
                const double by = (double)Ts[ti] * ins[ii] * (4.0 + (hf ? 2.0 : 4.0 + 4.0 / BONSAI_GROUP));
                fprintf(out, "bonsai rotation %-12s in %5u T=%-4u %8s us  %6s GB/s (in + out)\n", hf ? "bonsai_had_h" : "bonsai_had",
                        ins[ii], Ts[ti], FX(s * 1e6, 2), FX(by / s / 1e9, 1));
                fflush(out);
            }
            sx_pipeline_release(p);
        }
    { // embedding gather: random rows of a 248320 x 5120 table
        BMat m;
        TRY(bmat_new(x, 248320, 5120, &m));
        sx_buffer *ids;
        TRY(gpu_new_buffer(&x->g, 2048 * 4, &ids));
        uint32_t *ip = sx_buffer_contents(ids);
        for (size_t i = 0; i < 2048; i++) ip[i] = (uint32_t)(qgen_prng_next(&x->rng) % 248320);
        BonsaiFc fc = {5120, 1, 1, 1, {0, 0, 0}};
        sx_pipeline *p;
        TRY(bonsai_pipeline(&x->g, bonsai_src, "bonsai_embed", &fc, &p));
        static const size_t eT[2] = {1, 2048};
        for (size_t ti = 0; ti < 2; ti++) {
            EmbRun r = {p, &m, ids, sg, yb, eT[ti]};
            double s;
            TRY(timed(&x->g, &r, emb_run, &s));
            fprintf(out, "bonsai embed gather + inverse rotation T=%-4zu %8s us\n", eT[ti], FX(s * 1e6, 2));
            fflush(out);
        }
        sx_pipeline_release(p);
        sx_buffer_release(ids);
        bmat_free(&m);
    }
    sx_buffer *bufs[] = {xb, yb, gs, sg};
    for (size_t i = 0; i < COUNT(bufs); i++) sx_buffer_release(bufs[i]);
    return OK;
}

static Err mm_bench(QgenCtx *x, FILE *out) {
    static const struct {
        const char *what;
        uint32_t out, in;
    } shp[2] = {{"mlp gate", 17408, 5120}, {"mlp down", 5120, 17408}};
    enum { M = 2048 };
    sx_buffer *xh, *xf, *yb, *wh;
    TRY(qgen_ctx_halfs(x, (size_t)M * 17408, &xh));
    TRY(qgen_ctx_floats(x, (size_t)M * 17408, -1, 1, &xf));
    TRY(gpu_new_buffer(&x->g, (size_t)M * 17408 * 4, &yb));
    TRY(gpu_new_buffer(&x->g, (size_t)17408 * 5120 * 2, &wh));
    sx_pipeline *dq = NULL, *mmh = NULL;
    const bool accel = gpu_pipeline(&x->g, qmm_mpp_src_b, "mmh_dense", &mmh) == OK;
    for (size_t si = 0; si < 2; si++) {
        BMat m;
        TRY(bmat_new(x, shp[si].out, shp[si].in, &m));
        BonsaiFc fc = {shp[si].in, 1, 1, 1, {shp[si].out, 0, 0}};
        const double flop = 2.0 * M * shp[si].out * (double)shp[si].in;
        TRY(bonsai_pipeline(&x->g, bonsai_src, "bonsai_dq_f16", &fc, &dq));
        static const char *const names[3] = {"bonsai_mmh", "dq_f16+mmh_dense", "bonsai_mmp"};
        for (int kind = 0; kind < 3; kind++) {
            if (kind < 2 && !accel) continue;
            sx_pipeline *p = NULL;
            if (kind == 0) TRY(bonsai_pipeline(&x->g, bonsai_mpp_src, "bonsai_mmh", &fc, &p));
            if (kind == 2) TRY(bonsai_pipeline(&x->g, bonsai_src, "bonsai_mmp", &fc, &p));
            MmRun r = {p, dq, mmh, &m, kind == 2 ? xf : xh, yb, wh, M, kind};
            double s;
            TRY(timed(&x->g, &r, mm_run, &s));
            fprintf(out, "bonsai prompt %-9s %5ux%5u M=%d %-17s %9s us  %6s TFLOP/s  %5s%% of F_f16\n", shp[si].what, shp[si].out,
                    shp[si].in, M, names[kind], FX(s * 1e6, 1), FX(flop / s / 1e12, 2), FX(100 * flop / s / 1e12 / F_F16, 0));
            fflush(out);
            if (p) sx_pipeline_release(p);
        }
        sx_pipeline_release(dq);
        bmat_free(&m);
    }
    if (mmh) sx_pipeline_release(mmh);
    sx_buffer *bufs[] = {xh, xf, yb, wh};
    for (size_t i = 0; i < COUNT(bufs); i++) sx_buffer_release(bufs[i]);
    return OK;
}

// SAETTA_BONSAI_BENCH=mv|had|mm runs one part.
Err bonsai_bench(QgenCtx *x, FILE *out) {
    const char *part = getenv("SAETTA_BONSAI_BENCH");
    if (!part || strcmp(part, "mv") == 0) TRY(mv_bench(x, out));
    if (!part || strcmp(part, "had") == 0) TRY(had_bench(x, out));
    if (!part || strcmp(part, "mm") == 0) TRY(mm_bench(x, out));
    return OK;
}
