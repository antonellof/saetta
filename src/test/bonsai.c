// Ternary Bonsai 2.5 27B kernels (src/bonsai.h) against the scalar f64 references: random
// tensors at unaligned offsets, then the pack's own modules when the pack is on disk
// (SAETTA_BONSAI_PACK, default ~/Models/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit).
#include <math.h>
#include <stdlib.h>

#include "../bonsai.h"
#include "../safetensors.h"
#include "../test.h"
#include "../tolerances.h"

#define BUF(b) gpu_buf_arg(b)
#define NEWBUF(b, n) sx_buffer *b; EXPECT_OK(gpu_new_buffer(&x.g, (n) + 64, &b))

// max |a - b| / max |b|
static double rel_err_d(const float *a, const double *b, size_t n) {
    double m = 0, sc = 1e-300;
    for (size_t i = 0; i < n; i++) sc = fmax(sc, fabs(b[i]));
    for (size_t i = 0; i < n; i++) m = fmax(m, fabs((double)a[i] - b[i]));
    return m / sc;
}

static Err run1(QgenCtx *x, sx_pipeline *p, const sx_arg *a, size_t na, size_t gx, size_t gy, size_t th) {
    Err e = qgen_ctx_run(x, p, a, na, gx, gy, th);
    sx_pipeline_release(p);
    return e;
}

// A module (codes, scales) in GPU buffers at byte offsets shw, shs; host copies of the bytes.
typedef struct {
    size_t out, in;
    uint32_t sh[2];
    sx_buffer *w, *s;
    uint8_t *wh, *sh_; // the tensors' bytes (inside the buffers)
} Mod;

static void mod_free(Mod *m) {
    sx_buffer_release(m->w);
    sx_buffer_release(m->s);
}

static Err mod_alloc(QgenCtx *x, size_t out, size_t in, uint32_t shw, uint32_t shs, Mod *m) {
    *m = (Mod){.out = out, .in = in, .sh = {shw, shs}};
    TRY(gpu_new_buffer(&x->g, out * in / 4 + shw + 64, &m->w));
    TRY(gpu_new_buffer(&x->g, out * (in / BONSAI_GROUP) * 2 + shs + 64, &m->s));
    m->wh = (uint8_t *)sx_buffer_contents(m->w) + shw;
    m->sh_ = (uint8_t *)sx_buffer_contents(m->s) + shs;
    return OK;
}

// Random ternary codes, f16 scales of either sign in [0.005, 0.015).
static Err mod_random(QgenCtx *x, size_t out, size_t in, uint32_t shw, uint32_t shs, Mod *m) {
    TRY(mod_alloc(x, out, in, shw, shs, m));
    const size_t nb = out * in / 4;
    for (size_t i = 0; i < nb; i++) {
        uint8_t o = 0;
        for (int j = 0; j < 4; j++) o |= (uint8_t)((qgen_prng_next(&x->rng) % 3) << (2 * j));
        m->wh[i] = o;
    }
    _Float16 v;
    for (size_t i = 0; i < out * (in / BONSAI_GROUP); i++) {
        const float f = (0.5f + qgen_prng_float(&x->rng)) * 0.01f;
        v = (_Float16)(qgen_prng_boolean(&x->rng) ? f : -f);
        memcpy(m->sh_ + 2 * i, &v, 2);
    }
    return OK;
}

static float *rand_floats(QgenCtx *x, size_t n, float lo, float hi) {
    float *p = ARENA_ARRAY(x->arena, float, n);
    for (size_t i = 0; i < n; i++) p[i] = lo + (hi - lo) * qgen_prng_float(&x->rng);
    return p;
}

static float *rand_signs(QgenCtx *x, size_t n) {
    float *p = ARENA_ARRAY(x->arena, float, n);
    for (size_t i = 0; i < n; i++) p[i] = qgen_prng_boolean(&x->rng) ? 1.0f : -1.0f;
    return p;
}

static Err sign_buf(QgenCtx *x, const float *s, size_t n, sx_buffer **out) {
    TRY(gpu_new_buffer(&x->g, n / 8 + 64, out));
    bonsai_sign_bits(s, n, sx_buffer_contents(*out));
    return OK;
}

static Err float_buf(QgenCtx *x, const float *v, size_t n, sx_buffer **out) {
    TRY(gpu_new_buffer(&x->g, n * 4 + 64, out));
    memcpy(sx_buffer_contents(*out), v, n * 4);
    return OK;
}

// ---- the reference transform against the explicit Sylvester matrix --------------------------

TEST(bonsai_wht_reference) {
    Arena arena = {0};
    QgenPrng rng;
    qgen_prng_init(&rng, 0xb0a5a1);
    double worst = 0;
    for (size_t n = 2; n <= BONSAI_BLOCK; n *= 2) {
        double *v = ARENA_ARRAY(&arena, double, n), *y = ARENA_ARRAY(&arena, double, n);
        for (size_t i = 0; i < n; i++) v[i] = 2.0 * qgen_prng_float(&rng) - 1.0;
        // H[i][j] = (-1)^popcount(i & j) / sqrt(n): the Sylvester matrix in natural order
        double sc = 0;
        for (size_t i = 0; i < n; i++) {
            double acc = 0;
            for (size_t j = 0; j < n; j++) acc += (__builtin_popcountll(i & j) & 1 ? -v[j] : v[j]);
            y[i] = acc / sqrt((double)n);
            sc = fmax(sc, fabs(y[i]));
        }
        bonsai_ref_wht(v, n, n);
        double m = 0;
        for (size_t i = 0; i < n; i++) m = fmax(m, fabs(v[i] - y[i]));
        worst = fmax(worst, m / sc);
    }
    dbg("bonsai reference WHT vs explicit Sylvester matrices (2 .. 1024): %.2e\n", worst);
    EXPECT(worst < TOL_BONSAI_REF_WHT);
    arena_reset(&arena);
}

// ---- rotation ----------------------------------------------------------------------------------

// GPU bonsai_had / bonsai_had_h of T rows against H(s x) / 32 computed as an explicit Sylvester
// matrix product in f64; the group sums against the f64 sums of that product.
static Err check_had(QgenCtx *x, uint32_t in, uint32_t T, double *worst, double *worst_gs, double *worst_h) {
    const float *s = rand_signs(x, in);
    const float *xv = rand_floats(x, (size_t)T * in, -2, 2);
    double *ref = ARENA_ARRAY(x->arena, double, (size_t)T * in);
    for (size_t t = 0; t < T; t++)
        for (size_t b = 0; b < in; b += BONSAI_BLOCK)
            for (size_t i = 0; i < BONSAI_BLOCK; i++) {
                double acc = 0;
                for (size_t j = 0; j < BONSAI_BLOCK; j++) {
                    const double v = (double)s[b + j] * xv[t * in + b + j];
                    acc += __builtin_popcountll(i & j) & 1 ? -v : v;
                }
                ref[t * in + b + i] = acc / 32.0;
            }
    sx_buffer *xb, *sb, *yb, *gb, *hb;
    TRY(float_buf(x, xv, (size_t)T * in, &xb));
    TRY(sign_buf(x, s, in, &sb));
    TRY(gpu_new_buffer(&x->g, (size_t)T * in * 4, &yb));
    TRY(gpu_new_buffer(&x->g, (size_t)T * in / BONSAI_GROUP * 4, &gb));
    TRY(gpu_new_buffer(&x->g, (size_t)T * in * 2, &hb));
    BonsaiFc fc = {in, 1, 1, 1, {0, 0, 0}};
    sx_pipeline *p;
    TRY(bonsai_pipeline(&x->g, bonsai_src, "bonsai_had", &fc, &p));
    sx_arg a[4] = {BUF(xb), BUF(sb), BUF(yb), BUF(gb)};
    TRY(run1(x, p, a, 4, in / BONSAI_BLOCK, T, 32));
    TRY(bonsai_pipeline(&x->g, bonsai_src, "bonsai_had_h", &fc, &p));
    sx_arg ah[3] = {BUF(xb), BUF(sb), BUF(hb)};
    TRY(run1(x, p, ah, 3, in / BONSAI_BLOCK, T, 32));
    const size_t ng = (size_t)T * in / BONSAI_GROUP;
    double *gref = ARENA_ARRAY(x->arena, double, ng);
    for (size_t g = 0; g < ng; g++) {
        double acc = 0;
        for (size_t i = 0; i < BONSAI_GROUP; i++) acc += ref[g * BONSAI_GROUP + i];
        gref[g] = acc;
    }
    *worst = fmax(*worst, rel_err_d(gpu_floats(yb), ref, (size_t)T * in));
    *worst_gs = fmax(*worst_gs, rel_err_d(gpu_floats(gb), gref, ng));
    // half output: within half an f16 ulp of the f32 result (round to nearest)
    const _Float16 *h = sx_buffer_contents(hb);
    const float *y = gpu_floats(yb);
    for (size_t i = 0; i < (size_t)T * in; i++) {
        const double d = fabs((double)h[i] - (double)y[i]), u = fabs((double)(_Float16)y[i]) * 0x1p-11 + 0x1p-25;
        *worst_h = fmax(*worst_h, d / u);
    }
    sx_buffer *bufs[] = {xb, sb, yb, gb, hb};
    for (size_t i = 0; i < COUNT(bufs); i++) sx_buffer_release(bufs[i]);
    return OK;
}

TEST(bonsai_rotation) {
    Arena arena = {0};
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&arena, &x));
    double w = 0, wg = 0, wh = 0;
    static const uint32_t cases[4][2] = {{1024, 1}, {5120, 3}, {6144, 2}, {17408, 1}};
    for (size_t c = 0; c < 4; c++) EXPECT_OK(check_had(&x, cases[c][0], cases[c][1], &w, &wg, &wh));
    dbg("bonsai rotation vs explicit H in f64: %.2e, group sums %.2e, half output %.2f half-ulps\n", w, wg, wh);
    EXPECT(w < TOL_BONSAI_WHT_REL);
    EXPECT(wg < TOL_BONSAI_WHT_REL);
    EXPECT(wh <= 1.0);
    arena_reset(&arena);
}

// ---- decode matvec -----------------------------------------------------------------------------

// The matrices of fc (random or given) against f64: x random, xs its group sums (f32 of the f64
// sum), y_k = W_k x. Returns the worst relative error.
static Err check_mv(QgenCtx *x, const BonsaiFc *fc, Mod *mods, size_t nm, const float *xv, double *worst) {
    const uint32_t in = fc->in, T = fc->T, ng = in / BONSAI_GROUP;
    float *xs = ARENA_ARRAY(x->arena, float, (size_t)T * ng);
    for (size_t t = 0; t < T; t++)
        for (size_t g = 0; g < ng; g++) {
            double acc = 0;
            for (size_t i = 0; i < BONSAI_GROUP; i++) acc += xv[t * in + g * BONSAI_GROUP + i];
            xs[t * ng + g] = (float)acc;
        }
    sx_buffer *xb, *xsb, *yb[3];
    TRY(float_buf(x, xv, (size_t)T * in, &xb));
    TRY(float_buf(x, xs, (size_t)T * ng, &xsb));
    uint32_t sh[6] = {0};
    sx_arg a[12];
    for (size_t k = 0; k < 3; k++) {
        const Mod *m = &mods[k < nm ? k : 0];
        TRY(gpu_new_buffer(&x->g, (size_t)T * (fc->n[k] ? fc->n[k] : 1) * 4, &yb[k]));
        a[2 * k] = BUF(m->w);
        a[2 * k + 1] = BUF(m->s);
        sh[2 * k] = m->sh[0];
        sh[2 * k + 1] = m->sh[1];
        a[8 + k] = BUF(yb[k]);
    }
    a[6] = BUF(xb);
    a[7] = BUF(xsb);
    a[11] = gpu_bytes_arg(sh, sizeof sh);
    sx_pipeline *p;
    TRY(bonsai_pipeline(&x->g, bonsai_src, bonsai_mv_kernel(fc), fc, &p));
    TRY(run1(x, p, a, 12, bonsai_mv_groups(fc), 1, bonsai_mv_threads(fc)));
    double *xd = ARENA_ARRAY(x->arena, double, in);
    for (size_t k = 0; k < nm; k++) {
        const size_t N = fc->n[k];
        double *ref = ARENA_ARRAY(x->arena, double, (size_t)T * N), *yr = ARENA_ARRAY(x->arena, double, N);
        for (size_t t = 0; t < T; t++) {
            for (size_t i = 0; i < in; i++) xd[i] = xv[t * in + i];
            bonsai_ref_matvec(mods[k].wh, mods[k].sh_, in, N, xd, yr);
            memcpy(ref + t * N, yr, N * sizeof *yr);
        }
        const double e = rel_err_d(gpu_floats(yb[k]), ref, (size_t)T * N);
        if (!(e < TOL_BONSAI_MV_REL))
            dbg("bonsai_mv in %u T %u R %u nsg %u matrix %zu (%zu rows): %.2e\n", in, T, fc->R, fc->nsg, k, N, e);
        *worst = fmax(*worst, e);
    }
    for (int k = 0; k < 3; k++) sx_buffer_release(yb[k]);
    sx_buffer_release(xb);
    sx_buffer_release(xsb);
    return OK;
}

TEST(bonsai_mv_random) {
    Arena arena = {0};
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&arena, &x));
    double worst = 0;
    // shapes: one matrix with ragged rows, three matrices sharing the input, the 17408 input
    static const struct {
        uint32_t in, n[3];
    } shp[3] = {{1024, {72, 0, 0}}, {2048, {40, 8, 24}}, {17408, {20, 0, 0}}};
    static const uint32_t tiles[6][2] = {{1, 1}, {2, 2}, {4, 2}, {8, 1}, {2, 4}, {0, 4}};
    size_t ci = 0;
    for (size_t si = 0; si < 3; si++) {
        Mod m[3];
        size_t nm = 0;
        for (size_t k = 0; k < 3; k++)
            if (shp[si].n[k]) {
                // codes at every byte shift 0..3 (and the pack's 6), scales at even shifts
                const uint32_t shw = (uint32_t)((ci * 3 + k * 5) % 8), shs = 2 * (uint32_t)((ci + k) % 4);
                EXPECT_OK(mod_random(&x, shp[si].n[k], shp[si].in, shw, shs, &m[k]));
                nm++;
            }
        for (uint32_t T = 1; T <= BONSAI_MAX_T; T++) {
            const float *xv = rand_floats(&x, (size_t)T * shp[si].in, -1, 1);
            for (size_t ti = 0; ti < 6 && (T == 1 || T == 3 || T == 8 || ti == 5); ti++, ci++) {
                BonsaiFc fc = {shp[si].in, T, tiles[ti][0], tiles[ti][1], {shp[si].n[0], shp[si].n[1], shp[si].n[2]}};
                EXPECT_OK(check_mv(&x, &fc, m, nm, xv, &worst));
            }
            BonsaiFc fc = bonsai_mv_fc(shp[si].in, T, shp[si].n[0], shp[si].n[1], shp[si].n[2]);
            EXPECT_OK(check_mv(&x, &fc, m, nm, xv, &worst));
        }
        for (size_t k = 0; k < nm; k++) mod_free(&m[k]);
    }
    dbg("bonsai_mv random: worst %.2e\n", worst);
    EXPECT(worst < TOL_BONSAI_MV_REL);
    arena_reset(&arena);
}

// ---- embedding gather ---------------------------------------------------------------------------

static Err check_embed(QgenCtx *x, const Mod *m, const float *s, const uint32_t *ids, uint32_t T, double *worst) {
    const uint32_t in = (uint32_t)m->in;
    sx_buffer *ib, *sb, *yb;
    TRY(gpu_new_buffer(&x->g, T * 4, &ib));
    memcpy(sx_buffer_contents(ib), ids, T * 4);
    TRY(sign_buf(x, s, in, &sb));
    TRY(gpu_new_buffer(&x->g, (size_t)T * in * 4, &yb));
    BonsaiFc fc = {in, 1, 1, 1, {0, 0, 0}};
    sx_pipeline *p;
    TRY(bonsai_pipeline(&x->g, bonsai_src, "bonsai_embed", &fc, &p));
    sx_arg a[6] = {BUF(m->w), BUF(m->s), BUF(ib), BUF(sb), BUF(yb), gpu_bytes_arg(m->sh, 8)};
    TRY(run1(x, p, a, 6, in / BONSAI_BLOCK, T, 32));
    double *r = ARENA_ARRAY(x->arena, double, in), *e = ARENA_ARRAY(x->arena, double, in);
    for (size_t t = 0; t < T; t++) {
        bonsai_ref_deq_row(m->wh, m->sh_, NULL, in, ids[t], r);
        bonsai_ref_unrotate(s, r, in, e);
        *worst = fmax(*worst, rel_err_d(gpu_floats(yb) + t * in, e, in));
    }
    sx_buffer_release(ib);
    sx_buffer_release(sb);
    sx_buffer_release(yb);
    return OK;
}

// ---- dequantization (bit-exact) and the prompt matmuls -------------------------------------------

// bonsai_dq_f16 equal, bit for bit, to the reference dequantization (bi: the pack's biases, or
// NULL for -scale) of rows [0, N).
static Err check_dq(QgenCtx *x, const Mod *m, size_t N, const uint8_t *bi, size_t *bad) {
    sx_buffer *wb;
    TRY(gpu_new_buffer(&x->g, N * m->in * 2, &wb));
    BonsaiFc fc = {(uint32_t)m->in, 1, 1, 1, {(uint32_t)N, 0, 0}};
    sx_pipeline *p;
    TRY(bonsai_pipeline(&x->g, bonsai_src, "bonsai_dq_f16", &fc, &p));
    sx_arg a[4] = {BUF(m->w), BUF(m->s), BUF(wb), gpu_bytes_arg(m->sh, 8)};
    TRY(run1(x, p, a, 4, (N * m->in / 16 + 255) / 256, 1, 256));
    const _Float16 *h = sx_buffer_contents(wb);
    double *r = ARENA_ARRAY(x->arena, double, m->in);
    for (size_t row = 0; row < N; row++) {
        bonsai_ref_deq_row(m->wh, m->sh_, bi, m->in, row, r);
        for (size_t i = 0; i < m->in; i++) {
            const double g = (double)h[row * m->in + i];
            if (!(g == r[i])) (*bad)++; // values: s * (1 - 1) is -0 for a negative s, q * s + b is +0
        }
    }
    sx_buffer_release(wb);
    return OK;
}

// Rows [0, N) of m times X (T rows, rounded to half as the kernels do) against f64. accel: the
// tensor-op kernel (bonsai_mmh, half X) else the plain one (bonsai_mmp, f32 X). Skipped (*ran =
// false) when the accelerator kernel is not available.
static Err check_mm(QgenCtx *x, const Mod *m, size_t N, uint32_t T, bool accel, double *worst, bool *ran) {
    const size_t in = m->in;
    const float *xv = rand_floats(x, (size_t)T * in, -1, 1);
    sx_buffer *xb, *yb;
    TRY(gpu_new_buffer(&x->g, (size_t)T * in * 4 + 64, &xb));
    TRY(gpu_new_buffer(&x->g, (size_t)T * N * 4, &yb));
    double *xr = ARENA_ARRAY(x->arena, double, (size_t)T * in);
    for (size_t i = 0; i < (size_t)T * in; i++) xr[i] = (double)(_Float16)xv[i];
    if (accel) {
        _Float16 *hp = sx_buffer_contents(xb);
        for (size_t i = 0; i < (size_t)T * in; i++) hp[i] = (_Float16)xv[i];
    } else {
        memcpy(sx_buffer_contents(xb), xv, (size_t)T * in * 4);
    }
    BonsaiFc fc = {(uint32_t)in, 1, 1, 1, {(uint32_t)N, 0, 0}};
    sx_pipeline *p;
    Err e = bonsai_pipeline(&x->g, accel ? bonsai_mpp_src : bonsai_src, accel ? "bonsai_mmh" : "bonsai_mmp", &fc, &p);
    if (e && accel && strcmp(e, "AccelDisabled") == 0) {
        *ran = false;
        sx_buffer_release(xb);
        sx_buffer_release(yb);
        return OK;
    }
    TRY(e);
    sx_arg a[6] = {BUF(m->w), BUF(m->s), BUF(xb), BUF(yb), gpu_u32_arg(&T), gpu_bytes_arg(m->sh, 8)};
    TRY(run1(x, p, a, 6, (N + 63) / 64, accel ? (T + 63) / 64 : (T + 31) / 32, 128));
    double *ref = ARENA_ARRAY(x->arena, double, (size_t)T * N), *yr = ARENA_ARRAY(x->arena, double, N);
    for (size_t t = 0; t < T; t++) {
        bonsai_ref_matvec(m->wh, m->sh_, in, N, xr + t * in, yr);
        memcpy(ref + t * N, yr, N * sizeof *yr);
    }
    *worst = fmax(*worst, rel_err_d(gpu_floats(yb), ref, (size_t)T * N));
    *ran = true;
    sx_buffer_release(xb);
    sx_buffer_release(yb);
    return OK;
}

TEST(bonsai_dq_embed_mm_random) {
    Arena arena = {0};
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&arena, &x));
    Mod m;
    EXPECT_OK(mod_random(&x, 200, 5120, 6, 6, &m));
    size_t bad = 0;
    EXPECT_OK(check_dq(&x, &m, 200, NULL, &bad));
    EXPECT_EQ(bad, 0);
    double we = 0;
    const uint32_t ids[5] = {0, 199, 17, 3, 17};
    EXPECT_OK(check_embed(&x, &m, rand_signs(&x, 5120), ids, 5, &we));
    double wa = 0, wp = 0;
    bool ra = false, rp = false;
    static const uint32_t Ts[3] = {16, 77, 128};
    for (size_t i = 0; i < 3; i++) {
        EXPECT_OK(check_mm(&x, &m, 200, Ts[i], true, &wa, &ra));
        EXPECT_OK(check_mm(&x, &m, 136, Ts[i], false, &wp, &rp));
    }
    mod_free(&m);
    dbg("bonsai random: dq exact, embed %.2e, mmh %.2e%s, mmp %.2e\n", we, wa, ra ? "" : " (no accelerators)", wp);
    EXPECT(we < TOL_BONSAI_WHT_REL);
    EXPECT(wa < TOL_BONSAI_MM_REL);
    EXPECT(wp < TOL_BONSAI_MM_REL);
    arena_reset(&arena);
}

// ---- the pack's own modules ------------------------------------------------------------------------

typedef struct {
    const uint8_t *map;
    size_t len;
    StrMap t;
} Pk;

static const TensorInfo *pk_get(const Pk *p, const char *name) {
    void **v = strmap_get(&p->t, str(name));
    return v ? *v : NULL;
}

// Module `name` rows [0, N) (0 = all) into GPU buffers at the pack's own offsets mod 16.
static Err pk_mod(QgenCtx *x, const Pk *p, const char *name, size_t N, Mod *m, const uint8_t **biases) {
    char k[256];
    snprintf(k, sizeof k, "%s.weight", name);
    const TensorInfo *w = pk_get(p, k);
    snprintf(k, sizeof k, "%s.scales", name);
    const TensorInfo *s = pk_get(p, k);
    snprintf(k, sizeof k, "%s.biases", name);
    const TensorInfo *b = pk_get(p, k);
    if (!w || !s || !b || w->dtype != DTYPE_U32 || s->dtype != DTYPE_F16) return "BadTensor";
    const size_t out = N ? N : w->shape[0], in = w->shape[1] * 16;
    TRY(mod_alloc(x, out, in, (uint32_t)(w->offset % 16), (uint32_t)(s->offset % 16), m));
    memcpy(m->wh, p->map + w->offset, out * in / 4);
    memcpy(m->sh_, p->map + s->offset, out * (in / BONSAI_GROUP) * 2);
    *biases = p->map + b->offset;
    return OK;
}

static float *pk_signs(QgenCtx *x, const Pk *p, const char *name, size_t n) {
    char k[256];
    snprintf(k, sizeof k, "%s.signs", name);
    const TensorInfo *t = pk_get(p, k);
    if (!t || t->dtype != DTYPE_F32 || tensor_numel(t) != n) return NULL;
    float *s = ARENA_ARRAY(x->arena, float, n);
    memcpy(s, p->map + t->offset, n * 4);
    return s;
}

// The real chain of one linear: x (T rows, unrotated) -> bonsai_had (the module's signs) ->
// bonsai_mv, against the oracle's lin(): rotate in f64, then W (with the pack's biases) in f64.
static Err check_real_linear(QgenCtx *x, const Pk *p, const char *const *names, size_t nm, uint32_t T, double *worst) {
    Mod m[3];
    const uint8_t *bi[3];
    float *s = NULL;
    uint32_t n[3] = {0, 0, 0};
    for (size_t k = 0; k < nm; k++) {
        TRY(pk_mod(x, p, names[k], 0, &m[k], &bi[k]));
        n[k] = (uint32_t)m[k].out;
        float *sk = pk_signs(x, p, names[k], m[k].in);
        if (!sk) return "BadSigns";
        if (s && memcmp(s, sk, m[k].in * 4) != 0) return "SignsDiffer"; // a shared rotation
        s = sk;
    }
    const uint32_t in = (uint32_t)m[0].in;
    // inputs of an RMSNorm output's size: N(0, 1)-like values with a few large ones
    float *xv = ARENA_ARRAY(x->arena, float, (size_t)T * in);
    for (size_t i = 0; i < (size_t)T * in; i++) {
        const float u = qgen_prng_float(&x->rng) * 2 - 1;
        xv[i] = u * (qgen_prng_next(&x->rng) % 97 == 0 ? 20.0f : 1.5f);
    }
    sx_buffer *xb, *sb, *rb, *gb, *yb[3];
    TRY(float_buf(x, xv, (size_t)T * in, &xb));
    TRY(sign_buf(x, s, in, &sb));
    TRY(gpu_new_buffer(&x->g, (size_t)T * in * 4, &rb));
    TRY(gpu_new_buffer(&x->g, (size_t)T * in / BONSAI_GROUP * 4, &gb));
    BonsaiFc hf = {in, 1, 1, 1, {0, 0, 0}};
    sx_pipeline *ph;
    TRY(bonsai_pipeline(&x->g, bonsai_src, "bonsai_had", &hf, &ph));
    BonsaiFc fc = bonsai_mv_fc(in, T, n[0], n[1], n[2]);
    sx_pipeline *pm;
    TRY(bonsai_pipeline(&x->g, bonsai_src, bonsai_mv_kernel(&fc), &fc, &pm));
    uint32_t sh[6] = {0};
    sx_arg a[12];
    for (size_t k = 0; k < 3; k++) {
        const Mod *mk = &m[k < nm ? k : 0];
        TRY(gpu_new_buffer(&x->g, (size_t)T * (n[k] ? n[k] : 1) * 4, &yb[k]));
        a[2 * k] = BUF(mk->w), a[2 * k + 1] = BUF(mk->s), a[8 + k] = BUF(yb[k]);
        sh[2 * k] = mk->sh[0], sh[2 * k + 1] = mk->sh[1];
    }
    a[6] = BUF(rb), a[7] = BUF(gb), a[11] = gpu_bytes_arg(sh, sizeof sh);
    sx_arg ah[4] = {BUF(xb), BUF(sb), BUF(rb), BUF(gb)};
    sx_cmd *cmd = sx_cmd_begin(x->g.dev);
    if (!cmd) return "DispatchFailed";
    sx_cmd_dispatch(cmd, ph, ah, 4, in / BONSAI_BLOCK, T, 32);
    sx_cmd_dispatch(cmd, pm, a, 12, bonsai_mv_groups(&fc), 1, bonsai_mv_threads(&fc));
    char err[256];
    if (sx_cmd_finish(cmd, err, sizeof err) != 0) return "DispatchFailed";
    sx_pipeline_release(ph);
    sx_pipeline_release(pm);
    double *xd = ARENA_ARRAY(x->arena, double, in), *xr = ARENA_ARRAY(x->arena, double, (size_t)T * in);
    for (size_t t = 0; t < T; t++) {
        for (size_t i = 0; i < in; i++) xd[i] = xv[t * in + i];
        bonsai_ref_rotate(s, xd, in, xr + t * in);
    }
    double *wr = ARENA_ARRAY(x->arena, double, in);
    for (size_t k = 0; k < nm; k++) {
        const size_t N = n[k];
        double *ref = ARENA_ARRAY(x->arena, double, (size_t)T * N);
        for (size_t r = 0; r < N; r++) {
            bonsai_ref_deq_row(m[k].wh, m[k].sh_, bi[k], in, r, wr); // the oracle's dequantization, with the biases
            for (size_t t = 0; t < T; t++) {
                double acc = 0;
                for (size_t i = 0; i < in; i++) acc += wr[i] * xr[t * in + i];
                ref[t * N + r] = acc;
            }
        }
        const double e = rel_err_d(gpu_floats(yb[k]), ref, (size_t)T * N);
        dbg("bonsai real %s T=%u: %.2e\n", names[k], T, e);
        *worst = fmax(*worst, e);
    }
    for (size_t k = 0; k < 3; k++) sx_buffer_release(yb[k]);
    for (size_t k = 0; k < nm; k++) mod_free(&m[k]);
    sx_buffer *bufs[] = {xb, sb, rb, gb};
    for (size_t i = 0; i < COUNT(bufs); i++) sx_buffer_release(bufs[i]);
    return OK;
}

static bool pk_open(Arena *a, Pk *p) {
    const char *dir = getenv("SAETTA_BONSAI_PACK");
    char path[1024];
    if (dir) snprintf(path, sizeof path, "%s/model.safetensors", dir);
    else snprintf(path, sizeof path, "%s/Models/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit/model.safetensors", getenv("HOME"));
    *p = (Pk){0};
    p->map = sx_map_file(path, &p->len);
    if (!p->map) return false;
    if (safetensors_parse(a, p->map, p->len, 0, &p->t)) {
        sx_unmap_file(p->map, p->len);
        return false;
    }
    return true;
}

#define PRE "language_model.model."

TEST(bonsai_real_modules) {
    Arena arena = {0};
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&arena, &x));
    Pk p;
    if (!pk_open(&arena, &p)) SKIP("no Ternary Bonsai pack (SAETTA_BONSAI_PACK)");
    // 1. dequantization bit-exact against the oracle's (codes * scale + biases from the pack) on
    // 64 rows of every kind of module, and biases == -scales on those rows
    static const char *const kinds[] = {PRE "embed_tokens", "language_model.lm_head", PRE "layers.3.self_attn.q_proj",
                                        PRE "layers.3.self_attn.o_proj", PRE "layers.0.linear_attn.in_proj_qkv",
                                        PRE "layers.0.linear_attn.out_proj", PRE "layers.0.mlp.down_proj"};
    size_t bad = 0;
    for (size_t i = 0; i < COUNT(kinds); i++) {
        Mod m;
        const uint8_t *bi;
        EXPECT_OK(pk_mod(&x, &p, kinds[i], 64, &m, &bi));
        EXPECT_OK(check_dq(&x, &m, 64, bi, &bad));
        for (size_t g = 0; g < 64 * (m.in / BONSAI_GROUP); g++) EXPECT(bonsai_f16(bi, g) == -bonsai_f16(m.sh_, g));
        mod_free(&m);
    }
    EXPECT_EQ(bad, 0);
    // 2. the embedding gather with the inverse rotation, 6 rows (first, last, random)
    double we = 0;
    {
        Mod m;
        const uint8_t *bi;
        EXPECT_OK(pk_mod(&x, &p, PRE "embed_tokens", 0, &m, &bi));
        const float *s = pk_signs(&x, &p, PRE "embed_tokens", 5120);
        EXPECT(s != NULL);
        const uint32_t ids[6] = {0, 248319, 9707, 248045, 151643, 12};
        EXPECT_OK(check_embed(&x, &m, s, ids, 6, &we));
        mod_free(&m);
    }
    // 3. rotation + decode matvec on the linears of a GDN layer, an attention layer and the MLP
    double wm = 0;
    static const char *const g_in[2] = {PRE "layers.0.linear_attn.in_proj_qkv", PRE "layers.0.linear_attn.in_proj_z"};
    static const char *const a_in[3] = {PRE "layers.3.self_attn.q_proj", PRE "layers.3.self_attn.k_proj", PRE "layers.3.self_attn.v_proj"};
    static const char *const gu[2] = {PRE "layers.5.mlp.gate_proj", PRE "layers.5.mlp.up_proj"};
    static const char *const one[3] = {PRE "layers.0.linear_attn.out_proj", PRE "layers.3.self_attn.o_proj", PRE "layers.5.mlp.down_proj"};
    EXPECT_OK(check_real_linear(&x, &p, g_in, 2, 2, &wm));
    EXPECT_OK(check_real_linear(&x, &p, a_in, 3, 1, &wm));
    EXPECT_OK(check_real_linear(&x, &p, gu, 2, 1, &wm));
    for (size_t i = 0; i < 3; i++) EXPECT_OK(check_real_linear(&x, &p, &one[i], 1, i == 2 ? 8 : 3, &wm));
    // 4. prompt matmuls on 136 rows of real modules (5120 and 17408 inputs)
    double wa = 0, wp = 0;
    bool ra = false, rp = false;
    static const char *const mm[2] = {PRE "layers.5.mlp.gate_proj", PRE "layers.5.mlp.down_proj"};
    for (size_t i = 0; i < 2; i++) {
        Mod m;
        const uint8_t *bi;
        EXPECT_OK(pk_mod(&x, &p, mm[i], 136, &m, &bi));
        EXPECT_OK(check_mm(&x, &m, 136, 70, true, &wa, &ra));
        EXPECT_OK(check_mm(&x, &m, 136, 70, false, &wp, &rp));
        mod_free(&m);
    }
    dbg("bonsai real: dq exact (%zu module kinds), embed %.2e, had+mv %.2e, mmh %.2e%s, mmp %.2e\n", COUNT(kinds), we, wm, wa,
        ra ? "" : " (no accelerators)", wp);
    EXPECT(we < TOL_BONSAI_WHT_REL);
    EXPECT(wm < TOL_BONSAI_MV_REL);
    EXPECT(wa < TOL_BONSAI_MM_REL);
    EXPECT(wp < TOL_BONSAI_MM_REL);
    sx_unmap_file(p.map, p.len);
    arena_reset(&arena);
}
