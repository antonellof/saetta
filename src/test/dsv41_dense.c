// DeepSeek-V4.1 Q5_K / Q8_0 dense linears (src/kernels/dsv41_dense*.metal) against the scalar
// references (src/dsv41_ref_dense.c): on random blocks with no pack, and on the real tensors of
// DeepSeek-V4.1-Flash GSQ-RCO Coder when it is on disk (SAETTA_DSV41_PACK, default
// ~/Models/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF; skipped otherwise).
//   dequantization (the row gather): bit for bit;
//   decode matvecs (every pass, K-split and paired variant): against f64, TOL_DSV41_DENSE_MV_REL;
//   prompt matmuls (tensor ops and simdgroup): against the f64 sum of the same half products,
//   TOL_DSV41_DENSE_MM_REL, and against the exact f64 linear, TOL_DSV41_DENSE_MM_HALF_REL.
#include <math.h>
#include <stdlib.h>
#include <sys/stat.h>

#include "../dsv41_dense.h"
#include "../dsv41_ref_dense.h"
#include "../gguf_pack.h"
#include "../qgen.h"
#include "../test.h"
#include "../tolerances.h"

static uint32_t rnd(QgenPrng *r, uint32_t n) { return (uint32_t)(qgen_prng_next(r) % n); }

static void put_half(uint8_t *p, float v) {
    _Float16 h = (_Float16)v;
    memcpy(p, &h, 2);
}

// Random blocks: every code bit pattern, scales of either sign 2^-14 .. 2^-4 (some subnormal
// halves), dmin likewise.
static void fill_blocks(QgenPrng *r, DType dt, uint8_t *w, size_t nbytes) {
    qgen_prng_bytes(r, w, nbytes);
    const size_t bb = dtype_block_bytes(dt);
    for (size_t o = 0; o < nbytes; o += bb) {
        const float s = (rnd(r, 2) ? 1.0f : -1.0f) * ldexpf(1.0f + qgen_prng_float(r), -(int)rnd(r, 11) - 4);
        put_half(w + o, rnd(r, 64) == 0 ? ldexpf((float)rnd(r, 1024), -24) : s);
        if (dt == DTYPE_Q5_K) put_half(w + o + 2, ldexpf(1.0f + qgen_prng_float(r), -(int)rnd(r, 11) - 6));
    }
}

typedef struct {
    sx_buffer *buf;
    Dsv41Lin l;
} RandW;

static Err rand_w(QgenCtx *x, DType dt, uint32_t N, uint32_t K, RandW *o) {
    const size_t nb = (size_t)N * dsv41_row_bytes(dt, K);
    TRY(gpu_new_buffer(&x->g, nb + 64, &o->buf));
    fill_blocks(&x->rng, dt, sx_buffer_contents(o->buf), nb);
    o->l = (Dsv41Lin){gpu_buf_arg(o->buf), dt, N, K};
    return OK;
}

static const uint8_t *lin_bytes(const Dsv41Lin *l) {
    return (const uint8_t *)sx_buffer_contents(l->w.buffer) + l->w.offset;
}

static Err finish(sx_cmd *c) {
    char err[512];
    if (sx_cmd_finish(c, err, sizeof err) != 0) {
        dbg("dispatch: %s\n", err);
        return "DispatchFailed";
    }
    return OK;
}

// max |y - ref| / max |ref| over rows [0, N) step `step` of each of T rows (y floats, ref doubles).
static double rel_err(const float *y, size_t ldy, const double *ref, size_t ldr, size_t T, size_t N, size_t step) {
    double worst = 0;
    for (size_t t = 0; t < T; t++) {
        double m = 1e-300, d = 0;
        for (size_t n = 0; n < N; n += step) m = fmax(m, fabs(ref[t * ldr + n]));
        for (size_t n = 0; n < N; n += step) d = fmax(d, fabs((double)y[t * ldy + n] - ref[t * ldr + n]));
        worst = fmax(worst, d / m);
    }
    return worst;
}

static void fill_x(QgenPrng *r, float *x, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] = (qgen_prng_float(r) * 2 - 1) * (rnd(r, 32) == 0 ? 8.0f : 1.0f);
}

// ---- dequantization -----------------------------------------------------------------------------

// The row gather of rows ids (T of them) of l against dsv41_ref_dequant_row, bit for bit.
static Err check_gather(QgenCtx *x, Gpu *g, const Dsv41DensePipes *p, const Dsv41Lin *l, const uint8_t *wbytes,
                        const int32_t *ids, uint32_t T, size_t *nbad) {
    sx_buffer *ib, *yb;
    TRY(gpu_new_buffer(g, T * 4, &ib));
    TRY(gpu_new_buffer(g, (size_t)T * l->in * 4, &yb));
    memcpy(sx_buffer_contents(ib), ids, T * 4);
    sx_cmd *c = sx_cmd_begin(g->dev);
    dsv41_encode_gather(p, c, l, gpu_buf_arg(ib), gpu_buf_arg(yb), l->in, T);
    Err e = finish(c);
    float *ref = malloc((size_t)l->in * 4);
    const size_t rb = dsv41_row_bytes(l->dtype, l->in);
    for (uint32_t t = 0; !e && t < T; t++) {
        dsv41_ref_dequant_row(l->dtype, wbytes + (size_t)ids[t] * rb, l->in, ref);
        const float *y = gpu_floats(yb) + (size_t)t * l->in;
        for (uint32_t k = 0; k < l->in; k++)
            if (memcmp(&y[k], &ref[k], 4) != 0) {
                if (*nbad < 4) dbg("gather row %d k %u: GPU %a, reference %a\n", ids[t], k, (double)y[k], (double)ref[k]);
                (*nbad)++;
            }
    }
    (void)x;
    free(ref);
    sx_buffer_release(ib);
    sx_buffer_release(yb);
    return e;
}

TEST(dsv41_dense_dequant_bit_exact) {
    Arena a = {0};
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&a, &x));
    Dsv41DensePipes p;
    EXPECT_OK(dsv41_dense_init(&x.g, &p));
    static const DType dts[2] = {DTYPE_Q8_0, DTYPE_Q5_K};
    for (int i = 0; i < 2; i++) {
        RandW w;
        EXPECT_OK(rand_w(&x, dts[i], 256, 2048, &w));
        int32_t ids[256];
        for (int t = 0; t < 256; t++) ids[t] = (int32_t)((t * 97 + 13) % 256);
        size_t bad = 0;
        EXPECT_OK(check_gather(&x, &x.g, &p, &w.l, lin_bytes(&w.l), ids, 256, &bad));
        dbg("dequant %s: 256 x 2048 random values, %zu differ\n", dtype_name(dts[i]), bad);
        sx_buffer_release(w.buf);
        EXPECT_EQ(bad, 0);
    }
    arena_reset(&a);
}

// ---- decode matvecs -----------------------------------------------------------------------------

// One single (grouped when groups > 1) matvec on x [T][groups * K] against the f64 reference on
// rows step apart.
static Err check_mv(Gpu *g, const Dsv41DensePipes *p, const Dsv41Lin *l, const uint8_t *wb, uint32_t groups,
                    sx_buffer *xb, uint32_t T, size_t step, double *worst) {
    const uint32_t N = l->out, K = l->in, ldx = groups * K, rpg = N / groups;
    sx_buffer *yb;
    TRY(gpu_new_buffer(g, (size_t)T * N * 4, &yb));
    sx_cmd *c = sx_cmd_begin(g->dev);
    dsv41_encode_mv(p, c, l, gpu_buf_arg(xb), ldx, rpg, gpu_buf_arg(yb), N, T);
    Err e = finish(c);
    if (!e) {
        double *ref = calloc((size_t)T * N, sizeof *ref);
        float *scr = malloc((size_t)K * 4);
        for (uint32_t n = 0; n < N; n += (uint32_t)step)
            dsv41_ref_linear(l->dtype, wb, N, K, rpg, gpu_floats(xb), ldx, T, n, n + 1, ref, N, scr);
        *worst = fmax(*worst, rel_err(gpu_floats(yb), N, ref, N, T, N, step));
        free(ref);
        free(scr);
    }
    sx_buffer_release(yb);
    return e;
}

static Err check_dual(Gpu *g, const Dsv41DensePipes *p, const Dsv41Lin *a, const uint8_t *wa, const Dsv41Lin *b,
                      const uint8_t *wbb, sx_buffer *xb, uint32_t T, double *worst) {
    const uint32_t K = a->in;
    sx_buffer *ya, *yb;
    TRY(gpu_new_buffer(g, (size_t)T * a->out * 4, &ya));
    TRY(gpu_new_buffer(g, (size_t)T * b->out * 4, &yb));
    sx_cmd *c = sx_cmd_begin(g->dev);
    dsv41_encode_mv_dual(p, c, a, b, gpu_buf_arg(xb), K, gpu_buf_arg(ya), a->out, gpu_buf_arg(yb), b->out, T);
    Err e = finish(c);
    if (!e) {
        double *ref = calloc((size_t)T * (a->out + b->out), sizeof *ref);
        float *scr = malloc((size_t)K * 4);
        dsv41_ref_linear(a->dtype, wa, a->out, K, a->out, gpu_floats(xb), K, T, 0, a->out, ref, a->out, scr);
        *worst = fmax(*worst, rel_err(gpu_floats(ya), a->out, ref, a->out, T, a->out, 1));
        dsv41_ref_linear(b->dtype, wbb, b->out, K, b->out, gpu_floats(xb), K, T, 0, b->out, ref, b->out, scr);
        *worst = fmax(*worst, rel_err(gpu_floats(yb), b->out, ref, b->out, T, b->out, 1));
        free(ref);
        free(scr);
    }
    sx_buffer_release(ya);
    sx_buffer_release(yb);
    return e;
}

// lim < 0: a quarter of the largest |gate| output (random blocks give outputs in the thousands,
// where a clamp at 10 would shrink h far below the scale of the f32 error of g and u).
static Err check_gateup(Gpu *g, const Dsv41DensePipes *p, const Dsv41Lin *gt, const uint8_t *wg, const Dsv41Lin *up,
                        const uint8_t *wu, float lim, sx_buffer *xb, uint32_t T, double *worst) {
    const uint32_t N = gt->out, K = gt->in;
    double *rg = calloc((size_t)T * N, sizeof *rg), *ru = calloc((size_t)T * N, sizeof *ru);
    float *scr = malloc((size_t)K * 4);
    dsv41_ref_linear(gt->dtype, wg, N, K, N, gpu_floats(xb), K, T, 0, N, rg, N, scr);
    dsv41_ref_linear(up->dtype, wu, N, K, N, gpu_floats(xb), K, T, 0, N, ru, N, scr);
    if (lim < 0) {
        double m = 0;
        for (size_t i = 0; i < (size_t)T * N; i++) m = fmax(m, fabs(rg[i]));
        lim = (float)(m / 4);
    }
    for (size_t i = 0; i < (size_t)T * N; i++) rg[i] = dsv41_ref_swiglu(rg[i], ru[i], lim);
    sx_buffer *hb;
    Err e = gpu_new_buffer(g, (size_t)T * N * 4, &hb);
    if (!e) {
        sx_cmd *c = sx_cmd_begin(g->dev);
        dsv41_encode_mv_gateup(p, c, gt, up, lim, gpu_buf_arg(xb), K, gpu_buf_arg(hb), N, T);
        e = finish(c);
        if (!e) *worst = fmax(*worst, rel_err(gpu_floats(hb), N, rg, N, T, N, 1));
        sx_buffer_release(hb);
    }
    free(rg);
    free(ru);
    free(scr);
    return e;
}

static const uint32_t Ts[] = {1, 2, 3, 5, 8, 11};

TEST(dsv41_dense_matvec_random) {
    Arena a = {0};
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&a, &x));
    Dsv41DensePipes p;
    EXPECT_OK(dsv41_dense_init(&x.g, &p));
    sx_buffer *xb;
    EXPECT_OK(gpu_new_buffer(&x.g, (size_t)11 * 8 * 1280 * 4, &xb));
    fill_x(&x.rng, gpu_floats(xb), (size_t)11 * 8 * 1280);
    static const DType dts[2] = {DTYPE_Q8_0, DTYPE_Q5_K};
    double worst[2] = {0, 0};
    for (int i = 0; i < 2; i++) {
        // plain (K 5120 and 1280: one step), grouped (8 groups of 64 rows over 1280 inputs),
        // dual (448 + 64 rows), gate-up with the clamp and without
        RandW w0, w1, wgp, wd, wg, wu;
        EXPECT_OK(rand_w(&x, dts[i], 192, 5120, &w0));
        EXPECT_OK(rand_w(&x, dts[i], 256, 1280, &w1));
        EXPECT_OK(rand_w(&x, dts[i], 512, 1280, &wgp));
        EXPECT_OK(rand_w(&x, dts[i], 64, 5120, &wd));
        EXPECT_OK(rand_w(&x, dts[i], 128, 5120, &wg));
        EXPECT_OK(rand_w(&x, dts[i], 128, 5120, &wu));
        for (uint32_t ks = 0; ks <= 4; ks = ks ? ks * 2 : 1) {
            dsv41_dense_force_ks(ks);
            for (size_t ti = 0; ti < COUNT(Ts); ti++) {
                const uint32_t T = Ts[ti];
                EXPECT_OK(check_mv(&x.g, &p, &w0.l, lin_bytes(&w0.l), 1, xb, T, 1, &worst[i]));
                EXPECT_OK(check_mv(&x.g, &p, &w1.l, lin_bytes(&w1.l), 1, xb, T, 1, &worst[i]));
                EXPECT_OK(check_mv(&x.g, &p, &wgp.l, lin_bytes(&wgp.l), 8, xb, T, 1, &worst[i]));
                EXPECT_OK(check_dual(&x.g, &p, &w0.l, lin_bytes(&w0.l), &wd.l, lin_bytes(&wd.l), xb, T, &worst[i]));
                EXPECT_OK(check_gateup(&x.g, &p, &wg.l, lin_bytes(&wg.l), &wu.l, lin_bytes(&wu.l), -1.0f, xb, T, &worst[i]));
                EXPECT_OK(check_gateup(&x.g, &p, &wg.l, lin_bytes(&wg.l), &wu.l, lin_bytes(&wu.l), 0.0f, xb, T, &worst[i]));
            }
        }
        dsv41_dense_force_ks(0);
        RandW *ws[] = {&w0, &w1, &wgp, &wd, &wg, &wu};
        for (size_t j = 0; j < COUNT(ws); j++) sx_buffer_release(ws[j]->buf);
        dbg("matvec %s random: worst %.3g of the largest output (T 1 to 11, K-split 1, 2, 4, single, grouped, "
            "dual, gate-up clamped and not)\n", dtype_name(dts[i]), worst[i]);
    }
    sx_buffer_release(xb);
    arena_reset(&a);
    EXPECT(worst[0] <= TOL_DSV41_DENSE_MV_REL);
    EXPECT(worst[1] <= TOL_DSV41_DENSE_MV_REL);
}

// ---- prompt matmuls -------------------------------------------------------------------------------

// Y = Xh W^T (groups as check_mv) on tokens sampled across tiles, rows step apart: worst error
// against the half-product reference (*wh) and against the exact linear (*wx).
static Err check_mm(Gpu *g, const Dsv41DensePipes *p, const Dsv41Lin *l, const uint8_t *wb, uint32_t groups,
                    sx_buffer *xb, uint32_t M, bool plain, size_t step, double *wh, double *wx) {
    const uint32_t N = l->out, K = l->in, ldx = groups * K, rpg = N / groups;
    sx_buffer *xh, *yb;
    TRY(gpu_new_buffer(g, (size_t)M * ldx * 2, &xh));
    TRY(gpu_new_buffer(g, (size_t)M * N * 4, &yb));
    sx_cmd *c = sx_cmd_begin(g->dev);
    dsv41_encode_to_half(p, c, gpu_buf_arg(xb), ldx, gpu_buf_arg(xh), ldx, M);
    dsv41_encode_mm(p, c, l, gpu_buf_arg(xh), ldx, rpg, gpu_buf_arg(yb), N, M, plain);
    Err e = finish(c);
    if (!e) {
        static const uint32_t sm[] = {0, 1, 31, 32, 63, 64, 99, 127, 255, 2047};
        double *rh = calloc(N, sizeof *rh), *rx = calloc(N, sizeof *rx);
        float *scr = malloc((size_t)K * 4);
        for (size_t s = 0; s < COUNT(sm); s++) {
            const uint32_t m = sm[s];
            if (m >= M) continue;
            const float *xm = gpu_floats(xb) + (size_t)m * ldx;
            for (uint32_t n = 0; n < N; n += (uint32_t)step) {
                dsv41_ref_linear_half(l->dtype, wb, N, K, rpg, xm, ldx, 1, n, n + 1, rh, N, scr);
                dsv41_ref_linear(l->dtype, wb, N, K, rpg, xm, ldx, 1, n, n + 1, rx, N, scr);
            }
            const float *ym = gpu_floats(yb) + (size_t)m * N;
            *wh = fmax(*wh, rel_err(ym, N, rh, N, 1, N, step));
            *wx = fmax(*wx, rel_err(ym, N, rx, N, 1, N, step));
        }
        free(rh);
        free(rx);
        free(scr);
    }
    sx_buffer_release(xh);
    sx_buffer_release(yb);
    return e;
}

TEST(dsv41_dense_matmul_random) {
    Arena a = {0};
    QgenCtx x;
    EXPECT_OK(qgen_ctx_init(&a, &x));
    Dsv41DensePipes p;
    EXPECT_OK(dsv41_dense_init(&x.g, &p));
    static const uint32_t Ms[] = {1, 31, 100, 256};
    sx_buffer *xb;
    EXPECT_OK(gpu_new_buffer(&x.g, (size_t)256 * 8 * 512 * 4, &xb));
    fill_x(&x.rng, gpu_floats(xb), (size_t)256 * 8 * 512);
    static const DType dts[2] = {DTYPE_Q8_0, DTYPE_Q5_K};
    double wh[2][2] = {{0}}, wx[2][2] = {{0}}; // [plain, accel][type]
    for (int i = 0; i < 2; i++) {
        RandW w0, wgp;
        EXPECT_OK(rand_w(&x, dts[i], 192, 2304, &w0));
        EXPECT_OK(rand_w(&x, dts[i], 512, 512, &wgp));
        for (int v = 0; v < 2; v++) {
            if (v == 1 && !p.mm[0]) continue;
            for (size_t mi = 0; mi < COUNT(Ms); mi++) {
                EXPECT_OK(check_mm(&x.g, &p, &w0.l, lin_bytes(&w0.l), 1, xb, Ms[mi], v == 0, 1, &wh[v][i], &wx[v][i]));
                EXPECT_OK(check_mm(&x.g, &p, &wgp.l, lin_bytes(&wgp.l), 8, xb, Ms[mi], v == 0, 1, &wh[v][i], &wx[v][i]));
            }
            dbg("matmul %s random, %s: worst %.3g against the half products, %.3g against the exact linear\n",
                dtype_name(dts[i]), v ? "tensor ops" : "simdgroup", wh[v][i], wx[v][i]);
        }
        sx_buffer_release(w0.buf);
        sx_buffer_release(wgp.buf);
    }
    if (!p.mm[0]) dbg("matmul: no tensor ops on this GPU (or SAETTA_NO_ACCEL=1), simdgroup path only\n");
    sx_buffer_release(xb);
    arena_reset(&a);
    for (int v = 0; v < 2; v++)
        for (int i = 0; i < 2; i++) {
            EXPECT(wh[v][i] <= TOL_DSV41_DENSE_MM_REL);
            EXPECT(wx[v][i] <= TOL_DSV41_DENSE_MM_HALF_REL);
        }
}

// ---- the pack's tensors -------------------------------------------------------------------------

static const char *dsv41_dir(Arena *a) {
    const char *d = getenv("SAETTA_DSV41_PACK");
    if (!d) d = path_join(a, env_or("HOME", "/"), "Models/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF");
    struct stat st;
    return stat(d, &st) == 0 && S_ISDIR(st.st_mode) ? d : NULL;
}

static Err pack_lin(const Gpu *g, const Pack *pk, const char *name, Dsv41Lin *l, const uint8_t **bytes) {
    const TensorInfo *t = pack_get(pk, str(name));
    if (!t) {
        dbg("no tensor %s\n", name);
        return "NoTensor";
    }
    TRY(dsv41_lin(g, t, l));
    *bytes = pack_data(pk, t);
    return OK;
}

TEST(dsv41_dense_pack) {
    Arena a = {0};
    const char *dir = dsv41_dir(&a);
    if (!dir) {
        arena_reset(&a);
        SKIP("no DeepSeek-V4.1-Flash GSQ-RCO Coder pack (SAETTA_DSV41_PACK)");
    }
    Pack pk;
    EXPECT_OK(pack_open(&a, dir, &pk));
    Gpu g;
    EXPECT_OK(gpu_init(&a, &pk, &g));
    Dsv41DensePipes p;
    EXPECT_OK(dsv41_dense_init(&g, &p));
    QgenPrng r;
    qgen_prng_init(&r, 0xd541);

    // dequantization of token embeddings (Q5_K) and kv rows (Q8_0), bit for bit
    {
        Dsv41Lin emb, kv;
        const uint8_t *eb, *kb;
        EXPECT_OK(pack_lin(&g, &pk, "token_embd.weight", &emb, &eb));
        EXPECT_OK(pack_lin(&g, &pk, "blk.2.attn_kv.weight", &kv, &kb));
        int32_t ids[64];
        for (int t = 0; t < 64; t++) ids[t] = (int32_t)rnd(&r, emb.out);
        ids[0] = 0, ids[1] = (int32_t)emb.out - 1;
        size_t bad = 0;
        EXPECT_OK(check_gather(NULL, &g, &p, &emb, eb, ids, 64, &bad));
        for (int t = 0; t < 64; t++) ids[t] = (int32_t)rnd(&r, kv.out);
        EXPECT_OK(check_gather(NULL, &g, &p, &kv, kb, ids, 64, &bad));
        dbg("pack dequant: 64 token_embd rows (Q5_K) and 64 attn_kv rows (Q8_0), %zu values differ\n", bad);
        EXPECT_EQ(bad, 0);
    }

    // decode matvecs and prompt matmuls on layer 2's dense weights, engram_kv and the head
    sx_buffer *xb;
    const size_t xn = (size_t)128 * 32768;
    EXPECT_OK(gpu_new_buffer(&g, xn * 4, &xb));
    fill_x(&r, gpu_floats(xb), xn);
    struct {
        const char *name;
        uint32_t groups;
        size_t step; // rows checked: every step-th
    } lins[] = {
        {"blk.2.attn_q_a.weight", 1, 1},          {"blk.2.attn_kv.weight", 1, 1},
        {"blk.2.attn_q_b.weight", 1, 7},          {"blk.2.attn_output_a.weight", 8, 3},
        {"blk.2.attn_output_b.weight", 1, 3},     {"blk.2.ffn_gate_shexp.weight", 1, 1},
        {"blk.2.ffn_up_shexp.weight", 1, 1},      {"blk.2.ffn_down_shexp.weight", 1, 1},
        {"blk.1.engram_kv.weight", 1, 7},         {"output.weight", 1, 61},
    };
    double wmv = 0, wmh[2] = {0, 0}, wmx[2] = {0, 0};
    for (size_t i = 0; i < COUNT(lins); i++) {
        Dsv41Lin l;
        const uint8_t *wb;
        EXPECT_OK(pack_lin(&g, &pk, lins[i].name, &l, &wb));
        double w = 0;
        static const uint32_t pts[] = {1, 8};
        for (size_t ti = 0; ti < COUNT(pts); ti++)
            EXPECT_OK(check_mv(&g, &p, &l, wb, lins[i].groups, xb, pts[ti], lins[i].step, &w));
        double h[2] = {0, 0}, xx[2] = {0, 0};
        for (int v = 0; v < 2; v++) {
            if (v == 1 && !p.mm[0]) continue;
            EXPECT_OK(check_mm(&g, &p, &l, wb, lins[i].groups, xb, 100, v == 0, lins[i].step * 3, &h[v], &xx[v]));
            wmh[v] = fmax(wmh[v], h[v]);
            wmx[v] = fmax(wmx[v], xx[v]);
        }
        dbg("pack %-28s %-4s %6ux%-5u matvec %.3g; matmul simdgroup %.3g (exact %.3g), tensor ops %.3g (exact %.3g)\n",
            lins[i].name, dtype_name(l.dtype), l.out, l.in, w, h[0], xx[0], h[1], xx[1]);
        wmv = fmax(wmv, w);
    }
    // the paired variants on their tensors
    {
        Dsv41Lin qa, kv, gt, up;
        const uint8_t *qab, *kvb, *gtb, *upb;
        EXPECT_OK(pack_lin(&g, &pk, "blk.2.attn_q_a.weight", &qa, &qab));
        EXPECT_OK(pack_lin(&g, &pk, "blk.2.attn_kv.weight", &kv, &kvb));
        EXPECT_OK(pack_lin(&g, &pk, "blk.2.ffn_gate_shexp.weight", &gt, &gtb));
        EXPECT_OK(pack_lin(&g, &pk, "blk.2.ffn_up_shexp.weight", &up, &upb));
        double w = 0;
        static const uint32_t pts[] = {1, 3, 8};
        for (size_t ti = 0; ti < COUNT(pts); ti++) {
            EXPECT_OK(check_dual(&g, &p, &qa, qab, &kv, kvb, xb, pts[ti], &w));
            EXPECT_OK(check_gateup(&g, &p, &gt, gtb, &up, upb, 10.0f, xb, pts[ti], &w));
        }
        dbg("pack q_a + kv dual, shared gate-up SwiGLU (clamp 10): matvec %.3g\n", w);
        wmv = fmax(wmv, w);
    }
    sx_buffer_release(xb);
    gpu_deinit(&g);
    pack_close(&pk);
    arena_reset(&a);
    EXPECT(wmv <= TOL_DSV41_DENSE_MV_REL);
    for (int v = 0; v < 2; v++) {
        EXPECT(wmh[v] <= TOL_DSV41_DENSE_MM_REL);
        EXPECT(wmx[v] <= TOL_DSV41_DENSE_MM_HALF_REL);
    }
}
