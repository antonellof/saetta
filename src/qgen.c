// Run-time quantization kernels: sources, reference helpers and qgen-bench (see qgen.h).
#include "qgen.h"

// Zig's {d:.N} for the bench lines (ties round as Zig does, not as printf).
static const char *fx(char *buf, size_t cap, double x, int prec) {
    fmt_fixed(buf, cap, x, prec);
    return buf;
}
#define FX(x, prec) fx((char[64]){0}, 64, (x), (prec))

#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "attn27.h"
#include "bonsai.h"
#include "dsv4_moe.h"
#include "dsv41_dense.h"
#include "dsv41_moe.h"
#include "dsv41_ref_iq.h"
#include "dsv41_attn.h"
#include "ops.h"
#include <sys/stat.h>

const char qgen_src[] = {
#embed "kernels/qgen_common.metal"
    , '\n',
#embed "kernels/qgen.metal"
    , 0};
const char qgen_mpp_src[] = {
#embed "kernels/qgen_common.metal"
    , '\n',
#embed "kernels/qgen_mpp.metal"
    , 0};
const char qgen_moe_src[] = {
#embed "kernels/qgen_common.metal"
    , '\n',
#embed "kernels/qmoe_mpp.metal"
    , 0};
const char qgen_plain_src[] = {
#embed "kernels/qgen_common.metal"
    , '\n',
#embed "kernels/qmm_plain.metal"
    , 0};

QmmpVariant qgen_plain_variant(void) {
    static const char *const names[6][2] = {{"qmmp_l_gen", "qmmp_g_l_gen"},       {"qmmp_ldb_gen", "qmmp_g_ldb_gen"},
                                            {"qmmp_lf_gen", "qmmp_g_lf_gen"},     {"qmmp_lfdb_gen", "qmmp_g_lfdb_gen"},
                                            {"qmmp_m_gen", "qmmp_g_m_gen"},       {"qmmp_mdb_gen", "qmmp_g_mdb_gen"}};
    static const char *const keys[6] = {"l", "ldb", "lf", "lfdb", "m", "mdb"};
    const char *v = getenv("SAETTA_QMMP");
    if (v && strcmp(v, "off") == 0) return (QmmpVariant){"", "", 0};
    for (int i = 0; i < 6; i++)
        if (v && strcmp(v, keys[i]) == 0) return (QmmpVariant){names[i][0], names[i][1], i < 4 ? 64u : 32u};
    return (QmmpVariant){names[0][0], names[0][1], 64};
}

static const char qmatvec_src[] = {
#embed "kernels/qmatvec.metal"
    , 0};
static const char gdn_dec_src[] = {
#embed "kernels/decode.metal"
    , 0};
static const char qmm_mpp_src[] = {
#embed "kernels/qmm_mpp.metal"
    , 0};

uint32_t qgen_unpack(const uint8_t *row, size_t row_len, size_t i, size_t bits) {
    size_t bit = i * bits;
    uint32_t lo = row[bit / 8];
    uint32_t hi = bit / 8 + 1 < row_len ? row[bit / 8 + 1] : 0;
    return ((lo | (hi << 8)) >> (bit % 8)) & ((1u << bits) - 1);
}

static inline float bf16(const uint8_t *b, size_t i) {
    return ops_bf16_to_f32((uint16_t)(b[i * 2] | (b[i * 2 + 1] << 8)));
}

// ---- PRNG ------------------------------------------------------------------------------------

static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

void qgen_prng_init(QgenPrng *r, uint64_t seed) {
    uint64_t s = seed; // SplitMix64
    for (int i = 0; i < 4; i++) {
        s += 0x9e3779b97f4a7c15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        r->s[i] = z ^ (z >> 31);
    }
}

uint64_t qgen_prng_next(QgenPrng *r) {
    uint64_t *s = r->s;
    uint64_t res = rotl(s[0] + s[3], 23) + s[0];
    uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return res;
}

void qgen_prng_bytes(QgenPrng *r, uint8_t *buf, size_t n) {
    size_t i = 0, aligned = n - (n & 7);
    for (; i < aligned; i += 8) {
        uint64_t v = qgen_prng_next(r);
        for (int j = 0; j < 8; j++, v >>= 8) buf[i + j] = (uint8_t)v;
    }
    if (i != n) { // the rest cuts the stream
        uint64_t v = qgen_prng_next(r);
        for (; i < n; i++, v >>= 8) buf[i] = (uint8_t)v;
    }
}

static inline unsigned clz64(uint64_t x) { return x ? (unsigned)__builtin_clzll(x) : 64; }
static inline unsigned clz32(uint32_t x) { return x ? (unsigned)__builtin_clz(x) : 32; }

float qgen_prng_float(QgenPrng *r) {
    uint64_t rand = qgen_prng_next(r);
    unsigned lz = clz64(rand);
    if (lz >= 41) {
        lz = 41 + clz64(qgen_prng_next(r));
        if (lz == 41 + 64) lz += clz32((uint32_t)qgen_prng_next(r) | 0x7FF);
    }
    uint32_t bits = ((uint32_t)(126 - lz) << 23) | (uint32_t)(rand & 0x7FFFFF);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

bool qgen_prng_boolean(QgenPrng *r) { return (qgen_prng_next(r) & 1) != 0; }

// ---- packed matrices -------------------------------------------------------------------------

size_t qgen_mat_w_stride(const QgenMat *m) { return m->out * m->in * m->bits / 8; }
size_t qgen_mat_s_stride(const QgenMat *m) { return m->out * (m->in / m->group) * 2; }

uint8_t *qgen_mat_bytes(const QgenMat *m, int k) { return (uint8_t *)sx_buffer_contents(m->buf[k]) + m->sh[k]; }

void qgen_mat_row(const QgenMat *m, size_t e, size_t r, float *out) {
    size_t rb = m->in * m->bits / 8;
    const uint8_t *w = qgen_mat_bytes(m, 0) + e * qgen_mat_w_stride(m) + r * rb;
    size_t groups = m->in / m->group;
    const uint8_t *s = qgen_mat_bytes(m, 1) + e * qgen_mat_s_stride(m);
    const uint8_t *b = qgen_mat_bytes(m, 2) + e * qgen_mat_s_stride(m);
    for (size_t i = 0; i < m->in; i++) {
        size_t g = r * groups + i / m->group;
        out[i] = (float)qgen_unpack(w, rb, i, m->bits) * bf16(s, g) + bf16(b, g);
    }
}

void qgen_mat_row_half(const QgenMat *m, size_t e, size_t r, float *out) {
    size_t rb = m->in * m->bits / 8;
    const uint8_t *w = qgen_mat_bytes(m, 0) + e * qgen_mat_w_stride(m) + r * rb;
    size_t groups = m->in / m->group;
    const uint8_t *s = qgen_mat_bytes(m, 1) + e * qgen_mat_s_stride(m);
    const uint8_t *b = qgen_mat_bytes(m, 2) + e * qgen_mat_s_stride(m);
    for (size_t i = 0; i < m->in; i++) {
        size_t g = r * groups + i / m->group;
        _Float16 q = (_Float16)qgen_unpack(w, rb, i, m->bits);
        _Float16 sh = (_Float16)bf16(s, g);
        _Float16 bh = (_Float16)bf16(b, g);
        out[i] = (float)__builtin_fmaf16(q, sh, bh);
    }
}

void qgen_mat_row_plain(const QgenMat *m, size_t e, size_t r, float *out) {
    size_t rb = m->in * m->bits / 8;
    const uint8_t *w = qgen_mat_bytes(m, 0) + e * qgen_mat_w_stride(m) + r * rb;
    size_t groups = m->in / m->group;
    const uint8_t *s = qgen_mat_bytes(m, 1) + e * qgen_mat_s_stride(m);
    const uint8_t *b = qgen_mat_bytes(m, 2) + e * qgen_mat_s_stride(m);
    for (size_t i = 0; i < m->in; i++) {
        size_t g = r * groups + i / m->group;
        float q = (float)qgen_unpack(w, rb, i, m->bits);
        out[i] = (float)(_Float16)fmaf(q, bf16(s, g), bf16(b, g));
    }
}

void qgen_mat_args(const QgenMat *m, sx_arg out[3]) {
    for (int k = 0; k < 3; k++) out[k] = gpu_buf_arg(m->buf[k]);
}

void qgen_mat_deinit(const QgenMat *m) {
    for (int k = 0; k < 3; k++) sx_buffer_release(m->buf[k]);
}

// f32 to bf16 by truncation (the random scales and biases).
static uint16_t to_bf16_trunc(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

static inline void wr16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }

static Err new_mat(Gpu *g, QgenPrng *rng, size_t E, size_t out, size_t in, uint32_t bits, uint32_t group,
                   const uint32_t offs[3], QgenMat *mo) {
    assert(in % group == 0 && in % 32 == 0);
    QgenMat m = {.E = E, .out = out, .in = in, .bits = bits, .group = group, .sh = {offs[0], offs[1], offs[2]}};
    for (int k = 0; k < 3; k++) {
        size_t n = E * (k == 0 ? qgen_mat_w_stride(&m) : qgen_mat_s_stride(&m));
        Err e = gpu_new_buffer(g, offs[k] + n + 64, &m.buf[k]); // + over-read of the funnel shift
        if (e) {
            for (int j = 0; j < k; j++) sx_buffer_release(m.buf[j]);
            return e;
        }
    }
    qgen_prng_bytes(rng, qgen_mat_bytes(&m, 0), E * qgen_mat_w_stride(&m));
    uint8_t *s = qgen_mat_bytes(&m, 1);
    uint8_t *b = qgen_mat_bytes(&m, 2);
    size_t ns = E * qgen_mat_s_stride(&m) / 2;
    for (size_t i = 0; i < ns; i++) {
        float f = qgen_prng_float(rng); // drawn in the Zig order: float, then sign, then bias
        float sign = qgen_prng_boolean(rng) ? 1.0f : -1.0f;
        float sv = (0.5f + f) * 0.01f * sign;
        wr16(s + i * 2, to_bf16_trunc(sv));
        float bv = (qgen_prng_float(rng) * 2 - 1) * 0.1f;
        wr16(b + i * 2, to_bf16_trunc(bv));
    }
    *mo = m;
    return OK;
}

void qgen_offs_for(size_t ci, size_t k, uint32_t out[3]) {
    uint32_t base = (uint32_t)((ci * 5 + k * 7) % 15);
    out[0] = 1 + base;
    out[1] = 1 + (base + 4) % 15;
    out[2] = 1 + (base + 9) % 15;
}

// ---- context ---------------------------------------------------------------------------------

Err qgen_ctx_init(Arena *a, QgenCtx *x) {
    Pack empty = {0};
    *x = (QgenCtx){.arena = a};
    TRY(gpu_init(a, &empty, &x->g));
    qgen_prng_init(&x->rng, 0x5ae77a);
    return OK;
}

Err qgen_ctx_pipe(QgenCtx *x, const char *source, const char *name, sx_pipeline **out) {
    void **v = strmap_get(&x->pipes, str(name));
    if (v) {
        *out = *v;
        return OK;
    }
    TRY(gpu_pipeline(&x->g, source, name, out));
    strmap_put(&x->pipes, str(arena_strdup(x->arena, name)), *out);
    return OK;
}

Err qgen_ctx_floats(QgenCtx *x, size_t n, float lo, float hi, sx_buffer **out) {
    TRY(gpu_new_buffer(&x->g, MAX(n, (size_t)1) * 4, out));
    float *p = gpu_floats(*out);
    for (size_t i = 0; i < n; i++) p[i] = lo + (hi - lo) * qgen_prng_float(&x->rng);
    return OK;
}

Err qgen_ctx_halfs(QgenCtx *x, size_t n, sx_buffer **out) {
    TRY(gpu_new_buffer(&x->g, n * 2, out));
    _Float16 *p = sx_buffer_contents(*out);
    for (size_t i = 0; i < n; i++) p[i] = (_Float16)(qgen_prng_float(&x->rng) * 2 - 1);
    return OK;
}

Err qgen_ctx_mat(QgenCtx *x, size_t E, size_t out, size_t in, const uint32_t cfg[2], const uint32_t offs[3],
                 QgenMat *m) {
    return new_mat(&x->g, &x->rng, E, out, in, cfg[0], cfg[1], offs, m);
}

Err qgen_ctx_run(QgenCtx *x, sx_pipeline *p, const sx_arg *args, size_t nargs, size_t gx, size_t gy, size_t threads) {
    sx_cmd *cmd = sx_cmd_begin(x->g.dev);
    if (!cmd) return "DispatchFailed";
    sx_cmd_dispatch(cmd, p, args, nargs, gx, gy, threads);
    char err[512];
    if (sx_cmd_finish(cmd, err, sizeof err) != 0) {
        dbg("dispatch: %s\n", err);
        return "DispatchFailed";
    }
    return OK;
}

// ---- saetta qgen-bench -------------------------------------------------------------------

typedef void (*run_fn)(const void *ctx, sx_cmd *cmd);

// GPU seconds of one command buffer running run: about 0.3 s of the same work first (the
// first bursts after idle run at a low clock), then the best of 20.
static Err timed(Gpu *g, const void *ctx, run_fn run, double *best_out) {
    double warm = 0;
    char err[256];
    while (warm < 0.3) {
        sx_cmd *cmd = sx_cmd_begin(g->dev);
        if (!cmd) return "DispatchFailed";
        for (int i = 0; i < 8; i++) run(ctx, cmd);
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

typedef struct {
    sx_pipeline *p;
    const QgenMat *mats;
    size_t nmats;
    sx_buffer *xb, *yb;
    bool gen;
} MvRun;

static void mv_run(const void *ctx, sx_cmd *cmd) {
    const MvRun *r = ctx;
    for (size_t i = 0; i < r->nmats; i++) {
        const QgenMat *m = &r->mats[i];
        sx_arg a[3];
        qgen_mat_args(m, a);
        uint32_t d[2] = {(uint32_t)m->in, (uint32_t)m->out};
        uint32_t q[2] = {m->bits, m->group};
        sx_arg args[9] = {a[0], a[1], a[2], gpu_buf_arg(r->xb), gpu_buf_arg(r->yb), gpu_u32_arg(&d[0]),
                          gpu_u32_arg(&d[1]), gpu_bytes_arg(m->sh, 12), gpu_bytes_arg(q, 8)};
        sx_cmd_dispatch(cmd, r->p, args, r->gen ? 9 : 8, m->out, 1, 32);
    }
}

typedef struct {
    sx_pipeline *p;
    const QgenMat *m;
    sx_buffer *xb, *yb, *idx;
    size_t slots, reps;
    bool gen;
} ExRun;

static void ex_run(const void *ctx, sx_cmd *cmd) {
    const ExRun *r = ctx;
    sx_arg a[3];
    qgen_mat_args(r->m, a);
    uint32_t d[2] = {(uint32_t)r->m->in, (uint32_t)r->m->out};
    uint32_t st[4] = {(uint32_t)qgen_mat_w_stride(r->m), (uint32_t)qgen_mat_s_stride(r->m), (uint32_t)r->m->in, 1};
    uint32_t q[2] = {r->m->bits, r->m->group};
    for (size_t i = 0; i < r->reps; i++) {
        // each rep reads other experts (idx advances by slots), as the layers of a token do
        sx_arg args[11] = {a[0], a[1], a[2], gpu_buf_arg(r->xb), gpu_buf_arg(r->yb), gpu_u32_arg(&d[0]),
                           gpu_u32_arg(&d[1]), gpu_bytes_arg(r->m->sh, 12), {r->idx, i * r->slots * 4, NULL, 0},
                           gpu_bytes_arg(st, 16), gpu_bytes_arg(q, 8)};
        sx_cmd_dispatch(cmd, r->p, args, r->gen ? 11 : 10, r->m->out, r->slots, 32);
    }
}

typedef struct {
    sx_pipeline *p;
    const QgenMat *m;
    sx_buffer *xb, *yb, *tb, *nt;
    size_t ntiles, M;
    bool gen;
} GrRun;

static void gr_run(const void *ctx, sx_cmd *cmd) {
    const GrRun *r = ctx;
    sx_arg a[3];
    qgen_mat_args(r->m, a);
    uint32_t d[3] = {(uint32_t)r->m->in, (uint32_t)r->m->out, (uint32_t)r->M};
    uint32_t st[2] = {(uint32_t)qgen_mat_w_stride(r->m), (uint32_t)qgen_mat_s_stride(r->m)};
    uint32_t q[2] = {r->m->bits, r->m->group};
    sx_arg args[11] = {a[0], a[1], a[2], gpu_buf_arg(r->xb), gpu_buf_arg(r->yb), gpu_bytes_arg(d, 12),
                       gpu_bytes_arg(r->m->sh, 12), gpu_buf_arg(r->tb), gpu_buf_arg(r->nt), gpu_bytes_arg(st, 8),
                       gpu_bytes_arg(q, 8)};
    sx_cmd_dispatch(cmd, r->p, args, r->gen ? 11 : 10, r->m->out / 64, r->ntiles, 128);
}

// The same with 32 output rows per threadgroup (qmm_grouped_gen, qmmp_g_m*_gen).
static void gr_run32(const void *ctx, sx_cmd *cmd) {
    const GrRun *r = ctx;
    sx_arg a[3];
    qgen_mat_args(r->m, a);
    uint32_t d[3] = {(uint32_t)r->m->in, (uint32_t)r->m->out, (uint32_t)r->M};
    uint32_t st[2] = {(uint32_t)qgen_mat_w_stride(r->m), (uint32_t)qgen_mat_s_stride(r->m)};
    uint32_t q[2] = {r->m->bits, r->m->group};
    sx_arg args[11] = {a[0], a[1], a[2], gpu_buf_arg(r->xb), gpu_buf_arg(r->yb), gpu_bytes_arg(d, 12),
                       gpu_bytes_arg(r->m->sh, 12), gpu_buf_arg(r->tb), gpu_buf_arg(r->nt), gpu_bytes_arg(st, 8),
                       gpu_bytes_arg(q, 8)};
    sx_cmd_dispatch(cmd, r->p, args, 11, r->m->out / 32, r->ntiles, 128);
}

// DeepSeek-V4-Flash routed experts (src/kernels/dsv4_moe.metal): act_quant, gate + up and the
// summed down projection of T rows, 6 distinct experts per row, reps per command buffer, each
// rep on other slots of a cache larger than the system cache.
typedef struct {
    sx_pipeline *aq, *gu, *dn;
    sx_buffer *W, *S, *x, *xq, *slots, *rw, *hq, *y;
    uint32_t T, nslot, w_stride, s_stride;
    size_t reps;
} DsRun;

static void ds_run(const void *ctx, sx_cmd *cmd) {
    const DsRun *r = ctx;
    const Dsv4MoeP P = {r->T, r->w_stride, r->s_stride, 0, {DSV4_W1_OFF, DSV4_W2_OFF, DSV4_W3_OFF, 0},
                        {DSV4_S1_OFF, DSV4_S2_OFF, DSV4_S3_OFF, 0}};
    static const uint32_t K = 4096;
    const size_t np = (size_t)r->T * 6;
    for (size_t i = 0; i < r->reps; i++) {
        const sx_arg sl = {r->slots, i * np * 4, NULL, 0};
        sx_arg a0[3] = {gpu_buf_arg(r->x), gpu_buf_arg(r->xq), gpu_u32_arg(&K)};
        sx_cmd_dispatch(cmd, r->aq, a0, 3, 4096 / 128, r->T, 32);
        sx_arg a1[8] = {gpu_buf_arg(r->W), gpu_buf_arg(r->S), gpu_buf_arg(r->xq), sl, gpu_buf_arg(r->rw),
                        gpu_buf_arg(r->hq), gpu_buf_arg(r->hq), gpu_bytes_arg(&P, sizeof P)};
        sx_cmd_dispatch(cmd, r->gu, a1, 8, 2048 / 128, np, 256);
        sx_arg a2[6] = {gpu_buf_arg(r->W), gpu_buf_arg(r->S), gpu_buf_arg(r->hq), sl, gpu_buf_arg(r->y),
                        gpu_bytes_arg(&P, sizeof P)};
        sx_cmd_dispatch(cmd, r->dn, a2, 6, 4096 / 16, 1, 256);
    }
}

static Err dsv4_bench(QgenCtx *x, FILE *out) {
    enum { NSLOT = 40, REPS = 24 };
    const uint32_t ws = DSV4_EXPERT_W_BYTES, ss = DSV4_EXPERT_S_BYTES;
    DsRun r = {.nslot = NSLOT, .w_stride = ws, .s_stride = ss, .reps = REPS};
    TRY(qgen_ctx_pipe(x, dsv4_moe_src, "dsv4_act_quant", &r.aq));
    TRY(qgen_ctx_pipe(x, dsv4_moe_src, "dsv4_moe_gate_up", &r.gu));
    TRY(qgen_ctx_pipe(x, dsv4_moe_src, "dsv4_moe_down", &r.dn));
    TRY(gpu_new_buffer(&x->g, (size_t)NSLOT * ws, &r.W));
    TRY(gpu_new_buffer(&x->g, (size_t)NSLOT * ss, &r.S));
    qgen_prng_bytes(&x->rng, sx_buffer_contents(r.W), (size_t)NSLOT * ws);
    uint8_t *sp = sx_buffer_contents(r.S);
    for (size_t i = 0; i < (size_t)NSLOT * ss; i++) sp[i] = (uint8_t)(116 + qgen_prng_next(&x->rng) % 6);
    TRY(qgen_ctx_floats(x, 8 * 4096, -2, 2, &r.x));
    TRY(gpu_new_buffer(&x->g, 8 * 4096 * 4, &r.xq));
    TRY(gpu_new_buffer(&x->g, (size_t)REPS * 48 * 4, &r.slots));
    TRY(qgen_ctx_floats(x, 48, 0.1f, 0.4f, &r.rw));
    TRY(gpu_new_buffer(&x->g, 48 * 2048 * 4, &r.hq));
    TRY(gpu_new_buffer(&x->g, 8 * 4096 * 4, &r.y));
    static const uint32_t Ts[2] = {1, 4};
    for (size_t ti = 0; ti < 2; ti++) {
        r.T = Ts[ti];
        const size_t np = (size_t)r.T * 6;
        uint32_t *ip = sx_buffer_contents(r.slots);
        for (size_t i = 0; i < REPS * np; i++) ip[i] = (uint32_t)(i % NSLOT); // np <= NSLOT: distinct in a rep
        double s;
        TRY(timed(&x->g, &r, ds_run, &s));
        const double by = (double)REPS * (double)np * (ws + ss);
        fprintf(out, "dsv4 experts T=%u x6 4096x2048 fp4 act_quant+gate_up+down %7s us  %6s GB/s\n", r.T,
                FX(s * 1e6 / REPS, 2), FX(by / s / 1e9, 1));
        fflush(out);
    }
    sx_buffer *bufs[] = {r.W, r.S, r.x, r.xq, r.slots, r.rw, r.hq, r.y};
    for (size_t i = 0; i < COUNT(bufs); i++) sx_buffer_release(bufs[i]);
    return OK;
}

// DeepSeek-V4.1-Flash routed experts (src/dsv41_moe.h, dsv41_moe_encode) on the pack's own expert
// blocks: reps calls per command buffer, each rep on other ids so that the decode reps' weights
// exceed the system cache.
typedef struct {
    const Dsv41MoePipes *p;
    Dsv41MoeW w;
    sx_buffer *x, *ids, *rw, *y, *h1, *scr;
    uint32_t T;
    size_t reps;
    bool plain;
    unsigned parts; // 0: dsv41_moe_encode, else dsv41_moe_encode_parts
} D41Run;

static void d41_run(const void *ctx, sx_cmd *cmd) {
    const D41Run *r = ctx;
    const size_t np = (size_t)r->T * DSV41_MOE_TOPK;
    for (size_t i = 0; i < r->reps; i++) {
        const sx_arg ids = {r->ids, i * np * 4, NULL, 0};
        if (r->parts)
            dsv41_moe_encode_parts(r->p, cmd, &r->w, gpu_buf_arg(r->x), (sx_arg){0}, ids, gpu_buf_arg(r->rw),
                                   gpu_buf_arg(r->y), r->T, r->scr, 0, r->plain, r->parts);
        else
            dsv41_moe_encode(r->p, cmd, &r->w, gpu_buf_arg(r->x), (sx_arg){0}, ids, gpu_buf_arg(r->rw), gpu_buf_arg(r->y),
                             r->T, r->scr, 0, gpu_buf_arg(r->h1), r->plain);
    }
}

// Experts [0, ne) of tensor name into a new buffer; false when the pack's shards lack it.
static bool d41_load(QgenCtx *x, const char *name, size_t ne, bool down, uint32_t *type, sx_buffer **out, Err *err) {
    char path[1100];
    uint64_t off, bytes;
    *err = OK;
    if (!dsv41_gguf_locate(name, path, sizeof path, type, &off, &bytes)) return false;
    const size_t n = ne * dsv41_moe_expert_bytes(*type, down);
    if ((*err = gpu_new_buffer(&x->g, n, out))) return false;
    FILE *f = fopen(path, "rb");
    const bool ok = f && fseeko(f, (off_t)off, SEEK_SET) == 0 && fread(sx_buffer_contents(*out), 1, n, f) == n;
    if (f) fclose(f);
    if (!ok) *err = "ReadFailed";
    return ok;
}

// Layer il's experts [0, ne) into r->w; false when absent.
static bool d41_layer(QgenCtx *x, int il, size_t ne, D41Run *r, Err *e) {
    char name[3][64];
    static const char *const which[3] = {"gate", "up", "down"};
    for (int k = 0; k < 3; k++) snprintf(name[k], sizeof name[k], "blk.%d.ffn_%s_exps.weight", il, which[k]);
    uint32_t gt = 0, ut = 0, dt = 0;
    sx_buffer *G = NULL, *U = NULL, *D = NULL;
    bool have = d41_load(x, name[0], ne, false, &gt, &G, e);
    have = have && d41_load(x, name[1], ne, false, &ut, &U, e);
    have = have && d41_load(x, name[2], ne, true, &dt, &D, e);
    if (!have) {
        sx_buffer *b[] = {G, U, D};
        for (size_t i = 0; i < 3; i++)
            if (b[i]) sx_buffer_release(b[i]);
        return false;
    }
    r->w = (Dsv41MoeW){gpu_buf_arg(G), gpu_buf_arg(U), gpu_buf_arg(D), gt, dt};
    return true;
}

static void d41_layer_free(D41Run *r) {
    sx_buffer *b[] = {r->w.gate.buffer, r->w.up.buffer, r->w.down.buffer};
    for (size_t i = 0; i < 3; i++)
        if (b[i]) sx_buffer_release(b[i]);
    r->w = (Dsv41MoeW){0};
}

// Random ids of n tokens: 6 distinct of experts [0, ne) per token.
static void d41_random_ids(QgenCtx *x, uint32_t *ids, size_t n, uint32_t ne) {
    for (size_t t = 0; t < n; t++)
        for (size_t k = 0; k < DSV41_MOE_TOPK; k++) {
            uint32_t e;
            bool dup;
            do {
                e = (uint32_t)(qgen_prng_next(&x->rng) % ne);
                dup = false;
                for (size_t j = 0; j < k; j++) dup |= ids[t * DSV41_MOE_TOPK + j] == e;
            } while (dup);
            ids[t * DSV41_MOE_TOPK + k] = e;
        }
}

// Distinct experts per rep, averaged over the reps.
static double d41_distinct(const uint32_t *ids, size_t reps, size_t np) {
    double s = 0;
    for (size_t i = 0; i < reps; i++) {
        bool seen[DSV41_MOE_EXPERTS] = {0};
        for (size_t p = 0; p < np; p++)
            if (!seen[ids[i * np + p]]) seen[ids[i * np + p]] = true, s += 1;
    }
    return s / (double)reps;
}

// Decode calls of T tokens (reps per command buffer) against the DRAM bound: the distinct
// experts' bytes at B_gpu = 509 GB/s (docs/ceiling.md, gpu-bw median).
static Err d41_decode_line(QgenCtx *x, FILE *out, D41Run *r, int il, const char *dist) {
    static const double B_GPU = 509e9;
    const double eb = (double)(2 * dsv41_moe_expert_bytes(r->w.gu_type, false) + dsv41_moe_expert_bytes(r->w.dn_type, true));
    const double distinct = d41_distinct(sx_buffer_contents(r->ids), r->reps, (size_t)r->T * DSV41_MOE_TOPK);
    r->parts = 0;
    double s;
    TRY(timed(&x->g, r, d41_run, &s));
    const double per = s / (double)r->reps, by = distinct * eb;
    fprintf(out, "dsv41 experts L%-2d %-7s/%-7s %-9s T=%-2u %5.1f experts %8s us  %6s GB/s  bound %7s us (%3s%%)\n", il,
            dsv41_iq_name(r->w.gu_type), dsv41_iq_name(r->w.dn_type), dist, r->T, distinct, FX(per * 1e6, 2),
            FX(by / per / 1e9, 1), FX(by / B_GPU * 1e6, 2), FX(by / B_GPU / per * 100, 0));
    fflush(out);
    return OK;
}

// (1) Decode, per type combination of the pack (layers 0, 7, 10, 11, 17, 23, 38, 39, 48 experts
// loaded): T = 1, and T = 2, 4, 8 with each rep's tokens drawing 6 of 16 experts (several tokens
// per expert). (2) On layers 0, 10, 39 with all 192 experts: decode T = 2 to 32 with random top-6
// of 192, and the prompt matmul at T = 512, 2048, 4096 (random top-6 of 192), time per layer and
// TFLOP/s against F_f16 = 63.4 (docs/ceiling.md), on both paths, with the time of each stage on
// the tensor ops. Prints nothing when the shards are absent (SAETTA_DSV41_GGUF).
static Err dsv41_moe_bench(QgenCtx *x, FILE *out) {
    enum { REPS = 8, NE = 48 };
    static const int layers[] = {0, 7, 10, 11, 17, 23, 38, 39};
    static const double F_F16 = 63.4e12;
    Dsv41MoePipes P;
    TRY(dsv41_moe_init(&x->g, &P));
    D41Run r = {.p = &P, .reps = REPS};
    const uint32_t TMAX = DSV41_MOE_MAX_T;
    TRY(qgen_ctx_floats(x, (size_t)TMAX * DSV41_MOE_DIM, -2, 2, &r.x));
    TRY(gpu_new_buffer(&x->g, (size_t)REPS * 32 * DSV41_MOE_TOPK * 4 + (size_t)TMAX * DSV41_MOE_TOPK * 4, &r.ids));
    TRY(qgen_ctx_floats(x, (size_t)TMAX * DSV41_MOE_TOPK, 0.1f, 0.4f, &r.rw));
    TRY(gpu_new_buffer(&x->g, (size_t)TMAX * DSV41_MOE_DIM * 4, &r.y));
    TRY(gpu_new_buffer(&x->g, (size_t)DSV41_MOE_TOPK * DSV41_MOE_INTER * 4, &r.h1));
    TRY(gpu_new_buffer(&x->g, dsv41_moe_scratch_bytes(TMAX), &r.scr));
    Err e = OK;
    uint32_t seen[8][2];
    size_t nseen = 0;
    for (size_t li = 0; li < COUNT(layers) && !e; li++) {
        if (!d41_layer(x, layers[li], NE, &r, &e)) continue;
        bool dup = false;
        for (size_t s = 0; s < nseen; s++) dup |= seen[s][0] == r.w.gu_type && seen[s][1] == r.w.dn_type;
        if (!dup && nseen < COUNT(seen)) {
            seen[nseen][0] = r.w.gu_type, seen[nseen][1] = r.w.dn_type, nseen++;
            static const uint32_t Ts[4] = {1, 2, 4, 8};
            for (size_t ti = 0; ti < 4 && !e; ti++) {
                r.T = Ts[ti];
                uint32_t *ip = sx_buffer_contents(r.ids);
                const size_t np = (size_t)r.T * DSV41_MOE_TOPK;
                // T = 1: rep i reads experts 6i..6i+5; else rep i's tokens draw 6 of experts 16(i%3)..+15
                for (size_t i = 0; i < REPS; i++)
                    for (size_t p = 0; p < np; p++)
                        ip[i * np + p] = r.T == 1 ? (uint32_t)(i * 6 + p)
                                                  : (uint32_t)(16 * (i % 3) + ((p / 6) * 5 + (p % 6) * 3) % 16);
                e = d41_decode_line(x, out, &r, layers[li], r.T == 1 ? "" : "16-shared");
            }
        }
        d41_layer_free(&r);
    }
    static const int full[3] = {0, 10, 39};
    for (size_t li = 0; li < 3 && !e; li++) {
        if (!d41_layer(x, full[li], DSV41_MOE_EXPERTS, &r, &e)) continue;
        static const uint32_t Ts[5] = {2, 4, 8, 16, 32};
        for (size_t ti = 0; ti < 5 && !e; ti++) {
            r.T = Ts[ti];
            r.reps = REPS;
            d41_random_ids(x, sx_buffer_contents(r.ids), REPS * (size_t)r.T, DSV41_MOE_EXPERTS);
            e = d41_decode_line(x, out, &r, full[li], "random");
            if (e || (r.T != 8 && r.T != 32)) continue;
            // the stages alone (each reads what the full call left in the scratch)
            static const unsigned st[4] = {DSV41_MOE_ROUTE, DSV41_MOE_GATE_UP, DSV41_MOE_DOWN, DSV41_MOE_COMBINE};
            static const char *const sn[4] = {"route", "gate+up", "down", "combine"};
            for (int k = 0; k < 4 && !e; k++) {
                r.parts = st[k];
                double s;
                if ((e = timed(&x->g, &r, d41_run, &s))) break;
                fprintf(out, "    %-8s %9s us\n", sn[k], FX(s * 1e6 / REPS, 2));
            }
            r.parts = 0;
            fflush(out);
        }
        static const uint32_t Tp[3] = {512, 2048, 4096};
        for (size_t ti = 0; ti < 3 && !e; ti++) {
            r.T = Tp[ti];
            r.reps = 1;
            d41_random_ids(x, sx_buffer_contents(r.ids), r.T, DSV41_MOE_EXPERTS);
            const double flop = 2.0 * r.T * DSV41_MOE_TOPK * 3.0 * DSV41_MOE_INTER * DSV41_MOE_DIM;
            for (int v = 0; v < 2 && !e; v++) {
                if (v == 1 && !P.gux[0]) break;
                r.plain = v == 0;
                r.parts = 0;
                double s;
                if ((e = timed(&x->g, &r, d41_run, &s))) break;
                fprintf(out, "dsv41 prompt experts L%-2d %-7s/%-7s T=%-4u %-10s %9s us  %6s TFLOP/s (%3s%% of F_f16)\n",
                        full[li], dsv41_iq_name(r.w.gu_type), dsv41_iq_name(r.w.dn_type), r.T, v ? "tensor ops" : "simdgroup",
                        FX(s * 1e6, 1), FX(flop / s / 1e12, 2), FX(flop / s / F_F16 * 100, 0));
                fflush(out);
                if (v == 0) continue;
                static const unsigned st[5] = {DSV41_MOE_ROUTE, DSV41_MOE_HALF, DSV41_MOE_GATE_UP, DSV41_MOE_DOWN, DSV41_MOE_COMBINE};
                static const char *const sn[5] = {"route", "to half", "gate+up", "down", "combine"};
                for (int k = 0; k < 5 && !e; k++) {
                    r.parts = st[k];
                    if ((e = timed(&x->g, &r, d41_run, &s))) break;
                    const double f = k == 2 ? flop * 2 / 3 : k == 3 ? flop / 3 : 0;
                    fprintf(out, "    %-8s %9s us", sn[k], FX(s * 1e6, 1));
                    if (f > 0) fprintf(out, "  %6s TFLOP/s", FX(f / s / 1e12, 2));
                    fprintf(out, "\n");
                }
                r.parts = 0;
                fflush(out);
            }
        }
        r.plain = false;
        d41_layer_free(&r);
    }
    sx_buffer *bufs[] = {r.x, r.ids, r.rw, r.y, r.h1, r.scr};
    for (size_t i = 0; i < COUNT(bufs); i++) sx_buffer_release(bufs[i]);
    return e;
}

typedef struct {
    sx_pipeline *p;
    const QgenMat *m;
    sx_buffer *xb, *yb;
    size_t T, rows;
} PlRun;

static void pl_run(const void *ctx, sx_cmd *cmd) {
    const PlRun *r = ctx;
    sx_arg a[3];
    qgen_mat_args(r->m, a);
    uint32_t d[3] = {(uint32_t)r->m->in, (uint32_t)r->m->out, (uint32_t)r->T};
    uint32_t q[2] = {r->m->bits, r->m->group};
    sx_arg args[8] = {a[0], a[1], a[2], gpu_buf_arg(r->xb), gpu_buf_arg(r->yb), gpu_bytes_arg(d, 12),
                      gpu_bytes_arg(r->m->sh, 12), gpu_bytes_arg(q, 8)};
    sx_cmd_dispatch(cmd, r->p, args, 8, (r->m->out + r->rows - 1) / r->rows, (r->T + 31) / 32, 128);
}

// Prompt matmuls on GPUs without tensor ops (qmm_plain.metal, every variant) against the f32
// kernels they replace (qmm_gen, qmm_grouped_gen), f32 activations in and f32 out as the engine
// calls them, TFLOP/s. Shapes: Qwen3.8-27B 4/64 gate (17408 x 5120) and down (5120 x 17408) at
// T = 2048; Flash-Next routed experts 4/32 [512][2048] (32 experts, 2048 rows in 32-row tiles)
// and an 8/64 projection (8192 x 2048). The matching ceiling is the simdgroup-matrix f16 rate of
// the GPU cores, not F_f16 (that is the tensor-op rate): docs/ceiling.md has no figure for it.
static Err plain_bench(QgenCtx *x, FILE *out) {
    static const char *const vk[7] = {"f32", "l", "ldb", "lf", "lfdb", "m", "mdb"};
    static const char *const vd[7] = {"qmm_gen", "qmmp_l_gen", "qmmp_ldb_gen", "qmmp_lf_gen", "qmmp_lfdb_gen", "qmmp_m_gen", "qmmp_mdb_gen"};
    static const char *const vg[7] = {"qmm_grouped_gen", "qmmp_g_l_gen", "qmmp_g_ldb_gen", "qmmp_g_lf_gen",
                                      "qmmp_g_lfdb_gen", "qmmp_g_m_gen", "qmmp_g_mdb_gen"};
    static const size_t vrows[7] = {32, 64, 64, 64, 64, 32, 32};
    static const struct {
        const char *what;
        size_t out, in;
        uint32_t bits, group;
    } dn[3] = {{"27B gate", 17408, 5120, 4, 64}, {"27B down", 5120, 17408, 4, 64}, {"flash proj", 8192, 2048, 8, 64}};
    enum { T = 2048 };
    sx_buffer *xb, *yb;
    TRY(qgen_ctx_floats(x, (size_t)T * 17408, -1, 1, &xb));
    TRY(gpu_new_buffer(&x->g, (size_t)T * 17408 * 4, &yb));
    sx_pipeline *p;
    double s;
    for (size_t si = 0; si < 3; si++) {
        QgenMat m;
        static const uint32_t offs[3] = {3, 5, 7};
        const uint32_t cfg[2] = {dn[si].bits, dn[si].group};
        TRY(qgen_ctx_mat(x, 1, dn[si].out, dn[si].in, cfg, offs, &m));
        const double flop = 2.0 * T * (double)dn[si].out * (double)dn[si].in;
        Err e = OK;
        for (size_t v = 0; v < 7 && !e; v++) {
            e = qgen_ctx_pipe(x, v ? qgen_plain_src : qgen_src, vd[v], &p);
            PlRun r = {p, &m, xb, yb, T, vrows[v]};
            if (!e) e = timed(&x->g, &r, pl_run, &s);
            if (!e) {
                fprintf(out, "plain prompt %-10s %5zux%5zu %u/%-3u T=%d %-15s %8s us  %6s TFLOP/s\n", dn[si].what, dn[si].out,
                        dn[si].in, cfg[0], cfg[1], T, vk[v], FX(s * 1e6, 1), FX(flop / s / 1e12, 2));
                fflush(out);
            }
        }
        qgen_mat_deinit(&m);
        TRY(e);
    }
    { // routed experts, 32-row tiles
        enum { E = 32, M = 2048, K = 2048, N = 512, NT = M / 32 };
        sx_buffer *tb, *nt;
        uint32_t tiles[NT][4];
        for (uint32_t i = 0; i < NT; i++) {
            tiles[i][0] = i % E;
            tiles[i][1] = i * 32;
            tiles[i][2] = i * 32 + 32;
            tiles[i][3] = 0;
        }
        TRY(gpu_new_buffer(&x->g, sizeof tiles, &tb));
        memcpy(sx_buffer_contents(tb), tiles, sizeof tiles);
        TRY(gpu_new_buffer(&x->g, 4, &nt));
        *(uint32_t *)sx_buffer_contents(nt) = NT;
        QgenMat m;
        static const uint32_t offs[3] = {3, 5, 7};
        static const uint32_t cfg[2] = {4, 32};
        TRY(qgen_ctx_mat(x, E, N, K, cfg, offs, &m));
        const double flop = 2.0 * M * K * N;
        Err e = OK;
        for (size_t v = 0; v < 7 && !e; v++) {
            e = qgen_ctx_pipe(x, v ? qgen_plain_src : qgen_src, vg[v], &p);
            GrRun r = {p, &m, xb, yb, tb, nt, NT, M, true};
            // gr_run's grid has out / 64 columns; the 32-row kernels take gr_run32's out / 32
            if (!e) e = timed(&x->g, &r, vrows[v] == 64 ? gr_run : gr_run32, &s);
            if (!e) {
                fprintf(out, "plain prompt experts     2048x512x2048 x32 4/32  %-15s %8s us  %6s TFLOP/s\n", vk[v],
                        FX(s * 1e6, 1), FX(flop / s / 1e12, 2));
                fflush(out);
            }
        }
        qgen_mat_deinit(&m);
        sx_buffer_release(tb);
        sx_buffer_release(nt);
        TRY(e);
    }
    sx_buffer_release(xb);
    sx_buffer_release(yb);
    return OK;
}

// ---- prompt-chunk routed experts at the Flash-Next shapes (SAETTA_QGEN_BENCH=experts) ------

typedef struct {
    sx_pipeline *p;
    const QgenMat *g, *u; // u NULL: one matrix
    sx_buffer *xb, *yb, *tb, *nt;
    size_t ntiles, M;
    bool gen;          // run-time (bits, group) argument at the end
    uint32_t tn, threads; // columns and threads per threadgroup (0: 64 and 128)
    sx_buffer *tok;       // the row -> token map (row-mapped gate + up), else NULL
} XpRun;

static void xp_run(const void *ctx, sx_cmd *cmd) {
    const XpRun *r = ctx;
    const uint32_t tn = r->tn ? r->tn : 64, th = r->threads ? r->threads : 128;
    sx_arg a[3], b[3];
    qgen_mat_args(r->g, a);
    uint32_t d[3] = {(uint32_t)r->g->in, (uint32_t)r->g->out, (uint32_t)r->M};
    if (r->u == NULL) {
        uint32_t st[2] = {(uint32_t)qgen_mat_w_stride(r->g), (uint32_t)qgen_mat_s_stride(r->g)};
        uint32_t q[2] = {r->g->bits, r->g->group};
        sx_arg args[11] = {a[0], a[1], a[2], gpu_buf_arg(r->xb), gpu_buf_arg(r->yb), gpu_bytes_arg(d, 12),
                           gpu_bytes_arg(r->g->sh, 12), gpu_buf_arg(r->tb), gpu_buf_arg(r->nt), gpu_bytes_arg(st, 8),
                           gpu_bytes_arg(q, 8)};
        sx_cmd_dispatch(cmd, r->p, args, r->gen ? 11 : 10, r->g->out / tn, r->ntiles, th);
        return;
    }
    qgen_mat_args(r->u, b);
    uint32_t st[4] = {(uint32_t)qgen_mat_w_stride(r->g), (uint32_t)qgen_mat_s_stride(r->g), (uint32_t)qgen_mat_w_stride(r->u),
                      (uint32_t)qgen_mat_s_stride(r->u)};
    uint32_t sh6[6] = {r->g->sh[0], r->g->sh[1], r->g->sh[2], r->u->sh[0], r->u->sh[1], r->u->sh[2]};
    uint32_t q[4] = {r->g->bits, r->g->group, r->u->bits, r->u->group};
    sx_arg args[14] = {a[0], a[1], a[2], b[0], b[1], b[2], gpu_buf_arg(r->xb), gpu_buf_arg(r->yb), gpu_bytes_arg(d, 12),
                       gpu_bytes_arg(sh6, 24), gpu_buf_arg(r->tb), gpu_buf_arg(r->nt), gpu_bytes_arg(st, 16), gpu_bytes_arg(q, 16)};
    if (r->tok) args[13] = gpu_buf_arg(r->tok);
    sx_cmd_dispatch(cmd, r->p, args, r->gen || r->tok ? 14 : 13, r->g->out / tn, r->ntiles, th);
}

// Tile table of moe_group (rows per tile tr) for E experts holding cnt[e] rows each.
static size_t xp_tiles(const uint32_t *cnt, size_t E, uint32_t tr, uint32_t (*tiles)[4]) {
    size_t nt = 0;
    uint32_t off = 0;
    for (size_t e = 0; e < E; e++) {
        for (uint32_t j = 0; j * tr < cnt[e]; j++) {
            tiles[nt][0] = (uint32_t)e;
            tiles[nt][1] = off + j * tr;
            tiles[nt][2] = off + (cnt[e] < (j + 1) * tr ? cnt[e] : (j + 1) * tr);
            tiles[nt][3] = 0;
            nt++;
        }
        off += cnt[e];
    }
    return nt;
}

// One variant of the bench: kernel name, tile rows, columns and threads per threadgroup,
// one matrix (down) or two (gate + up).
typedef struct {
    const char *name;
    uint32_t tm, tn, threads;
    bool down;
} XpVar;

static Err experts_bench(QgenCtx *x, FILE *out) {
    // (experts, gate / up format, down format): the full pack and the Coder
    static const struct {
        const char *name;
        uint32_t E, gu[2], dn[2];
        size_t T;
    } packs[] = {{"coder 4096", 256, {4, 64}, {5, 64}, 4096}, {"full 4096", 512, {4, 32}, {4, 32}, 4096},
                 {"coder 8192", 256, {4, 64}, {5, 64}, 8192}, {"full 8192", 512, {4, 32}, {4, 32}, 8192}};
    enum { H = 2560, FF = 640, TOPK = 10 };
    const char *sel = getenv("SAETTA_QGEN_EXPERTS"); // comma-separated variant names to run (default all)
    for (size_t pi = 0; pi < COUNT(packs); pi++) {
        const uint32_t E = packs[pi].E;
        const size_t M = packs[pi].T * TOPK;
        // skewed routing: expert e gets a share proportional to u^2 + 0.05 (a few hot experts)
        uint32_t *cnt = calloc(E, 4);
        double *wt = calloc(E, sizeof(double)), sum = 0;
        for (uint32_t e = 0; e < E; e++) {
            double u = qgen_prng_float(&x->rng);
            wt[e] = u * u + 0.05;
            sum += wt[e];
        }
        size_t given = 0;
        for (uint32_t e = 0; e < E; e++) {
            cnt[e] = (uint32_t)(M * wt[e] / sum);
            given += cnt[e];
        }
        for (uint32_t e = 0; given < M; e = (e + 1) % E, given++) cnt[e]++;
        static const uint32_t trs[4] = {32, 64, 96, 128};
        sx_buffer *tb[4], *ntb[4];
        size_t ntl[4];
        for (int i = 0; i < 4; i++) {
            uint32_t(*t)[4] = calloc(M / trs[i] + E + 1, 16);
            ntl[i] = xp_tiles(cnt, E, trs[i], t);
            TRY(gpu_new_buffer(&x->g, ntl[i] * 16, &tb[i]));
            memcpy(sx_buffer_contents(tb[i]), t, ntl[i] * 16);
            TRY(gpu_new_buffer(&x->g, 4, &ntb[i]));
            *(uint32_t *)sx_buffer_contents(ntb[i]) = (uint32_t)ntl[i];
            free(t);
        }
        sx_buffer *xh, *hh, *yd, *tokb;
        TRY(qgen_ctx_halfs(x, M * H, &xh));
        // the row -> token map of a chunk (each token's 10 slots spread over the experts' runs)
        TRY(gpu_new_buffer(&x->g, M * 4, &tokb));
        for (size_t i = 0; i < M; i++) ((uint32_t *)sx_buffer_contents(tokb))[i] = (uint32_t)((i * 2654435761u) % packs[pi].T);
        TRY(qgen_ctx_halfs(x, M * FF, &hh));
        TRY(gpu_new_buffer(&x->g, M * H * 4, &yd));
        QgenMat mg, mu, md;
        static const uint32_t o0[3] = {3, 5, 7}, o1[3] = {1, 9, 2}, o2[3] = {6, 2, 11};
        TRY(qgen_ctx_mat(x, E, FF, H, packs[pi].gu, o0, &mg));
        TRY(qgen_ctx_mat(x, E, FF, H, packs[pi].gu, o1, &mu));
        TRY(qgen_ctx_mat(x, E, H, FF, packs[pi].dn, o2, &md));
        const double fgu = 4.0 * M * H * FF, fdn = 2.0 * M * H * FF;
        fprintf(out, "experts %s: %u experts, %zu rows (%.0f per expert), tiles %zu / %zu / %zu / %zu (32 / 64 / 96 / 128 rows)\n",
                packs[pi].name, E, M, (double)M / E, ntl[0], ntl[1], ntl[2], ntl[3]);
        const bool f32 = packs[pi].gu[0] == 4 && packs[pi].gu[1] == 32;
        char gun[48], gum[48], dnh[48], dnf[48];
        snprintf(gun, sizeof gun, "qn_gu_%u_%u", mg.bits, mg.group);
        snprintf(gum, sizeof gum, "qn_gu_map_%u_%u", mg.bits, mg.group);
        snprintf(dnh, sizeof dnh, "qn_mm_%u_%u_h", md.bits, md.group);
        snprintf(dnf, sizeof dnf, "qn_mm_%u_%u_f", md.bits, md.group);
        const XpVar vars[] = {{f32 ? "qmmh_gu_g_4_32" : "qmmh_gu_g_gen", 64, 64, 128, false}, {gun, 64, 32, 128, false},
                              {gum, 64, 32, 128, false},
                              {f32 ? "qmmh_g_4_32" : "qmmh_g_gen", 64, 64, 128, true},        {dnf, 64, 64, 128, true},
                              {dnh, 64, 64, 128, true}};
        for (size_t vi = 0; vi < COUNT(vars); vi++) {
            const XpVar *v = &vars[vi];
            if (sel) { // a comma-separated token occurs in the name
                bool hit = false;
                for (const char *t = sel; *t && !hit;) {
                    size_t n = strcspn(t, ",");
                    for (const char *q = v->name; *q && !hit; q++) hit = n > 0 && strncmp(q, t, n) == 0;
                    t += n + (t[n] == ',');
                }
                if (!hit) continue;
            }
            const bool old = strncmp(v->name, "qmmh", 4) == 0;
            const char *src = old ? (f32 ? qmm_mpp_src : qgen_mpp_src) : qgen_moe_src;
            sx_pipeline *p;
            Err e = qgen_ctx_pipe(x, src, v->name, &p);
            if (e) {
                fprintf(out, "  %-24s %s\n", v->name, e);
                continue;
            }
            const int ti = v->tm == 32 ? 0 : v->tm == 64 ? 1 : v->tm == 96 ? 2 : 3;
            const bool map = strstr(v->name, "_map_") != NULL;
            XpRun r = {p,       v->down ? &md : &mg, v->down ? NULL : &mu, v->down ? hh : xh, v->down ? yd : hh, tb[ti], ntb[ti],
                       ntl[ti], M,  old && !f32,  v->tn,     v->threads, map ? tokb : NULL};
            double s;
            TRY(timed(&x->g, &r, xp_run, &s));
            fprintf(out, "  %s %-24s %8s us %6s TFLOP/s\n", v->down ? "down   " : "gate+up", v->name, FX(s * 1e6, 1),
                    FX((v->down ? fdn : fgu) / s / 1e12, 1));
            fflush(out);
        }
        qgen_mat_deinit(&mg);
        qgen_mat_deinit(&mu);
        qgen_mat_deinit(&md);
        sx_buffer *bs[] = {tb[0], tb[1], tb[2], tb[3], ntb[0], ntb[1], ntb[2], ntb[3], xh, hh, yd, tokb};
        for (size_t i = 0; i < COUNT(bs); i++) sx_buffer_release(bs[i]);
        free(cnt);
        free(wt);
    }
    return OK;
}

// ---- the Flash-Next GDN recurrence of a 4,096-token prompt chunk (SAETTA_QGEN_BENCH=gdn) -----

typedef struct {
    sx_pipeline *p;
    sx_arg a[10];
    size_t cols; // threadgroups per head
} GdnRun;

static void gdn_run(const void *ctx, sx_cmd *cmd) {
    const GdnRun *r = ctx;
    sx_cmd_dispatch(cmd, r->p, r->a, 10, r->cols, 48, 64);
}

static Err gdn_bench(QgenCtx *x, FILE *out) {
    enum { NK = 16, NV = 48, DK = 128, DV = 128, KD = NK * DK, CONV = 2 * KD + NV * DV, T = 4096 };
    sx_buffer *cv, *ga, *gb, *al, *dt, *s0, *st, *o, *h;
    TRY(qgen_ctx_floats(x, (size_t)T * CONV, -0.3f, 0.3f, &cv));
    TRY(qgen_ctx_floats(x, (size_t)T * NV, -4, 4, &ga));
    TRY(qgen_ctx_floats(x, (size_t)T * NV, -3, 3, &gb));
    TRY(qgen_ctx_floats(x, NV, -3, 1, &al));
    TRY(qgen_ctx_floats(x, NV, -1, 1, &dt));
    TRY(qgen_ctx_floats(x, (size_t)NV * DK * DV, -0.5f, 0.5f, &s0));
    TRY(gpu_new_buffer(&x->g, (size_t)NV * DK * DV * 4, &st));
    TRY(gpu_new_buffer(&x->g, (size_t)T * NV * DV * 4, &o));
    TRY(gpu_new_buffer(&x->g, 16, &h));
    static struct { uint32_t nk, nv, dk, dv, key_dim, conv_dim, T; float eps; uint32_t save, slot; } gp = {NK, NV, DK, DV, KD, CONV, T, 1e-6f, 0, 0};
    static const char *const nm[2] = {"gdn_step", "gdn_step_t"};
    for (int i = 0; i < 2; i++) {
        GdnRun r = {NULL, {gpu_buf_arg(cv), gpu_buf_arg(ga), gpu_buf_arg(gb), gpu_buf_arg(al), gpu_buf_arg(dt), gpu_buf_arg(st),
                           gpu_buf_arg(o), gpu_bytes_arg(&gp, sizeof gp), gpu_buf_arg(h), gpu_buf_arg(s0)},
                    8};
        TRY(qgen_ctx_pipe(x, gdn_dec_src, nm[i], &r.p));
        double s;
        TRY(timed(&x->g, &r, gdn_run, &s));
        fprintf(out, "gdn %-12s T %d: %8s us per layer\n", nm[i], T, FX(s * 1e6, 1));
    }
    sx_buffer *bs[] = {cv, ga, gb, al, dt, s0, st, o, h};
    for (size_t i = 0; i < COUNT(bs); i++) sx_buffer_release(bs[i]);
    return OK;
}

// ---- DeepSeek-V4.1 dense linears on Q5_K / Q8_0 (src/dsv41_dense.h) ----------------------------
// On the pack's own tensors (SAETTA_DSV41_PACK, default ~/Models/ISTA-DASLab/DeepSeek-V4.1-Flash-
// 1017-GSQ-RCO-Coder-GGUF; skipped when absent). Decode, T = 1 and 8: every dense matvec of one
// layer as the model runs them (q_a + kv paired, q_b, wo_a grouped, wo_b, shared gate + up with
// the SwiGLU, shared down) over layers 2 to 9 in one command buffer (920 MB, past the system
// cache), the head, engram_kv of layers 1 and 14; GB/s of weight bytes against the 509 GB/s GPU
// read bandwidth (docs/ceiling.md B_gpu, saetta_private), and the per-token projection for 40
// layers + head + Engram. Prompt: 2048 tokens on attn_output_b (Q5_K 5120 x 8192), attn_q_b (Q5_K
// 32768 x 1280) and attn_q_a (Q8_0 1280 x 5120), tensor ops and simdgroup paths, TFLOP/s against
// the MLX 4-bit affine accelerator kernel (qmmh_4_32) on random weights of the same shape.
enum { D41B_FIRST = 2, D41B_NL = 8, D41B_PER = 8 };
static const char *const d41b_names[D41B_PER] = {"attn_q_a", "attn_kv", "attn_q_b", "attn_output_a",
                                                   "attn_output_b", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"};

typedef struct {
    const Dsv41DensePipes *p;
    const Dsv41Lin (*ly)[D41B_PER];
    size_t nly;
    const Dsv41Lin *one; // a single matvec (head, engram) when set; nly ignored
    sx_buffer *x, *y, *h;
    uint32_t T;
    // prompt
    const Dsv41Lin *mm;
    sx_buffer *xh;
    bool plain;
} D41DenseRun;

static void d41_dec_run(const void *ctx, sx_cmd *c) {
    const D41DenseRun *r = ctx;
    const sx_arg x = gpu_buf_arg(r->x), y = gpu_buf_arg(r->y), h = gpu_buf_arg(r->h);
    if (r->one) {
        for (size_t i = 0; i < r->nly; i++) dsv41_encode_mv(r->p, c, &r->one[i], x, r->one[i].in, r->one[i].out, y, r->one[i].out, r->T);
        return;
    }
    for (size_t l = 0; l < r->nly; l++) {
        const Dsv41Lin *w = r->ly[l];
        dsv41_encode_mv_dual(r->p, c, &w[0], &w[1], x, w[0].in, y, w[0].out, h, w[1].out, r->T);
        dsv41_encode_mv(r->p, c, &w[2], x, w[2].in, w[2].out, y, w[2].out, r->T);
        const uint32_t groups = w[3].out / 1024; // 8 groups of 1024 rows, 4096 inputs each
        dsv41_encode_mv(r->p, c, &w[3], x, groups * w[3].in, 1024, y, w[3].out, r->T);
        dsv41_encode_mv(r->p, c, &w[4], x, w[4].in, w[4].out, y, w[4].out, r->T);
        dsv41_encode_mv_gateup(r->p, c, &w[5], &w[6], 10.0f, x, w[5].in, h, w[5].out, r->T);
        dsv41_encode_mv(r->p, c, &w[7], x, w[7].in, w[7].out, y, w[7].out, r->T);
    }
}

static void d41_mm_run(const void *ctx, sx_cmd *c) {
    const D41DenseRun *r = ctx;
    dsv41_encode_mm(r->p, c, r->mm, gpu_buf_arg(r->xh), r->mm->in, r->mm->out, gpu_buf_arg(r->y), r->mm->out, 2048, r->plain);
}

typedef struct {
    sx_pipeline *p;
    const QgenMat *m;
    sx_buffer *xh, *y;
} AffRun;

static void d41_aff_run(const void *ctx, sx_cmd *c) {
    const AffRun *r = ctx;
    sx_arg a[3];
    qgen_mat_args(r->m, a);
    uint32_t d[3] = {(uint32_t)r->m->in, (uint32_t)r->m->out, 2048};
    sx_arg args[7] = {a[0], a[1], a[2], gpu_buf_arg(r->xh), gpu_buf_arg(r->y), gpu_bytes_arg(d, 12), gpu_bytes_arg(r->m->sh, 12)};
    sx_cmd_dispatch(c, r->p, args, 7, r->m->out / 64, 2048 / 64, 128);
}

// The tensor as a Dsv41Lin, its bytes added to *bytes and read once on the CPU (one word per page),
// so the timed runs do not wait on the SSD.
static Err d41_lin(const Pack *pk, const Gpu *g, const char *name, Dsv41Lin *l, double *bytes) {
    const TensorInfo *t = pack_get(pk, str(name));
    if (!t) return "NoTensor";
    TRY(dsv41_lin(g, t, l));
    *bytes += (double)t->nbytes;
    const volatile uint8_t *d = pack_data(pk, t);
    uint32_t sink = 0;
    for (uint64_t o = 0; o < t->nbytes; o += 4096) sink += d[o];
    (void)sink;
    return OK;
}

static Err dsv41_bench_pack(QgenCtx *x, FILE *out, const Pack *pk, Gpu *g) {
    Dsv41DensePipes p;
    TRY(dsv41_dense_init(g, &p));
    Dsv41Lin ly[D41B_NL][D41B_PER], head, eng[2];
    double ly_bytes = 0, head_bytes = 0, eng_bytes = 0;
    char nm[96];
    for (size_t l = 0; l < D41B_NL; l++)
        for (size_t i = 0; i < D41B_PER; i++) {
            snprintf(nm, sizeof nm, "blk.%zu.%s.weight", D41B_FIRST + l, d41b_names[i]);
            TRY(d41_lin(pk, g, nm, &ly[l][i], &ly_bytes));
        }
    TRY(d41_lin(pk, g, "output.weight", &head, &head_bytes));
    TRY(d41_lin(pk, g, "blk.1.engram_kv.weight", &eng[0], &eng_bytes));
    TRY(d41_lin(pk, g, "blk.14.engram_kv.weight", &eng[1], &eng_bytes));
    sx_buffer *xb, *yb, *hb, *xh;
    TRY(gpu_new_buffer(g, (size_t)8 * 32768 * 4, &xb));
    QgenPrng *rng = &x->rng;
    for (size_t i = 0; i < (size_t)8 * 32768; i++) gpu_floats(xb)[i] = qgen_prng_float(rng) * 2 - 1;
    TRY(gpu_new_buffer(g, (size_t)2048 * 32768 * 4, &yb));
    TRY(gpu_new_buffer(g, (size_t)8 * 2304 * 4, &hb));
    TRY(gpu_new_buffer(g, (size_t)2048 * 8192 * 2, &xh));
    { // random half inputs for the prompt matmuls
        _Float16 *hp = sx_buffer_contents(xh);
        for (size_t i = 0; i < (size_t)2048 * 8192; i++) hp[i] = (_Float16)(qgen_prng_float(rng) * 2 - 1);
    }
    static const double BW = 509e9; // docs/ceiling.md B_gpu (median)
    static const uint32_t Ts[2] = {1, 8};
    for (size_t ti = 0; ti < 2; ti++) {
        const uint32_t T = Ts[ti];
        double s_ly, s_head, s_eng;
        D41DenseRun r = {.p = &p, .ly = (const Dsv41Lin(*)[D41B_PER])ly, .nly = D41B_NL, .x = xb, .y = yb, .h = hb, .T = T};
        TRY(timed(g, &r, d41_dec_run, &s_ly));
        r.one = &head, r.nly = 1;
        TRY(timed(g, &r, d41_dec_run, &s_head));
        r.one = eng, r.nly = 2;
        TRY(timed(g, &r, d41_dec_run, &s_eng));
        const double per_ly = s_ly / D41B_NL, by_ly = ly_bytes / D41B_NL;
        fprintf(out, "dsv41 dense T=%u layer (8 matvecs, %5s MB) %8s us  %6s GB/s  %5s%% of %3.0f GB/s\n", T,
                FX(by_ly / 1e6, 1), FX(per_ly * 1e6, 1), FX(by_ly / per_ly / 1e9, 1), FX(100 * by_ly / per_ly / BW, 1), BW / 1e9);
        fprintf(out, "dsv41 dense T=%u head 129280x5120 q5_k     %8s us  %6s GB/s  %5s%%\n", T, FX(s_head * 1e6, 1),
                FX(head_bytes / s_head / 1e9, 1), FX(100 * head_bytes / s_head / BW, 1));
        fprintf(out, "dsv41 dense T=%u engram_kv x2 25600x6144   %8s us  %6s GB/s  %5s%%\n", T, FX(s_eng * 1e6, 1),
                FX(eng_bytes / s_eng / 1e9, 1), FX(100 * eng_bytes / s_eng / BW, 1));
        const double tok = 40 * per_ly + s_head + s_eng, bound = (40 * by_ly + head_bytes + eng_bytes) / BW;
        fprintf(out, "dsv41 dense T=%u per step: 40 layers + head + engram %7s ms (bound %s ms, %s ms per token)\n", T,
                FX(tok * 1e3, 2), FX(bound * 1e3, 2), FX(tok * 1e3 / T, 2));
        fflush(out);
    }
    // prompt matmuls, 2048 tokens
    struct {
        const Dsv41Lin *l;
        const char *name;
    } mms[3] = {{&ly[0][4], "attn_output_b q5_k  5120x8192"}, {&ly[0][2], "attn_q_b      q5_k 32768x1280"},
                {&ly[0][0], "attn_q_a      q8_0  1280x5120"}};
    for (size_t i = 0; i < 3; i++) {
        const double flop = 2.0 * 2048 * mms[i].l->out * mms[i].l->in;
        for (int v = 0; v < 2; v++) {
            if (v == 0 && !p.mm[0]) continue;
            D41DenseRun r = {.p = &p, .y = yb, .mm = mms[i].l, .xh = xh, .plain = v == 1};
            double s;
            TRY(timed(g, &r, d41_mm_run, &s));
            fprintf(out, "dsv41 prompt 2048 %s %-10s %8s us  %6s TFLOP/s\n", mms[i].name, v ? "simdgroup" : "tensor ops",
                    FX(s * 1e6, 1), FX(flop / s / 1e12, 2));
            fflush(out);
        }
    }
    if (p.mm[0]) { // the affine 4-bit / 32 accelerator kernel on random weights of the same shapes
        sx_pipeline *ap;
        TRY(qgen_ctx_pipe(x, qmm_mpp_src, "qmmh_4_32", &ap));
        sx_buffer *xh2, *y2;
        TRY(qgen_ctx_halfs(x, (size_t)2048 * 8192, &xh2));
        TRY(gpu_new_buffer(&x->g, (size_t)2048 * 32768 * 4, &y2));
        static const size_t shp[3][2] = {{5120, 8192}, {32768, 1280}, {1280, 5120}};
        static const uint32_t cfg[2] = {4, 32}, offs[3] = {0, 0, 0};
        for (size_t i = 0; i < 3; i++) {
            QgenMat m;
            TRY(qgen_ctx_mat(x, 1, shp[i][0], shp[i][1], cfg, offs, &m));
            AffRun r = {ap, &m, xh2, y2};
            double s;
            Err e = timed(&x->g, &r, d41_aff_run, &s);
            qgen_mat_deinit(&m);
            TRY(e);
            fprintf(out, "dsv41 prompt 2048 affine 4/32 %5zux%-5zu qmmh_4_32  %8s us  %6s TFLOP/s\n", shp[i][0], shp[i][1],
                    FX(s * 1e6, 1), FX(2.0 * 2048 * shp[i][0] * shp[i][1] / s / 1e12, 2));
            fflush(out);
        }
        sx_buffer_release(xh2);
        sx_buffer_release(y2);
    }
    sx_buffer *bs[] = {xb, yb, hb, xh};
    for (size_t i = 0; i < COUNT(bs); i++) sx_buffer_release(bs[i]);
    return OK;
}

static Err dsv41_dense_bench(QgenCtx *x, FILE *out) {
    const char *dir = getenv("SAETTA_DSV41_PACK");
    if (!dir) dir = path_join(x->arena, env_or("HOME", "/"), "Models/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF");
    struct stat st;
    if (stat(dir, &st) != 0 || !S_ISDIR(st.st_mode)) {
        fprintf(out, "dsv41 dense: no pack at %s, skipped\n", dir);
        return OK;
    }
    Pack pk;
    TRY(pack_open(x->arena, dir, &pk));
    Gpu g;
    Err e = gpu_init(x->arena, &pk, &g);
    if (!e) {
        e = dsv41_bench_pack(x, out, &pk, &g);
        gpu_deinit(&g);
    }
    pack_close(&pk);
    return e;
}

// The DeepSeek-V4.1 kernel benches: "dsv41" runs every group, "dsv41-moe", "dsv41-dense" or
// "dsv41-attn" one of them.
static Err dsv41_bench(QgenCtx *x, FILE *out, const char *which) {
    bool all = strcmp(which, "dsv41") == 0;
    if (all || strcmp(which, "dsv41-moe") == 0) TRY(dsv41_moe_bench(x, out));
    if (all || strcmp(which, "dsv41-dense") == 0) TRY(dsv41_dense_bench(x, out));
    if (all || strcmp(which, "dsv41-attn") == 0) TRY(dsv41_attn_bench(x, out));
    return OK;
}

// Decode matvecs: 24 distinct copies of the matrix per command buffer (more than the system
// cache), GB/s of weights + scales + biases. Expert matvec: 10 slots x 24 reps over 240
// distinct experts [640][2560]. Prompt grouped expert matmul (accelerators): 2048 rows over
// 32 experts [640][2560], TFLOP/s.
Err qgen_bench(Arena *a, FILE *out) {
    QgenCtx x;
    TRY(qgen_ctx_init(a, &x));
    // SAETTA_QGEN_BENCH=plain: only the prompt matmuls of GPUs without tensor ops
    const char *only = getenv("SAETTA_QGEN_BENCH");
    if (only && strcmp(only, "plain") == 0) return plain_bench(&x, out);
    if (only && strcmp(only, "experts") == 0) return experts_bench(&x, out);
    if (only && strcmp(only, "gdn") == 0) return gdn_bench(&x, out);
    // dsv41: the DeepSeek-V4.1 kernels (dsv41-moe, dsv41-dense, dsv41-attn for one group)
    if (only && strncmp(only, "dsv41", 5) == 0) return dsv41_bench(&x, out, only);
    if (only && strcmp(only, "bonsai") == 0) return bonsai_bench(&x, out);
    static const uint32_t cfgs[3][2] = {{4, 32}, {4, 64}, {5, 64}};
    static const size_t shapes[2][2] = {{6144, 2560}, {2560, 10240}}; // out x in
    sx_buffer *xb, *yb;
    TRY(qgen_ctx_floats(&x, 10240 * 16, -1, 1, &xb));
    TRY(gpu_new_buffer(&x.g, 10 * 10240 * 4 * 16, &yb));
    sx_pipeline *p;
    double s;
    for (size_t si = 0; si < 2; si++) {
        const size_t *shp = shapes[si];
        for (size_t ci = 0; ci < 3; ci++) {
            const uint32_t *cfg = cfgs[ci];
            QgenMat mats[24];
            for (size_t i = 0; i < 24; i++) {
                uint32_t offs[3];
                qgen_offs_for(i, 0, offs);
                Err e = qgen_ctx_mat(&x, 1, shp[0], shp[1], cfg, offs, &mats[i]);
                if (e) {
                    for (size_t j = 0; j < i; j++) qgen_mat_deinit(&mats[j]);
                    return e;
                }
            }
            double by = 0;
            for (size_t i = 0; i < 24; i++) by += (double)(qgen_mat_w_stride(&mats[i]) + 2 * qgen_mat_s_stride(&mats[i]));
            Err e = OK;
            if (ci == 0) {
                e = qgen_ctx_pipe(&x, qmatvec_src, "qmatvec_4_32", &p);
                MvRun r = {p, mats, 24, xb, yb, false};
                if (!e) e = timed(&x.g, &r, mv_run, &s);
                if (!e)
                    fprintf(out, "matvec %5zux%5zu qmatvec_4_32       4/32  %7s us  %6s GB/s\n", shp[0], shp[1],
                            FX(s * 1e6 / 24, 2), FX(by / s / 1e9, 1));
            }
            if (!e) e = qgen_ctx_pipe(&x, qgen_src, "qmatvec_gen", &p);
            if (!e) {
                MvRun r = {p, mats, 24, xb, yb, true};
                e = timed(&x.g, &r, mv_run, &s);
            }
            if (!e) {
                fprintf(out, "matvec %5zux%5zu qmatvec_gen        %u/%-3u %7s us  %6s GB/s\n", shp[0], shp[1], cfg[0],
                        cfg[1], FX(s * 1e6 / 24, 2), FX(by / s / 1e9, 1));
                fflush(out);
            }
            for (size_t i = 0; i < 24; i++) qgen_mat_deinit(&mats[i]);
            TRY(e);
        }
    }
    { // decode routed experts
        enum { E = 240, slots = 10, reps = 24 };
        sx_buffer *idx;
        TRY(gpu_new_buffer(&x.g, E * 4, &idx));
        uint32_t *ip = sx_buffer_contents(idx);
        for (size_t i = 0; i < E; i++) ip[i] = (uint32_t)((i * 97) % E);
        for (size_t ci = 0; ci < 3; ci++) {
            const uint32_t *cfg = cfgs[ci];
            QgenMat m;
            static const uint32_t offs[3] = {3, 5, 7};
            TRY(qgen_ctx_mat(&x, E, 640, 2560, cfg, offs, &m));
            double by = (double)(slots * reps * (qgen_mat_w_stride(&m) + 2 * qgen_mat_s_stride(&m)));
            Err e = OK;
            if (ci == 0) {
                e = qgen_ctx_pipe(&x, qmatvec_src, "qmatvec_expert_4_32", &p);
                ExRun r = {p, &m, xb, yb, idx, slots, reps, false};
                if (!e) e = timed(&x.g, &r, ex_run, &s);
                if (!e)
                    fprintf(out, "expert  640x 2560 x10 qmatvec_expert_4_32 4/32 %7s us  %6s GB/s\n", FX(s * 1e6 / reps, 2),
                            FX(by / s / 1e9, 1));
            }
            if (!e) e = qgen_ctx_pipe(&x, qgen_src, "qmatvec_expert_gen", &p);
            if (!e) {
                ExRun r = {p, &m, xb, yb, idx, slots, reps, true};
                e = timed(&x.g, &r, ex_run, &s);
            }
            if (!e) {
                fprintf(out, "expert  640x 2560 x10 qmatvec_expert_gen  %u/%-3u %7s us  %6s GB/s\n", cfg[0], cfg[1],
                        FX(s * 1e6 / reps, 2), FX(by / s / 1e9, 1));
                fflush(out);
            }
            qgen_mat_deinit(&m);
            TRY(e);
        }
    }
    { // prompt grouped experts on the accelerators
        enum { E = 32, M = 2048, K = 2560, N = 640 };
        sx_buffer *xh, *yh, *tb, *nt;
        TRY(qgen_ctx_halfs(&x, (size_t)M * K, &xh));
        TRY(gpu_new_buffer(&x.g, (size_t)M * N * 4, &yh));
        uint32_t tiles[E][4];
        for (uint32_t i = 0; i < E; i++) {
            tiles[i][0] = i;
            tiles[i][1] = i * 64;
            tiles[i][2] = i * 64 + 64;
            tiles[i][3] = 0;
        }
        TRY(gpu_new_buffer(&x.g, sizeof tiles, &tb));
        memcpy(sx_buffer_contents(tb), tiles, sizeof tiles);
        TRY(gpu_new_buffer(&x.g, 4, &nt));
        *(uint32_t *)sx_buffer_contents(nt) = E;
        double flop = 2.0 * M * K * N;
        for (size_t ci = 0; ci < 3; ci++) {
            const uint32_t *cfg = cfgs[ci];
            QgenMat m;
            static const uint32_t offs[3] = {3, 5, 7};
            TRY(qgen_ctx_mat(&x, E, N, K, cfg, offs, &m));
            Err e = OK;
            if (ci == 0) {
                e = qgen_ctx_pipe(&x, qmm_mpp_src, "qmmh_g_4_32", &p);
                GrRun r = {p, &m, xh, yh, tb, nt, E, M, false};
                if (!e) e = timed(&x.g, &r, gr_run, &s);
                if (!e)
                    fprintf(out, "prompt experts 2048x640x2560 qmmh_g_4_32 4/32  %7s us  %6s TFLOP/s\n", FX(s * 1e6, 1),
                            FX(flop / s / 1e12, 1));
            }
            if (!e) e = qgen_ctx_pipe(&x, qgen_mpp_src, "qmmh_g_gen", &p);
            if (!e) {
                GrRun r = {p, &m, xh, yh, tb, nt, E, M, true};
                e = timed(&x.g, &r, gr_run, &s);
            }
            if (!e) {
                fprintf(out, "prompt experts 2048x640x2560 qmmh_g_gen  %u/%-3u %7s us  %6s TFLOP/s\n", cfg[0], cfg[1],
                        FX(s * 1e6, 1), FX(flop / s / 1e12, 1));
                fflush(out);
            }
            qgen_mat_deinit(&m);
            TRY(e);
        }
    }
    TRY(dsv4_bench(&x, out));
    TRY(dsv41_bench(&x, out, "dsv41")); // DeepSeek-V4.1-Flash kernels, when the pack is present
    TRY(attn27_bench(a, out, NULL, 0)); // Qwen3.8-27B prompt attention (src/attn27.h)
    TRY(plain_bench(&x, out));          // prompt matmuls without tensor ops
    TRY(bonsai_bench(&x, out));         // Ternary Bonsai 2.5 27B kernels (src/bonsai.h)
    return OK;
}
