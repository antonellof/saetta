// DeepSeek-V4.1-Flash routed-expert kernels (src/kernels/dsv41_moe.metal) against the scalar
// reference (src/dsv41_ref_iq.c), on random IQ blocks and on the pack's own expert blocks when
// its shards are present (src/dsv41_ref_iq.h dsv41_gguf_locate).
//
//   dequantization (dsv41_dequant_<type>)   bit-exact against ggml's formulas
//   h (gate, up, clamped SwiGLU)            against the reference on the same x
//   y (down, route weights, slot-order sum) against the reference on the GPU's own h
//   y end to end                            against the reference's own h
// The bounds are TOL_DSV41_MOE_REL (src/tolerances.h): f32 summation order only.
#include <math.h>
#include <stdlib.h>
#include <unistd.h>
#include <fcntl.h>

#include "../dsv41_moe.h"
#include "../dsv41_ref_iq.h"
#include "../gpu.h"
#include "../qgen.h"
#include "../test.h"
#include "../tolerances.h"

#define DIM DSV41_MOE_DIM
#define INTER DSV41_MOE_INTER
#define TOPK DSV41_MOE_TOPK

typedef struct {
    Arena arena;
    Gpu g;
    QgenPrng rng;
    bool ready;
} Ctx;
static Ctx C;

static Err ctx_get(void) {
    if (C.ready) return OK;
    Pack empty = {0};
    TRY(gpu_init(&C.arena, &empty, &C.g));
    qgen_prng_init(&C.rng, 0xd541e9);
    C.ready = true;
    return OK;
}

static Err pipe_get(uint32_t type, const char *which, bool t1, sx_pipeline **out) {
    static struct {
        char name[48];
        sx_pipeline *p;
    } cache[32];
    static size_t n;
    char name[48];
    if (!dsv41_moe_kernel(type, which, t1, name, sizeof name)) return "BadType";
    for (size_t i = 0; i < n; i++)
        if (strcmp(cache[i].name, name) == 0) return *out = cache[i].p, OK;
    if (n == COUNT(cache)) return "TooManyPipelines";
    TRY(gpu_pipeline(&C.g, dsv41_moe_src, name, out));
    memcpy(cache[n].name, name, sizeof name);
    cache[n++].p = *out;
    return OK;
}

static float frand(void) { return qgen_prng_float(&C.rng); }

static uint16_t f16_bits(float v) {
    _Float16 h = (_Float16)v;
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}

// Random blocks: any bit pattern is a valid block apart from the f16 block scale, which is set to
// a value in [lo, hi) (IQ1_M keeps it in the top nibbles of its four scale words).
static void random_blocks(uint32_t type, uint8_t *b, size_t nblocks, float lo, float hi) {
    const size_t bb = dsv41_iq_block_bytes(type);
    qgen_prng_bytes(&C.rng, b, nblocks * bb);
    for (size_t i = 0; i < nblocks; i++) {
        uint8_t *p = b + i * bb;
        const uint16_t d = f16_bits(lo + (hi - lo) * frand());
        if (type == DSV41_IQ1_M) {
            for (int k = 0; k < 4; k++) p[48 + 2 * k + 1] = (uint8_t)((p[48 + 2 * k + 1] & 0x0f) | (((d >> (4 * k)) & 0xf) << 4));
        } else {
            p[0] = (uint8_t)d;
            p[1] = (uint8_t)(d >> 8);
        }
    }
}

// GPU dequantization of nblocks blocks at b, compared bit for bit with the reference.
static void check_dequant(int *failed_, uint32_t type, const uint8_t *b, size_t nblocks) {
    EXPECT_OK(ctx_get());
    sx_pipeline *p;
    EXPECT_OK(pipe_get(type, "dequant", false, &p));
    const size_t bb = dsv41_iq_block_bytes(type);
    sx_buffer *wb, *yb;
    EXPECT_OK(gpu_new_buffer(&C.g, nblocks * bb + 16, &wb));
    EXPECT_OK(gpu_new_buffer(&C.g, nblocks * 256 * 4, &yb));
    memcpy(sx_buffer_contents(wb), b, nblocks * bb);
    const uint32_t n = (uint32_t)nblocks;
    sx_arg a[] = {gpu_buf_arg(wb), gpu_buf_arg(yb), gpu_u32_arg(&n)};
    char err[256];
    EXPECT(sx_dispatch_sync(C.g.dev, p, a, COUNT(a), (nblocks + 7) / 8, 64, err, sizeof err) == 0);
    float *ref = malloc(nblocks * 256 * 4);
    EXPECT(ref);
    dsv41_iq_dequant(type, b, ref, nblocks * 256);
    size_t diff = 0;
    const float *y = gpu_floats(yb);
    for (size_t i = 0; i < nblocks * 256; i++) diff += memcmp(&y[i], &ref[i], 4) != 0;
    free(ref);
    sx_buffer_release(wb);
    sx_buffer_release(yb);
    if (diff) dbg("dsv41 dequant %s: %zu of %zu weights differ\n", dsv41_iq_name(type), diff, nblocks * 256);
    EXPECT_EQ(diff, 0);
}

// One layer's experts in GPU buffers: experts [0, ne) of gate, up and down.
typedef struct {
    uint32_t gu, dn;
    size_t ne;
    sx_buffer *G, *U, *D;
    char what[64];
} Layer;

static void layer_free(Layer *l) {
    sx_buffer *b[] = {l->G, l->U, l->D};
    for (size_t i = 0; i < 3; i++)
        if (b[i]) sx_buffer_release(b[i]);
}

static Err random_layer(uint32_t gu, uint32_t dn, size_t ne, Layer *l) {
    TRY(ctx_get());
    *l = (Layer){gu, dn, ne, NULL, NULL, NULL, {0}};
    snprintf(l->what, sizeof l->what, "random %s/%s", dsv41_iq_name(gu), dsv41_iq_name(dn));
    const size_t gb = dsv41_moe_expert_bytes(gu, false), db = dsv41_moe_expert_bytes(dn, true);
    TRY(gpu_new_buffer(&C.g, ne * gb, &l->G));
    TRY(gpu_new_buffer(&C.g, ne * gb, &l->U));
    TRY(gpu_new_buffer(&C.g, ne * db, &l->D));
    // scales for g, u of a few units (x in [-2, 2)), past the clamp at 10 now and then
    random_blocks(gu, sx_buffer_contents(l->G), ne * gb / dsv41_iq_block_bytes(gu), 2e-3f, 1.5e-2f);
    random_blocks(gu, sx_buffer_contents(l->U), ne * gb / dsv41_iq_block_bytes(gu), 2e-3f, 1.5e-2f);
    random_blocks(dn, sx_buffer_contents(l->D), ne * db / dsv41_iq_block_bytes(dn), 2e-3f, 1.5e-2f);
    return OK;
}

static Err read_at(const char *path, uint64_t off, void *dst, size_t n) {
    const int fd = open(path, O_RDONLY);
    if (fd < 0) return "OpenFailed";
    size_t done = 0;
    while (done < n) {
        const ssize_t r = pread(fd, (uint8_t *)dst + done, n - done, (off_t)(off + done));
        if (r <= 0) break;
        done += (size_t)r;
    }
    close(fd);
    return done == n ? OK : "ReadFailed";
}

// Experts [0, ne) of layer il from the pack's shards; false (nothing allocated) when absent.
static bool real_layer(int il, size_t ne, Layer *l, Err *err) {
    static const char *const names[3] = {"gate", "up", "down"};
    char path[3][1100], name[64];
    uint32_t type[3];
    uint64_t off[3], bytes[3];
    *err = OK;
    for (int k = 0; k < 3; k++) {
        snprintf(name, sizeof name, "blk.%d.ffn_%s_exps.weight", il, names[k]);
        if (!dsv41_gguf_locate(name, path[k], sizeof path[k], &type[k], &off[k], &bytes[k])) return false;
    }
    if ((*err = ctx_get())) return false;
    *l = (Layer){type[0], type[2], ne, NULL, NULL, NULL, {0}};
    snprintf(l->what, sizeof l->what, "layer %d %s/%s", il, dsv41_iq_name(type[0]), dsv41_iq_name(type[2]));
    sx_buffer **dst[3] = {&l->G, &l->U, &l->D};
    for (int k = 0; k < 3; k++) {
        const size_t eb = dsv41_moe_expert_bytes(type[k], k == 2);
        if (type[k] != (k == 2 ? type[2] : type[0]) || bytes[k] != eb * DSV41_MOE_EXPERTS) {
            *err = "UnexpectedShape";
            return false;
        }
        if ((*err = gpu_new_buffer(&C.g, ne * eb, dst[k]))) return false;
        if ((*err = read_at(path[k], off[k], sx_buffer_contents(*dst[k]), ne * eb))) return false;
    }
    return true;
}

static Dsv41Expert expert_of(const Layer *l, uint32_t e) {
    const uint8_t *g = sx_buffer_contents(l->G), *u = sx_buffer_contents(l->U), *d = sx_buffer_contents(l->D);
    const size_t gb = dsv41_moe_expert_bytes(l->gu, false), db = dsv41_moe_expert_bytes(l->dn, true);
    return (Dsv41Expert){g + e * gb, u + e * gb, d + e * db, l->gu, l->dn};
}

// Largest |got - ref| relative to the largest |ref|.
typedef struct {
    double h, y, e2e;
} Errs;
static double rel(const float *got, const float *ref, size_t n) {
    double m = 1e-30, e = 0;
    for (size_t i = 0; i < n; i++) {
        m = fmax(m, fabs((double)ref[i]));
        e = fmax(e, fabs((double)got[i] - (double)ref[i]));
    }
    return e / m;
}

// T tokens, ids [T][6] into the layer's experts; GPU (t1 kernels when T = 1 and t1) against the
// reference.
static void run_case(int *failed_, const Layer *l, size_t T, const uint32_t *ids, bool t1, Errs *er) {
    EXPECT_OK(ctx_get());
    const size_t np = T * TOPK;
    sx_pipeline *pgu, *pdn;
    EXPECT_OK(pipe_get(l->gu, "gate_up", t1, &pgu));
    EXPECT_OK(pipe_get(l->dn, "down", t1, &pdn));
    sx_buffer *xb, *ib, *rwb, *hb, *yb;
    EXPECT_OK(gpu_new_buffer(&C.g, T * DIM * 4, &xb));
    EXPECT_OK(gpu_new_buffer(&C.g, np * 4, &ib));
    EXPECT_OK(gpu_new_buffer(&C.g, np * 4, &rwb));
    EXPECT_OK(gpu_new_buffer(&C.g, np * INTER * 4, &hb));
    EXPECT_OK(gpu_new_buffer(&C.g, T * DIM * 4, &yb));
    float *x = gpu_floats(xb), *rw = gpu_floats(rwb);
    memcpy(sx_buffer_contents(ib), ids, np * 4);
    for (size_t i = 0; i < T * DIM; i++) x[i] = frand() * 4 - 2;
    for (size_t t = 0; t < T; t++) {
        float s = 0;
        for (size_t k = 0; k < TOPK; k++) s += rw[t * TOPK + k] = 0.05f + frand();
        for (size_t k = 0; k < TOPK; k++) rw[t * TOPK + k] = rw[t * TOPK + k] / s * 1.5f;
    }
    const uint32_t Tu = (uint32_t)T;
    sx_cmd *cmd = sx_cmd_begin(C.g.dev);
    EXPECT(cmd);
    sx_arg a1[] = {gpu_buf_arg(l->G), gpu_buf_arg(l->U), gpu_buf_arg(xb), gpu_buf_arg(ib), gpu_buf_arg(hb), gpu_u32_arg(&Tu)};
    sx_cmd_dispatch(cmd, pgu, a1, COUNT(a1), INTER / 8, np, 64);
    sx_arg a2[] = {gpu_buf_arg(l->D), gpu_buf_arg(hb), gpu_buf_arg(ib), gpu_buf_arg(rwb), gpu_buf_arg(yb), gpu_u32_arg(&Tu)};
    sx_cmd_dispatch(cmd, pdn, a2, COUNT(a2), DIM / 16, 1, 128);
    char err[256];
    EXPECT(sx_cmd_finish(cmd, err, sizeof err) == 0);

    const float *hg = gpu_floats(hb), *yg = gpu_floats(yb);
    float *h = malloc(np * INTER * 4), *dg = malloc(np * DIM * 4), *dr = malloc(np * DIM * 4), *y = malloc(DIM * 4);
    EXPECT(h && dg && dr && y);
    for (size_t p = 0; p < np; p++) {
        const Dsv41Expert e = expert_of(l, ids[p]);
        dsv41_gate_up_ref(&e, x + (p / TOPK) * DIM, h + p * INTER, DIM, INTER);
        er->h = fmax(er->h, rel(hg + p * INTER, h + p * INTER, INTER));
        dsv41_down_ref(&e, hg + p * INTER, dg + p * DIM, DIM, INTER);
        dsv41_down_ref(&e, h + p * INTER, dr + p * DIM, DIM, INTER);
    }
    for (size_t t = 0; t < T; t++) {
        const float *dk[TOPK], *rk[TOPK];
        for (size_t k = 0; k < TOPK; k++) dk[k] = dg + (t * TOPK + k) * DIM, rk[k] = dr + (t * TOPK + k) * DIM;
        dsv41_wsum_ref(dk, rw + t * TOPK, TOPK, y, DIM);
        er->y = fmax(er->y, rel(yg + t * DIM, y, DIM));
        dsv41_wsum_ref(rk, rw + t * TOPK, TOPK, y, DIM);
        er->e2e = fmax(er->e2e, rel(yg + t * DIM, y, DIM));
    }
    free(h), free(dg), free(dr), free(y);
    sx_buffer *bufs[] = {xb, ib, rwb, hb, yb};
    for (size_t i = 0; i < COUNT(bufs); i++) sx_buffer_release(bufs[i]);
}

static void check_layer(int *failed_, const Layer *l, bool chunk) {
    Errs e = {0};
    static const uint32_t i1[6] = {3, 0, 7, 5, 1, 6};
    run_case(failed_, l, 1, i1, true, &e); // the decode kernels
    if (*failed_) return;
    run_case(failed_, l, 1, i1, false, &e); // the chunk kernels at T = 1
    if (*failed_) return;
    if (chunk) {
        // T = 3 sharing some experts, T = 8 over 8 experts (each used by several tokens)
        static const uint32_t i3[18] = {3, 0, 7, 5, 1, 6, 7, 2, 3, 4, 6, 1, 0, 2, 5, 1, 7, 4};
        run_case(failed_, l, 3, i3, false, &e);
        if (*failed_) return;
        uint32_t i8[48];
        for (uint32_t t = 0; t < 8; t++)
            for (uint32_t k = 0; k < 6; k++) i8[t * 6 + k] = (t * 5 + k * 3) % 8; // distinct within a token
        run_case(failed_, l, 8, i8, false, &e);
        if (*failed_) return;
    }
    dbg("dsv41 %s: h rel %.2e, y rel %.2e, end to end %.2e\n", l->what, e.h, e.y, e.e2e);
    EXPECT(e.h <= TOL_DSV41_MOE_REL && e.y <= TOL_DSV41_MOE_REL && e.e2e <= TOL_DSV41_MOE_REL);
}

TEST(dsv41_dequant_random) {
    static const uint32_t types[3] = {DSV41_IQ1_M, DSV41_IQ2_XXS, DSV41_IQ2_XS};
    EXPECT_OK(ctx_get());
    for (size_t i = 0; i < 3; i++) {
        enum { NB = 4096 };
        uint8_t *b = malloc(NB * 74);
        EXPECT(b);
        random_blocks(types[i], b, NB, -0.05f, 0.05f);
        check_dequant(failed_, types[i], b, NB);
        free(b);
        if (*failed_) return;
    }
}

// Real blocks: 2 experts' worth (about 9,000-18,000 blocks) of each tensor of the layers below
// that are present, which cover the three types as gate/up and IQ1_M, IQ2_XXS as down.
TEST(dsv41_dequant_pack) {
    static const int layers[] = {0, 7, 10, 17, 23};
    size_t done = 0;
    for (size_t li = 0; li < COUNT(layers); li++) {
        Layer l;
        Err e;
        if (!real_layer(layers[li], 2, &l, &e)) {
            EXPECT_OK(e);
            continue;
        }
        const uint32_t ty[3] = {l.gu, l.gu, l.dn};
        sx_buffer *b[3] = {l.G, l.U, l.D};
        for (int k = 0; k < 3 && !*failed_; k++)
            check_dequant(failed_, ty[k], sx_buffer_contents(b[k]), sx_buffer_length(b[k]) / dsv41_iq_block_bytes(ty[k]));
        layer_free(&l);
        if (*failed_) return;
        done++;
    }
    if (!done) SKIP("no DeepSeek-V4.1-Flash GGUF shards (SAETTA_DSV41_GGUF)");
}

TEST(dsv41_moe_random) {
    // every kernel: gate/up IQ1_M, IQ2_XXS, IQ2_XS; down IQ2_XXS, IQ2_XS, IQ1_M
    static const uint32_t combos[3][2] = {{DSV41_IQ1_M, DSV41_IQ2_XXS}, {DSV41_IQ2_XXS, DSV41_IQ2_XS}, {DSV41_IQ2_XS, DSV41_IQ1_M}};
    for (size_t i = 0; i < 3; i++) {
        Layer l;
        EXPECT_OK(random_layer(combos[i][0], combos[i][1], 8, &l));
        check_layer(failed_, &l, true);
        layer_free(&l);
        if (*failed_) return;
    }
}

// The pack's experts, one layer per type combination present (layers 0-10 are in shard 2).
TEST(dsv41_moe_pack) {
    static const int layers[] = {0, 7, 10, 11, 17, 23, 26, 38, 39};
    uint32_t seen[16][2];
    size_t nseen = 0;
    for (size_t li = 0; li < COUNT(layers); li++) {
        Layer l;
        Err e;
        if (!real_layer(layers[li], 8, &l, &e)) {
            EXPECT_OK(e);
            continue;
        }
        bool dup = false;
        for (size_t s = 0; s < nseen; s++) dup |= seen[s][0] == l.gu && seen[s][1] == l.dn;
        if (!dup) {
            seen[nseen][0] = l.gu, seen[nseen][1] = l.dn, nseen++;
            check_layer(failed_, &l, nseen == 1);
        }
        layer_free(&l);
        if (*failed_) return;
    }
    if (!nseen) SKIP("no DeepSeek-V4.1-Flash GGUF shards (SAETTA_DSV41_GGUF)");
}
