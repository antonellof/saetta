// DeepSeek-V4.1-Flash routed-expert kernels (src/kernels/dsv41_moe.metal, dsv41_moe_mpp.metal,
// src/dsv41_moe.c) against the scalar reference (src/dsv41_ref_iq.c), on random IQ blocks and on the
// pack's own expert blocks when its shards are present (src/dsv41_ref_iq.h dsv41_gguf_locate).
//
//   dequantization (dsv41_dequant_<type>)    bit-exact against ggml's formulas
//   routing (d41_route, d41_route_tiles)     lists, counts, tiles and grids exact against the CPU
//   T = 1 and T 2..32 (f32 kernels)          h, y on the GPU's h, y end to end: TOL_DSV41_MOE_REL
//   T > 32 (prompt matmul, both paths)       h (stored in half) against the half-product
//                                            reference (TOL_DSV41_MOE_MM_H_REL); per-pair down
//                                            outputs and y on the GPU's h against the same half
//                                            products (TOL_DSV41_MOE_MM_REL); y end to end against
//                                            the exact f64 FFN (TOL_DSV41_MOE_MM_HALF_REL)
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
#define NEXP DSV41_MOE_EXPERTS

typedef struct {
    Arena arena;
    Gpu g;
    QgenPrng rng;
    Dsv41MoePipes p;
    bool ready;
} Ctx;
static Ctx C;

static Err ctx_get(void) {
    if (C.ready) return OK;
    Pack empty = {0};
    TRY(gpu_init(&C.arena, &empty, &C.g));
    TRY(dsv41_moe_init(&C.g, &C.p));
    qgen_prng_init(&C.rng, 0xd541e9);
    C.ready = true;
    return OK;
}

static float frand(void) { return qgen_prng_float(&C.rng); }
static uint32_t urand(uint32_t n) { return (uint32_t)(qgen_prng_next(&C.rng) % n); }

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
    char name[48];
    EXPECT(dsv41_moe_kernel(type, "dequant", false, name, sizeof name));
    EXPECT_OK(gpu_pipeline(&C.g, dsv41_moe_src, name, &p));
    const size_t bb = dsv41_iq_block_bytes(type);
    sx_buffer *wb, *yb;
    EXPECT_OK(gpu_new_buffer(&C.g, nblocks * bb + 16, &wb));
    EXPECT_OK(gpu_new_buffer(&C.g, nblocks * 256 * 4, &yb));
    memcpy(sx_buffer_contents(wb), b, nblocks * bb);
    const uint32_t n = (uint32_t)nblocks;
    sx_arg a[] = {gpu_buf_arg(wb), gpu_buf_arg(yb), gpu_u32_arg(&n)};
    char err[256];
    EXPECT(sx_dispatch_sync(C.g.dev, p, a, COUNT(a), (nblocks + 7) / 8, 64, err, sizeof err) == 0);
    sx_pipeline_release(p);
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
        if (type[k] != (k == 2 ? type[2] : type[0]) || bytes[k] != eb * NEXP) {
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

static Dsv41MoeW weights_of(const Layer *l) {
    return (Dsv41MoeW){gpu_buf_arg(l->G), gpu_buf_arg(l->U), gpu_buf_arg(l->D), l->gu, l->dn};
}

// Largest |got - ref| relative to the largest |ref|.
static double rel(const float *got, const float *ref, size_t n) {
    double m = 1e-30, e = 0;
    for (size_t i = 0; i < n; i++) {
        m = fmax(m, fabs((double)ref[i]));
        e = fmax(e, fabs((double)got[i] - (double)ref[i]));
    }
    return e / m;
}

// Random ids [T][6], distinct within a token, from experts [0, ne).
static void random_ids(uint32_t *ids, size_t T, uint32_t ne) {
    for (size_t t = 0; t < T; t++)
        for (size_t k = 0; k < TOPK; k++) {
            uint32_t e;
            bool dup;
            do {
                e = urand(ne);
                dup = false;
                for (size_t j = 0; j < k; j++) dup |= ids[t * TOPK + j] == e;
            } while (dup);
            ids[t * TOPK + k] = e;
        }
}

// Route weights as the router gives them: positive, normalized, scaled by 1.5.
static void random_rw(float *rw, size_t T) {
    for (size_t t = 0; t < T; t++) {
        float s = 0;
        for (size_t k = 0; k < TOPK; k++) s += rw[t * TOPK + k] = 0.05f + frand();
        for (size_t k = 0; k < TOPK; k++) rw[t * TOPK + k] = rw[t * TOPK + k] / s * 1.5f;
    }
}

// The inputs and outputs of one call, in shared buffers.
typedef struct {
    size_t T;
    sx_buffer *x, *ids, *rw, *y, *h1, *scr;
} Io;

static void io_free(Io *io) {
    sx_buffer *b[] = {io->x, io->ids, io->rw, io->y, io->h1, io->scr};
    for (size_t i = 0; i < COUNT(b); i++)
        if (b[i]) sx_buffer_release(b[i]);
}

static Err io_new(size_t T, const uint32_t *ids, Io *io) {
    *io = (Io){T, NULL, NULL, NULL, NULL, NULL, NULL};
    TRY(gpu_new_buffer(&C.g, T * DIM * 4, &io->x));
    TRY(gpu_new_buffer(&C.g, T * TOPK * 4, &io->ids));
    TRY(gpu_new_buffer(&C.g, T * TOPK * 4, &io->rw));
    TRY(gpu_new_buffer(&C.g, T * DIM * 4, &io->y));
    TRY(gpu_new_buffer(&C.g, TOPK * INTER * 4, &io->h1));
    TRY(gpu_new_buffer(&C.g, dsv41_moe_scratch_bytes((uint32_t)T) + 256, &io->scr));
    float *x = gpu_floats(io->x);
    for (size_t i = 0; i < T * DIM; i++) x[i] = frand() * 4 - 2;
    memcpy(sx_buffer_contents(io->ids), ids, T * TOPK * 4);
    random_rw(gpu_floats(io->rw), T);
    return OK;
}

// Runs the call (y first filled with NaN), plain or on the tensor ops.
static Err io_run(const Layer *l, Io *io, bool plain) {
    float *y = gpu_floats(io->y);
    for (size_t i = 0; i < io->T * DIM; i++) y[i] = NAN;
    const Dsv41MoeW w = weights_of(l);
    sx_cmd *c = sx_cmd_begin(C.g.dev);
    if (!c) return "DispatchFailed";
    dsv41_moe_encode(&C.p, c, &w, gpu_buf_arg(io->x), (sx_arg){0}, gpu_buf_arg(io->ids), gpu_buf_arg(io->rw),
                     gpu_buf_arg(io->y), (uint32_t)io->T, io->scr, 0, gpu_buf_arg(io->h1), plain);
    char err[256];
    if (sx_cmd_finish(c, err, sizeof err) != 0) {
        dbg("dsv41 moe: %s\n", err);
        return "DispatchFailed";
    }
    for (size_t i = 0; i < io->T * DIM; i++)
        if (!isfinite(y[i])) return "NonFinite";
    return OK;
}

// ---- dequantization -------------------------------------------------------------------------------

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

// ---- routing ----------------------------------------------------------------------------------------

// The routing stage alone on ids [T][6] (plain picks the 32-pair tiles for T > 32), against the CPU.
static void check_route(int *failed_, const uint32_t *ids, uint32_t T, bool plain) {
    EXPECT_OK(ctx_get());
    Io io;
    EXPECT_OK(io_new(T, ids, &io));
    const Dsv41MoeScratch s = dsv41_moe_scratch(T);
    uint8_t *scr = sx_buffer_contents(io.scr);
    memset(scr, 0xff, s.total);
    const Dsv41MoeW w = {.gu_type = DSV41_IQ1_M, .dn_type = DSV41_IQ1_M};
    sx_cmd *c = sx_cmd_begin(C.g.dev);
    EXPECT(c);
    dsv41_moe_encode_parts(&C.p, c, &w, gpu_buf_arg(io.x), (sx_arg){0}, gpu_buf_arg(io.ids), gpu_buf_arg(io.rw),
                           gpu_buf_arg(io.y), T, io.scr, 0, plain, DSV41_MOE_ROUTE);
    char err[256];
    EXPECT(sx_cmd_finish(c, err, sizeof err) == 0);
    const bool small = T <= DSV41_MOE_SMALL_T;
    const bool accel = !small && !plain && C.p.gux[0] != NULL;
    const uint32_t tr = small ? DSV41_MOE_SMALL_T : accel ? 64 : 32;
    const uint32_t *lists = (const uint32_t *)(scr + s.lists), *cnt = (const uint32_t *)(scr + s.cnt);
    const uint32_t(*tiles)[4] = (const uint32_t(*)[4])(scr + s.tiles), *grids = (const uint32_t *)(scr + s.grids);
    uint32_t nt = 0;
    for (uint32_t e = 0; e < NEXP; e++) {
        uint32_t n = 0;
        for (uint32_t p = 0; p < T * TOPK; p++) {
            if (ids[p] != e) continue;
            EXPECT_EQ(lists[e * T + n], p);
            n++;
        }
        EXPECT_EQ(cnt[e], n);
        for (uint32_t j = 0; j * tr < n; j++, nt++) {
            EXPECT_EQ(tiles[nt][0], e);
            EXPECT_EQ(tiles[nt][1], e * T + j * tr);
            EXPECT_EQ(tiles[nt][2], e * T + (n < (j + 1) * tr ? n : (j + 1) * tr));
        }
    }
    EXPECT_EQ(grids[1], nt);
    EXPECT_EQ(grids[4], nt);
    EXPECT_EQ(grids[0], small ? INTER / 8 : INTER / 32);
    EXPECT_EQ(grids[3], small ? DIM / 16 : DIM / 64);
    EXPECT_EQ(grids[2], 1);
    EXPECT_EQ(grids[5], 1);
    io_free(&io);
}

TEST(dsv41_moe_route) {
    EXPECT_OK(ctx_get());
    uint32_t *ids = malloc((size_t)DSV41_MOE_MAX_T * TOPK * 4);
    EXPECT(ids);
    static const uint32_t Ts[] = {2, 7, 32, 33, 1000, 1025, DSV41_MOE_MAX_T};
    for (size_t i = 0; i < COUNT(Ts) && !*failed_; i++) {
        random_ids(ids, Ts[i], NEXP);
        check_route(failed_, ids, Ts[i], false);
        if (!*failed_ && Ts[i] > DSV41_MOE_SMALL_T) check_route(failed_, ids, Ts[i], true);
        random_ids(ids, Ts[i], 7); // few experts: long lists, many tiles each
        if (!*failed_) check_route(failed_, ids, Ts[i], false);
    }
    // tile edges: expert 0 in exactly 64 tokens, 1 in 65, 2 in 128, 3 in 32, 4 in 33, none above 9
    if (!*failed_) {
        const uint32_t T = 200;
        for (uint32_t t = 0; t < T; t++) {
            const uint32_t e[6] = {t < 64 ? 0u : 5u, t < 65 ? 1u : 6u, t < 128 ? 2u : 7u, t < 32 ? 3u : 8u, t < 33 ? 4u : 9u,
                                   192u - 1 - t % 100};
            memcpy(ids + t * TOPK, e, sizeof e);
        }
        check_route(failed_, ids, T, false);
        if (!*failed_) check_route(failed_, ids, T, true);
    }
    free(ids);
}

// ---- T = 1 and T 2..32: f32 kernels ---------------------------------------------------------------

typedef struct {
    double h, y, e2e;
} Errs;

// T tokens, ids [T][6] into the layer's experts; check tokens chk (all when NULL).
static void run_small(int *failed_, const Layer *l, size_t T, const uint32_t *ids, const size_t *chk, size_t nchk, Errs *er) {
    EXPECT_OK(ctx_get());
    Io io;
    EXPECT_OK(io_new(T, ids, &io));
    EXPECT_OK(io_run(l, &io, false));
    const Dsv41MoeScratch s = dsv41_moe_scratch((uint32_t)T);
    const float *hg = T == 1 ? gpu_floats(io.h1) : (const float *)((const uint8_t *)sx_buffer_contents(io.scr) + s.h);
    const float *x = gpu_floats(io.x), *rw = gpu_floats(io.rw), *yg = gpu_floats(io.y);
    float *h = malloc(TOPK * INTER * 4), *dg = malloc(TOPK * DIM * 4), *dr = malloc(TOPK * DIM * 4), *y = malloc(DIM * 4);
    EXPECT(h && dg && dr && y);
    for (size_t c = 0; c < (chk ? nchk : T); c++) {
        const size_t t = chk ? chk[c] : c;
        for (size_t k = 0; k < TOPK; k++) {
            const size_t p = t * TOPK + k;
            const Dsv41Expert e = expert_of(l, ids[p]);
            // the T = 1 kernels index h by slot, the chunk kernels by pair
            const float *hp = hg + (T == 1 ? k : p) * INTER;
            dsv41_gate_up_ref(&e, x + t * DIM, h + k * INTER, DIM, INTER);
            er->h = fmax(er->h, rel(hp, h + k * INTER, INTER));
            dsv41_down_ref(&e, hp, dg + k * DIM, DIM, INTER);
            dsv41_down_ref(&e, h + k * INTER, dr + k * DIM, DIM, INTER);
        }
        const float *dk[TOPK], *rk[TOPK];
        for (size_t k = 0; k < TOPK; k++) dk[k] = dg + k * DIM, rk[k] = dr + k * DIM;
        dsv41_wsum_ref(dk, rw + t * TOPK, TOPK, y, DIM);
        er->y = fmax(er->y, rel(yg + t * DIM, y, DIM));
        dsv41_wsum_ref(rk, rw + t * TOPK, TOPK, y, DIM);
        er->e2e = fmax(er->e2e, rel(yg + t * DIM, y, DIM));
    }
    free(h), free(dg), free(dr), free(y);
    io_free(&io);
}

static void check_small(int *failed_, const Layer *l, bool more) {
    Errs e = {0};
    static const uint32_t i1[6] = {3, 0, 7, 5, 1, 6};
    run_small(failed_, l, 1, i1, NULL, 0, &e); // the decode kernels
    if (*failed_) return;
    // T = 3 sharing some experts, T = 8 over 8 experts (each used by several tokens)
    static const uint32_t i3[18] = {3, 0, 7, 5, 1, 6, 7, 2, 3, 4, 6, 1, 0, 2, 5, 1, 7, 4};
    run_small(failed_, l, 3, i3, NULL, 0, &e);
    if (*failed_) return;
    uint32_t i8[48];
    for (uint32_t t = 0; t < 8; t++)
        for (uint32_t k = 0; k < 6; k++) i8[t * 6 + k] = (t * 5 + k * 3) % 8; // distinct within a token
    run_small(failed_, l, 8, i8, NULL, 0, &e);
    if (*failed_) return;
    if (more) {
        // T = 2, and T = 32 over 8 experts (each in 24 tokens: six passes of 4), 4 tokens checked
        uint32_t i32[32 * 6];
        random_ids(i32, 2, 8);
        run_small(failed_, l, 2, i32, NULL, 0, &e);
        if (*failed_) return;
        random_ids(i32, 32, 8);
        static const size_t chk[4] = {0, 9, 22, 31};
        run_small(failed_, l, 32, i32, chk, 4, &e);
        if (*failed_) return;
    }
    dbg("dsv41 %s T<=32: h rel %.2e, y rel %.2e, end to end %.2e\n", l->what, e.h, e.y, e.e2e);
    EXPECT(e.h <= TOL_DSV41_MOE_REL && e.y <= TOL_DSV41_MOE_REL && e.e2e <= TOL_DSV41_MOE_REL);
}

TEST(dsv41_moe_random) {
    // every kernel: gate/up IQ1_M, IQ2_XXS, IQ2_XS; down IQ2_XXS, IQ2_XS, IQ1_M
    static const uint32_t combos[3][2] = {{DSV41_IQ1_M, DSV41_IQ2_XXS}, {DSV41_IQ2_XXS, DSV41_IQ2_XS}, {DSV41_IQ2_XS, DSV41_IQ1_M}};
    for (size_t i = 0; i < 3; i++) {
        Layer l;
        EXPECT_OK(random_layer(combos[i][0], combos[i][1], 8, &l));
        check_small(failed_, &l, true);
        layer_free(&l);
        if (*failed_) return;
    }
}

// The pack's experts: layers 0, 7, 10, 11, 17, 23, 38, 39 hold the eight type combinations.
static const int pack_layers[] = {0, 7, 10, 11, 17, 23, 38, 39};

TEST(dsv41_moe_pack) {
    size_t done = 0;
    for (size_t li = 0; li < COUNT(pack_layers); li++) {
        Layer l;
        Err e;
        if (!real_layer(pack_layers[li], 8, &l, &e)) {
            EXPECT_OK(e);
            continue;
        }
        check_small(failed_, &l, done == 0);
        layer_free(&l);
        if (*failed_) return;
        done++;
    }
    if (!done) SKIP("no DeepSeek-V4.1-Flash GGUF shards (SAETTA_DSV41_GGUF)");
}

// ---- T > 32: the prompt matmul ----------------------------------------------------------------------

typedef struct {
    double h, hx, yd, y, e2e; // h against the half products (hx: the exact h)
} MmErrs;

// The call on ids [T][6] for both paths (plain, then the tensor ops when present), tokens chk
// checked against the references (computed once for both).
static void run_mm(int *failed_, const Layer *l, size_t T, const uint32_t *ids, const size_t *chk, size_t nchk,
                   MmErrs er[2]) {
    EXPECT_OK(ctx_get());
    Io io;
    EXPECT_OK(io_new(T, ids, &io));
    const Dsv41MoeScratch s = dsv41_moe_scratch((uint32_t)T);
    const float *x = gpu_floats(io.x), *rw = gpu_floats(io.rw);
    float *hx = malloc(nchk * TOPK * INTER * 4), *dx = malloc(TOPK * DIM * 4);
    float *dh = malloc(TOPK * DIM * 4), *hg = malloc(TOPK * INTER * 4), *yx = malloc(nchk * DIM * 4), *y = malloc(DIM * 4);
    float *hhs = malloc(nchk * TOPK * INTER * 4);
    EXPECT(hx && dx && dh && hg && yx && y && hhs);
    // the exact FFN and the half-product h of the checked tokens
    for (size_t c = 0; c < nchk; c++) {
        const size_t t = chk[c];
        for (size_t k = 0; k < TOPK; k++) {
            const Dsv41Expert e = expert_of(l, ids[t * TOPK + k]);
            float *hxk = hx + (c * TOPK + k) * INTER;
            dsv41_gate_up_ref(&e, x + t * DIM, hxk, DIM, INTER);
            dsv41_down_ref(&e, hxk, dx + k * DIM, DIM, INTER);
            dsv41_gate_up_ref_half(&e, x + t * DIM, hhs + (c * TOPK + k) * INTER, DIM, INTER);
        }
        const float *dk[TOPK];
        for (size_t k = 0; k < TOPK; k++) dk[k] = dx + k * DIM;
        dsv41_wsum_ref(dk, rw + t * TOPK, TOPK, yx + c * DIM, DIM);
    }
    for (int v = 0; v < 2; v++) {
        if (v == 1 && !C.p.gux[0]) break;
        EXPECT_OK(io_run(l, &io, v == 0));
        const _Float16 *hgpu = (const _Float16 *)((const uint8_t *)sx_buffer_contents(io.scr) + s.h);
        const float *yd = (const float *)((const uint8_t *)sx_buffer_contents(io.scr) + s.yd), *yg = gpu_floats(io.y);
        for (size_t c = 0; c < nchk; c++) {
            const size_t t = chk[c];
            for (size_t k = 0; k < TOPK; k++) {
                const size_t p = t * TOPK + k;
                const Dsv41Expert e = expert_of(l, ids[p]);
                const float *hr = hhs + (c * TOPK + k) * INTER;
                for (size_t i = 0; i < INTER; i++) hg[k * INTER + i] = (float)hgpu[p * INTER + i];
                er[v].h = fmax(er[v].h, rel(hg + k * INTER, hr, INTER));
                er[v].hx = fmax(er[v].hx, rel(hg + k * INTER, hx + (c * TOPK + k) * INTER, INTER));
                dsv41_down_ref_half(&e, hg + k * INTER, dh + k * DIM, DIM, INTER);
                er[v].yd = fmax(er[v].yd, rel(yd + p * DIM, dh + k * DIM, DIM));
            }
            const float *dk[TOPK];
            for (size_t k = 0; k < TOPK; k++) dk[k] = dh + k * DIM;
            dsv41_wsum_ref(dk, rw + t * TOPK, TOPK, y, DIM);
            er[v].y = fmax(er[v].y, rel(yg + t * DIM, y, DIM));
            er[v].e2e = fmax(er[v].e2e, rel(yg + t * DIM, yx + c * DIM, DIM));
        }
    }
    free(hx), free(dx), free(dh), free(hg), free(yx), free(y), free(hhs);
    io_free(&io);
}

static void check_mm(int *failed_, const Layer *l, bool more) {
    MmErrs er[2] = {{0}, {0}};
    uint32_t *ids = malloc(200 * TOPK * 4);
    EXPECT(ids);
    // T = 33 (the smallest prompt chunk) over all of the layer's experts; T = 200 over 8 experts
    // (150 pairs each: 3 tiles of 64, 5 of 32, ragged last tiles)
    random_ids(ids, 33, (uint32_t)l->ne);
    static const size_t c33[3] = {0, 16, 32};
    run_mm(failed_, l, 33, ids, c33, 3, er);
    if (*failed_ || !more) goto done;
    random_ids(ids, 200, 8);
    static const size_t c200[3] = {1, 107, 199};
    run_mm(failed_, l, 200, ids, c200, 3, er);
done:
    free(ids);
    if (*failed_) return;
    for (int v = 0; v < 2; v++) {
        if (v == 1 && !C.p.gux[0]) {
            dbg("dsv41 %s: no tensor ops on this GPU (or SAETTA_NO_ACCEL=1), simdgroup path only\n", l->what);
            break;
        }
        dbg("dsv41 %s T>32 %s: h %.2e, yd %.2e, y %.2e (half products); h %.2e, y %.2e (exact)\n", l->what,
            v ? "tensor ops" : "simdgroup", er[v].h, er[v].yd, er[v].y, er[v].hx, er[v].e2e);
        EXPECT(er[v].h <= TOL_DSV41_MOE_MM_H_REL);
        EXPECT(er[v].yd <= TOL_DSV41_MOE_MM_REL && er[v].y <= TOL_DSV41_MOE_MM_REL);
        EXPECT(er[v].e2e <= TOL_DSV41_MOE_MM_HALF_REL);
    }
}

TEST(dsv41_moe_mm_random) {
    static const uint32_t combos[3][2] = {{DSV41_IQ1_M, DSV41_IQ2_XXS}, {DSV41_IQ2_XXS, DSV41_IQ2_XS}, {DSV41_IQ2_XS, DSV41_IQ1_M}};
    for (size_t i = 0; i < 3; i++) {
        Layer l;
        EXPECT_OK(random_layer(combos[i][0], combos[i][1], 16, &l));
        check_mm(failed_, &l, true);
        layer_free(&l);
        if (*failed_) return;
    }
}

TEST(dsv41_moe_mm_pack) {
    size_t done = 0;
    for (size_t li = 0; li < COUNT(pack_layers); li++) {
        Layer l;
        Err e;
        if (!real_layer(pack_layers[li], 16, &l, &e)) {
            EXPECT_OK(e);
            continue;
        }
        check_mm(failed_, &l, done == 0);
        layer_free(&l);
        if (*failed_) return;
        done++;
    }
    if (!done) SKIP("no DeepSeek-V4.1-Flash GGUF shards (SAETTA_DSV41_GGUF)");
}
