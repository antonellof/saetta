// DeepSeek-V4.1-Flash attention-side kernel source, rope tables and microbenchmark (see
// dsv41_attn.h).
#include "dsv41_attn.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "gpu.h"

const char dsv41_attn_src[] = {
#embed "kernels/dsv41_attn.metal"
    , 0};

static_assert(sizeof(Dsv41AttnP) == 32, "Dsv41AttnP must match the Metal struct");

void dsv41_rope_table(bool yarn, uint32_t pos0, size_t n, float *cs) {
    double f[DSV41A_NPAIR];
    dsv41r_rope_freqs(yarn, f);
    for (size_t k = 0; k < n; k++)
        for (int i = 0; i < DSV41A_NPAIR; i++) {
            const double th = (double)(pos0 + k) * f[i];
            cs[(k * DSV41A_NPAIR + i) * 2] = (float)cos(th);
            cs[(k * DSV41A_NPAIR + i) * 2 + 1] = (float)sin(th);
        }
}

// ---- microbenchmark ------------------------------------------------------------------------

// Layer kinds of one decode step, in the model's counts (40 layers).
enum { K_WIN, K_R2, K_R2_SRC, K_R1_CAND, K_R1_IDX, K_R1, K_N };
static const struct {
    const char *name;
    uint32_t ratio, layers;
    bool cmp, idx, cand, masked;
} kinds[K_N] = {
    {"window only (0-1)", 0, 2, false, false, false, false},
    {"ratio 2 reuse (3-19)", 2, 15, false, false, false, false},
    {"ratio 2 kv+index src (2,8,14)", 2, 3, true, true, false, false},
    {"ratio 1 kv+index+cand src (20)", 1, 1, true, true, true, false},
    {"ratio 1 index src, masked (24-36)", 1, 4, false, true, false, true},
    {"ratio 1 reuse (21-39)", 1, 15, false, false, false, false},
};

typedef struct {
    sx_pipeline *pkv, *rq, *riq, *cmp1, *cmp2, *cst, *isc, *bmx, *cand, *topk, *asc, *apv, *store;
    sx_buffer *kvx, *kvw, *kv, *q, *skv, *ssc, *st, *cnorm, *ak, *knorm, *cs, *cache, *iq, *iwx, *mask, *scores, *bm,
        *idx, *cnt, *ring, *asco, *sink, *o;
    int kind;
    Dsv41AttnP P;
    size_t nv, nb;
    int reps;
} BRun;

#define A(b) gpu_buf_arg(b)

static void b_run(const void *ctx, sx_cmd *cmd) {
    const BRun *r = ctx;
    const Dsv41AttnP *P = &r->P;
    const sx_arg pa = gpu_bytes_arg(P, sizeof *P);
    for (int rep = 0; rep < r->reps; rep++) {
        sx_arg a0[5] = {A(r->kvx), A(r->kvw), A(r->cs), A(r->kv), pa};
        sx_cmd_dispatch(cmd, r->pkv, a0, 5, 1, 1, 128);
        sx_arg a1[3] = {A(r->q), A(r->cs), pa};
        sx_cmd_dispatch(cmd, r->rq, a1, 3, 8, 1, 256);
        const int k = r->kind;
        if (kinds[k].cmp) {
            const uint32_t R = kinds[k].ratio, ne = (P->pos0 + 1) / R - P->pos0 / R;
            sx_arg a2[9] = {A(r->skv), A(r->ssc), A(r->st), A(r->cnorm), A(r->ak), A(r->knorm), A(r->cs), A(r->cache), pa};
            if (ne) sx_cmd_dispatch(cmd, R == 1 ? r->cmp1 : r->cmp2, a2, 9, ne, 1, 256);
            if (R == 2) {
                sx_arg a3[4] = {A(r->skv), A(r->ssc), A(r->st), pa};
                sx_cmd_dispatch(cmd, r->cst, a3, 4, 2, 1, 256);
            }
        }
        if (kinds[k].idx && r->nv) {
            sx_arg a4[3] = {A(r->iq), A(r->cs), pa};
            sx_cmd_dispatch(cmd, r->riq, a4, 3, 4, 1, 256);
            Dsv41AttnP Pi = *P;
            Pi.nmask = kinds[k].masked ? P->nmask : 0;
            sx_arg a5[6] = {A(r->cache), A(r->iq), A(r->iwx), A(r->mask), A(r->scores), gpu_bytes_arg(&Pi, sizeof Pi)};
            sx_cmd_dispatch(cmd, r->isc, a5, 6, (r->nv + 31) / 32, 1, 128);
            if (kinds[k].cand) {
                sx_arg a6[3] = {A(r->scores), A(r->bm), pa};
                sx_cmd_dispatch(cmd, r->bmx, a6, 3, (r->nb + 255) / 256, 1, 256);
                sx_arg a7[4] = {A(r->bm), A(r->mask), A(r->cnt), pa};
                sx_cmd_dispatch(cmd, r->cand, a7, 4, 1, 1, 1024);
            }
            sx_arg a8[4] = {A(r->scores), A(r->idx), A(r->cnt), pa};
            sx_cmd_dispatch(cmd, r->topk, a8, 4, 1, 1, 1024);
        }
        sx_arg a9[8] = {A(r->q), A(r->ring), A(r->kv), A(r->cache), A(r->idx), A(r->cnt), A(r->asco), pa};
        sx_cmd_dispatch3(cmd, r->asc, a9, 8, DSV41A_LMAX / 64, 4, 1, 128);
        sx_arg a10[10] = {A(r->asco), A(r->ring), A(r->kv), A(r->cache), A(r->idx), A(r->cnt), A(r->sink), A(r->cs), A(r->o), pa};
        sx_cmd_dispatch3(cmd, r->apv, a10, 10, 8, 4, 1, 128);
        sx_arg a11[3] = {A(r->kv), A(r->ring), pa};
        sx_cmd_dispatch(cmd, r->store, a11, 3, 1, 1, 128);
    }
}

// GPU seconds of one command buffer of r->reps layer steps: about 0.3 s of the same work
// first, then the best of 20 (qgen.c's timed).
static Err b_timed(Gpu *g, const BRun *r, double *best_out) {
    double warm = 0, best = INFINITY;
    char err[256];
    while (warm < 0.3) {
        sx_cmd *cmd = sx_cmd_begin(g->dev);
        if (!cmd) return "DispatchFailed";
        b_run(r, cmd);
        double secs = 0;
        if (sx_cmd_finish_timed(cmd, &secs, err, sizeof err) != 0) return "DispatchFailed";
        warm += secs;
    }
    for (int i = 0; i < 20; i++) {
        sx_cmd *cmd = sx_cmd_begin(g->dev);
        if (!cmd) return "DispatchFailed";
        b_run(r, cmd);
        double secs = 0;
        if (sx_cmd_finish_timed(cmd, &secs, err, sizeof err) != 0) return "DispatchFailed";
        best = fmin(best, secs);
    }
    *best_out = best;
    return OK;
}

Err dsv41_attn_bench(QgenCtx *x, FILE *out) {
    enum { CMAX = 131072, REPS = 16 };
    const double B_GPU = 509e9; // docs/ceiling.md B_gpu, median
    BRun r = {.reps = REPS};
    const char *src = dsv41_attn_src;
    TRY(qgen_ctx_pipe(x, src, "dsv41_kv", &r.pkv));
    TRY(qgen_ctx_pipe(x, src, "dsv41_rope_q", &r.rq));
    TRY(qgen_ctx_pipe(x, src, "dsv41_rope_iq", &r.riq));
    TRY(qgen_ctx_pipe(x, src, "dsv41_cmp_r1", &r.cmp1));
    TRY(qgen_ctx_pipe(x, src, "dsv41_cmp_r2", &r.cmp2));
    TRY(qgen_ctx_pipe(x, src, "dsv41_cmp_state", &r.cst));
    TRY(qgen_ctx_pipe(x, src, "dsv41_idx_score", &r.isc));
    TRY(qgen_ctx_pipe(x, src, "dsv41_blockmax", &r.bmx));
    TRY(qgen_ctx_pipe(x, src, "dsv41_cand", &r.cand));
    TRY(qgen_ctx_pipe(x, src, "dsv41_topk", &r.topk));
    TRY(qgen_ctx_pipe(x, src, "dsv41_attn_scores", &r.asc));
    TRY(qgen_ctx_pipe(x, src, "dsv41_attn_pv", &r.apv));
    TRY(qgen_ctx_pipe(x, src, "dsv41_kv_store", &r.store));
    const size_t nmask = CMAX / DSV41A_CBS / 32;
    TRY(qgen_ctx_floats(x, DSV41A_HD, -2, 2, &r.kvx));
    TRY(qgen_ctx_floats(x, DSV41A_HD, 0.5f, 1.5f, &r.kvw));
    TRY(gpu_new_buffer(&x->g, DSV41A_HD * 4, &r.kv));
    TRY(qgen_ctx_floats(x, DSV41A_NH * DSV41A_HD, -0.1f, 0.1f, &r.q));
    TRY(qgen_ctx_floats(x, DSV41A_HD, -2, 2, &r.skv));
    TRY(qgen_ctx_floats(x, DSV41A_HD, -2, 2, &r.ssc));
    TRY(qgen_ctx_floats(x, 2 * DSV41A_HD, -2, 2, &r.st));
    TRY(qgen_ctx_floats(x, DSV41A_HD, 0.5f, 1.5f, &r.cnorm));
    TRY(gpu_new_buffer(&x->g, DSV41A_IXD * DSV41A_HD * 2, &r.ak));
    uint16_t *ak = sx_buffer_contents(r.ak);
    for (size_t i = 0; i < DSV41A_IXD * DSV41A_HD; i++) ak[i] = (uint16_t)(0x3c00 + qgen_prng_next(&x->rng) % 0x200);
    TRY(qgen_ctx_floats(x, DSV41A_IXD, 0.5f, 1.5f, &r.knorm));
    TRY(gpu_new_buffer(&x->g, 2 * DSV41A_NPAIR * 2 * 4, &r.cs));
    TRY(qgen_ctx_floats(x, (size_t)CMAX * DSV41A_ROW, -0.1f, 0.1f, &r.cache));
    TRY(qgen_ctx_floats(x, DSV41A_IXH * DSV41A_IXD, -1, 1, &r.iq));
    TRY(qgen_ctx_floats(x, DSV41A_IXH, -1, 1, &r.iwx));
    TRY(gpu_new_buffer(&x->g, nmask * 4, &r.mask));
    TRY(gpu_new_buffer(&x->g, (size_t)CMAX * 4, &r.scores));
    TRY(gpu_new_buffer(&x->g, (size_t)CMAX * 4, &r.bm));
    TRY(gpu_new_buffer(&x->g, DSV41A_TOPK * 4, &r.idx));
    TRY(gpu_new_buffer(&x->g, 16, &r.cnt));
    TRY(qgen_ctx_floats(x, DSV41A_WIN * DSV41A_HD, -0.1f, 0.1f, &r.ring));
    TRY(gpu_new_buffer(&x->g, (size_t)DSV41A_NH * DSV41A_LMAX * 4, &r.asco));
    TRY(qgen_ctx_floats(x, DSV41A_NH, -1, 1, &r.sink));
    TRY(gpu_new_buffer(&x->g, DSV41A_NH * DSV41A_HD * 4, &r.o));
    fprintf(out, "dsv41 attention, decode T=1, one layer per row, %d steps per command buffer, best GPU time;\n"
                 "  bytes = q, o, window and selected rows, index keys; ceiling B_gpu %.0f GB/s (caches below ~48 MB stay on chip)\n",
            REPS, B_GPU / 1e9);
    static const size_t ctxs[3] = {4096, 32768, 131072};
    for (size_t ci = 0; ci < 3; ci++) {
        double total = 0;
        for (int k = 0; k < K_N; k++) {
            const uint32_t pos = (uint32_t)ctxs[ci] - 1, R = kinds[k].ratio;
            r.kind = k;
            r.nv = R ? (pos + 1) / R : 0;
            r.nb = (r.nv + DSV41A_CBS - 1) / DSV41A_CBS;
            r.P = (Dsv41AttnP){pos, 1, pos - 1, R, CMAX, (uint32_t)nmask, DSV41A_TOPK, 0};
            float cs[2 * DSV41A_NPAIR * 2];
            dsv41_rope_table(R != 0, pos - 1, 2, cs);
            memcpy(sx_buffer_contents(r.cs), cs, sizeof cs);
            // the selection a reusing layer reads: min(512, nv) rows spread over the cache
            const uint32_t n = (uint32_t)(r.nv < DSV41A_TOPK ? r.nv : DSV41A_TOPK);
            uint32_t *ip = sx_buffer_contents(r.idx);
            for (uint32_t i = 0; i < n; i++) ip[i] = (uint32_t)((uint64_t)i * r.nv / n);
            *(uint32_t *)sx_buffer_contents(r.cnt) = n;
            // the candidate mask of a masked layer: 2048 blocks spread over nb (all when fewer)
            uint32_t *mp = sx_buffer_contents(r.mask);
            memset(mp, 0, nmask * 4);
            for (size_t i = 0; i < r.nb && i < DSV41A_CTOPK; i++) {
                const size_t b = r.nb <= DSV41A_CTOPK ? i : i * r.nb / DSV41A_CTOPK;
                mp[b / 32] |= 1u << (b % 32);
            }
            double s;
            TRY(b_timed(&x->g, &r, &s));
            s /= REPS;
            const size_t keys = (pos + 1 < DSV41A_WIN ? pos + 1 : DSV41A_WIN) + (R ? n : 0);
            double by = 2.0 * DSV41A_NH * DSV41A_HD * 4 + (double)keys * DSV41A_HD * 4;
            if (kinds[k].idx) {
                const size_t scored = kinds[k].masked && r.nb > DSV41A_CTOPK ? (size_t)DSV41A_CTOPK * DSV41A_CBS : r.nv;
                by += (double)scored * DSV41A_IXD * 4;
            }
            fprintf(out, "dsv41 ctx %6zu %-34s %7.1f us  %6.1f GB/s  %4.1f%% of B_gpu\n", ctxs[ci], kinds[k].name, s * 1e6,
                    by / s / 1e9, 100 * by / s / B_GPU);
            fflush(out);
            total += s * kinds[k].layers;
        }
        fprintf(out, "dsv41 ctx %6zu attention side of one decode token, 40 layers: %.3f ms\n", ctxs[ci], total * 1e3);
        fflush(out);
    }
    sx_buffer *bufs[] = {r.kvx, r.kvw, r.kv, r.q, r.skv, r.ssc, r.st, r.cnorm, r.ak, r.knorm, r.cs, r.cache, r.iq, r.iwx,
                         r.mask, r.scores, r.bm, r.idx, r.cnt, r.ring, r.asco, r.sink, r.o};
    for (size_t i = 0; i < COUNT(bufs); i++) sx_buffer_release(bufs[i]);
    return OK;
}
