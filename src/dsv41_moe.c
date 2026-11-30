// DeepSeek-V4.1-Flash routed-expert kernels: sources, pipelines and encode functions (see
// dsv41_moe.h).
#include "dsv41_moe.h"

#include <stdio.h>

#include "dsv41_ref_iq.h"

const char dsv41_moe_src[] = {
#embed "kernels/dsv41_iq_grids.metal"
    , '\n',
#embed "kernels/dsv41_iq_dec.metal"
    , '\n',
#embed "kernels/dsv41_moe.metal"
    , 0};
const char dsv41_moe_mpp_src[] = {
#embed "kernels/dsv41_iq_grids.metal"
    , '\n',
#embed "kernels/dsv41_iq_dec.metal"
    , '\n',
#embed "kernels/dsv41_moe_mpp.metal"
    , 0};

bool dsv41_moe_kernel(uint32_t type, const char *which, bool t1, char *buf, size_t cap) {
    const char *n = dsv41_iq_name(type);
    if (!n) return false;
    const bool chunk = !t1 && strcmp(which, "dequant") != 0;
    const int w = snprintf(buf, cap, "dsv41_%s_%s%s%s", which, chunk ? "mt_" : "", n, t1 ? "_t1" : "");
    return w > 0 && (size_t)w < cap;
}

size_t dsv41_moe_expert_bytes(uint32_t type, bool down) {
    const size_t bb = dsv41_iq_block_bytes(type);
    return down ? (size_t)DSV41_MOE_DIM * (DSV41_MOE_INTER / 256) * bb : (size_t)DSV41_MOE_INTER * (DSV41_MOE_DIM / 256) * bb;
}

static const uint32_t types[3] = {DSV41_IQ1_M, DSV41_IQ2_XXS, DSV41_IQ2_XS};

static int type_index(uint32_t t) { return t == DSV41_IQ1_M ? 0 : t == DSV41_IQ2_XXS ? 1 : t == DSV41_IQ2_XS ? 2 : -1; }

Err dsv41_moe_init(Gpu *g, Dsv41MoePipes *p) {
    *p = (Dsv41MoePipes){0};
    char nm[64];
    for (int i = 0; i < 3; i++) {
        const char *n = dsv41_iq_name(types[i]);
        struct {
            const char *fmt;
            sx_pipeline **out;
        } k[6] = {{"dsv41_gate_up_%s_t1", &p->gu1[i]}, {"dsv41_down_%s_t1", &p->dn1[i]}, {"dsv41_gate_up_mt_%s", &p->gum[i]},
                  {"dsv41_down_mt_%s", &p->dnm[i]},    {"dsv41_pf_gate_up_%s", &p->gup[i]}, {"dsv41_pf_down_%s", &p->dnp[i]}};
        for (int j = 0; j < 6; j++) {
            snprintf(nm, sizeof nm, k[j].fmt, n);
            TRY(gpu_pipeline(g, dsv41_moe_src, nm, k[j].out));
        }
        for (int j = 0; j < 2; j++) {
            snprintf(nm, sizeof nm, j ? "dsv41_mm_down_%s" : "dsv41_mm_gate_up_%s", n);
            sx_pipeline **out = j ? &p->dnx[i] : &p->gux[i];
            Err e = gpu_pipeline(g, dsv41_moe_mpp_src, nm, out);
            if (e && strcmp(e, "AccelDisabled") != 0) return e;
            if (e) *out = NULL;
        }
    }
    TRY(gpu_pipeline(g, dsv41_moe_src, "d41_route", &p->route));
    TRY(gpu_pipeline(g, dsv41_moe_src, "d41_route_tiles", &p->tiles));
    TRY(gpu_pipeline(g, dsv41_moe_src, "d41_moe_combine", &p->combine));
    TRY(gpu_pipeline(g, dsv41_moe_src, "d41_moe_to_half", &p->to_half));
    TRY(gpu_require_threads(p->route, 1024));
    return OK;
}

static size_t up256(size_t n) { return (n + 255) & ~(size_t)255; }

Dsv41MoeScratch dsv41_moe_scratch(uint32_t T) {
    Dsv41MoeScratch s = {0};
    if (T <= 1) return s;
    const size_t np = (size_t)T * DSV41_MOE_TOPK;
    const bool small = T <= DSV41_MOE_SMALL_T;
    const size_t ntiles = small ? DSV41_MOE_EXPERTS : (np < np / 32 + DSV41_MOE_EXPERTS ? np : np / 32 + DSV41_MOE_EXPERTS);
    size_t o = 0;
    s.lists = o, o += up256((size_t)DSV41_MOE_EXPERTS * T * 4);
    s.cnt = o, o += up256(DSV41_MOE_EXPERTS * 4);
    s.tiles = o, o += up256(ntiles * 16);
    s.grids = o, o += up256(8 * 4);
    s.h = o, o += up256(np * DSV41_MOE_INTER * (small ? 4 : 2));
    s.yd = o, o += up256(np * DSV41_MOE_DIM * 4);
    s.xh = o;
    if (!small) o += up256((size_t)T * DSV41_MOE_DIM * 2);
    s.total = o;
    return s;
}

size_t dsv41_moe_scratch_bytes(uint32_t T) { return dsv41_moe_scratch(T).total; }

static sx_arg at(sx_buffer *b, size_t off) { return (sx_arg){b, off, NULL, 0}; }

void dsv41_moe_encode_parts(const Dsv41MoePipes *p, sx_cmd *c, const Dsv41MoeW *w, sx_arg x, sx_arg xh, sx_arg ids,
                            sx_arg rw, sx_arg y, uint32_t T, sx_buffer *scratch, size_t off, bool plain, unsigned parts) {
    if (T <= 1) return;
    const Dsv41MoeScratch s = dsv41_moe_scratch(T);
    const int gi = type_index(w->gu_type), di = type_index(w->dn_type);
    const bool small = T <= DSV41_MOE_SMALL_T;
    const bool accel = !small && !plain && p->gux[gi] && p->dnx[di];
    // tiles: one per expert for the chunk kernels, 64 pairs on the tensor ops, 32 on simdgroups;
    // threadgroup columns of gate_up and down per tile
    const uint32_t tr = small ? DSV41_MOE_SMALL_T : accel ? 64 : 32;
    const uint32_t gcols = small ? DSV41_MOE_INTER / 8 : DSV41_MOE_INTER / 32;
    const uint32_t dcols = small ? DSV41_MOE_DIM / 16 : DSV41_MOE_DIM / 64;
    const sx_arg lists = at(scratch, off + s.lists), cnt = at(scratch, off + s.cnt), tiles = at(scratch, off + s.tiles);
    const sx_arg h = at(scratch, off + s.h), yd = at(scratch, off + s.yd);
    const bool have_xh = xh.buffer != NULL;
    const sx_arg xin = have_xh ? xh : at(scratch, off + s.xh);
    if (parts & DSV41_MOE_ROUTE) {
        sx_arg a[] = {ids, lists, cnt, gpu_u32_arg(&T)};
        sx_cmd_dispatch(c, p->route, a, 4, DSV41_MOE_EXPERTS, 1, 1024);
        const uint32_t tp[4] = {T, tr, gcols, dcols};
        sx_arg b[] = {cnt, tiles, at(scratch, off + s.grids), gpu_bytes_arg(tp, sizeof tp)};
        sx_cmd_dispatch(c, p->tiles, b, 4, 1, 1, 256);
    }
    if (!small && !have_xh && (parts & DSV41_MOE_HALF)) {
        sx_arg a[] = {x, xin};
        sx_cmd_dispatch(c, p->to_half, a, 2, DSV41_MOE_DIM / 1024, T, 256);
    }
    if (parts & DSV41_MOE_GATE_UP) {
        sx_pipeline *k = small ? p->gum[gi] : accel ? p->gux[gi] : p->gup[gi];
        sx_arg a[] = {w->gate, w->up, small ? x : xin, lists, tiles, h};
        sx_cmd_dispatch_indirect(c, k, a, 6, scratch, off + s.grids, small ? 64 : 128);
    }
    if (parts & DSV41_MOE_DOWN) {
        sx_pipeline *k = small ? p->dnm[di] : accel ? p->dnx[di] : p->dnp[di];
        sx_arg a[] = {w->down, h, lists, tiles, yd};
        sx_cmd_dispatch_indirect(c, k, a, 5, scratch, off + s.grids + 12, 128);
    }
    if (parts & DSV41_MOE_COMBINE) {
        sx_arg a[] = {yd, rw, y};
        sx_cmd_dispatch(c, p->combine, a, 3, DSV41_MOE_DIM / 256, T, 64);
    }
}

void dsv41_moe_encode(const Dsv41MoePipes *p, sx_cmd *c, const Dsv41MoeW *w, sx_arg x, sx_arg xh, sx_arg ids,
                      sx_arg rw, sx_arg y, uint32_t T, sx_buffer *scratch, size_t off, sx_arg h1, bool plain) {
    if (T == 0) return;
    if (T == 1) {
        const int gi = type_index(w->gu_type), di = type_index(w->dn_type);
        sx_arg a[] = {w->gate, w->up, x, ids, h1, gpu_u32_arg(&T)};
        sx_cmd_dispatch(c, p->gu1[gi], a, 6, DSV41_MOE_INTER / 8, DSV41_MOE_TOPK, 64);
        sx_arg b[] = {w->down, h1, ids, rw, y, gpu_u32_arg(&T)};
        sx_cmd_dispatch(c, p->dn1[di], b, 6, DSV41_MOE_DIM / 16, 1, 128);
        return;
    }
    dsv41_moe_encode_parts(p, c, w, x, xh, ids, rw, y, T, scratch, off, plain, ~0u);
}
