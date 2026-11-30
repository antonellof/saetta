// DeepSeek-V4.1 Q5_K / Q8_0 dense linears: kernel sources, pipelines and encode functions (see
// dsv41_dense.h).
#include "dsv41_dense.h"

const char dsv41_dense_src[] = {
#embed "kernels/dsv41_dense_common.metal"
    , '\n',
#embed "kernels/dsv41_dense.metal"
    , 0};
const char dsv41_dense_mpp_src[] = {
#embed "kernels/dsv41_dense_common.metal"
    , '\n',
#embed "kernels/dsv41_dense_mpp.metal"
    , 0};

// Constant structs of the kernels.
typedef struct {
    uint32_t K, N, T, ldx, rpg, ldy, ks, N1, ldy1;
    float lim;
} D41MvP;
typedef struct {
    uint32_t K, ldy;
} D41GatherP;
typedef struct {
    uint32_t K, lds;
} D41HalfP;
typedef struct {
    uint32_t K, N, M, ldx, rpg, ldy;
} D41MmP;

enum { MV_R = 2, MV_TG = 128 };

Err dsv41_lin(const Gpu *g, const TensorInfo *t, Dsv41Lin *out) {
    if ((t->dtype != DTYPE_Q5_K && t->dtype != DTYPE_Q8_0) || t->rank != 2) return "Dsv41DenseType";
    if (t->shape[1] % 256 || t->shape[0] % 64 || t->shape[0] > UINT32_MAX || t->shape[1] > UINT32_MAX)
        return "Dsv41DenseShape";
    uint32_t sh;
    sx_arg w = gpu_tensor_arg(g, t, &sh);
    if (sh != 0) return "Dsv41DenseAlign";
    *out = (Dsv41Lin){w, t->dtype, (uint32_t)t->shape[0], (uint32_t)t->shape[1]};
    return OK;
}

Err dsv41_dense_init(Gpu *g, Dsv41DensePipes *p) {
    static const char *const ty[2] = {"q8", "q5"}, *const mode[3] = {"s", "d", "g"};
    static const int tt[4] = {1, 2, 4, 8};
    *p = (Dsv41DensePipes){0};
    char nm[64];
    for (int i = 0; i < 2; i++) {
        for (int m = 0; m < 3; m++)
            for (int t = 0; t < 4; t++) {
                snprintf(nm, sizeof nm, "d41_mv_%s_%s%d", ty[i], mode[m], tt[t]);
                TRY(gpu_pipeline(g, dsv41_dense_src, nm, &p->mv[i][m][t]));
            }
        snprintf(nm, sizeof nm, "d41_gather_%s", ty[i]);
        TRY(gpu_pipeline(g, dsv41_dense_src, nm, &p->gather[i]));
        snprintf(nm, sizeof nm, "d41_mmp_%s", ty[i]);
        TRY(gpu_pipeline(g, dsv41_dense_src, nm, &p->mmp[i]));
        snprintf(nm, sizeof nm, "d41_mm_%s", ty[i]);
        Err e = gpu_pipeline(g, dsv41_dense_mpp_src, nm, &p->mm[i]);
        if (e && strcmp(e, "AccelDisabled") != 0) return e;
        if (e) p->mm[i] = NULL;
    }
    if ((p->mm[0] == NULL) != (p->mm[1] == NULL)) return "CompileFailed";
    TRY(gpu_pipeline(g, dsv41_dense_src, "d41_to_half", &p->to_half));
    return OK;
}

static size_t cdiv(size_t a, size_t b) { return (a + b - 1) / b; }
static int ti(DType d) { return d == DTYPE_Q5_K; }

static uint32_t forced_ks;

void dsv41_dense_force_ks(uint32_t ks) { forced_ks = ks == 1 || ks == 2 || ks == 4 ? ks : 0; }

uint32_t dsv41_mv_ks(uint32_t rows, uint32_t in) {
    if (forced_ks) return forced_ks;
    // split K across the simdgroups of a tile until there are about 1024 threadgroups, keeping
    // at least four 256-value steps per simdgroup
    const uint32_t nst = in / 256;
    uint32_t ks = 1;
    while (ks < 4 && rows / (4 / ks * MV_R) < 1024 && nst >= 4 * ks) ks *= 2;
    return ks;
}

// The pass covering T tokens (index into the 1, 2, 4, 8 pipelines), 8 above.
static int pass_of(uint32_t T) { return T <= 1 ? 0 : T <= 2 ? 1 : T <= 4 ? 2 : 3; }

static void mv(const Dsv41DensePipes *p, sx_cmd *c, int mode, const Dsv41Lin *a, const Dsv41Lin *b, sx_arg x,
               D41MvP *P, sx_arg y0, sx_arg y1, uint32_t rows) {
    if (P->T == 0) return;
    const int pi = pass_of(P->T);
    P->ks = dsv41_mv_ks(rows, a->in);
    const uint32_t rows_tg = 4 / P->ks * MV_R;
    sx_arg args[6] = {a->w, b ? b->w : a->w, x, y0, y1, gpu_bytes_arg(P, sizeof *P)};
    sx_cmd_dispatch(c, p->mv[ti(a->dtype)][mode][pi], args, 6, rows / rows_tg, cdiv(P->T, 1u << pi), MV_TG);
}

void dsv41_encode_mv(const Dsv41DensePipes *p, sx_cmd *c, const Dsv41Lin *l, sx_arg x, uint32_t ldx, uint32_t rpg,
                     sx_arg y, uint32_t ldy, uint32_t T) {
    D41MvP P = {l->in, l->out, T, ldx, rpg, ldy, 1, 0, 0, 0.0f};
    mv(p, c, 0, l, NULL, x, &P, y, y, l->out);
}

void dsv41_encode_mv_dual(const Dsv41DensePipes *p, sx_cmd *c, const Dsv41Lin *a, const Dsv41Lin *b, sx_arg x,
                          uint32_t ldx, sx_arg ya, uint32_t ldya, sx_arg yb, uint32_t ldyb, uint32_t T) {
    D41MvP P = {a->in, a->out, T, ldx, a->out, ldya, 1, b->out, ldyb, 0.0f};
    mv(p, c, 1, a, b, x, &P, ya, yb, a->out + b->out);
}

void dsv41_encode_mv_gateup(const Dsv41DensePipes *p, sx_cmd *c, const Dsv41Lin *gate, const Dsv41Lin *up,
                            float lim, sx_arg x, uint32_t ldx, sx_arg h, uint32_t ldh, uint32_t T) {
    D41MvP P = {gate->in, gate->out, T, ldx, gate->out, ldh, 1, 0, 0, lim};
    mv(p, c, 2, gate, up, x, &P, h, h, gate->out);
}

void dsv41_encode_gather(const Dsv41DensePipes *p, sx_cmd *c, const Dsv41Lin *l, sx_arg ids, sx_arg y, uint32_t ldy,
                         uint32_t T) {
    if (T == 0) return;
    D41GatherP P = {l->in, ldy};
    sx_arg args[4] = {l->w, ids, y, gpu_bytes_arg(&P, sizeof P)};
    sx_cmd_dispatch(c, p->gather[ti(l->dtype)], args, 4, l->in / 256, T, 32);
}

void dsv41_encode_to_half(const Dsv41DensePipes *p, sx_cmd *c, sx_arg x, uint32_t ldx, sx_arg xh, uint32_t K,
                          uint32_t M) {
    if (M == 0) return;
    D41HalfP P = {K, ldx};
    sx_arg args[3] = {x, xh, gpu_bytes_arg(&P, sizeof P)};
    sx_cmd_dispatch(c, p->to_half, args, 3, cdiv(K, 256), M, 256);
}

void dsv41_encode_mm(const Dsv41DensePipes *p, sx_cmd *c, const Dsv41Lin *l, sx_arg xh, uint32_t ldx, uint32_t rpg,
                     sx_arg y, uint32_t ldy, uint32_t M, bool plain) {
    if (M == 0) return;
    D41MmP P = {l->in, l->out, M, ldx, rpg, ldy};
    sx_arg args[4] = {l->w, xh, y, gpu_bytes_arg(&P, sizeof P)};
    const int i = ti(l->dtype);
    if (!plain && p->mm[i]) sx_cmd_dispatch(c, p->mm[i], args, 4, l->out / 64, cdiv(M, 64), 128);
    else sx_cmd_dispatch(c, p->mmp[i], args, 4, l->out / 64, cdiv(M, 32), 128);
}
