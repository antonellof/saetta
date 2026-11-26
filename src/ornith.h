// Ornith-1.5 (src/ornith35b.c, src/ornith122b.c: src/dense.c with the MoE FFN), what verify
// uses beyond model.h. With SAETTA_DENSE_ROUTES=<golden dir> at load the model reads the
// reference's expert choices (routes.u8 [layers][n][8], rank order) and their 8th - 9th softmax
// probability margins (margins.f32 [layers][n]). Replay (the default once loaded): every router
// takes the reference's experts for positions below n (the weights stay its own probabilities of
// them, renormalized) and counts where its own top-k set differs. Long prompts have router near
// ties (8th and 9th probabilities within f32 rounding) where the f32 engine and the f64 oracle
// pick different experts, and one such difference reaches every later token.
#ifndef SAETTA_ORNITH_H
#define SAETTA_ORNITH_H

#include "model.h"

typedef struct {
    uint32_t sure; // own top-k different where the reference's margin exceeds TOL_MOE_ROUTE_MARGIN
    uint32_t near; // the same at near ties
} OrnithRouteStats;

// Whether m is an Ornith model with the reference's routes loaded.
bool ornith_has_routes(const Model *m);
// Replay the reference's experts (true) or route on its own (false).
void ornith_set_routes(Model *m, bool replay);
// The difference counts since the last call (then reset); valid after a pass has finished.
OrnithRouteStats ornith_route_stats(Model *m);

// Per size, in their translation units (src/dense.c under ARCH_PFX).
bool ornith35b_has_routes(const Model *m);
void ornith35b_set_routes(Model *m, bool replay);
OrnithRouteStats ornith35b_route_stats(Model *m);
bool ornith122b_has_routes(const Model *m);
void ornith122b_set_routes(Model *m, bool replay);
OrnithRouteStats ornith122b_route_stats(Model *m);

#endif
