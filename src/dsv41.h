// DeepSeek-V4.1-Flash (src/dsv41.c): what verify uses beyond model.h. With
// SAETTA_DSV41_FORCE=<golden dir> at load the model reads the oracle's streams, pre-mixes and
// expert choices of a golden that dumps every position (x_layers.f32, hc_pre.f32, routes.u8): in
// forced mode, layer l > 0 of the token at position t starts from the oracle's output streams of
// layer l - 1 and its FFN pre-mix (the lagged attention collapse), and every layer takes the
// oracle's experts (the weights stay the engine's own scores of them).
#ifndef SAETTA_DSV41_H
#define SAETTA_DSV41_H

#include "model.h"

// With SAETTA_DSV41_ROUTES=<golden dir> (any golden; FORCE implies it) the model reads only the
// oracle's expert choices (routes.u8) of every token: replay.
//
// Positions the forced streams and the replayed routes cover (0: none loaded).
size_t dsv41_force_positions(const Model *m);
size_t dsv41_route_positions(const Model *m);
// force: layer inputs from the oracle's streams; replay: the oracle's experts (each only where
// loaded). Both on after load when loaded; both off: the free run on the engine's own streams
// and experts.
void dsv41_set_mode(Model *m, bool force, bool replay);
// The experts the routers used at the last step, [40][6] in selection order.
void dsv41_last_routes(const Model *m, uint32_t out[40 * 6]);

#endif
