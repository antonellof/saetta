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

// Chunked prefill for verification: tokens from s->pos in chunks of exactly `chunk` tokens, the
// last shorter (clamped to dsv41_chunk_rows), the residual streams after every layer at the
// absolute positions cpos[0..ncpos) copied into cbuf [ncpos][40][20480] (cbuf may be NULL), and
// cb (may be NULL) called after each chunk with the logits of every position, in pieces: logits
// [T][vocab] of positions pos0 .. pos0 + T - 1 (valid during the call). force and replay
// apply to a chunk whose positions they cover entirely.
typedef Err (*Dsv41LogitsCb)(void *ctx, size_t pos0, size_t T, const float *logits);
Err dsv41_prefill_verify(Model *m, Session *s, const uint32_t *tokens, size_t n, size_t chunk, const size_t *cpos,
                         size_t ncpos, sx_buffer *cbuf, Dsv41LogitsCb cb, void *ctx);
// A hash of a session's state after s->pos tokens (the position, the Engram history, the complete
// compressed rows, the live window slots, an open ratio-2 pair): two sessions that read the same
// tokens the same way hash equal (tests); 0 for another model's session.
uint64_t dsv41_state_hash(const Session *s);
// The prefill chunk size the model was loaded with (SAETTA_DSV41_CHUNK); 0 for another model.
size_t dsv41_chunk_rows(const Model *m);
// Decoder-suffix pruning of prefill chunks (on unless SAETTA_DSV41_PRUNE=0 at load): layers after
// the last KV source run only the rows the chunk's end needs. Rows computed are the same bits
// either way (src/test/dsv41_sess.c dsv41_prune_exact).
void dsv41_set_prune(Model *m, bool on);

#endif
