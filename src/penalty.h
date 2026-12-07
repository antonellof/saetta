// Presence and frequency penalties (OpenAI's presence_penalty and frequency_penalty): a token the
// reply has already written n times has its logit lowered by presence + frequency * n before the
// token rule (top-k, top-p, temperature or argmax) sees the row. Only the reply's own tokens count,
// not the prompt's (OpenAI, vLLM; Strata engine/metal/kernels/sample.metal). Qwen4-35B-A3B's model
// card asks for presence 1.5 with thinking off, "to reduce endless repetition".
#ifndef SAETTA_PENALTY_H
#define SAETTA_PENALTY_H

#include "base.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    float presence, frequency;
    size_t vocab;
    uint32_t *count; // [vocab]: times each token was written
    uint32_t *ids;   // the distinct tokens written, first-seen order
    size_t n_ids;
    float *row; // [vocab]: the penalized copy of the last row
} Penalty;

// A penalty for a reply over a vocab-sized row (allocated in a, per request); NULL when both
// values are 0 (the token rules then read the model's rows unchanged).
Penalty *penalty_new(Arena *a, size_t vocab, float presence, float frequency);

// row (vocab values) with the penalty applied: p->row, or row itself when p is NULL.
const float *penalty_row(Penalty *p, const float *row);

// Counts token t as written by the reply.
void penalty_note(Penalty *p, uint32_t t);

#endif
