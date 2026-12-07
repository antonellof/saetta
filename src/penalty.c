// Presence and frequency penalties (src/penalty.h).
#include "penalty.h"

#include <string.h>

Penalty *penalty_new(Arena *a, size_t vocab, float presence, float frequency) {
    if (presence == 0 && frequency == 0) return NULL;
    Penalty *p = ARENA_ARRAY(a, Penalty, 1);
    *p = (Penalty){.presence = presence, .frequency = frequency, .vocab = vocab};
    p->count = ARENA_ARRAY(a, uint32_t, vocab);
    memset(p->count, 0, vocab * sizeof *p->count);
    p->ids = ARENA_ARRAY(a, uint32_t, vocab);
    p->row = ARENA_ARRAY(a, float, vocab);
    return p;
}

const float *penalty_row(Penalty *p, const float *row) {
    if (!p) return row;
    memcpy(p->row, row, p->vocab * sizeof *row);
    for (size_t i = 0; i < p->n_ids; i++) {
        const uint32_t t = p->ids[i];
        p->row[t] -= p->presence + p->frequency * (float)p->count[t];
    }
    return p->row;
}

void penalty_note(Penalty *p, uint32_t t) {
    if (!p || t >= p->vocab) return;
    if (p->count[t]++ == 0) p->ids[p->n_ids++] = t;
}
