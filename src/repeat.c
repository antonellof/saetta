// A reply caught in a loop (see repeat.h).
#include "repeat.h"

#include <stdlib.h>
#include <string.h>

// How many of the newest tokens are periodic with period p (ids[i] == ids[i - p]), plus p: the
// length of the stretch made of copies of the newest p tokens.
static size_t periodic_run(const uint32_t *ids, size_t n, size_t p) {
    size_t k = 0;
    while (k + p < n && ids[n - 1 - k] == ids[n - 1 - k - p]) k++;
    return k + p;
}

size_t repeat_period(const uint32_t *ids, size_t n) {
    const size_t key = REPEAT_KEY;
    if (n < REPEAT_MIN_TOKENS || n < REPEAT_MIN_COPIES * REPEAT_MIN_PERIOD) return 0;
    const uint32_t *tail = ids + n - key;
    // the earlier occurrences of the newest key tokens, nearest first: their distance is a
    // candidate period; a loop's nearest one is its period (or a multiple of a shorter one, which
    // the same test accepts)
    for (size_t end = n - REPEAT_MIN_PERIOD; end >= key; end--) {
        if (memcmp(ids + end - key, tail, key * sizeof *ids) != 0) continue;
        const size_t p = n - end;
        if (p * REPEAT_MIN_COPIES > n) return 0; // farther ones cannot have the copies
        const size_t run = periodic_run(ids, n, p);
        const size_t need = p * REPEAT_MIN_COPIES > REPEAT_MIN_TOKENS ? p * REPEAT_MIN_COPIES : REPEAT_MIN_TOKENS;
        return run >= need ? p : 0;
    }
    return 0;
}

bool repeat_on(void) {
    const char *v = getenv("SAETTA_LOOP_STOP");
    return !(v && v[0] == '0');
}
