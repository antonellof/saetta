// Tests of the loop check (src/repeat.h).
#include "../repeat.h"
#include "../test.h"

#include <stdlib.h>

// n pseudo-random tokens (no repeats of REPEAT_KEY tokens by chance).
static void noise(uint32_t *ids, size_t n, uint32_t seed) {
    uint64_t x = seed * 0x9e3779b97f4a7c15ull + 1;
    for (size_t i = 0; i < n; i++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        ids[i] = (uint32_t)(x % 150000);
    }
}

TEST(repeat_finds_a_block_written_four_times) {
    // 3,000 tokens of prose, then a 700-token block 4 times
    size_t pre = 3000, p = 700, n = pre + 4 * p;
    uint32_t *ids = malloc(n * sizeof *ids);
    noise(ids, pre + p, 1);
    for (size_t i = pre + p; i < n; i++) ids[i] = ids[i - p];
    EXPECT_EQ(repeat_period(ids, n), p);
    // three copies are not enough
    EXPECT_EQ(repeat_period(ids, n - p), (size_t)0);
    // the fourth copy not yet complete
    EXPECT_EQ(repeat_period(ids, n - 123), (size_t)0);
    // a fifth copy cut anywhere: still found
    uint32_t *more = malloc((n + 456) * sizeof *more);
    for (size_t i = 0; i < n + 456; i++) more[i] = i < n ? ids[i] : more[i - p];
    EXPECT_EQ(repeat_period(more, n + 456), p);
    free(more);
    free(ids);
}

TEST(repeat_needs_the_minimum_tokens_for_short_blocks) {
    // a 100-token block: 4 copies are 400 tokens, under REPEAT_MIN_TOKENS; 11 copies pass it
    size_t p = 100;
    uint32_t *ids = malloc(2000 * sizeof *ids);
    noise(ids, 500 + p, 2);
    for (size_t i = 500 + p; i < 2000; i++) ids[i] = ids[i - p];
    EXPECT_EQ(repeat_period(ids, 500 + 4 * p), (size_t)0);
    EXPECT_EQ(repeat_period(ids, 500 + 11 * p), p);
    free(ids);
}

TEST(repeat_short_patterns_and_plain_text) {
    uint32_t *ids = malloc(4000 * sizeof *ids);
    // a 10-token pattern over 4,000 tokens: found as a multiple of its period
    noise(ids, 10, 3);
    for (size_t i = 10; i < 4000; i++) ids[i] = ids[i - 10];
    EXPECT_EQ(repeat_period(ids, 4000) % 10, (size_t)0);
    EXPECT(repeat_period(ids, 4000) >= REPEAT_MIN_PERIOD);
    // ... but not over 1,000 tokens
    EXPECT_EQ(repeat_period(ids, 1000), (size_t)0);
    // no repetition
    noise(ids, 4000, 4);
    EXPECT_EQ(repeat_period(ids, 4000), (size_t)0);
    // one earlier copy of the newest tokens (a quoted passage), not a loop
    noise(ids, 4000, 5);
    for (size_t i = 0; i < 300; i++) ids[3700 + i] = ids[1000 + i];
    EXPECT_EQ(repeat_period(ids, 4000), (size_t)0);
    free(ids);
}
