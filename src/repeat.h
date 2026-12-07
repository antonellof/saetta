// A reply caught in a loop: its newest tokens are one block repeated word for word. A model deep
// in a long agent session can write the same few paragraphs until max_tokens (Qwen4-35B-A3B at
// 778K tokens: a 700-token block 35 times, 32,768 tokens in 5.6 minutes); the reply ends at the
// fourth copy instead.
#ifndef SAETTA_REPEAT_H
#define SAETTA_REPEAT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define REPEAT_MIN_PERIOD 64 // the nearest period searched (a shorter block counts by a multiple)
#define REPEAT_MIN_COPIES 4
#define REPEAT_MIN_TOKENS 1024 // the repeated stretch, all copies together
#define REPEAT_EVERY 64        // the check runs once per this many tokens of a reply
#define REPEAT_KEY 32          // the newest tokens searched for earlier in the reply

// The period P of a loop the reply's tokens end in, 0 when none: ids[n - k] == ids[n - k - P]
// for every k up to (REPEAT_MIN_COPIES - 1) * P and at least REPEAT_MIN_TOKENS - P, with P at
// least REPEAT_MIN_PERIOD (a shorter block is found as a multiple of its period): 1,024 tokens or
// more written word for word again, in 4 copies or more. Each candidate period is where the newest REPEAT_KEY tokens occurred
// before, the nearest first. O(n * REPEAT_KEY) at most, no allocation.
size_t repeat_period(const uint32_t *ids, size_t n);

// Whether the reply's environment turns the check off (SAETTA_LOOP_STOP=0).
bool repeat_on(void);

#endif
