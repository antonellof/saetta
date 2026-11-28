// Prompt-lookup drafting for speculative decoding: guesses that the tokens after the most
// recent earlier occurrence of the last N tokens follow again (copying code, file contents,
// tool output). The idea is the prompt-lookup / suffix drafter in sushi and qwental;
// this is a plain trigram index, O(1) per token.
#ifndef SAETTA_SPEC_H
#define SAETTA_SPEC_H

#include "base.h"

#define SPEC_N 3

// History of consumed tokens and a trigram -> position map (open addressing). Zero
// initialize (`Lookup lk = {0};`); memory is malloc'd, release it with lookup_free (the
// Zig engine took an arena; callers that used one free it where the arena ended).
typedef struct {
    VecU32 hist;
    // trigram -> position just after its most recent occurrence
    uint64_t *keys;
    uint32_t *vals;
    uint8_t *used;
    size_t cap, len;
} Lookup;

// Clears the history and the index, keeping their memory.
void lookup_reset(Lookup *l);
// Appends a consumed token; indexes the trigram that ends before it.
void lookup_push(Lookup *l, uint32_t tok);
// Up to n guessed tokens into out, after the history, from the most recent earlier
// occurrence of its last N tokens; 0 when there is none.
size_t lookup_draft(const Lookup *l, uint32_t *out, size_t n);
void lookup_free(Lookup *l);

// Drafting from another source (src/server.c, speculation fed by the agent): up to n tokens into
// out from src, after the most recent occurrence in src of the last SPEC_N tokens of ctx[0..nctx),
// stopping before a SPEC_SEP; *match: how many tokens of ctx end there, SPEC_N up to SPEC_CTX (an
// occurrence with a longer common context is the likelier copy). 0 when there is none. With src
// the history itself (ctx = src->hist) it drafts what lookup_draft drafts.
#define SPEC_CTX 32
// Pushed between the texts of one source (not a token id: vocabularies stay under 2^21, which the
// trigram key packs exactly), so no draft runs from one text into the next.
#define SPEC_SEP ((uint32_t)((1u << 21) - 1))
size_t lookup_draft_in(const Lookup *src, const uint32_t *ctx, size_t nctx, uint32_t *out, size_t n, size_t *match);
// Appends SPEC_SEP without indexing the trigram that ends before it (the last trigram of a text
// keeps pointing at its earlier occurrences, which have tokens after them).
void lookup_push_sep(Lookup *l);

// Models without an MTP head: prompt lookup speculates only while it pays: a verification pass
// costs about `break_even` decode steps (measured 37 ms against 14 ms: 2.6), so drafting continues
// while the running average of tokens per pass stays above it, and after a poor stretch pauses for
// `cooldown` steps (avg, pause; gate_allow, gate_depth, gate_note).
//
// Models with one: lookup windows priced against the MTP head's round (after Strata's DraftPolicy,
// src/spec/draft_policy.cpp at 13eedf5, MIT, Niko1221 and contributors; adapted: one table of round
// times by verification rows, the alternative priced by Depth, windows up to GATE_TMAX rows). A lookup
// of n drafts whose occurrence shares `match` tokens with the history (lookup_draft_in) is expected to
// give 1 + q + ... + q^n tokens, q the acceptance of a draft in the match's bucket (match < 6, < 12,
// < 24, longer): drafts accepted over drafts accepted plus rounds that stopped early, fading by
// GATE_DECAY a round, with a prior worth GATE_PRIOR_N rounds. It runs at the n that maximizes tokens
// per ms (ms[1 + n]: the time of a round of 1 + n rows, measured once used; before that the table
// scaled by `scale`, this model's MTP round over the table's), and only when that beats the best MTP
// round (or a plain step) by GATE_MARGIN; otherwise the round is the MTP head's (gate_pick, gate_record).
#define GATE_BREAK_EVEN 2.6f
#define GATE_COOLDOWN 16u
#define GATE_BUCKETS 4
#define GATE_TMAX 8
#define GATE_DECAY 0.97f
#define GATE_PRIOR_N 4.0f
#define GATE_MARGIN 0.03f
typedef struct {
    float avg;
    uint32_t pause;
    float ok[GATE_BUCKETS], bad[GATE_BUCKETS];
    float ms[GATE_TMAX + 1]; // ms[T]: a lookup round of T rows (ms[0] unused)
    uint32_t seen;           // bit T: ms[T] measured
} Gate;
// Verification chunks of 1..5 rows as Depth's table (13.6/17.7/23.2/27.9/33.2), 6..8 at +5.5 a row
// (`SAETTA_CHUNK_COST=1 saetta generate`, full pack, 22dd1c5: T=5..8 30.9/36.6/41.9/47.5).
#define GATE_MS_INIT {0.0f, 13.6f, 17.7f, 23.2f, 27.9f, 33.2f, 38.7f, 44.2f, 49.7f}
#define GATE_INIT ((Gate){.avg = 4.0f, .pause = 0, .ok = {0}, .bad = {0}, .ms = GATE_MS_INIT, .seen = 0})

bool gate_allow(Gate *g);
// Drafts to ask prompt lookup for: about 1.5x the recent tokens per pass, 2..max (long
// copies get deep drafts, fresh text short ones: KMAX 8 helped an edit 9.22 -> 8.41 ms/token
// but cost fresh code 11.12 -> 11.88 at a fixed depth).
size_t gate_depth(const Gate *g, size_t max);
// tokens: produced by a speculative pass (accepted drafts + 1).
void gate_note(Gate *g, size_t tokens);

// Lookup drafts to verify, of the n offered at match length `match`: 0 when the MTP head's round,
// at `base` tokens per ms, pays better.
size_t gate_pick(const Gate *g, size_t n, size_t match, float base, float scale);
// A lookup round of nd drafts at match length `match` accepted a of them and took ms.
void gate_record(Gate *g, size_t nd, size_t a, size_t match, float ms);

// MTP draft depth (after sushi's expected-value controller, src/round_cost.zig, MIT): keeps
// the acceptance rate p[i] of draft i given the ones before it and the measured wall time of
// a round at each depth, and picks the depth k that maximizes expected tokens per round,
// 1 + p0 + p0 p1 + ..., over its time (k = 0: a plain step). Times start from measurements
// on this machine (`SAETTA_CHUNK_COST=1 saetta generate`, step 13.1 ms;
// verify 1..5 tokens 13.6/17.7/23.2/27.9/33.2; a head pass about 1.9) and then follow what
// rounds really cost (server rounds include streaming).
typedef struct {
    float p[4];
    float ms[5];
    uint32_t rounds;
} Depth;
// ms[k] = verify(k + 1 tokens) + k head passes: 17.7 + 1.9, 23.2 + 3.8, 27.9 + 5.7, 33.2 + 7.6
// (written as their f32 sums, which is what the comptime arithmetic rounds to).
#define DEPTH_INIT ((Depth){.p = {0.7f, 0.6f, 0.5f, 0.4f}, .ms = {13.1f, 19.6f, 27.0f, 33.6f, 40.8f}, .rounds = 0})

size_t depth_pick(Depth *d, size_t kmax);
// Expected tokens per ms of the round depth_pick would choose (no probe), for gate_pick.
float depth_rate(const Depth *d, size_t kmax);
// This model's MTP rounds against DEPTH_INIT's (the scale of gate_pick's unmeasured prices).
float depth_scale(const Depth *d);
// A round at depth k (0: plain step) took `ms` and accepted a drafts.
void depth_record(Depth *d, size_t k, size_t a, float ms);

#endif
