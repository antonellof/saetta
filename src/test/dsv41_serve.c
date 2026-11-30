// The server's checkpoint rules for DeepSeek-V4.1 (ModelInfo.point_tail = 33: its chunks of 32 tokens
// or fewer run other expert kernels), through the in-process engine (src/server.c): no checkpoint is
// cut closer than 33 tokens to the prompt's end, a request does not start from a checkpoint that
// leaves fewer than 33 tokens before its last one, and a fork point asked for (saetta_fork_point)
// lies 33 tokens before the end. One engine for the test. Needs SAETTA_DSV41_SERVE_PACK (the
// DeepSeek-V4.1 pack; loads it, runs prompts on the GPU).
#include "../json.h"
#include "../model.h"
#include "../server.h"
#include "../test.h"

#include <stdlib.h>
#include <string.h>

enum { D41S_TAIL = 33 };

static void d41s_words(Buf *b, uint32_t seed, size_t n) {
    uint64_t x = 0x9E3779B97F4A7C15ull ^ seed;
    static const char *const w[] = {"river", "stone", "lamp", "orbit", "cedar", "quartz", "harbor", "ember"};
    for (size_t i = 0; i < n; i++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        buf_printf(b, " %s%llu", w[x % 8], (unsigned long long)(x >> 52));
    }
}

// [system S, user U] with U's words seeded u and n_u long, then `tail_words` words seeded t (the part
// two prompts differ in), greedy, no thinking, one token; fork asks for a fork point.
static char *d41s_body(size_t n_u, uint32_t t, size_t tail_words, bool fork) {
    Buf b = {0};
    buf_adds(&b, "{\"messages\":[{\"role\":\"system\",\"content\":\"You keep a log.");
    d41s_words(&b, 1, 1400);
    buf_adds(&b, "\"},{\"role\":\"user\",\"content\":\"Entries:");
    d41s_words(&b, 2, n_u);
    buf_adds(&b, " Last:");
    d41s_words(&b, t, tail_words);
    buf_printf(&b, "\"}],\"max_tokens\":1,\"temperature\":0,\"chat_template_kwargs\":{\"thinking_mode\":\"chat\"}%s}",
               fork ? ",\"saetta_fork_point\":true" : "");
    char *s = strdup(b.ptr);
    buf_free(&b);
    return s;
}

static int d41s_sink(void *ctx, int status, const void *p, size_t n) {
    (void)status;
    if (p && n) buf_add((Buf *)ctx, p, n);
    return 0;
}

// One request: its prompt tokens and the tokens it reused (usage), the active conversation's
// checkpoints after it.
static Err d41s_chat(Engine *e, char *body, size_t *n, size_t *reused, size_t *pts, size_t *npts) {
    Buf out = {0};
    Err err = server_engine_chat(e, str(body), d41s_sink, &out);
    free(body);
    Arena a = {0};
    JValue *r;
    if (!err && json_parse(&a, str_n(out.ptr, out.len), true, &r)) err = "BadResponse";
    const JValue *u = err ? NULL : json_get(r, "usage");
    const JValue *pt = u ? json_get(u, "prompt_tokens") : NULL, *d = u ? json_get(u, "prompt_tokens_details") : NULL;
    const JValue *ct = d ? json_get(d, "cached_tokens") : NULL;
    if (!err && (!pt || !ct || pt->kind != J_INTEGER || ct->kind != J_INTEGER)) err = "BadResponse";
    if (!err) *n = (size_t)pt->i, *reused = (size_t)ct->i;
    if (!err) *npts = server_engine_points(e, pts, PT_MAX);
    arena_reset(&a);
    buf_free(&out);
    return err;
}

static void point_tail(const char *dir, int *failed_);

// The body runs in point_tail so every early return of an EXPECT still restores SAETTA_CTX.
TEST(dsv41_serve_point_tail) {
    const char *dir = getenv("SAETTA_DSV41_SERVE_PACK");
    if (!dir) SKIP("SAETTA_DSV41_SERVE_PACK not set (loads a model)");
    const char *old = getenv("SAETTA_CTX");
    char *keep = old ? strdup(old) : NULL;
    setenv("SAETTA_CTX", "32768", 1);
    point_tail(dir, failed_);
    if (keep) setenv("SAETTA_CTX", keep, 1);
    else unsetenv("SAETTA_CTX");
    free(keep);
}

static void point_tail(const char *dir, int *failed_) {
    Arena a = {0};
    Engine *e;
    EXPECT_OK(server_engine_open(&a, dir, NULL, 0, NULL, &e));
    size_t n, reused, pts[PT_MAX], np;
    // 1: a fresh prompt; its message start (the user turn, after the system turn) is a checkpoint
    EXPECT_OK(d41s_chat(e, d41s_body(1500, 10, 5, false), &n, &reused, pts, &np));
    dbg("dsv41_serve_point_tail: request 1: %zu prompt tokens, %zu reused, %zu checkpoints, first %zu\n", n, reused, np, np ? pts[0] : 0);
    EXPECT(np >= 1);
    const size_t c1 = np ? pts[0] : 0;
    for (size_t i = 0; i < np; i++) EXPECT(pts[i] + D41S_TAIL <= n - 1);
    // 2: the same prompt but its last words (within 33 tokens of the end): another conversation,
    // started from request 1's checkpoint; where it leaves conversation 1's tokens is too close to
    // its end for a checkpoint (session_point_cuts_add alone would cut there: 10 tokens suffice)
    EXPECT_OK(d41s_chat(e, d41s_body(1500, 11, 5, false), &n, &reused, pts, &np));
    dbg("dsv41_serve_point_tail: request 2: %zu prompt tokens, %zu reused, %zu checkpoints, last %zu\n", n, reused, np,
        np ? pts[np - 1] : 0);
    EXPECT(reused > 0 && reused + D41S_TAIL <= n - 1);
    for (size_t i = 0; i < np; i++) EXPECT(pts[i] + D41S_TAIL <= n - 1);
    // 3: the system turn and a short user turn: request 1's checkpoint at the user turn leaves fewer
    // than 33 tokens to read, so the request does not start there
    EXPECT_OK(d41s_chat(e, d41s_body(3, 12, 3, false), &n, &reused, pts, &np));
    dbg("dsv41_serve_point_tail: request 3: %zu prompt tokens, %zu reused (checkpoint at %zu)\n", n, reused, c1);
    EXPECT(n - 1 < c1 + D41S_TAIL); // the case this checks
    EXPECT(reused == 0 || reused + D41S_TAIL <= n - 1);
    // 4: a fork point asked for: 33 tokens before the end (before the generation prompt)
    EXPECT_OK(d41s_chat(e, d41s_body(1600, 13, 14, true), &n, &reused, pts, &np));
    dbg("dsv41_serve_point_tail: request 4: %zu prompt tokens, %zu reused, %zu checkpoints, last %zu\n", n, reused, np,
        np ? pts[np - 1] : 0);
    EXPECT(np >= 1 && pts[np - 1] == n - 1 - D41S_TAIL);
}
