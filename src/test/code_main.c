// Tests for the repetition guard (src/code_main.c, run_turns): turn_signature, turn_repeat_step
// and the repeated-call note (code_call_repeats, code_repeat_note). The guard stops a degenerate
// model that re-emits the same tool call forever, so its signature must be stable for an
// identical answer and differ when the answer changes (a different command or a different range),
// and its count must reach the limit over identical turns in a row.
#include "../code.h"
#include "../code_oai.h"
#include "../metal/shim.h"
#include "../test.h"

#include <stdlib.h>
#include <string.h>

// An assistant message with one bash tool call running `command`.
static JValue *bash_call(const char *command) {
    Arena a = {0};
    JValue *call = json_new(&a, J_OBJECT);
    json_put(&a, call, S("type"), json_string(&a, S("toolCall")));
    json_put(&a, call, S("name"), json_string(&a, S("bash")));
    JValue *args = json_new(&a, J_OBJECT);
    json_put(&a, args, S("command"), json_string(&a, str(command)));
    json_put(&a, call, S("arguments"), args);
    JValue *content = json_new(&a, J_ARRAY);
    json_push(&a, content, call);
    JValue *msg = json_new(&a, J_OBJECT);
    json_put(&a, msg, S("content"), content);
    return msg;
}

static Str sig_str(JValue *msg) {
    Buf b = {0};
    turn_signature(msg, &b);
    return buf_str(&b);
}

TEST(rep_signature_same_command_is_identical) {
    Arena a = {0};
    EXPECT(str_eq(sig_str(bash_call("cd /x && sed -n '1,60p' f.rs")),
                  sig_str(bash_call("cd /x && sed -n '1,60p' f.rs"))));
    arena_reset(&a);
}

TEST(rep_signature_command_differs_by_range) {
    Arena a = {0};
    EXPECT(!str_eq(sig_str(bash_call("cd /x && sed -n '1,60p' f.rs")),
                   sig_str(bash_call("cd /x && sed -n '1,50p' f.rs"))));
    arena_reset(&a);
}

TEST(rep_signature_command_differs_by_target) {
    Arena a = {0};
    EXPECT(!str_eq(sig_str(bash_call("sed -n '1,60p' a.rs")),
                   sig_str(bash_call("sed -n '1,60p' b.rs"))));
    arena_reset(&a);
}

TEST(rep_signature_text_message) {
    Arena a = {0};
    JValue *msg = json_new(&a, J_OBJECT);
    JValue *content = json_new(&a, J_ARRAY);
    JValue *b = json_new(&a, J_OBJECT);
    json_put(&a, b, S("type"), json_string(&a, S("text")));
    json_put(&a, b, S("text"), json_string(&a, S("done, no tool call")));
    json_push(&a, content, b);
    json_put(&a, msg, S("content"), content);
    EXPECT(str_eq(sig_str(msg), str("text:done, no tool call;")));
    arena_reset(&a);
}

TEST(rep_signature_empty_when_no_content) {
    Arena a = {0};
    JValue *msg = json_new(&a, J_OBJECT); // no content field at all
    EXPECT(str_eq(sig_str(msg), str("(empty)")));
    arena_reset(&a);
}

// The guard counts identical turns in a row: the stored signature survives an identical turn (the
// 0.41.5 guard freed it there, so the count never passed 1 and the guard never fired).
TEST(rep_guard_fires_at_limit) {
    Buf store = {0};
    int count = 0;
    JValue *m = bash_call("sed -n '1,60p' f.rs");
    EXPECT(!turn_repeat_step(&store, &count, m, 2)); // first: stored
    EXPECT(!turn_repeat_step(&store, &count, m, 2)); // second: 1 repeat
    EXPECT(turn_repeat_step(&store, &count, m, 2));  // third: 2 repeats, the limit
    EXPECT(count == 2);
    EXPECT(!turn_repeat_step(&store, &count, bash_call("ls"), 2)); // a different turn clears it
    EXPECT(count == 0);
    EXPECT(!turn_repeat_step(&store, &count, bash_call("ls"), 0));
    EXPECT(!turn_repeat_step(&store, &count, bash_call("ls"), 0)); // limit 0: never
    buf_free(&store);
}

TEST(rep_limit_env) {
    setenv("SAETTA_REPEAT_LIMIT", "0", 1);
    EXPECT(code_repeat_limit() == 0);
    setenv("SAETTA_REPEAT_LIMIT", "5", 1);
    EXPECT(code_repeat_limit() == 5);
    setenv("SAETTA_REPEAT_LIMIT", "x", 1);
    EXPECT(code_repeat_limit() == 2);
    unsetenv("SAETTA_REPEAT_LIMIT");
    EXPECT(code_repeat_limit() == 2);
}

static JValue *role_msg(Arena *a, const char *role, JValue *base) {
    JValue *m = base ? base : json_new(a, J_OBJECT);
    json_put(a, m, S("role"), json_string(a, str(role)));
    return m;
}

static JValue *text_content(Arena *a, const char *text) {
    JValue *content = json_new(a, J_ARRAY), *part = json_new(a, J_OBJECT);
    json_put(a, part, S("type"), json_string(a, S("text")));
    json_put(a, part, S("text"), json_string(a, str(text)));
    json_push(a, content, part);
    return content;
}

// an assistant message with one bash call (id) and its tool result (text)
static void push_round(Arena *a, JValue *conv, const char *command, const char *id, const char *out, const char *stop) {
    JValue *m = role_msg(a, "assistant", bash_call(command));
    json_put(a, (JValue *)json_get(m, "content")->arr.items[0], S("id"), json_string(a, str(id)));
    if (stop) json_put(a, m, S("stopReason"), json_string(a, str(stop)));
    json_push(a, conv, m);
    if (!out) return;
    JValue *r = role_msg(a, "toolResult", NULL);
    json_put(a, r, S("toolCallId"), json_string(a, str(id)));
    json_put(a, r, S("content"), text_content(a, out));
    json_push(a, conv, r);
}

static const JValue *first_call(JValue *msg) { return json_get(msg, "content")->arr.items[0]; }

static JValue *result_of(Arena *a, const char *out) {
    JValue *r = role_msg(a, "toolResult", NULL);
    json_put(a, r, S("content"), text_content(a, out));
    return r;
}

TEST(rep_call_repeats_since_user) {
    Arena a = {0};
    JValue *conv = json_new(&a, J_ARRAY);
    json_push(&a, conv, role_msg(&a, "user", NULL));
    push_round(&a, conv, "sed -n '1,60p' f.rs", "c1", "lines", NULL);
    push_round(&a, conv, "ls", "c2", "a b", NULL);
    const JValue *same = first_call(bash_call("sed -n '1,60p' f.rs"));
    const JValue *other = first_call(bash_call("sed -n '1,50p' f.rs"));
    EXPECT(code_call_repeats(conv, conv->arr.len, same, NULL));
    EXPECT(!code_call_repeats(conv, conv->arr.len, other, NULL));
    // with its result: only the same output counts (a test run again after an edit does not)
    EXPECT(code_call_repeats(conv, conv->arr.len, same, result_of(&a, "lines")));
    EXPECT(!code_call_repeats(conv, conv->arr.len, same, result_of(&a, "changed lines")));
    json_push(&a, conv, role_msg(&a, "user", NULL)); // a user message since: not a repeat
    EXPECT(!code_call_repeats(conv, conv->arr.len, same, NULL));
    arena_reset(&a);
}

// the current assistant (conv[at]) is not an earlier call; an errored or aborted one never ran
TEST(rep_call_repeats_skips_current_and_failed) {
    Arena a = {0};
    JValue *conv = json_new(&a, J_ARRAY);
    json_push(&a, conv, role_msg(&a, "user", NULL));
    push_round(&a, conv, "make test", "c1", NULL, "error");
    push_round(&a, conv, "make test", "c2", NULL, NULL); // current: its result not in yet
    const JValue *call = first_call(bash_call("make test"));
    EXPECT(!code_call_repeats(conv, conv->arr.len - 1, call, NULL));
    EXPECT(!code_call_repeats(conv, conv->arr.len - 1, call, result_of(&a, "ok")));
    arena_reset(&a);
}

TEST(rep_note_appends_to_text) {
    Arena a = {0};
    JValue *res = json_new(&a, J_OBJECT), *content = json_new(&a, J_ARRAY), *part = json_new(&a, J_OBJECT);
    json_put(&a, part, S("type"), json_string(&a, S("text")));
    json_put(&a, part, S("text"), json_string(&a, S("out")));
    json_push(&a, content, part);
    json_put(&a, res, S("content"), content);
    code_repeat_note(&a, res);
    Str t = json_strs(json_get(content->arr.items[0], "text"));
    EXPECT(content->arr.len == 1 && t.len > 3 && !memcmp(t.ptr, "out\n\n[Saetta Code:", 18));
    arena_reset(&a);
}

// Per-turn effort is on by default only where it was measured without a loss (Flash-Next Coder).
TEST(effort_default_only_flash_next) {
    EXPECT(code_effort_default("qwen3.8-flash-next"));
    EXPECT(!code_effort_default("qwen4-35b-a3b"));
    EXPECT(!code_effort_default("ornith-1.5-122b"));
    EXPECT(!code_effort_default("inkling-2-mini"));
    EXPECT(!code_effort_default(NULL));
}
