// Tests for the repetition guard (src/code_main.c, run_turns): turn_signature. The guard stops a
// degenerate model that re-emits the same tool call forever, so its signature must be stable for
// an identical answer and differ when the answer changes (a different command or a different
// range). The run-loop wiring (repeat_guard_step, fail_repeating) is exercised end to end by the
// session golden; this is the scalar twin of the detection.
#include "../code.h"
#include "../code_oai.h"
#include "../metal/shim.h"
#include "../test.h"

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
