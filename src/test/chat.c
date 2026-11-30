// Tests of the JSON string writer of src/chat.h.
#include "../chat.h"
#include "../test.h"

static Str js(Buf *b, Str s) {
    b->len = 0;
    chat_json_string(b, s);
    return buf_str(b);
}

// Well-formed UTF-8 is written raw; each maximal ill-formed subpart becomes one U+FFFD.
TEST(chat_json_string_replaces_invalid_utf8) {
    Buf b = {0};
    EXPECT_STR(js(&b, S("caf\xc3\xa9 \xf0\x9f\x98\x80 \xef\xbf\xbf\x7f")), S("\"caf\xc3\xa9 \xf0\x9f\x98\x80 \xef\xbf\xbf\x7f\""));
    EXPECT_STR(js(&b, S("a\xc3")), S("\"a\xef\xbf\xbd\""));                   // cut after the lead byte
    EXPECT_STR(js(&b, S("a\xf0\x9f\x98")), S("\"a\xef\xbf\xbd\""));           // cut inside a 4-byte char
    EXPECT_STR(js(&b, S("\x80" "b")), S("\"\xef\xbf\xbd" "b\""));              // stray continuation
    EXPECT_STR(js(&b, S("\xc0\xaf")), S("\"\xef\xbf\xbd\xef\xbf\xbd\""));     // overlong: two bad bytes
    EXPECT_STR(js(&b, S("\xed\xa0\x80")), S("\"\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\"")); // a surrogate
    EXPECT_STR(js(&b, S("\xf4\x90\x80\x80")), S("\"\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\"")); // > U+10FFFF
    EXPECT_STR(js(&b, S("\xe2\x9c\"")), S("\"\xef\xbf\xbd\\\"\""));            // a quote after a cut char
    EXPECT_STR(js(&b, S("\xff\n")), S("\"\xef\xbf\xbd\\n\""));
    buf_free(&b);
}

// DeepSeek-V4.1: tool results with an empty content array (each still writes one block) render
// instead of overrunning the block array (release review 2026-11-30: BadRole, or a crash under
// Guard Malloc).
TEST(dsv41_tool_result_empty_array) {
    Arena a = {0};
    const char *body =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"},"
        "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"c\",\"type\":\"function\","
        "\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"c\",\"content\":[]},{\"role\":\"tool\",\"tool_call_id\":\"c\",\"content\":[]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"c\",\"content\":[]},{\"role\":\"tool\",\"tool_call_id\":\"c\",\"content\":[]}]}";
    JValue *req;
    EXPECT_OK(json_parse(&a, str(body), false, &req));
    Str p;
    EXPECT_OK(chat_render_as(&a, CHAT_DSV41, req, &p));
    EXPECT(str_find(p, S("<tool_result>"), 0) >= 0);
    arena_reset(&a);
}

// DeepSeek-V4.1: the OpenAI effort names the template does not know, mapped as llama.cpp maps them
// (minimal: low 50, medium: the default 75, xhigh: max 100); and the effort line in thinking mode only.
TEST(dsv41_reasoning_effort_aliases) {
    Arena a = {0};
    static const struct {
        const char *body, *want;
    } cases[] = {
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"reasoning_effort\":\"minimal\"}", "Reasoning Effort: 50 "},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"reasoning_effort\":\"medium\"}", "Reasoning Effort: 75 "},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"chat_template_kwargs\":{\"reasoning_effort\":\"xhigh\"}}", "Reasoning Effort: 100 "},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"reasoning_effort\":42}", "Reasoning Effort: 42 "},
    };
    for (size_t i = 0; i < COUNT(cases); i++) {
        JValue *req;
        EXPECT_OK(json_parse(&a, str(cases[i].body), false, &req));
        Str p;
        EXPECT_OK(chat_render_as(&a, CHAT_DSV41, req, &p));
        EXPECT(str_find(p, str(cases[i].want), 0) >= 0);
    }
    JValue *req;
    EXPECT_OK(json_parse(&a, S("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"chat_template_kwargs\":{\"enable_thinking\":false}}"),
                         false, &req));
    Str p;
    EXPECT_OK(chat_render_as(&a, CHAT_DSV41, req, &p));
    EXPECT_STR(p, S("<\xef\xbd\x9c" "begin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c><\xef\xbd\x9c" "User\xef\xbd\x9c>x<\xef\xbd\x9c"
                    "Assistant\xef\xbd\x9c></think>"));
    EXPECT_OK(json_parse(&a, S("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"reasoning_effort\":\"huge\"}"), false, &req));
    EXPECT_ERR(chat_render_as(&a, CHAT_DSV41, req, &p), "BadReasoningEffort");
    arena_reset(&a);
}
