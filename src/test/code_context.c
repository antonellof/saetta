// Tests for src/code_context_ui.c: /context's split of the context into its parts.
#include "../code_autocompact.h"
#include "../code_ui_ext.h"
#include "../test.h"

static JValue *parse(Arena *a, const char *text) {
    JValue *v = NULL;
    return json_parse(a, str(text), true, &v) ? NULL : v;
}

TEST(code_context_estimate_parts) {
    Arena a = {0};
    // a prompt with two context files and one skill: 40 characters of base instructions
    const char *sys = "You are a coding assistant. Help users.\n" // 40
                      "\n<project_context>\nProject-specific instructions and guidelines:\n\n"
                      "<project_instructions path=\"/a/AGENTS.md\">\nA\n</project_instructions>\n\n"
                      "<project_instructions path=\"/a/b/AGENTS.md\">\nB\n</project_instructions>\n</project_context>"
                      "\n\n<skills>\n<available_skills>\n  <skill>\n    <name>x</name>\n  </skill>\n</available_skills>\n</skills>";
    Str s = str(sys);
    const char *f = strstr(sys, "<project_context>"), *fe = strstr(sys, "</project_context>") + strlen("</project_context>");
    const char *k = strstr(sys, "<skills>"), *ke = strstr(sys, "</skills>") + strlen("</skills>");
    int64_t files = fe - f, skills = ke - k, rest = (int64_t)s.len - files - skills;

    JValue *tools = parse(&a, "[{\"name\":\"read\",\"description\":\"Read a file\",\"parameters\":{}}]");
    JValue *msgs = parse(&a,
        "[{\"role\":\"system\",\"content\":\"ignored, counted from the text\"},"
        "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"12345678\"},{\"type\":\"image\"}]},"
        "{\"role\":\"assistant\",\"content\":["
        "{\"type\":\"thinking\",\"thinking\":\"hmm\"},"
        "{\"type\":\"text\",\"text\":\"ok\"},"
        "{\"type\":\"toolCall\",\"name\":\"read\",\"arguments\":{\"path\":\"a.c\"}},"
        "{\"type\":\"toolCall\",\"name\":\"edit\",\"arguments\":{\"path\":\"a.c\"}},"
        "{\"type\":\"toolCall\",\"name\":\"grep\",\"arguments\":{}}]},"
        "{\"role\":\"toolResult\",\"toolName\":\"read\",\"content\":[{\"type\":\"text\",\"text\":\"int main(void) { return 0; }\"}]},"
        "{\"role\":\"toolResult\",\"toolName\":\"bash\",\"content\":[{\"type\":\"text\",\"text\":\"done\"}]},"
        "{\"role\":\"bashExecution\",\"command\":\"ls\",\"output\":\"a.c\"},"
        "{\"role\":\"bashExecution\",\"command\":\"secret\",\"output\":\"x\",\"excludeFromContext\":true},"
        "{\"role\":\"compactionSummary\",\"summary\":\"0123456789\"}]");
    EXPECT(tools && msgs);
    CodeContextUse u;
    code_context_estimate(s, tools, msgs, &u);
    EXPECT_EQ(u.files, 2);
    EXPECT_EQ(u.skills, 1);
    EXPECT_EQ(u.tools, 1);
    EXPECT_EQ((int64_t)u.tokens[CTX_FILES], (files + 3) / 4);
    EXPECT_EQ((int64_t)u.tokens[CTX_SKILLS], (skills + 3) / 4);
    EXPECT_EQ((int64_t)u.tokens[CTX_SYSTEM], (rest + 3) / 4);
    EXPECT_EQ((int64_t)u.tokens[CTX_TOOLS], (int64_t)(strlen("{\"name\":\"read\",\"description\":\"Read a file\",\"parameters\":{}}") + 3) / 4);
    EXPECT_EQ((int64_t)u.tokens[CTX_USER], (8 + 4800 + 3) / 4);              // an image is 4,800 characters
    EXPECT_EQ((int64_t)u.tokens[CTX_THINKING], 1);                          // "hmm"
    EXPECT_EQ((int64_t)u.tokens[CTX_REPLIES], 1);                           // "ok"
    EXPECT_EQ((int64_t)u.tokens[CTX_READ], (int64_t)(4 + 14 + strlen("int main(void) { return 0; }") + 3) / 4); // the call and the file
    EXPECT_EQ((int64_t)u.tokens[CTX_WRITTEN], (4 + 14 + 3) / 4);            // "edit" {"path":"a.c"}
    EXPECT_EQ((int64_t)u.tokens[CTX_OTHER], (4 + 2 + 3) / 4);               // "grep" {}
    EXPECT_EQ((int64_t)u.tokens[CTX_COMMANDS], (4 + 2 + 3 + 3) / 4);        // "done", "ls" "a.c"; the excluded one not
    EXPECT_EQ((int64_t)u.tokens[CTX_SUMMARIES], 3);                         // 10 characters
    double sum = 0;
    for (int p = 0; p < CTX_N; p++) sum += u.tokens[p];
    EXPECT(sum == u.total);
    arena_reset(&a);
}

TEST(code_context_estimate_empty) {
    CodeContextUse u;
    code_context_estimate((Str){0}, NULL, NULL, &u);
    EXPECT(u.total == 0 && u.files == 0 && u.skills == 0 && u.tools == 0);
    // a custom prompt without the sections is all system prompt
    code_context_estimate(S("12345678"), NULL, NULL, &u);
    EXPECT_EQ((int64_t)u.tokens[CTX_SYSTEM], 2);
    EXPECT(u.total == 2);
}

// Compaction's threshold: the window less reserveTokens (pi), or thresholdTokens when lower;
// off by default for every model (Qwen4-35B-A3B included: near its window, as other harnesses),
// set for all models or per model in settings.
TEST(compaction_threshold_tokens) {
    Arena a = {0};
    CodeCompactionSettings s = code_compaction_settings(NULL, "saetta", "qwen3.8-flash-next");
    EXPECT(s.threshold_tokens == 0 && code_compaction_at(&s, 1048576) == 1048576 - 16384);
    s = code_compaction_settings(NULL, "saetta", "qwen4-35b-a3b");
    EXPECT(s.threshold_tokens == 0 && code_compaction_at(&s, 1048576) == 1048576 - 16384);
    JValue *cfg;
    EXPECT(!json_parse(&a, S("{\"compaction\":{\"modelOverrides\":{\"saetta/qwen4-35b-a3b\":{\"thresholdTokens\":65536}}}}"), false, &cfg));
    s = code_compaction_settings(cfg, "saetta", "qwen4-35b-a3b");
    EXPECT(s.threshold_tokens == 65536 && code_compaction_at(&s, 1048576) == 65536);
    EXPECT(code_compaction_at(&s, 32768) == 32768 - 16384); // a window below the threshold: the window rule
    EXPECT(!json_parse(&a, S("{\"compaction\":{\"thresholdTokens\":100000}}"), false, &cfg));
    s = code_compaction_settings(cfg, "openai", "gpt");
    EXPECT(code_compaction_at(&s, 400000) == 100000);
    arena_reset(&a);
}
