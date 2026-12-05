// Tests for src/code_goal.c (/goal's verdicts and state) and src/code_plan.c (plan mode's tools).
#include "../code_goal.h"
#include "../code_plan.h"
#include "../test.h"

#include <stdlib.h>
#include <string.h>

TEST(code_goal_parse_verdicts) {
    Arena a = {0};
    char *why = NULL;
    EXPECT(code_goal_parse(&a, S("{\"verdict\": \"met\", \"reason\": \"make test exits 0\"}"), &why) == GOAL_MET);
    EXPECT(why && !strcmp(why, "make test exits 0"));
    // in a fence, with words around it
    EXPECT(code_goal_parse(&a, S("Here:\n```json\n{\"verdict\":\"not_met\",\"reason\":\"2 tests fail\"}\n```\n"), &why) == GOAL_NOT_MET);
    EXPECT(!strcmp(why, "2 tests fail"));
    EXPECT(code_goal_parse(&a, S("{\"verdict\":\"Not Met\",\"reason\":\"x\"}"), &why) == GOAL_NOT_MET);
    EXPECT(code_goal_parse(&a, S("{\"verdict\":\"impossible\",\"reason\":\"no network\"}"), &why) == GOAL_IMPOSSIBLE);
    // a first word
    EXPECT(code_goal_parse(&a, S("NOT MET: the build fails"), &why) == GOAL_NOT_MET);
    EXPECT(!strcmp(why, "the build fails"));
    EXPECT(code_goal_parse(&a, S("met. all green"), &why) == GOAL_MET);
    EXPECT(!strcmp(why, "all green"));
    EXPECT(code_goal_parse(&a, S("IMPOSSIBLE: no network"), &why) == GOAL_IMPOSSIBLE);
    // whole words only: no verdict from a word that starts like one
    EXPECT(code_goal_parse(&a, S("Metrics look fine"), &why) == GOAL_UNKNOWN);
    EXPECT(code_goal_parse(&a, S("Failed: 2 tests still fail"), &why) == GOAL_UNKNOWN);
    EXPECT(code_goal_parse(&a, S("nothing met"), &why) == GOAL_UNKNOWN);
    // neither
    EXPECT(code_goal_parse(&a, S("I think so"), &why) == GOAL_UNKNOWN);
    EXPECT(code_goal_parse(&a, S("{\"verdict\":\"maybe\"}"), &why) == GOAL_UNKNOWN);
    EXPECT(code_goal_parse(&a, S(""), &why) == GOAL_UNKNOWN);
    arena_reset(&a);
}

TEST(code_goal_state) {
    char *was = NULL;
    code_goal_clear(NULL);
    EXPECT(!code_goal_active());
    code_goal_set("tests pass");
    EXPECT(code_goal_active());
    EXPECT(code_goal_note_tools(false) == 1);
    EXPECT(code_goal_note_tools(false) == 2);
    EXPECT(code_goal_note_tools(true) == 0);
    GoalInfo g;
    code_goal_info(&g);
    uint64_t gen = g.gen;
    EXPECT(code_goal_record(gen, GOAL_NOT_MET, "one fails"));
    code_goal_info(&g);
    EXPECT(g.active && g.runs == 1 && !strcmp(g.reason, "one fails") && !strcmp(g.condition, "tests pass"));
    // a verdict for a goal replaced meanwhile is dropped, and does not clear the new one
    code_goal_set("other");
    EXPECT(!code_goal_record(gen, GOAL_MET, "stale"));
    EXPECT(!code_goal_clear_gen(gen));
    EXPECT(code_goal_active());
    code_goal_info(&g);
    EXPECT(g.runs == 0 && !g.reason[0]);
    EXPECT(code_goal_record(g.gen, GOAL_MET, "all pass"));
    EXPECT(!code_goal_active());
    // the condition is cut at 4000 characters, never through one (U+00E9 is two bytes)
    char *big = malloc(2 * GOAL_MAX_CHARS + 16);
    size_t n = 0;
    for (int i = 0; i < GOAL_MAX_CHARS + 5; i++) big[n++] = (char)0xC3, big[n++] = (char)0xA9;
    big[n] = 0;
    code_goal_set(big);
    code_goal_info(&g);
    EXPECT(strlen(g.condition) == 2 * GOAL_MAX_CHARS);
    free(big);
    code_goal_set("again");
    EXPECT(code_goal_clear(&was) && was && !strcmp(was, "again"));
    free(was);
    EXPECT(!code_goal_clear(&was) && !was);
}

TEST(code_plan_tool_set) {
    Arena a = {0};
    const char *in[] = {"read", "bash", "edit", "write", "subagent", "mcp_x"};
    const char **out;
    size_t n = code_plan_tools(&a, in, 6, &out);
    EXPECT(n == 6);
    const char *want[] = {"read", "grep", "find", "ls", "subagent", PLAN_TOOL};
    for (size_t i = 0; i < n && i < 6; i++) EXPECT(!strcmp(out[i], want[i]));
    n = code_plan_tools(&a, in, 4, &out); // no subagent
    EXPECT(n == 5 && !strcmp(out[4], PLAN_TOOL));
    JValue *s = code_plan_schema(&a);
    EXPECT(s && str_eqz(json_strs(json_get(json_get(s, "function"), "name")), PLAN_TOOL));
    arena_reset(&a);
}
