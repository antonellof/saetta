// /goal in Saetta Code: a condition the agent keeps working toward across turns (Claude Code's
// /goal, https://code.claude.com/docs/en/goal). Setting it starts a turn with the condition as
// the directive; after each run an evaluator (one request to the same model that asks about
// the conversation so far) answers met, not met or impossible with a reason; not met starts another
// run with the reason as guidance. It stops when met or impossible (the goal is cleared), on
// /goal clear or /new, on an error, and after GOAL_IDLE_RUNS runs in a row without a tool call
// (the goal stays set until the next prompt).
#ifndef SAETTA_CODE_GOAL_H
#define SAETTA_CODE_GOAL_H

#include "base.h"
#include "code.h"
#include "json.h"

#define GOAL_MAX_CHARS 4000 // the condition's length limit, as Claude Code's
#define GOAL_IDLE_RUNS 3    // runs in a row without a tool call that stop the loop
#define GOAL_EVAL_FAILS 3   // evaluator failures in a row that stop the loop

typedef enum { GOAL_NOT_MET, GOAL_MET, GOAL_IMPOSSIBLE, GOAL_UNKNOWN } GoalVerdict;

// The goal, shared by the UI thread (/goal) and the agent thread (the loop), under a lock.
// code_goal_set replaces any goal and resets its counters; the condition is cut to GOAL_MAX_CHARS
// characters (UTF-8).
void code_goal_set(const char *condition);
// Clears the goal; true (and *was, malloc'd, may be NULL) when there was one.
bool code_goal_clear(char **was);
bool code_goal_active(void);

typedef struct {
    bool active;
    char condition[4 * GOAL_MAX_CHARS + 1]; // UTF-8
    uint32_t runs;       // runs evaluated
    uint64_t started_ns; // when it was set (now_ns)
    char reason[512];    // the last verdict's reason ("" before the first)
    uint32_t idle_runs, eval_fails;
    uint64_t gen; // which goal: each code_goal_set gives a new one
} GoalInfo;
void code_goal_info(GoalInfo *out);
// Records the verdict of one run (counters and reason) on goal gen; MET and IMPOSSIBLE clear it.
// False (nothing recorded) when that goal was cleared or replaced meanwhile.
bool code_goal_record(uint64_t gen, GoalVerdict v, const char *reason);
// Clears goal gen only (not one set since); true when it did.
bool code_goal_clear_gen(uint64_t gen);
// Records whether a run called a tool; returns the runs in a row without one.
uint32_t code_goal_note_tools(bool used);
// Records an evaluator failure; returns the failures in a row.
uint32_t code_goal_note_eval_fail(void);

// The user message that starts the goal.
const char *code_goal_directive(Arena *a, const char *condition);
// The system prompt's "mode" section of a goal's runs when they offer the subagent tool: the
// model decides whether independent work in parallel would help.
const char *code_goal_prompt(void);
// The user message of a run after a "not met" verdict.
const char *code_goal_continue(Arena *a, const char *condition, const char *reason);

// One evaluation: the run's own request (system message, conversation, tools, as the agent's
// next request would send them) with one more user message that asks for the verdict, sent to m
// with thinking off and not kept in the session. The prompt continues the conversation's, so the
// engine reads only that question (src/server.c route). *reason (arena) is the verdict's reason,
// or the failure. GOAL_UNKNOWN when the request failed or the answer did not parse.
GoalVerdict code_goal_evaluate(Arena *a, const CodeModel *m, const CodeEnv *env, const char *condition, const JValue *system,
                               const JValue *messages, const JValue *tools, char **reason);
// The evaluator's answer: a JSON object {"verdict": "met" | "not_met" | "impossible", "reason":
// "..."} anywhere in text (a code fence or words around it are allowed), else a whole first word
// MET, NOT MET (NOT_MET) or IMPOSSIBLE. GOAL_UNKNOWN when neither.
GoalVerdict code_goal_parse(Arena *a, Str text, char **reason);
#endif
