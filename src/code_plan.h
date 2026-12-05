// Plan mode in Saetta Code (Claude Code's plan mode, https://code.claude.com/docs/en/permission-modes):
// while it is on, a prompt's run offers only the read-only tools (read, grep, find, ls; subagent
// when enabled, whose children inherit that set) and submit_plan, and the system prompt gains a
// "mode" section that asks for a plan. Nothing can change a file: bash is left out, as Saetta
// Code has no approval prompt for commands. submit_plan saves the plan under ~/.saetta/plans/
// and ends the run; the user then approves it (plan mode ends and the agent implements it) or
// keeps planning.
#ifndef SAETTA_CODE_PLAN_H
#define SAETTA_CODE_PLAN_H

#include "base.h"
#include "json.h"

#define PLAN_TOOL "submit_plan"

// The mode, set by the UI thread (/plan) and read at each prompt's start by the agent thread.
void code_plan_set(bool on);
bool code_plan_on(void);

// The tools a run in plan mode offers, from the run's own: the read-only built-in tools (always
// read, grep, find, ls), subagent if listed, and submit_plan. Arena-allocated.
size_t code_plan_tools(Arena *a, const char *const *tools, size_t ntools, const char ***out);
// submit_plan's function schema.
JValue *code_plan_schema(Arena *a);
// The system prompt's "mode" section while plan mode is on.
const char *code_plan_prompt(void);
// Saves a plan as markdown under home/.saetta/plans/<slug of its first line>-<hash>.md; the path
// (arena), or NULL with *err set.
const char *code_plan_save(Arena *a, const char *home, Str plan, const char **err);
// The user message that starts the work once the plan is approved.
const char *code_plan_approved(Arena *a, const char *path);
// path with home shown as ~ (arena).
const char *code_plan_tilde(Arena *a, const char *home, const char *path);

#endif
