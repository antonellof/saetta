// Plan mode (see code_plan.h).
#include "code_plan.h"

#include <ctype.h>
#include <errno.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "code_subagent.h"

static atomic_bool g_on;

void code_plan_set(bool on) { atomic_store(&g_on, on); }
bool code_plan_on(void) { return atomic_load(&g_on); }

static const char *const READ_ONLY[] = {"read", "grep", "find", "ls"};

size_t code_plan_tools(Arena *a, const char *const *tools, size_t ntools, const char ***out) {
    const char **t = arena_alloc(a, (COUNT(READ_ONLY) + 2) * sizeof *t);
    size_t n = 0;
    for (size_t i = 0; i < COUNT(READ_ONLY); i++) t[n++] = READ_ONLY[i];
    for (size_t i = 0; i < ntools; i++)
        if (!strcmp(tools[i], SUBAGENT_TOOL)) t[n++] = SUBAGENT_TOOL;
    t[n++] = PLAN_TOOL;
    *out = t;
    return n;
}

static const char SCHEMA[] =
    "{\"type\":\"function\",\"function\":{\"name\":\"submit_plan\",\"description\":\"Present your finished plan to the "
    "user for approval. Call it once, when the plan is complete, then stop: the user approves it (you then implement "
    "it) or asks for changes.\",\"parameters\":{\"type\":\"object\",\"required\":[\"plan\"],\"properties\":{\"plan\":{"
    "\"type\":\"string\",\"description\":\"The plan in markdown: the goal, the files to change and how, the order of "
    "the steps, and how the result will be checked\"}}}}}";

JValue *code_plan_schema(Arena *a) {
    JValue *v = NULL;
    json_parse(a, S(SCHEMA), true, &v);
    return v;
}

const char *code_plan_prompt(void) {
    return "Plan mode is on. Do not change anything: you have read-only tools only. Study the code that the request "
           "touches (read the files, search with grep and find), then write a concrete plan: what to change in which "
           "files and how, in what order, the risks, and how the result will be checked. Ask the user when a decision "
           "is theirs to make. When the plan is complete, call submit_plan with it and stop.";
}

const char *code_plan_save(Arena *a, const char *home, Str plan, const char **err) {
    const char *dir = arena_printf(a, "%s/.saetta", home);
    mkdir(dir, 0755);
    dir = arena_printf(a, "%s/plans", dir);
    if (mkdir(dir, 0755) && errno != EEXIST) {
        *err = arena_printf(a, "cannot create %s: %s", dir, strerror(errno));
        return NULL;
    }
    // the name: the plan's first line as a slug and a hash of the text (the same plan, the same file)
    Buf slug = {0};
    size_t i = 0;
    while (i < plan.len && (plan.ptr[i] == '#' || plan.ptr[i] == ' ' || plan.ptr[i] == '\n')) i++;
    for (; i < plan.len && plan.ptr[i] != '\n' && slug.len < 40; i++) {
        char c = (char)tolower((unsigned char)plan.ptr[i]);
        if (isalnum((unsigned char)c)) buf_addc(&slug, c);
        else if (slug.len && slug.ptr[slug.len - 1] != '-') buf_addc(&slug, '-');
    }
    while (slug.len && slug.ptr[slug.len - 1] == '-') slug.len--;
    uint32_t h = 2166136261u; // FNV-1a
    for (size_t k = 0; k < plan.len; k++) h = (h ^ (uint8_t)plan.ptr[k]) * 16777619u;
    const char *path = arena_printf(a, "%s/%.*s%s%08x.md", dir, (int)slug.len, slug.ptr ? slug.ptr : "", slug.len ? "-" : "plan-", h);
    buf_free(&slug);
    FILE *f = fopen(path, "w");
    if (!f) {
        *err = arena_printf(a, "cannot write %s: %s", path, strerror(errno));
        return NULL;
    }
    fwrite(plan.ptr, 1, plan.len, f);
    if (!plan.len || plan.ptr[plan.len - 1] != '\n') fputc('\n', f);
    if (fclose(f)) {
        *err = arena_printf(a, "cannot write %s", path);
        return NULL;
    }
    return path;
}

const char *code_plan_approved(Arena *a, const char *path) {
    return arena_printf(a,
                        "The user approved your plan (saved at %s). Plan mode is off and every tool is available again: "
                        "implement the plan now, step by step, and check the result as the plan says.",
                        path);
}

const char *code_plan_tilde(Arena *a, const char *home, const char *path) {
    size_t n = home ? strlen(home) : 0;
    if (n && !strncmp(path, home, n) && path[n] == '/') return arena_printf(a, "~%s", path + n);
    return arena_strdup(a, path);
}
