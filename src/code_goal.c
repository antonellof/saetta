// /goal (see code_goal.h).
#include "code_goal.h"

#include <ctype.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "code_oai.h"

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static GoalInfo g_goal;
static uint64_t g_gen;

void code_goal_set(const char *condition) {
    pthread_mutex_lock(&g_lock);
    memset(&g_goal, 0, sizeof g_goal);
    g_goal.active = true;
    g_goal.gen = ++g_gen;
    // at most GOAL_MAX_CHARS characters, cut at a character's start (UTF-8)
    const char *c = condition ? condition : "";
    size_t n = 0, chars = 0;
    while (c[n] && n + 1 < sizeof g_goal.condition) {
        if (((unsigned char)c[n] & 0xC0) != 0x80 && chars++ == GOAL_MAX_CHARS) break;
        n++;
    }
    while (n && c[n] && ((unsigned char)c[n] & 0xC0) == 0x80) n--; // never through a character
    memcpy(g_goal.condition, c, n);
    g_goal.condition[n] = 0;
    g_goal.started_ns = now_ns();
    pthread_mutex_unlock(&g_lock);
}

bool code_goal_clear(char **was) {
    pthread_mutex_lock(&g_lock);
    bool had = g_goal.active;
    if (was) *was = had ? strdup(g_goal.condition) : NULL;
    memset(&g_goal, 0, sizeof g_goal);
    pthread_mutex_unlock(&g_lock);
    return had;
}

bool code_goal_active(void) {
    pthread_mutex_lock(&g_lock);
    bool a = g_goal.active;
    pthread_mutex_unlock(&g_lock);
    return a;
}

void code_goal_info(GoalInfo *out) {
    pthread_mutex_lock(&g_lock);
    *out = g_goal;
    pthread_mutex_unlock(&g_lock);
}

bool code_goal_clear_gen(uint64_t gen) {
    pthread_mutex_lock(&g_lock);
    bool hit = g_goal.active && g_goal.gen == gen;
    if (hit) memset(&g_goal, 0, sizeof g_goal);
    pthread_mutex_unlock(&g_lock);
    return hit;
}

bool code_goal_record(uint64_t gen, GoalVerdict v, const char *reason) {
    pthread_mutex_lock(&g_lock);
    bool hit = g_goal.active && g_goal.gen == gen;
    if (hit) {
        g_goal.runs++;
        g_goal.eval_fails = 0;
        snprintf(g_goal.reason, sizeof g_goal.reason, "%s", reason ? reason : "");
        if (v == GOAL_MET || v == GOAL_IMPOSSIBLE) g_goal.active = false;
    }
    pthread_mutex_unlock(&g_lock);
    return hit;
}

uint32_t code_goal_note_tools(bool used) {
    pthread_mutex_lock(&g_lock);
    g_goal.idle_runs = used ? 0 : g_goal.idle_runs + 1;
    uint32_t n = g_goal.idle_runs;
    pthread_mutex_unlock(&g_lock);
    return n;
}

uint32_t code_goal_note_eval_fail(void) {
    pthread_mutex_lock(&g_lock);
    uint32_t n = ++g_goal.eval_fails;
    pthread_mutex_unlock(&g_lock);
    return n;
}

const char *code_goal_directive(Arena *a, const char *condition) {
    return arena_printf(a,
                        "Goal: %s\n\n"
                        "Work toward this goal until it is met. After each of your turns a reviewer reads this conversation "
                        "and decides whether the goal is met, so show the evidence in the conversation (run the check the goal "
                        "names and let its output appear). If the goal cannot be reached, say so plainly with the reason.",
                        condition);
}

const char *code_goal_prompt(void) {
    return "A goal is set: you keep working over several turns until a reviewer finds it met. Decide whether the work "
           "splits into independent parts (research in separate areas, edits to separate files). If it does, hand those "
           "parts to the subagent tool, several calls in one message, and keep the rest yourself; if it does not, do "
           "the work directly.";
}

const char *code_goal_continue(Arena *a, const char *condition, const char *reason) {
    return arena_printf(a, "The goal is not met yet: %s\n\nGoal: %s\n\nContinue working toward it.", reason && *reason ? reason : "no reason given",
                        condition);
}

// ---- the verdict ---------------------------------------------------------------------------

static GoalVerdict verdict_of(Str v) {
    char w[32];
    size_t n = 0;
    for (size_t i = 0; i < v.len && n + 1 < sizeof w; i++) {
        char c = (char)tolower((unsigned char)v.ptr[i]);
        if (c == ' ' || c == '-') c = '_';
        if (isalpha((unsigned char)c) || c == '_') w[n++] = c;
    }
    w[n] = 0;
    if (!strcmp(w, "met") || !strcmp(w, "achieved") || !strcmp(w, "done")) return GOAL_MET;
    if (!strcmp(w, "not_met") || !strcmp(w, "notmet") || !strcmp(w, "not_yet_met")) return GOAL_NOT_MET;
    if (!strcmp(w, "impossible") || !strcmp(w, "failed")) return GOAL_IMPOSSIBLE;
    return GOAL_UNKNOWN;
}

GoalVerdict code_goal_parse(Arena *a, Str text, char **reason) {
    *reason = NULL;
    // a JSON object: from each '{' to the last '}' after it
    for (size_t i = 0; i < text.len; i++) {
        if (text.ptr[i] != '{') continue;
        for (size_t j = text.len; j > i; j--) {
            if (text.ptr[j - 1] != '}') continue;
            JValue *v;
            if (json_parse(a, str_n(text.ptr + i, j - i), true, &v) || !json_is(v, J_OBJECT)) continue;
            const JValue *vd = json_get(v, "verdict");
            if (!json_is(vd, J_STRING)) continue;
            GoalVerdict g = verdict_of(vd->s);
            if (g == GOAL_UNKNOWN) continue;
            const char *r = json_str(json_get(v, "reason"));
            *reason = arena_strdup(a, r ? r : "");
            return g;
        }
    }
    // else a first word, whole: MET, NOT MET (NOT_MET, NOT-MET) or IMPOSSIBLE
    Str t = str_trim(text);
    static const struct {
        const char *w;
        GoalVerdict v;
    } words[] = {{"not met", GOAL_NOT_MET}, {"not_met", GOAL_NOT_MET}, {"not-met", GOAL_NOT_MET}, {"impossible", GOAL_IMPOSSIBLE}, {"met", GOAL_MET}};
    for (size_t i = 0; i < COUNT(words); i++) {
        size_t n = strlen(words[i].w);
        if (t.len < n || strncasecmp(t.ptr, words[i].w, n) || (t.len > n && (isalnum((unsigned char)t.ptr[n]) || t.ptr[n] == '_'))) continue;
        Str rest = str_trim(str_n(t.ptr + n, t.len - n));
        while (rest.len && (rest.ptr[0] == ':' || rest.ptr[0] == '.' || rest.ptr[0] == '-')) rest = str_trim(str_n(rest.ptr + 1, rest.len - 1));
        *reason = arena_strndup(a, rest.ptr ? rest.ptr : "", rest.len);
        return words[i].v;
    }
    return GOAL_UNKNOWN;
}

static const char EVAL_QUESTION[] =
    "Stop working for a moment: you are now a reviewer of the work above. Judge whether the goal below is met, only "
    "from what the agent's messages and the tool results above already show. Do not do the work yourself, do not "
    "count, compute or check anything that the conversation has not shown, and do not call any tool. Answer with one "
    "JSON object on one line and nothing else: {\"verdict\": \"met\" | \"not_met\" | \"impossible\", \"reason\": "
    "\"one short sentence\"}. met: the agent has shown the goal's condition satisfied (the output or check the goal "
    "names appears above and passes, or the agent stated the answer or the finished work the goal asks for). "
    "impossible: the agent has shown, with a concrete reason, that the goal cannot be reached here. Otherwise "
    "not_met, and the reason says what is still missing, as guidance for the agent's next step. A condition can "
    "include its own limit (such as \"or stop after 10 runs\"): judge it from the conversation.";

GoalVerdict code_goal_evaluate(Arena *a, const CodeModel *m, const CodeEnv *env, const char *condition, const JValue *system,
                               const JValue *messages, const JValue *tools, char **reason) {
    *reason = NULL;
    CodeModel em = *m;
    em.thinking = "off"; // a short verdict: no reasoning (the generation prompt only; the history is the same)
    em.fork_point = false;
    JValue *blk = json_new(a, J_OBJECT);
    json_put(a, blk, S("type"), json_string(a, S("text")));
    json_put(a, blk, S("text"), json_string(a, code_utf8_clean(a, str(arena_printf(a, "%s\n\n<goal>\n%s\n</goal>", EVAL_QUESTION, condition)))));
    JValue *content = json_new(a, J_ARRAY);
    json_push(a, content, blk);
    JValue *user = json_new(a, J_OBJECT);
    json_put(a, user, S("role"), json_string(a, S("user")));
    json_put(a, user, S("content"), content);
    json_put(a, user, S("timestamp"), json_int(a, (int64_t)env->now_ms));
    JValue *msgs = json_new(a, J_ARRAY);
    for (size_t i = 0; json_is(messages, J_ARRAY) && i < messages->arr.len; i++) json_push(a, msgs, messages->arr.items[i]);
    json_push(a, msgs, user);
    Buf body = {0};
    Err e = code_oai_body(a, &em, system, msgs, tools, &body);
    JValue *resp = NULL;
    if (!e) e = code_oai_complete(a, &em, env, buf_str(&body), NULL, &resp);
    buf_free(&body);
    if (e) {
        *reason = arena_printf(a, "the check failed: %s", e);
        return GOAL_UNKNOWN;
    }
    Str stop = json_strs(json_get(resp, "stopReason"));
    if (str_eqz(stop, "error") || str_eqz(stop, "aborted")) {
        const char *em2 = json_str(json_get(resp, "errorMessage"));
        *reason = arena_printf(a, "the check failed: %s", str_eqz(stop, "aborted") ? "aborted" : em2 ? em2 : "error");
        return GOAL_UNKNOWN;
    }
    Buf t = {0};
    const JValue *rc = json_get(resp, "content");
    for (size_t i = 0; json_is(rc, J_ARRAY) && i < rc->arr.len; i++) {
        Str tx = json_strs(json_get(rc->arr.items[i], "text"));
        if (str_eqz(json_strs(json_get(rc->arr.items[i], "type")), "text")) buf_add(&t, tx.ptr, tx.len);
    }
    GoalVerdict v = code_goal_parse(a, buf_str(&t), reason);
    if (v == GOAL_UNKNOWN) *reason = arena_printf(a, "the check gave no verdict: %.*s", (int)MIN(t.len, (size_t)200), t.ptr ? t.ptr : "");
    buf_free(&t);
    return v;
}
