// /context (Saetta Code's own; pi has none): what fills the model's context window. The system
// prompt split into its parts (the base instructions, the context files, the skills list), the
// tools' declarations, and the conversation split by what it holds (the user's messages, the
// replies, thinking, files read, code written, commands and their output, other tools, summaries).
//
// Each part is estimated as pi's compaction estimates a message (a token per 4 characters, an
// image 1,200 tokens). When a reply reported its usage, the total is the footer's (that usage
// plus the estimate of the messages after it) and the parts are scaled to it; before that, the
// estimate counts the system prompt and the tools too, which the footer's does not.
#include "code_sessions.h"
#include "code_autocompact.h"
#include "code_ui_ext.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static const char *const part_names[CTX_N] = {
    [CTX_SYSTEM] = "System prompt", [CTX_FILES] = "Context files", [CTX_SKILLS] = "Skills",
    [CTX_TOOLS] = "Tool definitions", [CTX_USER] = "Your messages", [CTX_REPLIES] = "Replies",
    [CTX_THINKING] = "Thinking", [CTX_READ] = "Files read", [CTX_WRITTEN] = "Code written",
    [CTX_COMMANDS] = "Commands and output", [CTX_OTHER] = "Other tools", [CTX_SUMMARIES] = "Summaries",
};

static const ThemeColor part_colors[CTX_N] = {
    [CTX_SYSTEM] = T_MUTED, [CTX_FILES] = T_MD_HEADING, [CTX_SKILLS] = T_CUSTOM_LABEL,
    [CTX_TOOLS] = T_TOOL_TITLE, [CTX_USER] = T_ACCENT, [CTX_REPLIES] = T_SUCCESS,
    [CTX_THINKING] = T_THINKING_TEXT, [CTX_READ] = T_SYN_STRING, [CTX_WRITTEN] = T_SYN_KEYWORD,
    [CTX_COMMANDS] = T_BASH_MODE, [CTX_OTHER] = T_SYN_FUNCTION, [CTX_SUMMARIES] = T_WARNING,
};

const char *code_context_part_name(CodeContextPart p) { return p < CTX_N ? part_names[p] : ""; }

static Str jstrs(const JValue *v) { return json_is(v, J_STRING) ? v->s : (Str){0}; }

// estimateTokens' characters of a content: its text, 4,800 per image
static int64_t content_chars(const JValue *c) {
    if (json_is(c, J_STRING)) return (int64_t)tui_js_len(c->s);
    int64_t n = 0;
    for (size_t i = 0; json_is(c, J_ARRAY) && i < c->arr.len; i++) {
        const JValue *b = c->arr.items[i];
        Str t = jstrs(json_get(b, "type"));
        if (str_eqz(t, "text")) n += (int64_t)tui_js_len(jstrs(json_get(b, "text")));
        else if (str_eqz(t, "image")) n += 4800;
    }
    return n;
}

static int64_t json_chars(const JValue *v) {
    if (!v) return 0;
    Buf b = {0};
    json_write(&b, v);
    int64_t n = (int64_t)tui_js_len(str_n(b.ptr ? b.ptr : "", b.len));
    buf_free(&b);
    return n;
}

static size_t count_of(Str s, const char *needle) {
    size_t n = 0, k = strlen(needle);
    for (size_t i = 0; k && i + k <= s.len; i++)
        if (!memcmp(s.ptr + i, needle, k)) n++, i += k - 1;
    return n;
}

// The span of "<name>\n...\n</name>" in the system prompt (code_prompt.c's put_section), empty when
// the prompt has no such section.
static Str section(Str sys, const char *name) {
    char open[64], close[64];
    snprintf(open, sizeof open, "<%s>\n", name);
    snprintf(close, sizeof close, "\n</%s>", name);
    size_t ol = strlen(open), cl = strlen(close);
    for (size_t i = 0; i + ol <= sys.len; i++) {
        if (memcmp(sys.ptr + i, open, ol) || (i && sys.ptr[i - 1] != '\n')) continue;
        for (size_t j = i + ol; j + cl <= sys.len; j++)
            if (!memcmp(sys.ptr + j, close, cl)) return str_n(sys.ptr + i, j + cl - i);
        return (Str){0};
    }
    return (Str){0};
}

static CodeContextPart tool_part(Str name) {
    if (str_eqz(name, "read")) return CTX_READ;
    if (str_eqz(name, "write") || str_eqz(name, "edit")) return CTX_WRITTEN;
    if (str_eqz(name, "bash")) return CTX_COMMANDS;
    return CTX_OTHER;
}

void code_context_estimate(Str system_text, const JValue *tool_decls, const JValue *messages, CodeContextUse *out) {
    memset(out, 0, sizeof *out);
    int64_t chars[CTX_N] = {0};
    Str files = section(system_text, "project_context"), skills = section(system_text, "skills");
    out->files = count_of(files, "<project_instructions path=");
    out->skills = count_of(skills, "<skill>\n");
    chars[CTX_FILES] = (int64_t)tui_js_len(files);
    chars[CTX_SKILLS] = (int64_t)tui_js_len(skills);
    chars[CTX_SYSTEM] = (int64_t)tui_js_len(system_text) - chars[CTX_FILES] - chars[CTX_SKILLS];
    if (chars[CTX_SYSTEM] < 0) chars[CTX_SYSTEM] = 0;
    for (size_t i = 0; json_is(tool_decls, J_ARRAY) && i < tool_decls->arr.len; i++) {
        chars[CTX_TOOLS] += json_chars(tool_decls->arr.items[i]);
        out->tools++;
    }
    for (size_t i = 0; json_is(messages, J_ARRAY) && i < messages->arr.len; i++) {
        const JValue *m = messages->arr.items[i];
        Str role = jstrs(json_get(m, "role"));
        if (str_eqz(role, "user") || str_eqz(role, "custom")) chars[CTX_USER] += content_chars(json_get(m, "content"));
        else if (str_eqz(role, "assistant")) {
            const JValue *c = json_get(m, "content");
            for (size_t k = 0; json_is(c, J_ARRAY) && k < c->arr.len; k++) {
                const JValue *b = c->arr.items[k];
                Str t = jstrs(json_get(b, "type"));
                if (str_eqz(t, "text")) chars[CTX_REPLIES] += (int64_t)tui_js_len(jstrs(json_get(b, "text")));
                else if (str_eqz(t, "thinking")) chars[CTX_THINKING] += (int64_t)tui_js_len(jstrs(json_get(b, "thinking")));
                else if (str_eqz(t, "toolCall")) {
                    Str name = jstrs(json_get(b, "name"));
                    chars[tool_part(name)] += (int64_t)tui_js_len(name) + json_chars(json_get(b, "arguments"));
                }
            }
        } else if (str_eqz(role, "toolResult"))
            chars[tool_part(jstrs(json_get(m, "toolName")))] += content_chars(json_get(m, "content"));
        else if (str_eqz(role, "bashExecution")) {
            const JValue *ex = json_get(m, "excludeFromContext");
            if (json_is(ex, J_BOOL) && ex->b) continue;
            chars[CTX_COMMANDS] += (int64_t)(tui_js_len(jstrs(json_get(m, "command"))) + tui_js_len(jstrs(json_get(m, "output"))));
        } else if (str_eqz(role, "branchSummary") || str_eqz(role, "compactionSummary"))
            chars[CTX_SUMMARIES] += (int64_t)tui_js_len(jstrs(json_get(m, "summary")));
        // system messages: the prompt is counted from system_text
    }
    for (int p = 0; p < CTX_N; p++) {
        out->tokens[p] = (double)((chars[p] + 3) / 4);
        out->total += out->tokens[p];
    }
}

// getAssistantUsage: a reply that reported its usage (not aborted, not an error)
static bool has_usage(const JValue *msgs) {
    for (size_t i = 0; json_is(msgs, J_ARRAY) && i < msgs->arr.len; i++) {
        const JValue *m = msgs->arr.items[i];
        if (!str_eqz(jstrs(json_get(m, "role")), "assistant")) continue;
        Str stop = jstrs(json_get(m, "stopReason"));
        if (str_eqz(stop, "aborted") || str_eqz(stop, "error")) continue;
        const JValue *u = json_get(m, "usage");
        double t = 0;
        const char *keys[] = {"totalTokens", "input", "output", "cacheRead", "cacheWrite"};
        for (size_t k = 0; k < 5; k++) {
            const JValue *v = json_get(u, keys[k]);
            if (json_is(v, J_INTEGER)) t += (double)v->i;
            else if (json_is(v, J_FLOAT)) t += v->f;
            else if (json_is(v, J_NUMBER_STRING)) t += strtod(v->s.ptr, NULL); // session files keep the literal
        }
        if (t > 0) return true;
    }
    return false;
}

// formatTokens (footer.ts)
static void fmt_tokens(Buf *b, double n) {
    if (n < 1000) buf_printf(b, "%.0f", n);
    else if (n < 10000) buf_printf(b, "%.1fk", n / 1000);
    else if (n < 1000000) buf_printf(b, "%.0fk", round(n / 1000));
    else if (n < 10000000) buf_printf(b, "%.1fM", n / 1000000);
    else buf_printf(b, "%.0fM", round(n / 1000000));
}

static void pad_to(Buf *b, size_t start, size_t width) {
    size_t w = (size_t)tui_width(str_n(b->ptr + start, b->len - start));
    while (w++ < width) buf_addc(b, ' ');
}

#define BAR 50
#define LABEL 22

void code_context_command(void) {
    const CodeUiOps *ops = uix_ops();
    CodeSession *s = ops->session ? ops->session(uix_host()) : NULL;
    if (!s) return;
    Arena a = {0};
    const JValue *entries = code_session_entries(s);
    const char *leaf = code_session_leaf(s);
    const JValue *msgs = code_sessions_projection(&a, entries, leaf);
    const char *sys = ops->system_prompt ? ops->system_prompt(uix_host()) : NULL;
    const JValue *tools = ops->tool_decls ? ops->tool_decls(uix_host()) : NULL;
    CodeContextUse u;
    code_context_estimate(str(sys ? sys : ""), tools, msgs, &u);

    // the footer's total when a reply reported its usage, the parts scaled to it
    bool measured = has_usage(msgs) && !code_sessions_context_unknown(&a, entries, leaf);
    double total = u.total;
    if (measured) {
        double t = code_sessions_projected_tokens(&a, entries, leaf);
        if (t > 0 && u.total > 0) {
            for (int p = 0; p < CTX_N; p++) u.tokens[p] *= t / u.total;
            total = t;
        }
    }
    const CodeUiModel *model = uix_model();
    double window = (double)model->context_window;

    Buf b = {0}, t = {0};
    th_bold(&b, S("Context"));
    buf_printf(&b, "  %s\n", model->label ? model->label : model->id ? model->id : "");
    fmt_tokens(&t, total);
    buf_addstr(&b, buf_str(&t));
    if (window > 0) {
        t.len = 0;
        fmt_tokens(&t, window);
        buf_printf(&b, " of %.*s tokens (%.1f%%)", (int)t.len, t.ptr, total / window * 100);
    } else buf_adds(&b, " tokens");
    buf_adds(&b, measured ? "\n\n" : ", estimated\n\n");

    // the bar: the used cells (at least one when anything is used) of the window, or of the total
    // when the window is unknown, shared out by the parts' running sum so they add up
    double scale = window > total ? window : total;
    if (scale > 0) {
        int used = total > 0 ? (int)lround(total / scale * BAR) : 0;
        if (total > 0 && used < 1) used = 1;
        if (used > BAR) used = BAR;
        double cum = 0;
        int at = 0;
        for (int p = 0; p < CTX_N; p++) {
            cum += u.tokens[p];
            int end = total > 0 ? (int)lround(cum / total * used) : 0;
            if (end > BAR) end = BAR;
            if (end <= at) continue;
            t.len = 0;
            for (int k = at; k < end; k++) buf_adds(&t, "\xe2\x96\x88"); // full block
            th_fg(&b, part_colors[p], buf_str(&t));
            at = end;
        }
        t.len = 0;
        for (int k = at; k < BAR; k++) buf_adds(&t, "\xe2\x96\x91"); // light shade
        th_fg(&b, T_DIM, buf_str(&t));
        buf_adds(&b, "\n\n");
    }

    for (int p = 0; p < CTX_N; p++) {
        if (u.tokens[p] < 0.5) continue;
        th_fgz(&b, part_colors[p], "\xe2\x96\x88 ");
        size_t start = b.len;
        buf_adds(&b, part_names[p]);
        pad_to(&b, start, LABEL);
        t.len = 0;
        fmt_tokens(&t, u.tokens[p]);
        buf_printf(&b, "%7.*s", (int)t.len, t.ptr);
        if (window > 0) buf_printf(&b, "  %5.1f%%", u.tokens[p] / window * 100);
        Buf d = {0};
        if (p == CTX_FILES) buf_printf(&d, "%zu file%s", u.files, u.files == 1 ? "" : "s");
        else if (p == CTX_SKILLS) buf_printf(&d, "%zu skill%s", u.skills, u.skills == 1 ? "" : "s");
        else if (p == CTX_TOOLS) buf_printf(&d, "%zu tool%s", u.tools, u.tools == 1 ? "" : "s");
        if (d.len) {
            buf_adds(&b, "  ");
            th_fg(&b, T_DIM, buf_str(&d));
        }
        buf_free(&d);
        buf_addc(&b, '\n');
    }
    if (window > 0) {
        double free_tokens = window > total ? window - total : 0;
        th_fgz(&b, T_DIM, "\xe2\x96\x91 ");
        size_t start = b.len;
        buf_adds(&b, "Free");
        pad_to(&b, start, LABEL);
        t.len = 0;
        fmt_tokens(&t, free_tokens);
        buf_printf(&b, "%7.*s  %5.1f%%\n", (int)t.len, t.ptr, free_tokens / window * 100);
        CodeCompactionSettings cs = code_compaction_settings(uix_cfg()->settings, model->provider, model->id);
        double at = code_compaction_at(&cs, window);
        if (uix_auto_compact() && cs.enabled && at > 0) {
            Buf d = {0};
            buf_adds(&d, "\nAuto-compacts at ");
            fmt_tokens(&d, at);
            if (at < window - (double)cs.reserve_tokens) buf_adds(&d, " (this model's threshold, below its window)");
            else {
                buf_adds(&d, " (");
                fmt_tokens(&d, (double)cs.reserve_tokens);
                buf_adds(&d, " kept free for the reply and the summary)");
            }
            th_fg(&b, T_DIM, buf_str(&d));
            buf_addc(&b, '\n');
            buf_free(&d);
        }
    }
    buf_addc(&b, '\n');
    th_fgz(&b, T_DIM, measured ? "Total from the last reply's usage; the split is estimated (about 4 characters a token)."
                               : "Estimated (about 4 characters a token): no reply has reported its usage since the last change.");
    comp_add(uix_chat(), comp_spacer(1));
    comp_add(uix_chat(), comp_text(buf_str(&b), 1, 0));
    buf_free(&b);
    buf_free(&t);
    arena_reset(&a);
    uix_request_render();
}
