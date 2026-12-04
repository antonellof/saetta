// Chat prompt rendering for the Qwen3.8-Flash-Next, Ornith-1.5, Inkling 2 and DeepSeek-V4.1 templates (see
// chat.h).
#include "chat.h"

#include <inttypes.h>
#include <math.h>
#include <stdlib.h>

#include "unicode.h"

static const char tools_head[] = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
static const char tools_tail[] = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";
static const char effort_xhigh[] = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
static const char effort_low[] = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";

// Member of an object, or NULL when absent, null, or v is not an object.
static const JValue *get(const JValue *v, const char *key) {
    if (!v || v->kind != J_OBJECT) return NULL;
    const JValue *r = json_get(v, key);
    return r && r->kind != J_NULL ? r : NULL;
}

static bool contains(const JValue *obj, const char *key) { return json_get(obj, key) != NULL; }

static const JValue *kwarg(const JValue *req, const char *key) {
    const JValue *k = get(req, "chat_template_kwargs");
    if (k) {
        const JValue *v = get(k, key);
        if (v) return v;
    }
    return get(req, key);
}

static bool is_bool(const JValue *v, bool b) { return v && v->kind == J_BOOL && v->b == b; }

// Python str.strip() whitespace.
static bool is_py_space(uint32_t cp) { return unicode_space(cp) || (cp >= 0x1c && cp <= 0x1f); }

static int seq_len(uint8_t b) {
    if (b <= 0x7F) return 1;
    if (b >= 0xC0 && b <= 0xDF) return 2;
    if (b >= 0xE0 && b <= 0xEF) return 3;
    if (b >= 0xF0 && b <= 0xF7) return 4;
    return 0;
}

// std.unicode.utf8Decode of the n bytes at s (the length picks the form, as in Zig).
static bool decode(const uint8_t *s, size_t n, uint32_t *cp) {
    if (n == 1) {
        *cp = s[0];
        return true;
    }
    if (n < 2 || n > 4) return false;
    static const uint8_t lead_mask[5] = {0, 0, 0x1F, 0x0F, 0x07};
    static const uint32_t min_cp[5] = {0, 0, 0x80, 0x800, 0x10000};
    uint32_t v = s[0] & lead_mask[n];
    for (size_t k = 1; k < n; k++) {
        if ((s[k] & 0xC0) != 0x80) return false;
        v = v << 6 | (s[k] & 0x3F);
    }
    if (v < min_cp[n]) return false;
    if (n == 3 && v >= 0xD800 && v <= 0xDFFF) return false;
    if (n == 4 && v > 0x10FFFF) return false;
    *cp = v;
    return true;
}

static Str trim(Str s) {
    const uint8_t *p = (const uint8_t *)s.ptr;
    size_t a = 0, b = s.len;
    uint32_t cp;
    while (a < b) {
        int n = seq_len(p[a]);
        if (n == 0) n = 1;
        if (!decode(p + a, MIN(a + (size_t)n, b) - a, &cp)) break;
        if (!is_py_space(cp)) break;
        a += (size_t)n;
    }
    while (b > a) {
        size_t st = b - 1;
        while (st > a && (p[st] & 0xC0) == 0x80) st -= 1;
        if (!decode(p + st, b - st, &cp)) break;
        if (!is_py_space(cp)) break;
        b = st;
    }
    return str_sub(s, a, b);
}

// render_content(content): string, list of text parts, or none. Images and video are out of scope.
static Err content(Arena *a, const JValue *c, Str *out) {
    if (!c) {
        *out = S("");
        return OK;
    }
    if (c->kind == J_STRING) {
        *out = c->s;
        return OK;
    }
    if (c->kind != J_ARRAY) return "BadContent";
    Buf o = {0};
    Err err = OK;
    for (size_t i = 0; i < c->arr.len; i++) {
        const JValue *item = c->arr.items[i];
        if (item->kind != J_OBJECT) { err = "BadContent"; break; }
        const JValue *t = get(item, "type");
        Str ty = t && t->kind == J_STRING ? t->s : S("");
        if (contains(item, "image") || contains(item, "image_url") || str_eqz(ty, "image") ||
            contains(item, "video") || str_eqz(ty, "video")) { err = "VisionUnsupported"; break; }
        const JValue *tx = json_get(item, "text");
        if (!tx || tx->kind != J_STRING) { err = "BadContent"; break; }
        buf_addstr(&o, tx->s);
    }
    if (!err) *out = str_n(arena_dup(a, o.ptr ? o.ptr : "", o.len), o.len);
    buf_free(&o);
    return err;
}

static Str role(const JValue *m) {
    const JValue *r = get(m, "role");
    return r && r->kind == J_STRING ? r->s : S("");
}

static Err trimmed_content(Arena *a, const JValue *m, Str *out) {
    TRY(content(a, get(m, "content"), out));
    *out = trim(*out);
    return OK;
}

// pystr: Ornith-1.5-122B's template (HF 7681ef6:118): non-string scalar tool-call arguments
// written by Python str(), not JSON.
// q35: Ornith-1.5's template (the Qwen3.5 one: HF ornith-ai/Ornith-1.5-35B-A3B 10fbf86
// chat_template.jinja, also its MLX conversion's): no reasoning-effort instructions, the system
// turn written even when empty, every assistant turn with its <think> block (reasoning_content,
// else what precedes </think> in the content), preserve_thinking not read.
// Python's repr of a float and of a JSON number after json.loads (the Inkling helpers below;
// json.dumps spelling: Infinity, NaN).
static void py_float(Buf *o, double x);
static void py_number(Buf *o, const JValue *v);

// Python str() of a JSON scalar (the 122B template's `args_value | string`): True, False, None,
// numbers as py_number but inf, -inf and nan as str() spells them.
static void py_str(Buf *o, const JValue *v) {
    if (v->kind == J_BOOL) {
        buf_adds(o, v->b ? "True" : "False");
        return;
    }
    if (v->kind == J_NULL) {
        buf_adds(o, "None");
        return;
    }
    double x = 0;
    if (v->kind == J_FLOAT) x = v->f;
    else if (v->kind == J_NUMBER_STRING) {
        // an integer literal past f64's range is still an int in Python: its digits, not inf
        bool is_float = false;
        for (size_t i = 0; i < v->s.len; i++)
            if (v->s.ptr[i] == '.' || v->s.ptr[i] == 'e' || v->s.ptr[i] == 'E') is_float = true;
        if (!is_float) {
            py_number(o, v);
            return;
        }
        char nb[400];
        const size_t nl = MIN(v->s.len, sizeof nb - 1);
        memcpy(nb, v->s.ptr, nl);
        nb[nl] = 0;
        x = strtod(nb, NULL);
    }
    if (isnan(x)) buf_adds(o, "nan");
    else if (isinf(x)) buf_adds(o, x < 0 ? "-inf" : "inf");
    else py_number(o, v);
}

static Err render_q(Arena *a, const JValue *req, Buf *o, bool q35, bool pystr) {
    const JValue *msgs = get(req, "messages");
    if (!msgs || msgs->kind != J_ARRAY || msgs->arr.len == 0) return "NoMessages";
    JValue *const *M = msgs->arr.items;
    size_t nm = msgs->arr.len;

    const JValue *thinking = kwarg(req, "enable_thinking");
    bool thinking_on = thinking == NULL || is_bool(thinking, true);
    const char *reasoning = "";
    if (thinking_on && !q35) {
        const JValue *e = kwarg(req, "reasoning_effort");
        Str eff = S("xhigh");
        if (e) {
            if (e->kind != J_STRING) return "BadReasoningEffort";
            eff = e->s;
        }
        if (str_eqz(eff, "xhigh")) reasoning = effort_xhigh;
        else if (str_eqz(eff, "low")) reasoning = effort_low;
        else if (!str_eqz(eff, "medium")) return "BadReasoningEffort";
    }

    const JValue *tools = get(req, "tools");
    bool first_system = str_eqz(role(M[0]), "system");
    if (tools && tools->kind == J_ARRAY && tools->arr.len > 0) {
        buf_adds(o, "<|im_start|>system\n");
        if (reasoning[0]) buf_printf(o, "%s\n\n", reasoning);
        buf_adds(o, tools_head);
        for (size_t i = 0; i < tools->arr.len; i++) {
            buf_addc(o, '\n');
            chat_to_json(o, tools->arr.items[i]);
        }
        buf_adds(o, "\n</tools>");
        buf_adds(o, tools_tail);
        if (first_system) {
            Str sc;
            TRY(trimmed_content(a, M[0], &sc));
            if (sc.len > 0) {
                buf_adds(o, "\n\n");
                buf_addstr(o, sc);
            }
        }
        buf_adds(o, "<|im_end|>\n");
    } else {
        Str sc = S("");
        if (first_system) TRY(trimmed_content(a, M[0], &sc));
        if (q35 && first_system) {
            buf_adds(o, "<|im_start|>system\n");
            buf_addstr(o, sc);
            buf_adds(o, "<|im_end|>\n");
        } else if (sc.len > 0) {
            buf_adds(o, "<|im_start|>system\n");
            if (reasoning[0]) buf_printf(o, "%s\n\n", reasoning);
            buf_addstr(o, sc);
            buf_adds(o, "<|im_end|>\n");
        } else if (reasoning[0]) {
            buf_printf(o, "<|im_start|>system\n%s<|im_end|>\n", reasoning);
        }
    }

    // last real user query (not a wrapped tool response)
    bool found = false;
    size_t lq = 0;
    for (size_t k = nm; k > 0;) {
        k -= 1;
        if (!str_eqz(role(M[k]), "user")) continue;
        Str c;
        TRY(trimmed_content(a, M[k], &c));
        if (!(str_starts(c, S("<tool_response>")) && str_ends(c, S("</tool_response>")))) {
            lq = k;
            found = true;
            break;
        }
    }
    if (!found) return "NoUserQuery";
    const JValue *pt = kwarg(req, "preserve_thinking");
    bool preserve = pt == NULL || is_bool(pt, true);

    for (size_t i = 0; i < nm; i++) {
        const JValue *m = M[i];
        Str r = role(m);
        Str c;
        TRY(trimmed_content(a, m, &c));
        if (str_eqz(r, "system")) {
            if (i != 0) return "SystemNotFirst";
        } else if (str_eqz(r, "user")) {
            buf_adds(o, "<|im_start|>user\n");
            buf_addstr(o, c);
            buf_adds(o, "<|im_end|>\n");
        } else if (str_eqz(r, "assistant")) {
            const JValue *x = get(m, "reasoning_content");
            Str rc = x && x->kind == J_STRING ? trim(x->s) : S("");
            if (q35 && !(x && x->kind == J_STRING)) {
                // content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n'),
                // then content.split('</think>')[-1].lstrip('\n')
                ptrdiff_t e = str_find(c, S("</think>"), 0);
                if (e >= 0) {
                    Str head = str_sub(c, 0, (size_t)e);
                    while (head.len > 0 && head.ptr[head.len - 1] == '\n') head.len--;
                    for (ptrdiff_t k; (k = str_find(head, S("<think>"), 0)) >= 0;) head = str_sub(head, (size_t)k + 7, head.len);
                    while (head.len > 0 && head.ptr[0] == '\n') head = str_sub(head, 1, head.len);
                    rc = trim(head);
                    Str tail = c;
                    for (ptrdiff_t k; (k = str_find(tail, S("</think>"), 0)) >= 0;) tail = str_sub(tail, (size_t)k + 8, tail.len);
                    while (tail.len > 0 && tail.ptr[0] == '\n') tail = str_sub(tail, 1, tail.len);
                    c = tail;
                }
            }
            buf_adds(o, "<|im_start|>assistant\n");
            if (q35 || preserve || i > lq) {
                buf_adds(o, "<think>\n");
                buf_addstr(o, rc);
                buf_adds(o, "\n</think>\n\n");
                buf_addstr(o, c);
            } else {
                buf_addstr(o, c);
            }
            const JValue *tcs = get(m, "tool_calls");
            if (tcs && tcs->kind == J_ARRAY) {
                for (size_t j = 0; j < tcs->arr.len; j++) {
                    const JValue *tc0 = tcs->arr.items[j];
                    const JValue *tc = get(tc0, "function");
                    if (!tc) tc = tc0;
                    const JValue *n = get(tc, "name");
                    if (!n || n->kind != J_STRING) return "BadToolCall";
                    if (j == 0) {
                        if (trim(c).len > 0) buf_adds(o, "\n\n");
                    } else {
                        buf_addc(o, '\n');
                    }
                    buf_adds(o, "<tool_call>\n<function=");
                    buf_addstr(o, n->s);
                    buf_adds(o, ">\n");
                    const JValue *args0 = get(tc, "arguments");
                    if (args0) {
                        // OpenAI sends arguments as a JSON string; the template iterates a mapping.
                        const JValue *av = args0;
                        if (args0->kind == J_STRING) {
                            if (args0->s.len == 0) {
                                av = NULL;
                            } else {
                                JValue *p;
                                if (json_parse(a, args0->s, false, &p)) return "BadToolCall";
                                av = p;
                            }
                        }
                        if (av) {
                            if (av->kind != J_OBJECT) return "BadToolCall";
                            for (size_t k = 0; k < av->obj.len; k++) {
                                const JMember *e = &av->obj.items[k];
                                buf_adds(o, "<parameter=");
                                buf_addstr(o, e->key);
                                buf_adds(o, ">\n");
                                if (e->val->kind == J_STRING) buf_addstr(o, e->val->s);
                                else if (pystr && e->val->kind != J_ARRAY && e->val->kind != J_OBJECT) py_str(o, e->val);
                                else chat_to_json(o, e->val);
                                buf_adds(o, "\n</parameter>\n");
                            }
                        }
                    }
                    buf_adds(o, "</function>\n</tool_call>");
                }
            }
            buf_adds(o, "<|im_end|>\n");
        } else if (str_eqz(r, "tool")) {
            if (i > 0 && !str_eqz(role(M[i - 1]), "tool")) buf_adds(o, "<|im_start|>user");
            buf_adds(o, "\n<tool_response>\n");
            buf_addstr(o, c);
            buf_adds(o, "\n</tool_response>");
            if (i + 1 == nm || !str_eqz(role(M[i + 1]), "tool")) buf_adds(o, "<|im_end|>\n");
        } else {
            return "BadRole";
        }
    }
    buf_adds(o, "<|im_start|>assistant\n");
    if (is_bool(thinking, false)) buf_adds(o, "<think>\n\n</think>\n\n");
    else buf_adds(o, "<think>\n");
    return OK;
}

static Err render(Arena *a, const JValue *req, Buf *o) { return render_q(a, req, o, false, false); }

// ---- Qwen4 (HF Qwen/Qwen4-35B-A3B 849378c tokenizer-compat/chat_template.jinja, identical to
// mlx-community/Qwen4-35B-A3B-4bit-text a273992 chat_template.jinja) ----------------------------

// render_content: a string, a list of strings and text parts, none (empty) or any other value as
// tojson. Image, video and audio parts are out of scope (text-only pack).

// item.get('text', '') | default('', true): nothing for a falsy value (none, false, 0, '', an empty
// list or mapping), else Jinja's str(): a string as is, True, a number as Python writes it; a
// non-empty list or mapping as JSON (Python's repr differs; no client sends one)
static void q4_text_value(const JValue *v, Buf *o) {
    if (!v || v->kind == J_NULL) return;
    switch (v->kind) {
    case J_STRING: buf_addstr(o, v->s); return;
    case J_BOOL: if (v->b) buf_adds(o, "True"); return;
    case J_ARRAY: if (v->arr.len) chat_to_json(o, v); return;
    case J_OBJECT: if (v->obj.len) chat_to_json(o, v); return;
    case J_INTEGER: if (v->i != 0) py_str(o, v); return;
    case J_FLOAT: if (v->f != 0.0) py_str(o, v); return;
    case J_NUMBER_STRING: {
        char nb[400];
        const size_t nl = MIN(v->s.len, sizeof nb - 1);
        memcpy(nb, v->s.ptr, nl);
        nb[nl] = 0;
        if (strtod(nb, NULL) != 0.0) py_str(o, v);
        return;
    }
    default: chat_to_json(o, v); return;
    }
}
static Err q4_content(const JValue *c, Buf *o) {
    if (!c || c->kind == J_NULL) return OK;
    if (c->kind == J_STRING) {
        buf_addstr(o, c->s);
        return OK;
    }
    if (c->kind != J_ARRAY) {
        chat_to_json(o, c);
        return OK;
    }
    for (size_t i = 0; i < c->arr.len; i++) {
        const JValue *it = c->arr.items[i];
        if (it->kind == J_STRING) {
            buf_addstr(o, it->s);
            continue;
        }
        if (it->kind != J_OBJECT) return "BadContent";
        const JValue *t = get(it, "type");
        Str ty = t && t->kind == J_STRING ? t->s : S("");
        if (str_eqz(ty, "text")) {
            q4_text_value(get(it, "text"), o);
        } else if (str_eqz(ty, "image") || str_eqz(ty, "image_url") || str_eqz(ty, "video") || str_eqz(ty, "video_url") ||
                   str_eqz(ty, "audio") || str_eqz(ty, "audio_url")) {
            return "VisionUnsupported";
        } else {
            return "BadContent";
        }
    }
    return OK;
}

// render_reasoning: a string, a list (strings, text parts; other items as tojson), none, else tojson.
static void q4_reasoning(const JValue *r, Buf *o) {
    if (!r || r->kind == J_NULL) return;
    if (r->kind == J_STRING) {
        buf_addstr(o, r->s);
        return;
    }
    if (r->kind != J_ARRAY) {
        chat_to_json(o, r);
        return;
    }
    for (size_t i = 0; i < r->arr.len; i++) {
        const JValue *it = r->arr.items[i];
        if (it->kind == J_STRING) {
            buf_addstr(o, it->s);
            continue;
        }
        const JValue *t = it->kind == J_OBJECT ? json_get(it, "type") : NULL;
        if (it->kind == J_OBJECT && (!t || t->kind == J_NULL || (t->kind == J_STRING && str_eqz(t->s, "text")))) {
            q4_text_value(get(it, "text"), o);
        } else {
            chat_to_json(o, it);
        }
    }
}

// A text-only tool result (for the reordering): string or none content, or a list of text parts.
static bool q4_text_only(const JValue *c) {
    if (!c || c->kind == J_NULL || c->kind == J_STRING) return true;
    if (c->kind != J_ARRAY) return false;
    for (size_t i = 0; i < c->arr.len; i++) {
        const JValue *it = c->arr.items[i];
        if (it->kind == J_STRING) continue; // `part is not string and ...` is false for a string: text
        const JValue *t = it->kind == J_OBJECT ? get(it, "type") : NULL;
        if (!t || t->kind != J_STRING || !str_eqz(t->s, "text")) return false;
    }
    return true;
}

// Jinja's `x | string` of a JSON scalar id, for comparing tool_call_id with a call's id.
static void q4_idstr(const JValue *v, Buf *o) {
    if (v->kind == J_STRING) buf_addstr(o, v->s);
    else if (v->kind == J_ARRAY || v->kind == J_OBJECT) chat_to_json(o, v); // Python str() differs; ids are scalars
    else py_str(o, v);
}

static Err q4_tool_calls(Arena *a, const JValue *tcs, Buf *o) {
    for (size_t j = 0; j < tcs->arr.len; j++) {
        const JValue *tc0 = tcs->arr.items[j];
        const JValue *fn = get(tc0, "function");
        const JValue *tc = fn && fn->kind == J_OBJECT ? fn : tc0;
        const JValue *n = get(tc, "name");
        Str name = n && n->kind == J_STRING ? n->s : S("");
        buf_adds(o, "<tool_call>\n<function=");
        buf_addstr(o, name);
        buf_adds(o, ">\n");
        const JValue *av = get(tc, "arguments");
        // OpenAI sends arguments as a JSON string; the template reads a mapping (an empty or blank
        // string is no arguments)
        if (av && av->kind == J_STRING) {
            if (trim(av->s).len == 0) {
                av = NULL;
            } else {
                JValue *p;
                if (json_parse(a, av->s, false, &p)) return "BadToolCall";
                av = p;
            }
        }
        if (av && av->kind == J_OBJECT) {
            for (size_t k = 0; k < av->obj.len; k++) {
                const JMember *e = &av->obj.items[k];
                buf_adds(o, "<parameter=");
                buf_addstr(o, e->key);
                buf_adds(o, ">\n");
                if (e->val->kind == J_STRING) buf_addstr(o, e->val->s);
                else chat_to_json(o, e->val);
                buf_adds(o, "\n</parameter>\n");
            }
        } else if (av) {
            return "BadToolCall";
        }
        buf_adds(o, "</function>\n</tool_call>");
    }
    return OK;
}

static Err render_qwen4(Arena *a, const JValue *req, Buf *o) {
    const JValue *msgs = get(req, "messages");
    if (!msgs || msgs->kind != J_ARRAY || msgs->arr.len == 0) return "NoMessages";
    JValue *const *M0 = msgs->arr.items;
    size_t nm = msgs->arr.len;

    // effort from enable_thinking (none, true, false) and reasoning_effort (xhigh, high, low, off)
    const JValue *th = kwarg(req, "enable_thinking");
    if (th && th->kind != J_BOOL) return "BadReasoningEffort";
    const JValue *re = kwarg(req, "reasoning_effort");
    Str eff = S("high");
    if (re) {
        if (re->kind != J_STRING || !(str_eqz(re->s, "xhigh") || str_eqz(re->s, "high") || str_eqz(re->s, "low") ||
                                      str_eqz(re->s, "off")))
            return "BadReasoningEffort";
        eff = re->s;
    }
    if (th && th->b && str_eqz(eff, "off")) return "BadReasoningEffort";
    if (th && !th->b) {
        if (re && !str_eqz(eff, "off")) return "BadReasoningEffort";
        eff = S("off");
    }
    const bool off = str_eqz(eff, "off");
    const JValue *pt = kwarg(req, "preserve_thinking");
    if (pt && pt->kind != J_BOOL) return "BadReasoningEffort";
    const bool preserve = !pt || pt->b;

    buf_adds(o, "<|im_start|>system\nReasoning effort is set to ");
    buf_addstr(o, eff);
    buf_addc(o, '.');
    const JValue *tools = get(req, "tools");
    if (tools && tools->kind == J_ARRAY && tools->arr.len > 0) {
        buf_adds(o, "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided "
                    "with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (size_t i = 0; i < tools->arr.len; i++) {
            const JValue *t = tools->arr.items[i];
            if (t->kind != J_OBJECT) return "BadTool";
            const JValue *ty = get(t, "type");
            const JValue *fn = json_get(t, "function");
            if (ty && ty->kind == J_STRING && str_eqz(ty->s, "function") && fn) {
                chat_to_json(o, t);
            } else {
                buf_adds(o, "{\"type\": \"function\", \"function\": ");
                chat_to_json(o, fn ? fn : t);
                buf_addc(o, '}');
            }
            buf_addc(o, '\n');
        }
        buf_adds(o, "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-"
                    "name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    buf_adds(o, "<|im_end|>\n");

    // tool-result runs in the order of the preceding assistant's calls, when every result names one
    // of its call ids and is text only (a stable sort by that position)
    const JValue **M = ARENA_ARRAY(a, const JValue *, nm);
    size_t *pos = ARENA_ARRAY(a, size_t, nm);
    if (!M || !pos) return "OutOfMemory";
    const JValue *calls = NULL; // the last assistant's tool_calls
    for (size_t i = 0; i < nm;) {
        const JValue *m = M0[i];
        if (!str_eqz(role(m), "tool")) {
            if (str_eqz(role(m), "assistant")) calls = get(m, "tool_calls");
            M[i] = m;
            i++;
            continue;
        }
        size_t j = i;
        bool unresolved = false;
        for (; j < nm && str_eqz(role(M0[j]), "tool"); j++) {
            const JValue *t = M0[j];
            M[j] = t;
            if (!q4_text_only(json_get(t, "content"))) unresolved = true;
            const JValue *cid = get(t, "tool_call_id");
            bool hit = false;
            if (cid && calls && calls->kind == J_ARRAY) {
                Buf cb = {0};
                q4_idstr(cid, &cb);
                size_t k = 0;
                for (size_t c = 0; c < calls->arr.len && !hit; c++) {
                    const JValue *call = calls->arr.items[c];
                    const JValue *id = call->kind == J_OBJECT ? get(call, "id") : NULL;
                    if (!id) continue; // only calls with an id are listed
                    Buf ib = {0};
                    q4_idstr(id, &ib);
                    if (str_eq(buf_str(&ib), buf_str(&cb))) {
                        hit = true;
                        pos[j] = k;
                    }
                    buf_free(&ib);
                    k++;
                }
                buf_free(&cb);
            }
            if (!hit) unresolved = true;
        }
        if (!unresolved) // insertion sort: stable
            for (size_t x = i + 1; x < j; x++)
                for (size_t y = x; y > i && pos[y - 1] > pos[y]; y--) {
                    const JValue *tm = M[y];
                    M[y] = M[y - 1];
                    M[y - 1] = tm;
                    size_t tp = pos[y];
                    pos[y] = pos[y - 1];
                    pos[y - 1] = tp;
                }
        i = j;
    }

    // with preserve_thinking false, reasoning only on and after the last user turn
    size_t last_user = 0;
    bool any_user = false;
    if (!preserve)
        for (size_t i = 0; i < nm; i++)
            if (str_eqz(role(M[i]), "user")) last_user = i, any_user = true;

    for (size_t i = 0; i < nm; i++) {
        const JValue *m = M[i];
        Str r = role(m);
        if (str_eqz(r, "developer")) r = S("system");
        if (str_eqz(r, "system") || str_eqz(r, "user")) {
            buf_adds(o, "<|im_start|>");
            buf_addstr(o, r);
            buf_addc(o, '\n');
            TRY(q4_content(get(m, "content"), o));
            buf_adds(o, "<|im_end|>\n");
        } else if (str_eqz(r, "assistant")) {
            Buf rb = {0}, cb = {0};
            if (!(!preserve && any_user && i < last_user)) {
                if (json_get(m, "reasoning_content")) q4_reasoning(json_get(m, "reasoning_content"), &rb);
                else if (json_get(m, "reasoning")) q4_reasoning(json_get(m, "reasoning"), &rb);
            }
            Err err = q4_content(get(m, "content"), &cb);
            if (err) {
                buf_free(&rb);
                buf_free(&cb);
                return err;
            }
            Str rs = trim(buf_str(&rb)), cs = trim(buf_str(&cb));
            // '<think>' then '</think>' (effort off, no reasoning) or reasoning + '</think>': the same text
            buf_adds(o, "<|im_start|>assistant\n<think>");
            buf_addstr(o, rs);
            buf_adds(o, "</think>");
            buf_addstr(o, cs);
            buf_free(&rb);
            buf_free(&cb);
            const JValue *tcs = get(m, "tool_calls");
            if (tcs && tcs->kind == J_ARRAY) TRY(q4_tool_calls(a, tcs, o));
            buf_adds(o, "<|im_end|>\n");
        } else if (str_eqz(r, "tool")) {
            buf_adds(o, "<|im_start|>tool\n");
            TRY(q4_content(get(m, "content"), o));
            buf_adds(o, "\n<|im_end|>\n");
        } else {
            return "BadRole";
        }
    }
    buf_adds(o, "<|im_start|>assistant\n<think>");
    if (off) buf_adds(o, "</think>");
    return OK;
}

// ---- Inkling 2 -------------------------------------------------------------------------
// The template (HF thinkingmachines/Inkling-2-Mini b85c3cf chat_template.jinja) as jinja2
// renders it the way transformers does. Its values follow Python: truthiness, str.strip(),
// json.dumps(ensure_ascii=False) on what json.loads made of the request (so a float literal
// is written as Python's repr of its double: 1.50 as 1.5, 1e2 as 100.0).

// Python truthiness of a JSON value (absent is false).
static bool truthy(const JValue *v) {
    if (!v) return false;
    switch (v->kind) {
    case J_NULL: return false;
    case J_BOOL: return v->b;
    case J_INTEGER: return v->i != 0;
    case J_FLOAT: return v->f != 0;
    case J_NUMBER_STRING: return strtod(v->s.ptr, NULL) != 0;
    case J_STRING: return v->s.len > 0;
    case J_ARRAY: return v->arr.len > 0;
    case J_OBJECT: return v->obj.len > 0;
    }
    return false;
}

static bool is_str_v(const JValue *v) { return v && v->kind == J_STRING; }

static bool number_value(const JValue *v, double *x) {
    if (v->kind == J_INTEGER) *x = (double)v->i;
    else if (v->kind == J_FLOAT) *x = v->f;
    else if (v->kind == J_NUMBER_STRING) *x = strtod(v->s.ptr, NULL);
    else return false;
    return true;
}

// Python repr(float) (json.dumps writes floats with it, and inf / nan as Infinity / NaN):
// the shortest digits that round-trip, positional when the decimal exponent is in [-4, 16),
// else d.ddde+XX.
static void py_float(Buf *o, double x) {
    if (x != x) {
        buf_adds(o, "NaN");
        return;
    }
    if (x == __builtin_inf() || x == -__builtin_inf()) {
        buf_adds(o, x > 0 ? "Infinity" : "-Infinity");
        return;
    }
    char e[48];
    for (int prec = 1; prec <= 17; prec++) {
        snprintf(e, sizeof e, "%.*e", prec - 1, x);
        if (strtod(e, NULL) == x) break;
    }
    // e is [-]d[.ddd]e(+|-)XX
    const char *p = e;
    bool neg = *p == '-';
    if (neg) p++;
    char dig[24];
    size_t nd = 0;
    for (; *p && *p != 'e'; p++)
        if (*p != '.') dig[nd++] = *p;
    int exp = atoi(p + 1);
    while (nd > 1 && dig[nd - 1] == '0') nd--;
    if (neg) buf_addc(o, '-');
    if (exp >= -4 && exp < 16) {
        if (exp < 0) {
            buf_adds(o, "0.");
            for (int k = 0; k < -exp - 1; k++) buf_addc(o, '0');
            buf_add(o, dig, nd);
        } else {
            size_t ip = (size_t)exp + 1;
            for (size_t k = 0; k < ip; k++) buf_addc(o, k < nd ? dig[k] : '0');
            buf_addc(o, '.');
            if (nd > ip) buf_add(o, dig + ip, nd - ip);
            else buf_addc(o, '0');
        }
    } else {
        buf_addc(o, dig[0]);
        if (nd > 1) {
            buf_addc(o, '.');
            buf_add(o, dig + 1, nd - 1);
        }
        buf_printf(o, "e%c%02d", exp < 0 ? '-' : '+', exp < 0 ? -exp : exp);
    }
}

// A JSON number as Python writes what json.loads made of it: integers as spelled (-0 is 0),
// floats as repr.
static void py_number(Buf *o, const JValue *v) {
    if (v->kind == J_INTEGER) {
        buf_printf(o, "%" PRId64, v->i);
        return;
    }
    if (v->kind == J_FLOAT) {
        py_float(o, v->f);
        return;
    }
    Str s = v->s;
    bool is_float = false;
    for (size_t i = 0; i < s.len; i++)
        if (s.ptr[i] == '.' || s.ptr[i] == 'e' || s.ptr[i] == 'E') is_float = true;
    if (is_float) py_float(o, strtod(s.ptr, NULL));
    else if (str_eqz(s, "-0")) buf_addc(o, '0');
    else buf_addstr(o, s);
}

// Byte order of two keys (UTF-8 byte order is code point order, as Python sorts str).
static int key_cmp(Str x, Str y) {
    int c = memcmp(x.ptr, y.ptr, MIN(x.len, y.len));
    return c ? c : (x.len > y.len) - (x.len < y.len);
}

// The members of object v, sorted by key when sort (stable insertion sort); free() it.
static const JMember **members(const JValue *v, bool sort) {
    size_t n = v->obj.len;
    const JMember **ms = xmalloc((n ? n : 1) * sizeof *ms);
    for (size_t i = 0; i < n; i++) ms[i] = &v->obj.items[i];
    for (size_t i = 1; sort && i < n; i++) {
        const JMember *x = ms[i];
        size_t j = i;
        while (j > 0 && key_cmp(ms[j - 1]->key, x->key) > 0) {
            ms[j] = ms[j - 1];
            j--;
        }
        ms[j] = x;
    }
    return ms;
}

// json.dumps(v, ensure_ascii=False, separators=(",", ":"), sort_keys=sort).
static void compact_json(Buf *o, const JValue *v, bool sort) {
    switch (v->kind) {
    case J_NULL: buf_adds(o, "null"); break;
    case J_BOOL: buf_adds(o, v->b ? "true" : "false"); break;
    case J_INTEGER:
    case J_FLOAT:
    case J_NUMBER_STRING: py_number(o, v); break;
    case J_STRING: chat_json_string(o, v->s); break;
    case J_ARRAY:
        buf_addc(o, '[');
        for (size_t i = 0; i < v->arr.len; i++) {
            if (i > 0) buf_addc(o, ',');
            compact_json(o, v->arr.items[i], sort);
        }
        buf_addc(o, ']');
        break;
    case J_OBJECT: {
        size_t n = v->obj.len;
        const JMember **ms = members(v, sort);
        buf_addc(o, '{');
        for (size_t i = 0; i < n; i++) {
            if (i > 0) buf_addc(o, ',');
            chat_json_string(o, ms[i]->key);
            buf_addc(o, ':');
            compact_json(o, ms[i]->val, sort);
        }
        buf_addc(o, '}');
        free(ms);
        break;
    }
    }
}

static const struct {
    const char *name;
    double value;
} ink_efforts[] = {{"none", 0.0}, {"minimal", 0.1}, {"low", 0.2}, {"medium", 0.7}, {"high", 0.9}, {"xhigh", 0.99}, {"max", 0.99}};

// The kwarg as the template sees it: chat_template_kwargs first (null included), then the
// request's own field.
static const JValue *kwarg_raw(const JValue *req, const char *key) {
    const JValue *k = get(req, "chat_template_kwargs");
    const JValue *v = k ? json_get(k, key) : NULL;
    return v ? v : json_get(req, key);
}

// emit_thinking_effort(): default 0.9; a name from the map (stripped) or a number (jinja's
// float filter: true is 1.0, anything else that is no number 0.0); in [0, 0.99].
static Err ink_effort(const JValue *req, Buf *o) {
    const JValue *e = kwarg_raw(req, "reasoning_effort");
    double num = 0.9;
    if (e && e->kind == J_STRING) {
        Str key = trim(e->s);
        size_t k = 0;
        while (k < COUNT(ink_efforts) && !str_eqz(key, ink_efforts[k].name)) k++;
        if (k == COUNT(ink_efforts)) return "BadReasoningEffort";
        num = ink_efforts[k].value;
    } else if (e && e->kind != J_NULL) {
        if (!number_value(e, &num)) num = e->kind == J_BOOL && e->b ? 1.0 : 0.0;
    }
    if (!(num >= 0.0 && num <= 0.99)) return "BadReasoningEffort";
    buf_adds(o, "<|message_system|><|content_text|>Thinking effort level: ");
    if (num == 0.0) buf_addc(o, '0');
    else py_float(o, num);
    buf_adds(o, "<|end_message|>");
    return OK;
}

static Err ink_tools(const JValue *tools, Buf *o) {
    if (!truthy(tools)) return OK;
    if (tools->kind != J_ARRAY) return "BadTool";
    buf_adds(o, "<|message_system|>tool_declare<|content_xml|>[");
    for (size_t i = 0; i < tools->arr.len; i++) {
        const JValue *tool = tools->arr.items[i];
        if (tool->kind != J_OBJECT) return "BadTool";
        const JValue *fn = json_get(tool, "function");
        if (!fn) fn = tool;
        if (fn->kind != J_OBJECT) return "BadTool";
        const JValue *d = json_get(fn, "description"), *n = json_get(fn, "name"), *p = json_get(fn, "parameters"),
                     *t = json_get(tool, "type");
        if (!n) return "BadTool";
        // the spec's keys, already in sorted order: description, name, parameters, type
        if (i > 0) buf_addc(o, ',');
        buf_adds(o, "{\"description\":");
        if (truthy(d)) compact_json(o, d, true);
        else buf_adds(o, "\"\"");
        buf_adds(o, ",\"name\":");
        compact_json(o, n, true);
        buf_adds(o, ",\"parameters\":");
        if (truthy(p)) compact_json(o, p, true);
        else buf_adds(o, "{}");
        buf_adds(o, ",\"type\":");
        if (truthy(t)) compact_json(o, t, true);
        else buf_adds(o, "\"function\"");
        buf_addc(o, '}');
    }
    buf_adds(o, "]<|end_message|>");
    return OK;
}

static void ink_text_block(Buf *o, Str rtok, Str text) {
    buf_addstr(o, rtok);
    buf_adds(o, "<|content_text|>");
    buf_addstr(o, text);
    buf_adds(o, "<|end_message|>");
}

// The message's content blocks (string, or a list of parts).
static Err ink_content(const JValue *m, bool assistant, Str rtok, Buf *o) {
    const JValue *c = json_get(m, "content");
    if (is_str_v(c)) {
        bool skip_empty = assistant && (truthy(json_get(m, "tool_calls")) || truthy(json_get(m, "reasoning_content")));
        if (c->s.len > 0 || !skip_empty) ink_text_block(o, rtok, c->s);
        return OK;
    }
    if (!truthy(c)) return OK;
    if (c->kind != J_ARRAY) return "BadContent";
    for (size_t i = 0; i < c->arr.len; i++) {
        const JValue *part = c->arr.items[i];
        if (is_str_v(part)) {
            ink_text_block(o, rtok, part->s);
            continue;
        }
        if (part->kind != J_OBJECT) return "BadContent";
        const JValue *ty = json_get(part, "type");
        Str t = json_strs(ty);
        if (!ty || (is_str_v(ty) && (str_eqz(t, "text") || str_eqz(t, "input_text")))) {
            const JValue *tx = json_get(part, "text");
            ink_text_block(o, rtok, is_str_v(tx) ? tx->s : S(""));
        } else if (is_str_v(ty) && (str_eqz(t, "image") || str_eqz(t, "input_image") || str_eqz(t, "image_url"))) {
            return "VisionUnsupported"; // the template writes <|content_image|><|unused_200054|> here
        } else {
            return "BadContent"; // audio and unknown part types are template errors
        }
    }
    return OK;
}

static Err ink_tool_calls(Arena *a, const JValue *m, Buf *o) {
    const JValue *tcs = json_get(m, "tool_calls");
    if (!truthy(tcs)) return OK;
    if (tcs->kind != J_ARRAY) return "BadToolCall";
    const JValue *mname = json_get(m, "name");
    for (size_t j = 0; j < tcs->arr.len; j++) {
        const JValue *fn = json_get(tcs->arr.items[j], "function");
        const JValue *n = json_get(fn, "name");
        if (!is_str_v(n)) return "BadToolCall";
        if (truthy(mname) && !(is_str_v(mname) && str_eq(mname->s, n->s))) return "BadToolCall";
        const JValue *args = json_get(fn, "arguments");
        // OpenAI sends arguments as a JSON string; the template wants the parsed object
        if (is_str_v(args) && args->s.len > 0) {
            JValue *p;
            if (json_parse(a, args->s, false, &p)) return "BadToolCall";
            args = p;
        }
        if (truthy(args) && args->kind != J_OBJECT) return "BadToolCall";
        buf_adds(o, "<|message_model|>");
        buf_addstr(o, n->s);
        buf_adds(o, "<|content_invoke_tool_json|>{\"name\":");
        chat_json_string(o, n->s);
        buf_adds(o, ",\"args\":{");
        if (truthy(args)) {
            // args | dictsort(case_sensitive=true): top-level keys sorted, values compact as given
            size_t na = args->obj.len;
            const JMember **ms = members(args, true);
            for (size_t i = 0; i < na; i++) {
                if (i > 0) buf_addc(o, ',');
                chat_json_string(o, ms[i]->key);
                buf_addc(o, ':');
                compact_json(o, ms[i]->val, false);
            }
            free(ms);
        }
        buf_adds(o, "}}<|end_message|>");
    }
    return OK;
}

static const struct {
    const char *role, *token;
} ink_roles[] = {{"user", "<|message_user|>"}, {"assistant", "<|message_model|>"}, {"system", "<|message_system|>"}, {"tool", "<|message_tool|>"}};

static Err render_inkling(Arena *a, const JValue *req, Buf *o) {
    const JValue *msgs = get(req, "messages");
    if (!msgs || msgs->kind != J_ARRAY) return "NoMessages";
    TRY(ink_tools(get(req, "tools"), o));
    bool effort_done = false;
    Buf hdr = {0};
    Err err = OK;
    for (size_t i = 0; i < msgs->arr.len && !err; i++) {
        const JValue *m = msgs->arr.items[i];
        Str r = role(m);
        size_t k = 0;
        while (k < COUNT(ink_roles) && !str_eqz(r, ink_roles[k].role)) k++;
        if (k == COUNT(ink_roles)) {
            err = "BadRole";
            break;
        }
        if (!effort_done && !str_eqz(r, "system")) {
            effort_done = true;
            if ((err = ink_effort(req, o))) break;
        }
        bool assistant = str_eqz(r, "assistant"), tool = str_eqz(r, "tool");
        hdr.len = 0;
        buf_adds(&hdr, ink_roles[k].token);
        const JValue *name = json_get(m, "name");
        if ((tool || assistant) && truthy(name)) {
            if (!is_str_v(name)) {
                err = "BadRole";
                break;
            }
            buf_addstr(&hdr, name->s);
        } else if (tool) {
            // the name of every earlier or later assistant tool call with this id
            const JValue *id = json_get(m, "tool_call_id");
            for (size_t p = 0; truthy(id) && p < msgs->arr.len; p++) {
                const JValue *pm = msgs->arr.items[p];
                if (!str_eqz(role(pm), "assistant")) continue;
                const JValue *tcs = json_get(pm, "tool_calls");
                if (!truthy(tcs) || tcs->kind != J_ARRAY) continue;
                for (size_t q = 0; q < tcs->arr.len; q++) {
                    const JValue *tc = tcs->arr.items[q];
                    const JValue *tid = json_get(tc, "id");
                    const JValue *tn = json_get(json_get(tc, "function"), "name");
                    if (is_str_v(tid) && is_str_v(id) && str_eq(tid->s, id->s) && is_str_v(tn)) buf_addstr(&hdr, tn->s);
                }
            }
        }
        Str rtok = buf_str(&hdr);
        const JValue *rc = json_get(m, "reasoning_content");
        if (assistant && truthy(rc)) {
            if (!is_str_v(rc)) {
                err = "BadContent";
                break;
            }
            buf_addstr(o, rtok);
            buf_adds(o, "<|content_thinking|>");
            buf_addstr(o, rc->s);
            buf_adds(o, "<|end_message|>");
        }
        if ((err = ink_content(m, assistant, rtok, o))) break;
        if (assistant) {
            if ((err = ink_tool_calls(a, m, o))) break;
            buf_adds(o, "<|content_model_end_sampling|>");
        }
    }
    buf_free(&hdr);
    if (!err && !effort_done) err = ink_effort(req, o);
    return err;
}

// ---- DeepSeek-V4.1 -----------------------------------------------------------------------
// The pack's chat_template.jinja (ISTA-DASLab DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF 54229d3,
// from Unsloth's, itself the official encoding/encoding.py of deepseek-ai DeepSeek-V4.1-Flash-1017
// 08c8657 written in jinja) as jinja2 renders it: tool messages merged into user turns as
// <tool_result> blocks (consecutive user turns too), tool results ordered as the calls that
// asked for them, top-level tools declared on a leading system turn, tool calls written in DSML
// (`<｜DSML｜ invoke name="..">`, `<｜DSML｜ parameter name=".." string="true|false">`), the
// reasoning of assistant turns after the last user turn kept (all of them when a turn declares
// tools: drop_thinking is then off), reasoning effort as a number in the first turn. Kwargs
// (chat_template_kwargs; enable_thinking and reasoning_effort also at the request's top level):
// thinking_mode ("thinking", the default, or "chat"), enable_thinking, thinking, drop_thinking,
// reasoning_effort (1 to 100, or low 50, high 75 (the default), max 100; also the OpenAI names
// minimal, medium and xhigh, mapped as llama.cpp maps them for this template: low, the default,
// max), response_format. Images are refused (no vision here).

static const char ds_img[] = "<\xef\xbd\x9c" "deepseek_image\xef\xbd\x9c>";
#define DS_DSML "\xef\xbd\x9c" "DSML\xef\xbd\x9c"
static const char ds_tools_head[] =
    "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a "
    "\"<" DS_DSML " calls>\" block like the following:\n\n<" DS_DSML " calls>\n<" DS_DSML " invoke name=\"$TOOL_NAME\">\n<" DS_DSML
    " parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</" DS_DSML " parameter>\n...\n</" DS_DSML
    " invoke>\n<" DS_DSML " invoke name=\"$TOOL_NAME2\">\n...\n</" DS_DSML " invoke>\n</" DS_DSML
    " calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, "
    "arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by "
    "<think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
    "Otherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n";
static const char ds_tools_tail[] = "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";

typedef enum { DB_TEXT, DB_IMAGE, DB_TOOL, DB_OTHER } DsBlockKind;
typedef struct {
    DsBlockKind kind;
    Str text;           // DB_TEXT: the text; DB_OTHER: the type
    const JValue *tc;   // DB_TOOL: the result (a string, a list of parts, or NULL for "")
    Str id;             // DB_TOOL: tool_use_id
    size_t order;       // DB_TOOL: the index of the call it answers
} DsBlock;

typedef struct {
    Str role;
    const JValue *m;     // the request's message (NULL for a merged tool result or the added system turn)
    DsBlock *b;          // user turns: their blocks
    size_t nb;
    const JValue *tools; // system turns: the tools they declare (NULL: none)
    const JValue *rf;    // system turns: response_format
} DsMsg;

static bool ds_has_img(Str s) { return str_find(s, str(ds_img), 0) >= 0; }

// `x or ""` for a text: absent, null or "" is "", another string itself; anything else is refused.
static Err ds_text(const JValue *v, Str *out) {
    if (!truthy(v)) *out = S("");
    else if (v->kind == J_STRING) *out = v->s;
    else return "BadContent";
    return OK;
}

static Str ds_type(const JValue *b) { return json_strs(json_get(b, "type")); }

// A content list's text: text parts and image placeholders joined by "\n\n" (other parts dropped).
static Err ds_join_parts(const JValue *c, Buf *o) {
    bool first = true;
    for (size_t i = 0; i < c->arr.len; i++) {
        const JValue *b = c->arr.items[i];
        Str ty = ds_type(b), t;
        if (str_eqz(ty, "text")) TRY(ds_text(json_get(b, "text"), &t));
        else if (str_eqz(ty, "image") || str_eqz(ty, "image_url")) return "VisionUnsupported";
        else continue;
        if (!first) buf_adds(o, "\n\n");
        buf_addstr(o, t);
        first = false;
    }
    return OK;
}

// A message's content as the render step reads it: a string, or a list's parts joined.
static Err ds_content(Arena *a, const JValue *c, Str *out) {
    if (c && c->kind == J_ARRAY) {
        Buf o = {0};
        Err e = ds_join_parts(c, &o);
        if (!e) *out = str_n(arena_dup(a, o.ptr ? o.ptr : "", o.len), o.len);
        buf_free(&o);
        return e;
    }
    return ds_text(c, out);
}

// User blocks from a content list (or content_blocks).
static Err ds_blocks(const JValue *list, DsBlock *out, size_t *n) {
    for (size_t i = 0; i < list->arr.len; i++) {
        const JValue *b = list->arr.items[i];
        if (b->kind != J_OBJECT) return "BadContent";
        Str ty = ds_type(b);
        DsBlock d = {0};
        if (str_eqz(ty, "text")) {
            d.kind = DB_TEXT;
            TRY(ds_text(json_get(b, "text"), &d.text));
        } else if (str_eqz(ty, "image") || str_eqz(ty, "image_url")) {
            return "VisionUnsupported";
        } else if (str_eqz(ty, "tool_result")) {
            d.kind = DB_TOOL;
            const JValue *c = json_get(b, "content");
            if (c && c->kind != J_STRING && c->kind != J_ARRAY) return "BadContent";
            d.tc = c;
            d.id = json_strs(json_get(b, "tool_use_id"));
        } else {
            d.kind = DB_OTHER;
            d.text = ty;
        }
        out[(*n)++] = d;
    }
    return OK;
}

static bool ds_real_user(const DsMsg *m) {
    if (!m->b || m->nb == 0) return true;
    for (size_t i = 0; i < m->nb; i++)
        if (m->b[i].kind == DB_TEXT || m->b[i].kind == DB_IMAGE) return true;
    return false;
}

static const JValue *ds_get(const DsMsg *m, const char *key) { return m->m ? get(m->m, key) : NULL; }

// qualified_name(name, ns): "ns::name", or name alone.
static Err ds_qname(Arena *a, Str name, const JValue *ns, Str *out) {
    Str nss = {0};
    bool has_ns = false;
    if (ns && ns->kind == J_OBJECT) ns = get(ns, "name");
    if (ns) {
        if (ns->kind != J_STRING) return "BadTool";
        nss = ns->s;
        has_ns = true;
    }
    ptrdiff_t k = str_find(name, S("::"), 0);
    if (k >= 0) {
        Str pre = str_sub(name, 0, (size_t)k);
        if (has_ns && !str_eq(nss, pre)) return "BadTool";
        nss = pre;
        has_ns = true;
        name = str_sub(name, (size_t)k + 2, name.len);
    }
    if (str_find(name, S("::"), 0) >= 0 || (has_ns && str_find(nss, S("::"), 0) >= 0)) return "BadTool";
    *out = has_ns ? str(arena_printf(a, "%.*s::%.*s", (int)nss.len, nss.ptr, (int)name.len, name.ptr)) : name;
    return OK;
}

static Err ds_render_tools(Arena *a, const JValue *tools, Buf *o) {
    if (tools->kind != J_ARRAY) return "BadTool";
    buf_adds(o, ds_tools_head);
    for (size_t i = 0; i < tools->arr.len; i++) {
        const JValue *tool = tools->arr.items[i];
        if (tool->kind != J_OBJECT) return "BadTool";
        const JValue *fn = json_get(tool, "function") ? json_get(tool, "function") : tool;
        if (fn->kind != J_OBJECT) return "BadTool";
        const JValue *ns = get(tool, "namespace");
        if (!ns) ns = get(fn, "namespace");
        const JValue *nm = json_get(fn, "name");
        if (!nm || nm->kind != J_STRING) return "BadTool";
        Str qn;
        TRY(ds_qname(a, nm->s, ns, &qn));
        const JValue *nsd = ns && ns->kind == J_OBJECT ? get(ns, "description") : NULL;
        if (nsd && nsd->kind != J_STRING) return "BadTool";
        bool nsdesc = nsd && nsd->s.len > 0;
        if (i > 0) buf_addc(o, '\n');
        buf_addc(o, '{');
        bool first = true;
        for (size_t k = 0; k < fn->obj.len; k++) {
            const JMember *e = &fn->obj.items[k];
            if (str_eqz(e->key, "namespace")) continue;
            if (!first) buf_adds(o, ", ");
            first = false;
            chat_json_string(o, e->key);
            buf_adds(o, ": ");
            if (str_eqz(e->key, "name")) chat_json_string(o, qn);
            else if (str_eqz(e->key, "description") && nsdesc) {
                Str fd;
                TRY(ds_text(e->val, &fd));
                chat_json_string(o, str(arena_printf(a, "%.*s\n%.*s", (int)nsd->s.len, nsd->s.ptr, (int)fd.len, fd.ptr)));
            } else chat_to_json(o, e->val);
        }
        if (!json_get(fn, "description") && nsdesc) {
            if (!first) buf_adds(o, ", ");
            buf_adds(o, "\"description\": ");
            chat_json_string(o, str(arena_printf(a, "%.*s\n", (int)nsd->s.len, nsd->s.ptr)));
        }
        buf_addc(o, '}');
    }
    buf_adds(o, ds_tools_tail);
    return OK;
}

// The reasoning effort's number: an integer 1..100, its decimal spelling, low / high / max, or
// the OpenAI names minimal (low), medium (the default) and xhigh (max). Default: high, 75.
static Err ds_effort(const JValue *req, int *out) {
    const JValue *e = kwarg(req, "reasoning_effort");
    *out = 75;
    if (!e) return OK;
    if (e->kind == J_STRING) {
        Str s = e->s;
        if (str_eqz(s, "low") || str_eqz(s, "minimal")) *out = 50;
        else if (str_eqz(s, "high") || str_eqz(s, "medium")) *out = 75;
        else if (str_eqz(s, "max") || str_eqz(s, "xhigh")) *out = 100;
        else {
            // (reasoning_effort | int | string) == reasoning_effort: the canonical spelling only
            if (s.len == 0 || s.len > 3 || (s.ptr[0] == '0')) return "BadReasoningEffort";
            int v = 0;
            for (size_t i = 0; i < s.len; i++) {
                if (s.ptr[i] < '0' || s.ptr[i] > '9') return "BadReasoningEffort";
                v = v * 10 + (s.ptr[i] - '0');
            }
            if (v < 1 || v > 100) return "BadReasoningEffort";
            *out = v;
        }
        return OK;
    }
    int64_t v;
    if (e->kind == J_INTEGER) v = e->i;
    else if (e->kind == J_NUMBER_STRING) {
        Str s = e->s;
        size_t i = s.len > 0 && s.ptr[0] == '-' ? 1 : 0;
        if (i == s.len || s.len > 4) return "BadReasoningEffort"; // a float spelling, or out of range
        v = 0;
        for (; i < s.len; i++) {
            if (s.ptr[i] < '0' || s.ptr[i] > '9') return "BadReasoningEffort";
            v = v * 10 + (s.ptr[i] - '0');
        }
        if (s.ptr[0] == '-') v = -v;
    } else return "BadReasoningEffort";
    if (v < 1 || v > 100) return "BadReasoningEffort";
    *out = (int)v;
    return OK;
}

// A tool call's DSML invoke block.
static Err ds_call(Arena *a, const JValue *tc, Buf *o) {
    if (tc->kind != J_OBJECT) return "BadToolCall";
    const JValue *fn = json_get(tc, "function") ? json_get(tc, "function") : tc;
    if (fn->kind != J_OBJECT) return "BadToolCall";
    const JValue *nm = json_get(fn, "name");
    if (!nm || nm->kind != J_STRING) return "BadToolCall";
    const JValue *ns = get(tc, "namespace");
    if (!truthy(ns)) ns = get(fn, "namespace");
    Str qn;
    if (ds_qname(a, nm->s, ns, &qn)) return "BadToolCall";
    const JValue *args = json_get(fn, "arguments");
    if (!args) return "BadToolCall";
    // OpenAI sends arguments as a JSON string; the template iterates a mapping, and puts anything
    // else under the key "arguments"
    if (args->kind == J_STRING && args->s.len > 0) {
        JValue *p;
        if (json_parse(a, args->s, false, &p)) return "BadToolCall";
        args = p;
    }
    buf_adds(o, "<" DS_DSML " invoke name=\"");
    buf_addstr(o, qn);
    buf_adds(o, "\">\n");
    JMember one = {S("arguments"), (JValue *)args};
    const JMember *ms = args->kind == J_OBJECT ? args->obj.items : &one;
    size_t n = args->kind == J_OBJECT ? args->obj.len : 1;
    for (size_t k = 0; k < n; k++) {
        if (k > 0) buf_addc(o, '\n');
        bool s = ms[k].val->kind == J_STRING;
        buf_adds(o, "<" DS_DSML " parameter name=\"");
        buf_addstr(o, ms[k].key);
        buf_adds(o, s ? "\" string=\"true\">" : "\" string=\"false\">");
        if (s) buf_addstr(o, ms[k].val->s);
        else chat_to_json(o, ms[k].val);
        buf_adds(o, "</" DS_DSML " parameter>");
    }
    buf_adds(o, "\n</" DS_DSML " invoke>");
    return OK;
}

static const struct {
    const char *task, *token;
} ds_tasks[] = {{"action", "<\xef\xbd\x9c" "action\xef\xbd\x9c>"}, {"query", "<\xef\xbd\x9c" "query\xef\xbd\x9c>"},
                {"authority", "<\xef\xbd\x9c" "authority\xef\xbd\x9c>"}, {"domain", "<\xef\xbd\x9c" "domain\xef\xbd\x9c>"},
                {"title", "<\xef\xbd\x9c" "title\xef\xbd\x9c>"}, {"read_url", "<\xef\xbd\x9c" "read_url\xef\xbd\x9c>"}};

static Err render_dsv41(Arena *a, const JValue *req, Buf *o) {
    const JValue *msgs = get(req, "messages");
    if (!msgs || msgs->kind != J_ARRAY) return "NoMessages";
    const JValue *ctk = get(req, "chat_template_kwargs");
    // thinking mode
    bool thinking = true;
    const JValue *tm = get(ctk, "thinking_mode");
    if (tm) {
        if (tm->kind != J_STRING || !(str_eqz(tm->s, "thinking") || str_eqz(tm->s, "chat"))) return "BadThinkingMode";
        thinking = str_eqz(tm->s, "thinking");
    } else if (kwarg(req, "enable_thinking")) {
        thinking = truthy(kwarg(req, "enable_thinking"));
    } else {
        const JValue *th = get(ctk, "thinking");
        if (th && th->kind != J_STRING) thinking = truthy(th);
    }
    const JValue *dt = get(ctk, "drop_thinking");
    bool drop = dt ? truthy(dt) : true;
    int budget;
    TRY(ds_effort(req, &budget));
    const JValue *tools = get(req, "tools");
    const JValue *rf = get(ctk, "response_format");

    // 1. tool results and consecutive user turns merged into user turns of blocks
    size_t nm = msgs->arr.len, nbmax = 0;
    for (size_t i = 0; i < nm; i++) {
        const JValue *m = msgs->arr.items[i];
        const JValue *cb = get(m, "content_blocks"), *c = get(m, "content");
        size_t k = cb && cb->kind == J_ARRAY ? cb->arr.len : c && c->kind == J_ARRAY ? c->arr.len : 1;
        nbmax += k ? k : 1; // a tool result writes one block even when its content array is empty
    }
    DsBlock *blocks = ARENA_ARRAY(a, DsBlock, nbmax + 1);
    size_t nb = 0;
    DsMsg *M = ARENA_ARRAY(a, DsMsg, nm + 2);
    size_t n = 1; // M[0] is kept for a leading system turn the tools may need
    for (size_t i = 0; i < nm; i++) {
        const JValue *m = msgs->arr.items[i];
        if (m->kind != J_OBJECT) return "BadRole";
        Str r = role(m);
        const JValue *c = get(m, "content");
        const JValue *cb = get(m, "content_blocks");
        if (str_eqz(r, "tool") && truthy(cb) && !(c && c->kind == J_STRING)) c = cb;
        if (c && c->kind == J_STRING && ds_has_img(c->s)) return "BadContent";
        const JValue *rc = get(m, "reasoning_content");
        if (!rc) rc = get(m, "thinking");
        if (rc && rc->kind == J_STRING && ds_has_img(rc->s)) return "BadContent";
        DsMsg *prev = n > 1 ? &M[n - 1] : NULL;
        if (str_eqz(r, "tool")) {
            if (c && c->kind != J_STRING && c->kind != J_ARRAY) return "BadContent";
            DsBlock t = {.kind = DB_TOOL, .tc = c, .id = json_strs(get(m, "tool_call_id"))};
            if (prev && prev->b) {
                // the blocks of the turn before are the last ones written: append in place
                blocks[nb++] = t;
                prev->nb++;
            } else {
                blocks[nb] = t;
                M[n++] = (DsMsg){.role = S("user"), .b = &blocks[nb], .nb = 1};
                nb++;
            }
        } else if (str_eqz(r, "user")) {
            size_t b0 = nb;
            if (cb) {
                if (cb->kind != J_ARRAY) return "BadContent";
                TRY(ds_blocks(cb, blocks, &nb));
            } else if (c && c->kind == J_ARRAY) {
                TRY(ds_blocks(c, blocks, &nb));
            } else {
                Str t;
                TRY(ds_text(c, &t));
                blocks[nb++] = (DsBlock){.kind = DB_TEXT, .text = t};
            }
            if (prev && prev->b && !get(prev->m, "task")) {
                // appended in place: the turn before is the last one whose blocks were written (its
                // object stays, so a later message's "task" is not read, as dict(prev, ...) keeps prev's)
                prev->nb += nb - b0;
            } else {
                M[n++] = (DsMsg){.role = r, .m = m, .b = &blocks[b0], .nb = nb - b0};
            }
        } else {
            M[n++] = (DsMsg){.role = r, .m = m};
        }
    }
    // top-level tools and response_format on the leading system turn (a new empty one if needed)
    size_t start = 1;
    if (truthy(tools) || rf) {
        if (!(n > 1 && str_eqz(M[1].role, "system"))) {
            M[0] = (DsMsg){.role = S("system")};
            start = 0;
        }
        DsMsg *f = &M[start];
        f->tools = truthy(ds_get(f, "tools")) ? ds_get(f, "tools") : tools;
        f->rf = truthy(ds_get(f, "response_format")) ? ds_get(f, "response_format") : rf;
    }
    M += start;
    n -= start;
    for (size_t i = 0; i < n; i++) {
        if (!M[i].tools && truthy(ds_get(&M[i], "tools"))) M[i].tools = ds_get(&M[i], "tools");
        if (!M[i].rf && truthy(ds_get(&M[i], "response_format"))) M[i].rf = ds_get(&M[i], "response_format");
    }

    // 2. tool results in the order of the calls of the assistant turn before them
    VecStr ids = {0};
    for (size_t i = 0; i < n; i++) {
        DsMsg *m = &M[i];
        const JValue *tcs = str_eqz(m->role, "assistant") ? ds_get(m, "tool_calls") : NULL;
        if (truthy(tcs)) {
            if (tcs->kind != J_ARRAY) {
                vec_free(&ids);
                return "BadToolCall";
            }
            ids.len = 0;
            for (size_t k = 0; k < tcs->arr.len; k++) {
                const JValue *tc = tcs->arr.items[k];
                const JValue *id = get(tc, "id");
                if (!truthy(id)) id = get(get(tc, "function"), "id");
                vec_push(&ids, truthy(id) && id->kind == J_STRING ? id->s : S(""));
            }
        } else if (str_eqz(m->role, "user") && m->nb > 0) {
            size_t nt = 0;
            for (size_t k = 0; k < m->nb; k++) {
                DsBlock *b = &m->b[k];
                if (b->kind != DB_TOOL) continue;
                nt++;
                b->order = 0;
                for (size_t j = 0; j < ids.len; j++)
                    if (ids.ptr[j].len > 0 && str_eq(ids.ptr[j], b->id)) b->order = j;
            }
            if (nt > 1 && ids.len > 0) {
                // a stable sort of the tool results by order, put back into their slots
                DsBlock *t = ARENA_ARRAY(a, DsBlock, nt);
                size_t q = 0;
                for (size_t k = 0; k < m->nb; k++)
                    if (m->b[k].kind == DB_TOOL) t[q++] = m->b[k];
                for (size_t x = 1; x < nt; x++) {
                    DsBlock y = t[x];
                    size_t j = x;
                    while (j > 0 && t[j - 1].order > y.order) {
                        t[j] = t[j - 1];
                        j--;
                    }
                    t[j] = y;
                }
                q = 0;
                for (size_t k = 0; k < m->nb; k++)
                    if (m->b[k].kind == DB_TOOL) m->b[k] = t[q++];
            }
        }
    }
    vec_free(&ids);

    // the last user turn (users and later systems, not turns of tool results alone); declared tools
    // turn drop_thinking off
    ptrdiff_t last_user = -1;
    bool has_tools = false;
    for (size_t i = 0; i < n; i++) {
        if ((str_eqz(M[i].role, "user") || (str_eqz(M[i].role, "system") && i > 0)) && ds_real_user(&M[i])) last_user = (ptrdiff_t)i;
        if (M[i].tools) has_tools = true;
    }
    bool drop_eff = drop && !has_tools;
    if (thinking && drop_eff) {
        // messages of other roles before the last user turn are dropped
        static const char *const keep[] = {"user", "system", "tool", "latest_reminder", "direct_search_results", "assistant"};
        size_t k = 0;
        for (size_t i = 0; i < n; i++) {
            bool kept = (ptrdiff_t)i >= last_user;
            for (size_t j = 0; j < COUNT(keep) && !kept; j++) kept = str_eqz(M[i].role, keep[j]);
            if (kept) M[k++] = M[i];
        }
        if (k != n) {
            n = k;
            last_user = -1;
            for (size_t i = 0; i < n; i++)
                if ((str_eqz(M[i].role, "user") || (str_eqz(M[i].role, "system") && i > 0)) && ds_real_user(&M[i])) last_user = (ptrdiff_t)i;
        }
    }

    // 3. the turns
    buf_adds(o, "<\xef\xbd\x9c" "begin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>");
    for (size_t i = 0; i < n; i++) {
        const DsMsg *m = &M[i];
        Str r = m->role;
        Str content = S("");
        if (!str_eqz(r, "user")) TRY(ds_content(a, ds_get(m, "content"), &content));
        if (i == 0) {
            if (thinking || str_eqz(r, "system")) buf_adds(o, "<\xef\xbd\x9c" "System\xef\xbd\x9c>");
            if (thinking)
                buf_printf(o, "Reasoning Effort: %d (range 1-100, the higher the value, the more thorough the reasoning)\n\n", budget);
        }
        if (str_eqz(r, "system")) {
            if (i > 0) buf_adds(o, "<\xef\xbd\x9c" "System\xef\xbd\x9c>");
            buf_addstr(o, content);
            if (m->tools) {
                buf_adds(o, "\n\n");
                TRY(ds_render_tools(a, m->tools, o));
            }
            if (m->rf) {
                buf_adds(o, "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
                chat_to_json(o, m->rf);
            }
        } else if (str_eqz(r, "user")) {
            buf_adds(o, "<\xef\xbd\x9c" "User\xef\xbd\x9c>");
            for (size_t k = 0; k < m->nb; k++) {
                const DsBlock *b = &m->b[k];
                if (k > 0) buf_adds(o, "\n\n");
                if (b->kind == DB_TEXT) {
                    if (ds_has_img(b->text)) return "BadContent";
                    buf_addstr(o, b->text);
                } else if (b->kind == DB_TOOL) {
                    buf_adds(o, "<tool_result>");
                    if (b->tc && b->tc->kind == J_ARRAY) {
                        for (size_t j = 0; j < b->tc->arr.len; j++) {
                            const JValue *s = b->tc->arr.items[j];
                            Str ty = ds_type(s);
                            if (j > 0) buf_adds(o, "\n\n");
                            if (str_eqz(ty, "text")) {
                                const JValue *tx = json_get(s, "text");
                                if (tx && tx->kind != J_STRING) return "BadContent";
                                Str t = tx ? tx->s : S("");
                                if (ds_has_img(t)) return "BadContent";
                                buf_addstr(o, t);
                            } else if (str_eqz(ty, "image") || str_eqz(ty, "image_url")) {
                                return "VisionUnsupported";
                            } else {
                                buf_adds(o, "[Unsupported ");
                                buf_addstr(o, ty);
                                buf_addc(o, ']');
                            }
                        }
                    } else if (b->tc) {
                        buf_addstr(o, b->tc->s);
                    }
                    buf_adds(o, "</tool_result>");
                } else {
                    buf_adds(o, "[Unsupported ");
                    buf_addstr(o, b->text);
                    buf_addc(o, ']');
                }
            }
        } else if (str_eqz(r, "latest_reminder")) {
            buf_adds(o, "<\xef\xbd\x9c" "latest_reminder\xef\xbd\x9c>");
            buf_addstr(o, content);
        } else if (str_eqz(r, "assistant")) {
            bool prev_task = i > 0 && ds_get(&M[i - 1], "task");
            if (thinking && !prev_task && (!drop_eff || (ptrdiff_t)i > last_user)) {
                const JValue *rc = ds_get(m, "reasoning_content");
                if (!rc) rc = ds_get(m, "thinking");
                Str t;
                TRY(ds_text(rc, &t));
                buf_addstr(o, t);
                buf_adds(o, "</think>");
            }
            buf_addstr(o, content);
            const JValue *tcs = ds_get(m, "tool_calls");
            if (truthy(tcs)) {
                if (tcs->kind != J_ARRAY) return "BadToolCall";
                buf_adds(o, "\n\n<" DS_DSML " calls>\n");
                for (size_t k = 0; k < tcs->arr.len; k++) {
                    if (k > 0) buf_addc(o, '\n');
                    TRY(ds_call(a, tcs->arr.items[k], o));
                }
                buf_adds(o, "\n</" DS_DSML " calls>");
            }
            if (!truthy(ds_get(m, "wo_eos"))) buf_adds(o, "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>");
        } else {
            return "BadRole";
        }
        // the turn's end: the assistant header after the last turn, or before an assistant turn
        bool last = i + 1 == n;
        if (last || str_eqz(M[i + 1].role, "assistant") || str_eqz(M[i + 1].role, "latest_reminder")) {
            const JValue *task = ds_get(m, "task");
            if (task) {
                size_t k = 0;
                while (k < COUNT(ds_tasks) && !(task->kind == J_STRING && str_eqz(task->s, ds_tasks[k].task))) k++;
                if (k == COUNT(ds_tasks)) return "BadTask";
                if (k == 0) buf_adds(o, thinking ? "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c><think>" : "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c></think>");
                buf_adds(o, ds_tasks[k].token);
            } else if (str_eqz(r, "user") || (str_eqz(r, "system") && i > 0)) {
                buf_adds(o, "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>");
                buf_adds(o, thinking && (!drop_eff || (ptrdiff_t)i >= last_user) ? "<think>" : "</think>");
            }
        }
    }
    return OK;
}

Err chat_render_as(Arena *a, ChatFormat f, const JValue *req, Str *out) {
    Buf o = {0};
    Err err = f == CHAT_INKLING ? render_inkling(a, req, &o)
              : f == CHAT_DSV41 ? render_dsv41(a, req, &o)
              : f == CHAT_QWEN4 ? render_qwen4(a, req, &o)
                                : render_q(a, req, &o, f == CHAT_QWEN35 || f == CHAT_QWEN35_PY, f == CHAT_QWEN35_PY);
    if (!err) *out = str_n(arena_dup(a, o.ptr ? o.ptr : "", o.len + 1), o.len);
    buf_free(&o);
    return err;
}

Err chat_render(Arena *a, const JValue *req, Str *out) {
    Buf o = {0};
    Err err = render(a, req, &o);
    if (!err) *out = str_n(arena_dup(a, o.ptr ? o.ptr : "", o.len + 1), o.len);
    buf_free(&o);
    return err;
}

void chat_to_json(Buf *o, const JValue *v) {
    switch (v->kind) {
    case J_NULL: buf_adds(o, "null"); break;
    case J_BOOL: buf_adds(o, v->b ? "true" : "false"); break;
    case J_INTEGER: buf_printf(o, "%" PRId64, v->i); break;
    case J_FLOAT: {
        char tmp[512]; // "{d}" writes no exponent: up to ~330 digits for f64
        int n = fmt_f64(tmp, sizeof tmp, v->f);
        buf_add(o, tmp, MIN((size_t)n, sizeof tmp - 1));
        break;
    }
    case J_NUMBER_STRING: py_number(o, v); break; // as the template's tojson writes it after json.loads
    case J_STRING: chat_json_string(o, v->s); break;
    case J_ARRAY:
        buf_addc(o, '[');
        for (size_t i = 0; i < v->arr.len; i++) {
            if (i > 0) buf_adds(o, ", ");
            chat_to_json(o, v->arr.items[i]);
        }
        buf_addc(o, ']');
        break;
    case J_OBJECT:
        buf_addc(o, '{');
        for (size_t i = 0; i < v->obj.len; i++) {
            if (i > 0) buf_adds(o, ", ");
            chat_json_string(o, v->obj.items[i].key);
            buf_adds(o, ": ");
            chat_to_json(o, v->obj.items[i].val);
        }
        buf_addc(o, '}');
        break;
    }
}

// Length of the well-formed UTF-8 sequence at p[0..n) (Unicode Table 3-7), p[0] >= 0x80;
// 0 when ill-formed, with *bad the length of its maximal subpart (replaced by one U+FFFD).
static size_t utf8_seq(const uint8_t *p, size_t n, size_t *bad) {
    uint8_t b = p[0], lo = 0x80, hi = 0xBF;
    size_t need;
    if (b >= 0xC2 && b <= 0xDF) need = 1;
    else if (b >= 0xE0 && b <= 0xEF) {
        need = 2;
        if (b == 0xE0) lo = 0xA0;
        if (b == 0xED) hi = 0x9F;
    } else if (b >= 0xF0 && b <= 0xF4) {
        need = 3;
        if (b == 0xF0) lo = 0x90;
        if (b == 0xF4) hi = 0x8F;
    } else {
        *bad = 1;
        return 0;
    }
    for (size_t i = 1; i <= need; i++) {
        if (i >= n || p[i] < lo || p[i] > hi) {
            *bad = i;
            return 0;
        }
        lo = 0x80;
        hi = 0xBF;
    }
    return need + 1;
}

void chat_json_string(Buf *o, Str s) {
    buf_reserve(o, s.len + 2);
    buf_addc(o, '"');
    size_t run = 0; // start of the pending run of bytes written as they are
    for (size_t i = 0; i < s.len; i++) {
        uint8_t ch = (uint8_t)s.ptr[i];
        const char *esc = NULL;
        if (ch >= 0x80) {
            size_t bad = 0, n = utf8_seq((const uint8_t *)s.ptr + i, s.len - i, &bad);
            if (n > 0) {
                i += n - 1;
                continue;
            }
            buf_add(o, s.ptr + run, i - run);
            buf_adds(o, "\xef\xbf\xbd"); // U+FFFD
            i += bad - 1;
            run = i + 1;
            continue;
        }
        switch (ch) {
        case '"': esc = "\\\""; break;
        case '\\': esc = "\\\\"; break;
        case '\n': esc = "\\n"; break;
        case '\r': esc = "\\r"; break;
        case '\t': esc = "\\t"; break;
        case 0x08: esc = "\\b"; break;
        case 0x0c: esc = "\\f"; break;
        default:
            if (ch >= 0x20) continue;
        }
        buf_add(o, s.ptr + run, i - run);
        run = i + 1;
        if (esc) buf_adds(o, esc);
        else buf_printf(o, "\\u%04x", ch);
    }
    buf_add(o, s.ptr + run, s.len - run);
    buf_addc(o, '"');
}
