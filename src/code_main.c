// `saetta code` (see code.h): the command line, print and json modes, the interactive prompt,
// the agent loop and its retries, and the in-process engine (--pack).
// Adapted from pi (MIT, Copyright (c) 2025 Mario Zechner; github.com/earendil-works/pi v1.5.2,
// b4afddd): packages/agent/src/agent-loop.ts (runLoop, streamAssistantResponse,
// executeToolCalls*, failToolCallsFromTruncatedMessage, declareToolChanges),
// packages/coding-agent/src/main.ts (readPipedStdin, the app mode), cli/args.ts,
// cli/initial-message.ts, core/agent-session.ts (the system prompt delta, _prepareRetry,
// _handlePostAgentRun, _omitRecoveryAttempt), modes/print-mode.ts (signals), modes/json-event.ts,
// utils/shell.ts (killTrackedDetachedChildren), packages/ai/src/utils/transcript.ts
// (getCurrentSystemMessage, getToolStateChanges), utils/retry.ts (the retryable patterns).
#include "code.h"
#include "code_ahead.h"
#include "code_autocompact.h"
#include "code_cfg.h"
#include "code_durable.h"
#include "code_goal.h"
#include "code_plan.h"
#include "code_mcp.h"
#include "code_oai.h"
#include "code_pkg.h"
#include "code_res.h"
#include "code_rpc.h"
#include "code_share.h"
#include "code_subagent.h"
#include "code_sessions.h"
#include "code_tui.h"
#include "code_monitor.h"
#include "download.h"
#include "instance.h"
#include "model.h"
#include "server.h"

#include <ctype.h>
#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>
#include <mach-o/dyld.h>
#include <errno.h>
#include "fit.h"
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <sys/mount.h>
#include <sys/socket.h>
#include <sys/stat.h>

static const char *const default_tools[] = {"read", "bash", "edit", "write"};

typedef struct {
    const char *provider, *model, *thinking, *mode, *system_prompt, *tools, *pack, *ctx, *session;
    const char *kwargs;  // --default-chat-template-kwargs (with --pack)
    DownloadLoras loras; // --lora-modules and --lora (with --pack)
    bool print, cont, no_session, no_tools, no_skills, no_prompt_templates, no_mcp, subagents, recover;
    int approve; // --approve 1, --no-approve 0, else -1
    VEC(const char *) skills;
    VEC(const char *) prompt_templates; // --prompt-template
    VEC(const char *) prompts;
    VEC(const char *) append;
} Args;

typedef struct {
    Arena *a;
    CodeEnv env;
    CodeModel model;
    CodeSession *session;
    Arena *session_arena; // the arena of a session loaded after the start (/resume, /import), else NULL
    const char **tools;
    size_t ntools;
    const char **base_tools; // the built-in ones (--tools); tools adds the MCP tools (code_mcp.c)
    size_t nbase_tools;
    bool json;
    bool ui; // the interactive mode prints the stream as it arrives
    int64_t retry_attempt; // the retries of the current prompt so far (pi's _retryAttempt)
    JValue *new_messages; // this run's messages, for agent_end
    const char *pack;     // --pack as given (a download name or a folder), NULL over HTTP
    const char *ctx;      // --ctx (a joined session that takes the model over loads it with this)
    // --lora-modules with --pack: the adapters as given ("name=path"), their names and folders,
    // loaded with the model; the one the session runs on (its name; NULL: the base model, whose
    // id is base_id); --default-chat-template-kwargs
    const char *const *loras;
    size_t nloras;
    const char **lora_names, **lora_dirs;
    const char *lora_cur, *base_id, *want_model, *kwargs;
    bool interactive;     // the screen (only it shares a model it loads: code_share.c)
    const char *const *argv; // the command line after "code", for a restart on another model
    size_t argc;
    const JValue *call;   // the tool call running (for its partial results)
    // prefill ahead (code_ahead.h) while call runs: the round's results before it, and the length of
    // its output last handed on
    JValue *const *round_done;
    size_t round_ndone, ahead_len;
    // repetition guard (repeat_guard): the previous turn's assistant signature and how many turns
    // in a row it has repeated. A degenerate model (a small MoE on a long, self-similar context)
    // can fall into a fixed point and re-emit the same tool call forever; the guard stops the run
    // at the cap rather than feeding the identical output back in.
    Buf repeat_sig;
    int repeat_count;
    char *restart_provider, *restart_id; // set by the interactive mode: start again on this model
    CodeAutoCompact ac;   // automatic compaction (code_autocompact.c)
    bool deliver_queued;  // the run continues to deliver queued messages (agent.continue())
    // /goal (code_goal.c): the user message of the next run toward the goal, NULL for none;
    // subagents as the start configured them (a goal's runs offer the tool anyway)
    const char *goal_next;
    bool subagents_cfg;
    // the modes as the prompt started (a /plan or /goal typed during the run applies from the next
    // prompt), and that goal's generation (code_goal.h)
    bool plan_mode, goal_mode;
    uint64_t goal_gen;
    // plan mode (code_plan.c): submit_plan ran this turn, and the plan's file
    bool plan_done;
    const char *plan_path;
    // the rpc mode (code_rpc.c): the model's answers and the tools run without its lock, in an
    // arena of their own (the rpc thread uses a only under the lock)
    bool rpc;
    Arena *io;
    // a run resumed after a crash (code_durable.c): its open round's calls, and the assistant
    // message the turn loop starts from instead of a request
    DurRecovery *recover;
    JValue *resume_msg;
    // the interrupted run to resume when the interactive screen starts (Resume in its prompt)
    DurRecovery *pending;
    bool recovered; // the session is an interrupted run's, opened at start: drawn as a continued one
    // declareToolChanges: a declaration already precedes the next request (one per request), and
    // the tool names last declared (the system message is rebuilt only when they change)
    bool tools_declared;
    Buf tools_key;
} Run;

static double wall_ms(void) { return (double)(wall_ns() / 1000000); }

// ---- output --------------------------------------------------------------------------------------

static void emit(Run *r, JValue *ev) {
    if (r->rpc) {
        code_rpc_event(ev);
        return;
    }
    if (r->ui) {
        code_ui_event(ev);
        return;
    }
    if (!r->json) return;
    Buf b = {0};
    json_write(&b, ev);
    buf_addc(&b, '\n');
    fwrite(b.ptr, 1, b.len, stdout);
    fflush(stdout);
    buf_free(&b);
}

static JValue *ev_new(Arena *a, const char *type) {
    JValue *e = json_new(a, J_OBJECT);
    json_put(a, e, S("type"), json_string(a, str(type)));
    return e;
}

static void emit_message(Run *r, const char *type, const JValue *m) {
    JValue *e = ev_new(r->a, type);
    json_put(r->a, e, S("message"), (JValue *)m);
    emit(r, e);
}

// ---- arguments (cli/args.ts, the subset print mode needs) -----------------------------------------

static Err parse_args(Arena *a, const char *const *v, size_t n, Args *o) {
    for (size_t i = 0; i < n; i++) {
        const char *x = v[i];
        bool more = i + 1 < n;
        if (!strcmp(x, "--provider") && more) o->provider = v[++i];
        else if (!strcmp(x, "--model") && more) o->model = v[++i];
        else if (!strcmp(x, "--thinking") && more) o->thinking = v[++i];
        else if (!strcmp(x, "--mode") && more) o->mode = v[++i];
        else if (!strcmp(x, "--print") || !strcmp(x, "-p")) o->print = true;
        else if (!strcmp(x, "--continue") || !strcmp(x, "-c")) o->cont = true;
        else if (!strcmp(x, "--no-session")) o->no_session = true;
        else if (!strcmp(x, "--system-prompt") && more) o->system_prompt = v[++i];
        else if (!strcmp(x, "--append-system-prompt") && more) vec_push(&o->append, v[++i]);
        else if (!strcmp(x, "--tools") && more) o->tools = v[++i];
        else if (!strcmp(x, "--pack") && more) o->pack = v[++i];
        else if (!strcmp(x, "--ctx") && more) o->ctx = v[++i];
        else if (!strcmp(x, "--dspark")) setenv("SAETTA_DSPARK", "1", 1); // Inkling 2 Mini's drafter (inkling.c)
        else if (!strcmp(x, "--lora-modules")) TRY(download_lora_args(a, v, n, &i, &o->loras));
        else if (!strcmp(x, "--lora") && more) TRY(download_lora_add(a, v[++i], &o->loras));
        else if (!strcmp(x, "--default-chat-template-kwargs") && more) o->kwargs = v[++i];
        else if (!strcmp(x, "--session") && more) o->session = v[++i];
        else if (!strcmp(x, "--no-tools") || !strcmp(x, "-nt")) o->no_tools = true;
        else if (!strcmp(x, "--skill") && more) vec_push(&o->skills, v[++i]);
        else if (!strcmp(x, "--no-skills") || !strcmp(x, "-ns")) o->no_skills = true;
        else if (!strcmp(x, "--prompt-template") && more) vec_push(&o->prompt_templates, v[++i]);
        else if (!strcmp(x, "--no-prompt-templates") || !strcmp(x, "-np")) o->no_prompt_templates = true;
        else if (!strcmp(x, "--approve") || !strcmp(x, "-a")) o->approve = 1;
        else if (!strcmp(x, "--no-approve") || !strcmp(x, "-na")) o->approve = 0;
        else if (!strcmp(x, "--no-mcp")) o->no_mcp = true;
        else if (!strcmp(x, "--subagents")) o->subagents = true;
        else if (!strcmp(x, "--recover")) o->recover = true;
        else if (!strcmp(x, "--help") || !strcmp(x, "-h")) {
            printf("usage: saetta code [options] [prompt ...]\n"
                   "\n"
                   "Saetta Code, a coding agent compatible with pi 1.5.2: the same tools (read, bash,\n"
                   "edit, write; grep, find, ls with --tools), system prompt, AGENTS.md / CLAUDE.md files, skills and\n"
                   "session files, so pi and Saetta Code resume each other's sessions. It talks to saetta or any\n"
                   "OpenAI-compatible chat completions server named in pi's models.json ($PI_CODING_AGENT_DIR, else\n"
                   "~/.pi/agent). `saetta start code` starts the server and Saetta Code together.\n"
                   "\n"
                   "  -p, --print              answer the prompt and exit (text output)\n"
                   "  --mode json              print pi's JSON event stream\n"
                   "  --mode rpc               pi's rpc protocol: JSON commands on stdin, responses and events on stdout\n"
                   "  -c, --continue           continue the most recent session in this folder\n"
                   "  --session FILE           continue this session file\n"
                   "  --no-session             do not save the session\n"
                   "  --recover                resume the run a crash interrupted in this folder (or --session's):\n"
                   "                           read-only tools run again, the others are reported as interrupted\n"
                   "  --provider P --model M   the model (M may be provider/id and end in :thinking)\n"
                   "  --thinking LEVEL         off, minimal, low, medium, high, xhigh, max\n"
                   "  --tools a,b,c | --no-tools   the tool set\n"
                   "  --no-mcp                 no MCP servers (pi's mcp.json) and no MCP tools\n"
                   "  --subagents              offer the subagent tool: tasks handed to child agents that run in\n"
                   "                           parallel (also \"subagents\": true in settings.json)\n"
                   "  --system-prompt T, --append-system-prompt T   text or a file\n"
                   "  --skill PATH             load a skill file or folder (can be repeated)\n"
                   "  --no-skills, -ns         no skill discovery (--skill paths still load)\n"
                   "  --prompt-template PATH   load a prompt template file or folder (can be repeated)\n"
                   "  --no-prompt-templates, -np   no prompt template discovery\n"
                   "\n"
                   "Packages (pi's: npm, git or a local folder; skills, prompt templates and themes load,\n"
                   "extensions are listed, not run; pi shares the installs):\n"
                   "  saetta code install <source> [-l]   install and add to settings.json \"packages\"\n"
                   "  saetta code remove <source> [-l]    remove (alias: uninstall)\n"
                   "  saetta code update [source]         update installed packages\n"
                   "  saetta code list                    list configured packages\n"
                   "  --approve, -a            trust this project for the session (--no-approve, -na: do not)\n"
                   "  --pack P                 run the model in this process (a download name such as coder, or a\n"
                   "                           folder): no server, no HTTP; the requests are the same\n"
                   "  --ctx N                  with --pack: the context in tokens (default 204800, 1048576 for the\n"
                   "                           1M models, as saetta start; less when this Mac's memory holds less)\n"
                   "  --dspark                 with --pack inkling: speculative decoding with the DSpark drafter\n"
                   "                           (saetta download inkling-dspark; as SAETTA_DSPARK=1)\n"
                   "  --lora-modules name=path [name=path ...]   with --pack: LoRA adapters loaded with the model, as\n"
                   "                           saetta serve takes them (path: a folder, a download name such as 27b-pi,\n"
                   "                           or org/repo under ~/Models; also name=path,name=path; --lora name=path);\n"
                   "                           the session runs on the first, --model NAME picks another or the base\n"
                   "  --default-chat-template-kwargs JSON   with --pack: chat template values a request leaves out\n"
                   "                           ({\"enable_thinking\": false} also starts with thinking off)\n"
                   "\n"
                   "Without -p in a terminal it opens the interactive screen: Enter sends, Shift+Enter (or a\n"
                   "trailing \\) starts a new line, \"/\" lists the commands, \"@\" completes file names, Escape stops a\n"
                   "turn, Ctrl-C clears, Ctrl-C twice or Ctrl-D quits.\n");
            exit(0);
        } else if (x[0] == '-' && x[1]) {
            dbg("saetta code: unknown option %s\n", x);
            return "UnknownOption";
        } else vec_push(&o->prompts, x);
    }
    if (o->mode && strcmp(o->mode, "text") && strcmp(o->mode, "json") && strcmp(o->mode, "rpc")) return "UnknownMode";
    JValue *kw;
    if (o->kwargs && (json_parse(a, str(o->kwargs), true, &kw) || kw->kind != J_OBJECT)) {
        dbg("saetta code: --default-chat-template-kwargs wants a JSON object, got %s\n", o->kwargs);
        return "BadKwargs";
    }
    if ((o->loras.n || o->kwargs) && !o->pack) {
        dbg("saetta code: --lora-modules and --default-chat-template-kwargs go with the model in this process (--pack P),\n"
            "or to the server (saetta serve P --lora-modules ...)\n");
        return "UnknownOption";
    }
    if (o->thinking) {
        static const char *const levels[] = {"off", "minimal", "low", "medium", "high", "xhigh", "max"};
        bool ok = false;
        for (size_t k = 0; k < COUNT(levels); k++) ok |= !strcmp(o->thinking, levels[k]);
        if (!ok) {
            dbg("Invalid thinking level \"%s\". Valid values: off, minimal, low, medium, high, xhigh, max\n", o->thinking);
            return "BadThinkingLevel";
        }
    }
    return OK;
}

// ---- config: models.json, settings.json (core/model-config.ts, settings-manager.ts) --------------

static JValue *read_json(Arena *a, const char *path) {
    char *text;
    size_t len;
    if (read_file(path, (size_t)16 << 20, &text, &len)) return NULL;
    JValue *v = NULL;
    if (json_parse(a, str_n(text, len), true, &v)) v = NULL;
    free(text);
    return v;
}

static bool jbool(const JValue *v, bool dflt) { return json_is(v, J_BOOL) ? v->b : dflt; }

static uint64_t juint(const JValue *v, uint64_t dflt) { return json_is(v, J_INTEGER) && v->i >= 0 ? (uint64_t)v->i : dflt; }

// resolveConfigValue (resolve-config-value.ts): "$NAME" / "${NAME}" interpolated, "!command"
// run, the rest literal (code_cfg.c).
static const char *config_value(Arena *a, const char *v) { return cfg_resolve_value(a, v); }

static Err find_model(Run *r, const Args *args, const JValue *settings) {
    Arena *a = r->a;
    JValue *models = read_json(a, path_join(a, r->env.agent_dir, "models.json"));
    const JValue *providers = json_get(models, "providers");
    const char *want_p = args->provider ? args->provider : json_str(json_get(settings, "defaultProvider"));
    const char *want_m = args->model ? args->model : json_str(json_get(settings, "defaultModel"));
    const char *level_suffix = NULL;
    if (want_m) {
        // "provider/id" and ":thinking"
        const char *slash = strchr(want_m, '/');
        if (slash && !args->provider) {
            want_p = arena_strndup(a, want_m, (size_t)(slash - want_m));
            want_m = slash + 1;
        }
        const char *colon = strrchr(want_m, ':');
        if (colon) {
            level_suffix = colon + 1;
            want_m = arena_strndup(a, want_m, (size_t)(colon - want_m));
        }
    }
    if (!json_is(providers, J_OBJECT)) return "NoModels";
    for (size_t i = 0; i < providers->obj.len; i++) {
        const JMember *p = &providers->obj.items[i];
        if (want_p && !str_eqz(p->key, want_p)) continue;
        const JValue *list = json_get(p->val, "models");
        if (!json_is(list, J_ARRAY)) continue;
        for (size_t k = 0; k < list->arr.len; k++) {
            const JValue *m = list->arr.items[k];
            if (want_m && !str_eqz(json_strs(json_get(m, "id")), want_m)) continue;
            if (!str_eqz(json_strs(json_get(p->val, "api")), "openai-completions") &&
                !str_eqz(json_strs(json_get(m, "api")), "openai-completions"))
                return "UnsupportedApi"; // Saetta Code speaks OpenAI chat completions only
            const JValue *compat = json_get(p->val, "compat");
            CodeModel *cm = &r->model;
            cm->provider = str_z(a, p->key);
            cm->id = json_str(json_get(m, "id"));
            cm->name = json_str(json_get(m, "name"));
            cm->base_url = json_str(json_get(m, "baseUrl")) ? json_str(json_get(m, "baseUrl")) : json_str(json_get(p->val, "baseUrl"));
            cm->api_key = config_value(a, json_str(json_get(p->val, "apiKey")));
            cm->reasoning = jbool(json_get(m, "reasoning"), false);
            cm->context_window = juint(json_get(m, "contextWindow"), 128000);
            cm->max_tokens = juint(json_get(m, "maxTokens"), 16384);
            cm->compat = compat;
            cm->supports_developer_role = jbool(json_get(compat, "supportsDeveloperRole"), true);
            cm->supports_store = jbool(json_get(compat, "supportsStore"), true);
            cm->supports_reasoning_effort = jbool(json_get(compat, "supportsReasoningEffort"), true);
            cm->max_tokens_field = json_str(json_get(compat, "maxTokensField")) ? json_str(json_get(compat, "maxTokensField"))
                                                                                  : "max_completion_tokens";
            cm->thinking_format = json_str(json_get(compat, "thinkingFormat"));
            if (level_suffix) cm->thinking = level_suffix;
            return OK;
        }
    }
    return "NoModel";
}

// ---- the system message and tools (transcript.ts, agent-session.ts) -------------------------------

// getCurrentSystemMessage: every system message replayed into one.
static JValue *current_system(Arena *a, const JValue *messages) {
    JValue *sections = json_new(a, J_OBJECT);
    JValue *tools = json_new(a, J_ARRAY);
    Buf content = {0};
    const JValue *ts = NULL;
    for (size_t i = 0; messages && i < messages->arr.len; i++) {
        const JValue *m = messages->arr.items[i];
        if (!str_eqz(json_strs(json_get(m, "role")), "system")) continue;
        if (!ts) ts = json_get(m, "timestamp");
        Str text = json_strs(json_get(m, "content"));
        if (text.len) {
            if (content.len) buf_adds(&content, "\n\n");
            buf_addstr(&content, text);
        }
        const JValue *sec = json_get(m, "sections");
        for (size_t k = 0; sec && json_is(sec, J_OBJECT) && k < sec->obj.len; k++) {
            const JMember *s = &sec->obj.items[k];
            if (s->val->kind == J_NULL) {
                // Map.delete: remove, keeping the others' order
                for (size_t j = 0; j < sections->obj.len; j++)
                    if (str_eq(sections->obj.items[j].key, s->key)) {
                        memmove(&sections->obj.items[j], &sections->obj.items[j + 1], (sections->obj.len - j - 1) * sizeof(JMember));
                        sections->obj.len--;
                        break;
                    }
            } else json_put(a, sections, s->key, s->val);
        }
        const JValue *rm = json_get(m, "toolsRemoved");
        for (size_t k = 0; rm && json_is(rm, J_ARRAY) && k < rm->arr.len; k++) {
            Str name = json_strs(json_get(rm->arr.items[k], "name"));
            for (size_t j = 0; j < tools->arr.len; j++)
                if (str_eq(json_strs(json_get(tools->arr.items[j], "name")), name)) {
                    memmove(&tools->arr.items[j], &tools->arr.items[j + 1], (tools->arr.len - j - 1) * sizeof(JValue *));
                    tools->arr.len--;
                    break;
                }
        }
        const JValue *add = json_get(m, "toolsAdded");
        for (size_t k = 0; add && json_is(add, J_ARRAY) && k < add->arr.len; k++) {
            Str name = json_strs(json_get(add->arr.items[k], "name"));
            bool replaced = false;
            for (size_t j = 0; j < tools->arr.len && !replaced; j++)
                if (str_eq(json_strs(json_get(tools->arr.items[j], "name")), name)) {
                    tools->arr.items[j] = add->arr.items[k];
                    replaced = true;
                }
            if (!replaced) json_push(a, tools, add->arr.items[k]);
        }
    }
    if (!ts && tools->arr.len == 0) {
        buf_free(&content);
        return NULL;
    }
    JValue *s = json_new(a, J_OBJECT);
    json_put(a, s, S("role"), json_string(a, S("system")));
    json_put(a, s, S("content"), json_string(a, str_n(arena_strndup(a, content.ptr ? content.ptr : "", content.len), content.len)));
    if (sections->obj.len) json_put(a, s, S("sections"), sections);
    if (tools->arr.len) json_put(a, s, S("toolsAdded"), tools);
    json_put(a, s, S("timestamp"), ts ? (JValue *)ts : json_int(a, 0));
    buf_free(&content);
    return s;
}

// pi's tool declaration from an OpenAI tools entry: name, description, parameters,
// constrainedSampling for the tools that declare it.
static JValue *declaration(Arena *a, const JValue *oai) {
    const JValue *f = json_get(oai, "function");
    JValue *d = json_new(a, J_OBJECT);
    json_put(a, d, S("name"), (JValue *)json_get(f, "name"));
    json_put(a, d, S("description"), (JValue *)json_get(f, "description"));
    json_put(a, d, S("parameters"), (JValue *)json_get(f, "parameters"));
    // read, bash, edit and write prefer JSON-schema constrained sampling (their definitions in
    // core/tools/*.ts); grep, find and ls declare none
    Str name = json_strs(json_get(f, "name"));
    if (str_eqz(name, "read") || str_eqz(name, "bash") || str_eqz(name, "edit") || str_eqz(name, "write")) {
        JValue *cs = json_new(a, J_OBJECT);
        json_put(a, cs, S("type"), json_string(a, S("json_schema")));
        json_put(a, cs, S("strict"), json_string(a, S("prefer")));
        json_put(a, d, S("constrainedSampling"), cs);
    }
    return d;
}

// The system message to add before this prompt, or NULL when the transcript already has it
// (diffSystemPromptSections and the tool declarations; with sections false, the tool
// declarations only: the agent loop's declareToolChanges before a later turn's request).
static Err pending_system(Run *r, const JValue *messages, bool sections, JValue **out) {
    Arena *a = r->a;
    *out = NULL;
    JValue *want;
    TRY(code_system_message(a, &r->env, r->tools, r->ntools, &want));
    const JValue *cur = current_system(a, messages);
    const JValue *prev = cur ? json_get(cur, "sections") : NULL;
    const JValue *now = json_get(want, "sections");
    JValue *patch = json_new(a, J_OBJECT);
    for (size_t i = 0; sections && now && i < now->obj.len; i++) {
        const JMember *m = &now->obj.items[i];
        const JValue *p = prev ? json_get(prev, str_z(a, m->key)) : NULL;
        if (!p || !str_eq(json_strs(p), json_strs(m->val))) json_put(a, patch, m->key, m->val);
    }
    for (size_t i = 0; sections && prev && i < prev->obj.len; i++)
        if (!now || !json_get(now, str_z(a, prev->obj.items[i].key))) json_put(a, patch, prev->obj.items[i].key, json_new(a, J_NULL));
    // tools (getToolStateChanges): the run's declarations the transcript lacks or holds
    // differently are added; the transcript's tools this run lacks or declares differently are
    // removed, by name
    JValue *schemas = code_tool_schemas(a, r->tools, r->ntools);
    const JValue *have = cur ? json_get(cur, "toolsAdded") : NULL;
    JValue *added = json_new(a, J_ARRAY), *removed = json_new(a, J_ARRAY);
    JValue **want_d = arena_alloc(a, (schemas->arr.len + 1) * sizeof *want_d);
    for (size_t i = 0; i < schemas->arr.len; i++) want_d[i] = declaration(a, schemas->arr.items[i]);
    Buf x = {0}, y = {0};
    for (size_t i = 0; i < schemas->arr.len; i++) {
        x.len = 0;
        json_write(&x, want_d[i]);
        bool same = false;
        for (size_t k = 0; have && k < have->arr.len && !same; k++) {
            y.len = 0;
            json_write(&y, have->arr.items[k]);
            same = str_eq(buf_str(&x), buf_str(&y));
        }
        if (!same) json_push(a, added, want_d[i]);
    }
    for (size_t k = 0; have && k < have->arr.len; k++) {
        y.len = 0;
        json_write(&y, have->arr.items[k]);
        bool same = false;
        for (size_t i = 0; i < schemas->arr.len && !same; i++) {
            x.len = 0;
            json_write(&x, want_d[i]);
            same = str_eq(buf_str(&x), buf_str(&y));
        }
        if (!same) {
            JValue *n = json_new(a, J_OBJECT);
            json_put(a, n, S("name"), (JValue *)json_get(have->arr.items[k], "name"));
            json_push(a, removed, n);
        }
    }
    buf_free(&x);
    buf_free(&y);
    if (patch->obj.len == 0 && added->arr.len == 0 && removed->arr.len == 0) return OK;
    JValue *s = json_new(a, J_OBJECT);
    json_put(a, s, S("role"), json_string(a, S("system")));
    json_put(a, s, S("content"), json_string(a, S("")));
    if (patch->obj.len) json_put(a, s, S("sections"), patch);
    json_put(a, s, S("timestamp"), json_int(a, (int64_t)wall_ms()));
    if (added->arr.len) json_put(a, s, S("toolsAdded"), added);
    if (removed->arr.len) json_put(a, s, S("toolsRemoved"), removed);
    *out = s;
    return OK;
}

// The OpenAI tools for the tools the transcript declares, in declaration order.
static JValue *current_tools(Arena *a, const JValue *system) {
    const JValue *decl = system ? json_get(system, "toolsAdded") : NULL;
    size_t n = decl && json_is(decl, J_ARRAY) ? decl->arr.len : 0;
    const char **names = arena_alloc(a, (n + 1) * sizeof *names);
    for (size_t i = 0; i < n; i++) names[i] = json_str(json_get(decl->arr.items[i], "name"));
    return code_tool_schemas(a, names, n);
}

// ---- the agent loop (agent-loop.ts runLoop, streamAssistantResponse, executeToolCalls) ------------

static Err add_message(Run *r, JValue *m) {
    code_autocompact_observe(&r->ac, m);
    emit_message(r, "message_start", m);
    emit_message(r, "message_end", m);
    json_push(r->a, r->new_messages, m);
    return code_session_append(r->session, "message", ({
                                   JValue *f = json_new(r->a, J_OBJECT);
                                   json_put(r->a, f, S("message"), m);
                                   f;
                               }));
}

typedef struct {
    Run *r;
    bool started;
} Stream;

// ---- the interactive mode's state ------------------------------------------------------------------

const char *code_version = "dev";

static volatile int g_abort;

// pi's message_update, as json mode prints it: usage, and the event without its partial
// (toolcall_start gains the call's id and name).
static void on_event_locked(void *ctx, const JValue *event, const JValue *partial) {
    Stream *st = ctx;
    Run *r = st->r;
    Arena *a = r->a;
    Str type = json_strs(json_get(event, "type"));
    if (str_eqz(type, "start")) {
        st->started = true;
        emit_message(r, "message_start", partial);
        return;
    }
    if (str_eqz(type, "done") || str_eqz(type, "error")) return;
    // the interactive mode: the deltas go into the UI's ring as they are (no JSON, no allocation:
    // the per-token path); the UI rebuilds the partial message. The *_end events carry nothing
    // it shows (the final message comes with message_end).
    if (r->ui) {
        const JValue *idx = json_get(event, "contentIndex");
        long k = -1;
        if (json_is(idx, J_INTEGER)) k = (long)idx->i;
        else if (json_is(idx, J_FLOAT)) k = (long)idx->f;
        else if (json_is(idx, J_NUMBER_STRING)) {
            k = 0;
            for (size_t i = 0; i < idx->s.len && idx->s.ptr[i] >= '0' && idx->s.ptr[i] <= '9'; i++) k = k * 10 + (idx->s.ptr[i] - '0');
        }
        Str delta = json_strs(json_get(event, "delta"));
        if (str_eqz(type, "text_start")) code_ui_stream(UI_S_TEXT_START, (int)k, S(""), S(""));
        else if (str_eqz(type, "text_delta")) code_ui_stream(UI_S_TEXT, (int)k, delta, S(""));
        else if (str_eqz(type, "thinking_start")) code_ui_stream(UI_S_THINK_START, (int)k, S(""), S(""));
        else if (str_eqz(type, "thinking_delta")) code_ui_stream(UI_S_THINK, (int)k, delta, S(""));
        else if (str_eqz(type, "toolcall_start")) {
            const JValue *content = json_get(partial, "content");
            const JValue *tc = k >= 0 && json_is(content, J_ARRAY) && (size_t)k < content->arr.len ? content->arr.items[k] : NULL;
            code_ui_stream(UI_S_TOOL_START, (int)k, json_strs(json_get(tc, "id")), json_strs(json_get(tc, "name")));
        } else if (str_eqz(type, "toolcall_delta")) code_ui_stream(UI_S_TOOL_ARGS, (int)k, delta, S(""));
        return;
    }
    JValue *e = ev_new(a, "message_update");
    json_put(a, e, S("usage"), (JValue *)json_get(partial, "usage"));
    JValue *ame = json_new(a, J_OBJECT);
    for (size_t i = 0; i < event->obj.len; i++)
        if (!str_eqz(event->obj.items[i].key, "partial")) json_put(a, ame, event->obj.items[i].key, event->obj.items[i].val);
    if (str_eqz(type, "toolcall_start")) {
        const JValue *idx = json_get(event, "contentIndex");
        const JValue *content = json_get(partial, "content");
        // the client writes numbers as JavaScript does (J_NUMBER_STRING)
        long k = json_is(idx, J_INTEGER) ? (long)idx->i : json_is(idx, J_NUMBER_STRING) ? strtol(str_z(a, idx->s), NULL, 10) : -1;
        const JValue *tc = k >= 0 && content && (size_t)k < content->arr.len ? content->arr.items[k] : NULL;
        json_put(a, ame, S("id"), tc ? (JValue *)json_get(tc, "id") : json_string(a, S("")));
        json_put(a, ame, S("toolName"), tc ? (JValue *)json_get(tc, "name") : json_string(a, S("")));
    }
    json_put(a, e, S("assistantMessageEvent"), ame);
    emit(r, e);
}

// The rpc mode: the stream's events arrive while the run has let its lock go (code_rpc.h).
static void on_event(void *ctx, const JValue *event, const JValue *partial) {
    Run *r = ((Stream *)ctx)->r;
    if (r->rpc) code_rpc_lock();
    on_event_locked(ctx, event, partial);
    if (r->rpc) code_rpc_unlock();
}

static const char *level_of(const Run *r) { return r->model.thinking ? r->model.thinking : "off"; }

// A joined session's request that found no holder (code_share.c): the connection refused or cut,
// and the holder no longer there (a reset with the same holder still answering is transient: the
// retries resend it).
static bool share_lost(const CodeModel *model, const JValue *msg) {
    if (!code_share_joined() || !str_eqz(json_strs(json_get(msg, "stopReason")), "error")) return false;
    Str m = json_strs(json_get(msg, "errorMessage"));
    return (str_starts(m, S("Connection error")) || str_starts(m, S("terminated"))) && code_share_verify(model) == 0;
}

static Err open_engine(Arena *a, Run *r, const char *arg, const char *ctx, bool splash, bool interactive);

// The model's holder is gone: for up to 30 s (backing off), join whoever holds it now (another
// session may have taken it over), else load it in this process; a takeover lost to another
// session (EngineBusy) tries again and then joins the winner.
static bool g_share_recovering;
static uint64_t g_share_deadline;
static bool share_recover(Run *r) {
    // the strings of a model joined now: an arena of its own, which the rpc thread never uses
    static Arena joined_arena;
    const uint64_t deadline = now_ns() + 30ull * 1000000000ull; // everything, the waits for a holder too
    int delay = 200;
    bool ok = false;
    g_share_recovering = true;
    g_share_deadline = deadline;
    // every wait for a holder, here and in open_engine's join, lets the rpc lock go: the rpc
    // commands go on meanwhile
    if (r->rpc) code_share_set_wait_hooks(code_rpc_unlock, code_rpc_lock);
    while (!ok && now_ns() < deadline && !(r->env.abort && *r->env.abort)) {
        CodeModel m = r->model;
        int j = code_share_rejoin(&joined_arena, &m, deadline, r->env.abort); // its waits let the rpc lock go
        if (j > 0) {
            m.thinking = r->model.thinking; // as the rpc mode may have set it meanwhile
            r->model = m;
            ok = true;
            break;
        }
        if (j < 0) break; // refused (another pack, a holder that keeps the model, Esc): said once, no retry
        dbg("saetta code: the session that held the model exited; loading it here\n");
        if (r->nloras) r->want_model = r->lora_cur ? r->lora_cur : r->base_id; // the same model again
        Err e = open_engine(r->a, r, r->pack, r->ctx, false, r->interactive);
        if (!e) ok = true;
        else if (strcmp(e, "EngineBusy")) break;
        else { // another session is taking it: join it once it is ready
            if (r->rpc) code_rpc_unlock();
            struct timespec ts = {delay / 1000, (long)(delay % 1000) * 1000000L};
            nanosleep(&ts, NULL);
            if (r->rpc) code_rpc_lock();
            delay = MIN(delay * 2, 2000);
        }
    }
    g_share_recovering = false;
    code_share_set_wait_hooks(NULL, NULL);
    if (ok) dbg("saetta code: the model is back (%s)\n", r->model.base_url);
    return ok;
}

// ---- edit match (SAETTA_EDIT_MATCH=1; saetta's engine: in process or over the share socket) ---

// A file over this is not offered (the engine would refuse an oldText past the part it was given);
// nor files past the total.
#define EDIT_MATCH_FILE_MAX ((size_t)256 << 10)
#define EDIT_MATCH_TOTAL_MAX ((size_t)1 << 20)

static bool edit_match_on(void) {
    const char *v = getenv("SAETTA_EDIT_MATCH");
    return v && v[0] && v[0] != '0';
}

static bool has_tool(const JValue *tools, const char *name) {
    for (size_t i = 0; json_is(tools, J_ARRAY) && i < tools->arr.len; i++) {
        const JValue *t = tools->arr.items[i], *f = json_get(t, "function");
        if (str_eqz(json_strs(json_get(f ? f : t, "name")), name)) return true;
    }
    return false;
}

// "saetta_edit_match" for a request on conv (src/grammar.h grammar_edit_files): the files the
// session's read, edit and write calls succeeded on, as they are on disk now (the edit tool's
// view of them), so the engine holds an edit's oldText to text that is in its file. NULL: none.
static JValue *edit_match_spec(Arena *a, const Run *r, const JValue *conv) {
    JValue *files = json_new(a, J_ARRAY);
    VecStr seen = {0};
    size_t total = 0;
    for (size_t i = 0; json_is(conv, J_ARRAY) && i < conv->arr.len; i++) {
        const JValue *m = conv->arr.items[i], *ct = json_get(m, "content");
        if (!str_eqz(json_strs(json_get(m, "role")), "assistant")) continue;
        for (size_t k = 0; json_is(ct, J_ARRAY) && k < ct->arr.len; k++) {
            const JValue *b = ct->arr.items[k];
            Str name = json_strs(json_get(b, "name"));
            if (!str_eqz(json_strs(json_get(b, "type")), "toolCall") ||
                !(str_eqz(name, "read") || str_eqz(name, "edit") || str_eqz(name, "write")))
                continue;
            Str id = json_strs(json_get(b, "id")), p = json_strs(json_get(json_get(b, "arguments"), "path"));
            if (!id.len || !p.len) continue;
            bool ok = false;
            for (size_t j = i + 1; j < conv->arr.len && !ok; j++) {
                const JValue *t = conv->arr.items[j];
                ok = str_eqz(json_strs(json_get(t, "role")), "toolResult") && str_eq(json_strs(json_get(t, "toolCallId")), id) &&
                     !jbool(json_get(t, "isError"), false);
            }
            if (!ok) continue;
            // the edit tool's resolution of the path (the engine resolves the edit's path the same way)
            char *abs = code_tools_path(a, &r->env, p, false);
            bool dup = false;
            for (size_t q = 0; q < seen.len && !dup; q++) dup = str_eqz(seen.ptr[q], abs);
            if (dup) continue;
            vec_push(&seen, str(abs));
            Str text;
            if (!code_tools_edit_text(a, abs, EDIT_MATCH_FILE_MAX, &text) || !text.len || total + text.len > EDIT_MATCH_TOTAL_MAX) continue;
            total += text.len;
            JValue *f = json_new(a, J_OBJECT);
            json_put(a, f, S("path"), json_string(a, str(abs)));
            json_put(a, f, S("text"), json_string(a, text));
            json_push(a, files, f);
        }
    }
    vec_free(&seen);
    if (files->arr.len == 0) return NULL;
    JValue *spec = json_new(a, J_OBJECT);
    json_put(a, spec, S("cwd"), json_string(a, str(r->env.cwd)));
    json_put(a, spec, S("home"), json_string(a, str(r->env.home ? r->env.home : "")));
    json_put(a, spec, S("files"), files);
    return spec;
}

// ---- per-turn effort (SAETTA_EFFORT=auto; saetta's engine: in process or over the share socket) --

// The reasoning budget of the next request (src/server.h thinking_token_budget): after tool results
// that all succeeded, SAETTA_EFFORT_BUDGET tokens (default 0: no reasoning); a turn the user starts
// and one after a tool error (a failed edit, a malformed call, a failing command) reason in full.
// A tool call the model repeats word for word since the user's last message also gets a turn in full:
// a command that exits 0 but shows the same failure (a test printing mismatches) would otherwise be
// called again and again with no reasoning in between, a loop greedy decoding never leaves.
// On by default (user decision 2026-11-28); SAETTA_EFFORT=off or 0: every turn reasons in full (pi's behaviour).
static void call_key(Buf *b, const JValue *call) {
    b->len = 0;
    buf_addstr(b, json_strs(json_get(call, "name")));
    buf_addc(b, '\n');
    const JValue *args = json_get(call, "arguments");
    if (args) json_write(b, args);
}

// The text parts of a message's content, joined (a tool result's output).
static void result_text(const JValue *msg, Buf *out) {
    out->len = 0;
    const JValue *c = json_get(msg, "content");
    for (size_t i = 0; json_is(c, J_ARRAY) && i < c->arr.len; i++)
        if (str_eqz(json_strs(json_get(c->arr.items[i], "type")), "text")) buf_addstr(out, json_strs(json_get(c->arr.items[i], "text")));
}

// true when the tool call call (same name and arguments) occurs in an assistant message of
// conv[0 .. at) after the last user message, one that did not end in an error or an abort (those
// never reach the prompt). With result, only when that earlier call's result had the same text:
// the call ran before and gave the same output, nothing in between changed it.
bool code_call_repeats(const JValue *conv, size_t at, const JValue *call, const JValue *result) {
    if (!json_is(conv, J_ARRAY) || at > conv->arr.len) return false;
    Buf k = {0}, o = {0}, now = {0}, then = {0};
    call_key(&k, call);
    if (result) result_text(result, &now);
    bool rep = false;
    for (size_t j = at; j > 0 && !rep; j--) {
        const JValue *m = conv->arr.items[j - 1];
        Str role = json_strs(json_get(m, "role"));
        if (str_eqz(role, "user")) break;
        const JValue *mc = json_get(m, "content");
        if (!str_eqz(role, "assistant") || !json_is(mc, J_ARRAY)) continue;
        Str stop = json_strs(json_get(m, "stopReason"));
        if (str_eqz(stop, "error") || str_eqz(stop, "aborted")) continue;
        for (size_t q = 0; q < mc->arr.len && !rep; q++) {
            const JValue *tc = mc->arr.items[q];
            if (!str_eqz(json_strs(json_get(tc, "type")), "toolCall")) continue;
            call_key(&o, tc);
            if (!(o.len == k.len && memcmp(o.ptr, k.ptr, k.len) == 0)) continue;
            if (!result) {
                rep = true;
                break;
            }
            // its result: the toolResult naming its id, between it and conv[at]
            Str id = json_strs(json_get(tc, "id"));
            for (size_t x = j; x < at && !rep; x++) {
                const JValue *r = conv->arr.items[x];
                if (!str_eqz(json_strs(json_get(r, "role")), "toolResult") || !str_eq(json_strs(json_get(r, "toolCallId")), id)) continue;
                if (jbool(json_get(r, "isError"), false)) break;
                result_text(r, &then);
                rep = then.len == now.len && memcmp(then.ptr, now.ptr, now.len) == 0;
                break;
            }
        }
    }
    buf_free(&k);
    buf_free(&o);
    buf_free(&now);
    buf_free(&then);
    return rep;
}

// true when a tool call of the assistant message conv[at] occurs, same name and arguments, in an
// earlier assistant message after the last user message
static bool repeats_call(const JValue *conv, size_t at) {
    const JValue *calls = json_get(conv->arr.items[at], "content");
    if (!json_is(calls, J_ARRAY)) return false;
    for (size_t i = 0; i < calls->arr.len; i++)
        if (str_eqz(json_strs(json_get(calls->arr.items[i], "type")), "toolCall") && code_call_repeats(conv, at, calls->arr.items[i], NULL))
            return true;
    return false;
}

// The note a repeated call's result carries (code_repeat_note). On a Qwen4-35B-A3B session that
// re-ran one sed command 111 times, the prompt at the third identical call, sampled again, re-ran it
// 13 times out of 13 without the note (with or without reasoning, presence penalty 0 or 1.5); with
// the note and the full reasoning effort_budget gives a repeated call, the model reasoned and took a
// different step 3 times out of 3.
static const char repeat_note[] = "\n\n[Saetta Code: this exact call already ran earlier in this task and returned this same output. "
                                  "Running it again will not give new information: take a different step.]";

// Appends the note to a tool result message's text (its last text part, or a new one).
void code_repeat_note(Arena *a, JValue *result) {
    JValue *content = (JValue *)json_get(result, "content");
    if (!json_is(content, J_ARRAY)) return;
    for (size_t i = content->arr.len; i > 0; i--) {
        JValue *part = content->arr.items[i - 1];
        if (!str_eqz(json_strs(json_get(part, "type")), "text")) continue;
        Str t = json_strs(json_get(part, "text"));
        json_put(a, part, S("text"), json_string(a, str(arena_printf(a, "%.*s%s", (int)t.len, t.ptr, repeat_note))));
        return;
    }
    JValue *part = json_new(a, J_OBJECT);
    json_put(a, part, S("type"), json_string(a, S("text")));
    json_put(a, part, S("text"), json_string(a, str(repeat_note + 2)));
    json_push(a, content, part);
}

// The models per-turn effort is on for by default: those it was measured on without a loss
// (Qwen3.8-Flash-Next Coder, 30 coding tasks). Qwen4-35B-A3B under it stopped reasoning almost
// altogether in long sessions (1 to 16% of turns), then re-ran one call for good, reasoning allowed
// or not: other models reason in full unless SAETTA_EFFORT=auto asks.
bool code_effort_default(const char *model_id) { return model_id && !strcmp(model_id, "qwen3.8-flash-next"); }

static bool effort_budget(const JValue *conv, const char *model_id, size_t *budget) {
    const char *v = getenv("SAETTA_EFFORT");
    if (v && (!strcmp(v, "off") || !strcmp(v, "0"))) return false;
    if (!(v && !strcmp(v, "auto")) && !code_effort_default(model_id)) return false;
    if (!json_is(conv, J_ARRAY) || conv->arr.len == 0) return false;
    size_t k = conv->arr.len;
    if (!str_eqz(json_strs(json_get(conv->arr.items[k - 1], "role")), "toolResult")) return false;
    for (; k > 0 && str_eqz(json_strs(json_get(conv->arr.items[k - 1], "role")), "toolResult"); k--)
        if (jbool(json_get(conv->arr.items[k - 1], "isError"), false)) return false;
    if (k > 0 && str_eqz(json_strs(json_get(conv->arr.items[k - 1], "role")), "assistant") && repeats_call(conv, k - 1)) return false;
    // digits only (anything else is 0: no reasoning), at most 1 << 20
    const char *b = getenv("SAETTA_EFFORT_BUDGET");
    size_t n = 0;
    for (const char *p = b ? b : ""; *p; p++) {
        if (*p < '0' || *p > '9') {
            n = 0;
            break;
        }
        n = MIN(n * 10 + (size_t)(*p - '0'), (size_t)1 << 20);
    }
    *budget = n;
    return true;
}

static Err stream_assistant(Run *r, JValue **out) {
    Arena *a = r->a;
    const JValue *all = code_session_messages(r->session);
    JValue *system = current_system(a, all);
    JValue *conv = json_new(a, J_ARRAY);
    for (size_t i = 0; i < all->arr.len; i++)
        if (!str_eqz(json_strs(json_get(all->arr.items[i], "role")), "system")) json_push(a, conv, all->arr.items[i]);
    Buf body = {0};
    // with subagents on, the engine keeps a checkpoint where the children's prompts leave this one
    // (SAETTA_FORK_POINT=0: not asked for)
    CodeModel bm = r->model;
    const char *fpv = getenv("SAETTA_FORK_POINT");
    bm.fork_point = code_subagent_enabled() && !(fpv && fpv[0] == '0');
    const JValue *tools = current_tools(a, system);
    // Saetta Code's own request fields (saetta's engine only), in an arena of this request (the run's
    // arena lives as long as the run: the files' texts would pile up there turn after turn)
    Arena xa = {0};
    JValue *extra = json_new(&xa, J_OBJECT);
    if (edit_match_on() && (bm.engine || bm.sock) && has_tool(tools, "edit")) {
        JValue *spec = edit_match_spec(&xa, r, conv);
        if (spec) json_put(&xa, extra, S("saetta_edit_match"), spec);
    }
    size_t budget;
    if ((bm.engine || bm.sock) && bm.reasoning && bm.thinking && strcmp(bm.thinking, "off") && effort_budget(conv, bm.id, &budget))
        json_put(&xa, extra, S("thinking_token_budget"), json_int(&xa, (int64_t)budget));
    if (extra->obj.len) bm.extra = extra;
    Err be = code_oai_body(a, &bm, system, conv, tools, &body);
    arena_reset(&xa);
    TRY(be);
    code_durable_request(code_session_leaf(r->session), buf_str(&body));
    Stream st = {.r = r};
    CodeSink sink = {.on_event = on_event, .ctx = &st};
    r->env.now_ms = wall_ms();
    JValue *msg;
    Err e;
    if (r->rpc) { // the answer streams without the lock, on copies the rpc thread cannot change
        CodeModel m = r->model;
        CodeEnv env = r->env;
        code_rpc_unlock();
        e = code_oai_complete(r->io, &m, &env, buf_str(&body), &sink, &msg);
        code_rpc_lock();
    } else e = code_oai_complete(a, &r->model, &r->env, buf_str(&body), &sink, &msg);
    if (!e && share_lost(&r->model, msg)) {
        // the session that held the model exited: join the next holder or load the model here,
        // then send the request once more when nothing of the answer was shown yet (else the
        // error stays, and the retry sends it to the model's new place)
        bool back = share_recover(r);
        if (back && !st.started) {
            if (r->rpc) {
                CodeModel m = r->model;
                CodeEnv env = r->env;
                code_rpc_unlock();
                e = code_oai_complete(r->io, &m, &env, buf_str(&body), &sink, &msg);
                code_rpc_lock();
            } else e = code_oai_complete(a, &r->model, &r->env, buf_str(&body), &sink, &msg);
        }
        if (!e && !back)
            json_put(a, msg, S("errorMessage"), json_string(a, S("The session that held the model exited; restart to load it here")));
    }
    buf_free(&body);
    TRY(e);
    json_put(a, msg, S("thinkingLevel"), json_string(a, str(level_of(r))));
    code_autocompact_observe(&r->ac, msg);
    CodeGenStats gen;
    if (r->ui && !r->rpc && code_oai_last_gen(&gen)) { // the footer's tok/s (the interactive mode's own event)
        JValue *ev = ev_new(a, "ui_gen");
        const char *keys[] = {"genTokens", "genMs", "promptTokens", "promptMs"};
        double vals[] = {gen.gen_tokens, gen.gen_ms, gen.prompt_tokens, gen.prompt_ms};
        for (size_t i = 0; i < COUNT(keys); i++) {
            JValue *v = json_new(a, J_FLOAT);
            v->f = vals[i];
            json_put(a, ev, str(keys[i]), v);
        }
        emit(r, ev);
    }
    if (!st.started) emit_message(r, "message_start", msg);
    emit_message(r, "message_end", msg);
    // a successful answer ends the retries at once (AgentSession._handleAgentEvent)
    if (r->retry_attempt > 0 && !str_eqz(json_strs(json_get(msg, "stopReason")), "error")) {
        JValue *end = ev_new(a, "auto_retry_end");
        json_put(a, end, S("success"), json_bool(a, true));
        json_put(a, end, S("attempt"), json_int(a, r->retry_attempt));
        emit(r, end);
        r->retry_attempt = 0;
    }
    json_push(a, r->new_messages, msg);
    JValue *f = json_new(a, J_OBJECT);
    json_put(a, f, S("message"), msg);
    TRY(code_session_append(r->session, "message", f));
    *out = msg;
    return OK;
}

// The part of the edit tool's prepareArguments (edit.ts prepareEditArguments) that rewrites the
// call's own arguments object in place: edits sent as a JSON string, or a single edit object,
// become an array. pi's session line was written before, so the file keeps the original while
// later requests of this process send the rewritten call; a resumed session sends the original.
static bool single_edit(const JValue *v) {
    return json_is(v, J_OBJECT) && json_is(json_get(v, "oldText"), J_STRING) && json_is(json_get(v, "newText"), J_STRING);
}

static void prepare_edit_in_place(Arena *a, const JValue *call) {
    if (!str_eqz(json_strs(json_get(call, "name")), "edit")) return;
    JValue *args = (JValue *)json_get(call, "arguments");
    if (!json_is(args, J_OBJECT)) return;
    JValue *edits = (JValue *)json_get(args, "edits");
    JValue *repl = NULL;
    if (json_is(edits, J_STRING)) {
        char *err = NULL;
        JValue *parsed = code_oai_js_parse(a, edits->s, &err);
        if (parsed && json_is(parsed, J_ARRAY)) repl = parsed;
        else if (parsed && single_edit(parsed)) {
            repl = json_new(a, J_ARRAY);
            json_push(a, repl, parsed);
        }
    } else if (single_edit(edits)) {
        repl = json_new(a, J_ARRAY);
        json_push(a, repl, edits);
    }
    if (repl) json_put(a, args, S("edits"), repl);
}

static void emit_tool_end(Run *r, const JValue *call, JValue *msg, JValue *raw) {
    Arena *a = r->a;
    JValue *e = ev_new(a, "tool_execution_end");
    json_put(a, e, S("toolCallId"), (JValue *)json_get(call, "id"));
    json_put(a, e, S("toolName"), (JValue *)json_get(call, "name"));
    json_put(a, e, S("result"), raw ? raw : json_new(a, J_OBJECT));
    json_put(a, e, S("isError"), (JValue *)json_get(msg, "isError"));
    const JValue *d = json_get(msg, "durationMs");
    if (d) json_put(a, e, S("durationMs"), (JValue *)d);
    emit(r, e);
}

// createErrorToolResult + createToolResultMessage for a call that is not run.
static void error_result(Arena *a, const JValue *call, const char *text, JValue **msg, JValue **raw) {
    JValue *content = json_new(a, J_ARRAY);
    JValue *block = json_new(a, J_OBJECT);
    json_put(a, block, S("type"), json_string(a, S("text")));
    json_put(a, block, S("text"), json_string(a, str(text)));
    json_push(a, content, block);
    *raw = json_new(a, J_OBJECT);
    json_put(a, *raw, S("content"), content);
    json_put(a, *raw, S("details"), json_new(a, J_OBJECT));
    JValue *m = json_new(a, J_OBJECT);
    json_put(a, m, S("role"), json_string(a, S("toolResult")));
    json_put(a, m, S("toolCallId"), (JValue *)json_get(call, "id"));
    json_put(a, m, S("toolName"), (JValue *)json_get(call, "name"));
    json_put(a, m, S("content"), content);
    json_put(a, m, S("details"), json_new(a, J_OBJECT));
    json_put(a, m, S("isError"), json_bool(a, true));
    json_put(a, m, S("timestamp"), json_int(a, (int64_t)wall_ms()));
    *msg = m;
}

// ---- prefill ahead of the request (code_ahead.h; in process only) --------------------------------

static CodeAhead *g_ahead;
static Engine *g_ahead_engine;

// The next request as far as it is known goes to the reader: the session's messages, the round's
// finished results done[0..ndone), and growing, the result being produced (its tool_call_id is the
// one the engine treats as still growing). Built as stream_assistant builds the request.
static void ahead_post(Run *r, JValue *const *done, size_t ndone, const JValue *growing) {
    Engine *e = r->model.engine;
    if (!e || !r->env.session_id) return;
    if (g_ahead_engine != e) {
        code_ahead_free(g_ahead);
        g_ahead = code_ahead_new(e);
        g_ahead_engine = e;
    }
    const char *id = json_str(json_get(growing, "toolCallId"));
    if (!g_ahead || !id) return;
    Arena t = {0};
    const JValue *all = code_session_messages(r->session);
    JValue *system = current_system(&t, all);
    JValue *conv = json_new(&t, J_ARRAY);
    for (size_t i = 0; i < all->arr.len; i++)
        if (!str_eqz(json_strs(json_get(all->arr.items[i], "role")), "system")) json_push(&t, conv, all->arr.items[i]);
    for (size_t i = 0; i < ndone; i++)
        if (done[i]) json_push(&t, conv, done[i]);
    json_push(&t, conv, (JValue *)growing);
    Buf body = {0};
    if (!code_oai_body(&t, &r->model, system, conv, current_tools(&t, system), &body))
        code_ahead_post(g_ahead, buf_str(&body), r->env.session_id, id);
    buf_free(&body);
    arena_reset(&t);
}

// ---- speculation fed by the agent (server_engine_feed; in process only) -----------------------

// A file over this is fed by its head (the engine keeps a text's first 65,536 tokens anyway).
#define FEED_FILE_MAX ((size_t)256 << 10)
// The session whose files the engine was last fed: feeding another (after /new, /resume or a /fork
// to a new file) drops its files first.
static char g_feed_session[96];

// After a read, edit or write that succeeded, the file's content as it now is on disk goes to the
// engine's prompt lookup for this session: an edit's oldText and newText, which copy it in the form
// of a JSON string, then draft from it (a read's result holds the file's own text, which they do not
// match past a line; and an edit or write changed it since).
static void feed_file(Run *r, const JValue *call, const JValue *msg) {
    Engine *e = r->model.engine;
    const char *sid = r->env.session_id;
    if (!e || !sid || !sid[0] || strlen(sid) >= sizeof g_feed_session || !server_engine_feeds(e)) return;
    if (!msg || jbool(json_get(msg, "isError"), false)) return;
    Str name = json_strs(json_get(call, "name"));
    bool rd = str_eqz(name, "read");
    if (!rd && !str_eqz(name, "edit") && !str_eqz(name, "write")) return;
    const JValue *args = json_get(call, "arguments");
    Str p = json_strs(json_get(args, "path"));
    if (!p.len) return;
    if (strcmp(g_feed_session, sid)) {
        if (g_feed_session[0]) server_engine_feed_clear(e, g_feed_session);
        snprintf(g_feed_session, sizeof g_feed_session, "%s", sid);
    }
    Arena t = {0};
    // one key per file whichever tool named it (the read's spelling: the file exists now)
    char *abs = code_tools_path(&t, &r->env, p, true);
    int fd = open(abs, O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        char *buf = arena_alloc(&t, FEED_FILE_MAX);
        size_t n = 0;
        while (n < FEED_FILE_MAX) {
            ssize_t k = read(fd, buf + n, FEED_FILE_MAX - n);
            if (k <= 0) break;
            n += (size_t)k;
        }
        close(fd);
        // text only (a read of an image returns it as an attachment, nothing an edit copies)
        if (n > 0 && !memchr(buf, 0, n)) (void)server_engine_feed(e, sid, str(abs), str_n(buf, n));
    }
    arena_reset(&t);
}

// The step of new output (bytes) worth a read ahead: about 128 tokens or more.
#define AHEAD_STEP 512

// A running bash call's output so far, cut after its last complete line, as the tool result the
// request will start with: handed on once it grew by AHEAD_STEP. Output cut at its head (over the
// tool's limits, only its tail is kept) is not: the result's start changes.
static void ahead_partial(Run *r, const JValue *partial) {
    if (!r->model.engine || !str_eqz(json_strs(json_get(r->call, "name")), "bash")) return;
    if (json_get(json_get(partial, "details"), "truncation")) return;
    const JValue *content = json_get(partial, "content");
    const JValue *b = json_is(content, J_ARRAY) && content->arr.len == 1 ? content->arr.items[0] : NULL;
    Str text = json_strs(json_get(b, "text"));
    while (text.len > 0 && text.ptr[text.len - 1] != '\n') text.len--;
    if (text.len < r->ahead_len + AHEAD_STEP) return;
    r->ahead_len = text.len;
    Arena t = {0};
    JValue *m = json_new(&t, J_OBJECT), *parts = json_new(&t, J_ARRAY), *tb = json_new(&t, J_OBJECT);
    json_put(&t, tb, S("type"), json_string(&t, S("text")));
    json_put(&t, tb, S("text"), json_string(&t, text));
    json_push(&t, parts, tb);
    json_put(&t, m, S("role"), json_string(&t, S("toolResult")));
    json_put(&t, m, S("toolCallId"), (JValue *)json_get(r->call, "id"));
    json_put(&t, m, S("toolName"), (JValue *)json_get(r->call, "name"));
    json_put(&t, m, S("content"), parts);
    json_put(&t, m, S("isError"), json_bool(&t, false));
    ahead_post(r, r->round_done, r->round_ndone, m);
    arena_reset(&t);
}

// tool_execution_update (emitToolExecutionUpdate): a tool's partial result, built in a throwaway
// arena (a long command sends one every 100 ms)
static void on_tool_partial(void *ctx, const JValue *partial) {
    Run *r = ctx;
    if (r->call) code_durable_output(r->call, partial);
    if (r->call && r->model.engine) {
        if (r->rpc) code_rpc_lock();
        ahead_partial(r, partial);
        if (r->rpc) code_rpc_unlock();
    }
    if (!r->call || (!r->ui && !r->json && !r->rpc)) return;
    if (r->rpc) code_rpc_lock();
    Arena t = {0};
    JValue *e = ev_new(&t, "tool_execution_update");
    json_put(&t, e, S("toolCallId"), (JValue *)json_get(r->call, "id"));
    json_put(&t, e, S("toolName"), (JValue *)json_get(r->call, "name"));
    json_put(&t, e, S("args"), (JValue *)json_get(r->call, "arguments"));
    json_put(&t, e, S("partialResult"), (JValue *)partial);
    emit(r, e);
    arena_reset(&t);
    if (r->rpc) code_rpc_unlock();
}

static void emit_tool_start(Run *r, const JValue *call) {
    JValue *e = ev_new(r->a, "tool_execution_start");
    json_put(r->a, e, S("toolCallId"), (JValue *)json_get(call, "id"));
    json_put(r->a, e, S("toolName"), (JValue *)json_get(call, "name"));
    json_put(r->a, e, S("args"), (JValue *)json_get(call, "arguments"));
    emit(r, e);
}

// failToolCallsFromTruncatedMessage: a message cut by the output limit runs none of its calls.
static Err fail_truncated(Run *r, const JValue *assistant, JValue *results) {
    Arena *a = r->a;
    const JValue *content = json_get(assistant, "content");
    for (size_t i = 0; content && i < content->arr.len; i++) {
        const JValue *call = content->arr.items[i];
        if (!str_eqz(json_strs(json_get(call, "type")), "toolCall")) continue;
        emit_tool_start(r, call);
        Str name = json_strs(json_get(call, "name"));
        JValue *msg, *raw;
        error_result(a, call,
                     arena_printf(a,
                                  "Tool call \"%.*s\" was not executed: the response hit the output token limit, so its arguments may be "
                                  "truncated. Re-issue the tool call with complete arguments.",
                                  (int)name.len, name.ptr),
                     &msg, &raw);
        emit_tool_end(r, call, msg, raw);
        TRY(add_message(r, msg));
        json_push(a, results, msg);
    }
    return OK;
}

// failRepeatingMessage: the repetition guard stopped a degenerate turn. None of its calls run;
// each gets an error telling the model to change course, so a continued run has a signal instead
// of the same fixed point waiting for it.
static Err fail_repeating(Run *r, const JValue *assistant, JValue *results) {
    Arena *a = r->a;
    const JValue *content = json_get(assistant, "content");
    for (size_t i = 0; content && i < content->arr.len; i++) {
        const JValue *call = content->arr.items[i];
        if (!str_eqz(json_strs(json_get(call, "type")), "toolCall")) continue;
        emit_tool_start(r, call);
        Str name = json_strs(json_get(call, "name"));
        JValue *msg, *raw;
        error_result(a, call,
                     arena_printf(a,
                                  "Tool call \"%.*s\" was not executed: the model had emitted this same "
                                  "response %d times in a row, so the run was stopped to break a "
                                  "repetition loop. Do not repeat it: take a different action or "
                                  "read a different file.",
                                  (int)name.len, name.ptr, r->repeat_count + 1),
                     &msg, &raw);
        emit_tool_end(r, call, msg, raw);
        TRY(add_message(r, msg));
        json_push(a, results, msg);
    }
    return OK;
}

// The run's tool set (pi looks a call up in context.tools: a call to any other is "Tool <name>
// not found", whatever the tools module knows or an older part of the transcript declared).
static bool declared(const Run *r, Str name) {
    for (size_t i = 0; i < r->ntools; i++)
        if (str_eqz(name, r->tools[i])) return true;
    return false;
}

// A subagent's progress (code_subagent.c), from the children's threads one at a time while this
// run's thread waits for them.
static void subagent_emit(void *ctx, JValue *ev) {
    Run *r = ctx;
    if (r->rpc) code_rpc_lock(); // the run waits for its children without the rpc lock
    emit(r, ev);
    if (r->rpc) code_rpc_unlock();
}

// The children of this assistant message: the request the parent just sent (system message, tools,
// the messages before this answer), so their requests start with the same prefix.
static SubagentBatch *subagent_begin(Run *r) {
    Arena *a = r->a;
    const JValue *all = code_session_messages(r->session);
    JValue *system = current_system(a, all);
    JValue *prefix = json_new(a, J_ARRAY);
    // the calling answer is the last message: the children's conversation stops before it
    for (size_t i = 0; i + 1 < all->arr.len; i++)
        if (!str_eqz(json_strs(json_get(all->arr.items[i], "role")), "system")) json_push(a, prefix, all->arr.items[i]);
    const char **names = arena_alloc(a, (r->ntools + 1) * sizeof *names);
    size_t nn = 0;
    for (size_t i = 0; i < r->ntools; i++) // submit_plan is the parent's (plan mode)
        if (strcmp(r->tools[i], SUBAGENT_TOOL) && strcmp(r->tools[i], PLAN_TOOL)) names[nn++] = r->tools[i];
    SubagentParent p = {.model = &r->model, .env = &r->env, .system = system, .tools = current_tools(a, system), .prefix = prefix,
                        .names = names, .nnames = nn, .emit = subagent_emit, .emit_ctx = r};
    return code_subagent_begin(&p);
}

// executeToolCallsParallel: each call's tool_execution_start in order; a call that fails before
// running (unknown tool, bad arguments: its result has no durationMs) ends at once, the executed
// ones end after every start (failures first); then the results, in call order. Subagent calls
// (code_subagent.c) run together once every call has started, on threads of their own.
// The recovery plan's entry for a call of the round a resumed run starts with, or NULL.
static const DurCall *recover_call(const Run *r, const JValue *call) {
    if (!r->recover) return NULL;
    const char *id = json_str(json_get(call, "id"));
    for (size_t i = 0; id && i < r->recover->ncalls; i++)
        if (r->recover->calls[i].id && !strcmp(r->recover->calls[i].id, id)) return &r->recover->calls[i];
    return NULL;
}

// A resumed round's call that is not run: its journalled result, or the interrupted error result.
static bool settle_recovered(Run *r, const JValue *call, JValue **msg, JValue **raw) {
    const DurCall *dc = recover_call(r, call);
    if (!dc) return false;
    bool limit = r->recover->limit;
    if (dc->state == DC_RECORDED) {
        *msg = dc->result;
        *raw = json_new(r->a, J_OBJECT);
        json_put(r->a, *raw, S("content"), (JValue *)json_get(*msg, "content"));
        json_put(r->a, *raw, S("details"), json_get(*msg, "details") ? (JValue *)json_get(*msg, "details") : json_new(r->a, J_OBJECT));
        return true;
    }
    if (!limit && (dc->state == DC_NOT_STARTED || dc->state == DC_SAFE || (dc->state == DC_ASK && dc->rerun))) return false;
    error_result(r->a, call, code_durable_interrupted_text(r->a, str(dc->name), dc->output), msg, raw);
    code_durable_result(call, *msg);
    return true;
}

// submit_plan (plan mode, code_plan.c): the plan saved, the run ends after this turn and the
// user decides (the plan_ready event).
static void plan_call(Run *r, const JValue *call, JValue **msg, JValue **raw) {
    Arena *a = r->a;
    const char *verr;
    JValue *valid = code_tool_validate(a, call, json_get(json_get(code_plan_schema(a), "function"), "parameters"), &verr);
    if (!valid) {
        error_result(a, call, verr, msg, raw);
        return;
    }
    Str plan = json_strs(json_get(valid, "plan"));
    const char *err = NULL, *path = code_plan_save(a, r->env.home, plan, &err);
    if (!path) {
        error_result(a, call, arena_printf(a, "The plan was not saved: %s", err), msg, raw);
        return;
    }
    path = code_plan_tilde(a, r->env.home, path); // pi's tools expand ~
    error_result(a, call, arena_printf(a, "Plan saved to %s. The user will review it: stop here and wait for their answer.", path), msg, raw);
    json_put(a, *msg, S("isError"), json_bool(a, false));
    r->plan_done = true;
    r->plan_path = path;
    JValue *ev = ev_new(a, "plan_ready");
    json_put(a, ev, S("path"), json_string(a, str(path)));
    json_put(a, ev, S("plan"), json_string(a, plan));
    emit(r, ev);
}

static Err run_tools(Run *r, const JValue *assistant, JValue *results) {
    Arena *a = r->a;
    const JValue *content = json_get(assistant, "content");
    VEC(const JValue *) calls = {0};
    for (size_t i = 0; content && i < content->arr.len; i++)
        if (str_eqz(json_strs(json_get(content->arr.items[i], "type")), "toolCall")) {
            const DurCall *dc = recover_call(r, content->arr.items[i]);
            if (dc && dc->state == DC_HAVE) continue; // its result is in the session already
            vec_push(&calls, content->arr.items[i]);
        }
    JValue **msgs = arena_alloc(a, (calls.len + 1) * sizeof *msgs);
    JValue **raws = arena_alloc(a, (calls.len + 1) * sizeof *raws);
    Err err = OK;
    size_t started = 0;
    SubagentBatch *sb = NULL;
    // a call that repeats one made since the user's last message, word for word, with the same
    // output gets a note on its result: a model in a fixed point otherwise re-runs it turn after turn
    // (code_repeat_note). The session's last assistant message is this round's (its results are not
    // in yet).
    const JValue *all = code_repeat_limit() > 0 ? code_session_messages(r->session) : NULL;
    size_t at = all && json_is(all, J_ARRAY) ? all->arr.len : 0;
    while (at > 0 && !str_eqz(json_strs(json_get(all->arr.items[at - 1], "role")), "assistant")) at--;
    for (size_t i = 0; i < calls.len && !err; i++) {
        // aborted: no further call starts (executeToolCallsParallel breaks out of its loop)
        if (g_abort && i > 0) break;
        started = i + 1;
        emit_tool_start(r, calls.ptr[i]);
        r->env.now_ms = wall_ms();
        Str name = json_strs(json_get(calls.ptr[i], "name"));
        if (settle_recovered(r, calls.ptr[i], &msgs[i], &raws[i])) {
            if (!json_get(msgs[i], "durationMs")) emit_tool_end(r, calls.ptr[i], msgs[i], raws[i]);
            continue;
        }
        if (!declared(r, name)) {
            error_result(a, calls.ptr[i], arena_printf(a, "Tool %.*s not found", (int)name.len, name.ptr), &msgs[i], &raws[i]);
            emit_tool_end(r, calls.ptr[i], msgs[i], raws[i]);
            continue;
        }
        if (str_eqz(name, PLAN_TOOL)) {
            plan_call(r, calls.ptr[i], &msgs[i], &raws[i]);
            emit_tool_end(r, calls.ptr[i], msgs[i], raws[i]);
            continue;
        }
        if (str_eqz(name, SUBAGENT_TOOL) && code_subagent_enabled()) {
            // its arguments checked as any tool's: a failure ends the call at once
            const char *verr;
            JValue *valid = code_tool_validate(a, calls.ptr[i], json_get(json_get(code_subagent_schema(a), "function"), "parameters"), &verr);
            if (!valid) {
                error_result(a, calls.ptr[i], verr, &msgs[i], &raws[i]);
                emit_tool_end(r, calls.ptr[i], msgs[i], raws[i]);
                continue;
            }
            // the validated arguments go to the tool; the message keeps the model's (agent-loop.ts)
            JValue *run = json_new(a, J_OBJECT);
            for (size_t k = 0; k < calls.ptr[i]->obj.len; k++) {
                const JMember *mb = &calls.ptr[i]->obj.items[k];
                json_put(a, run, mb->key, str_eqz(mb->key, "arguments") ? valid : mb->val);
            }
            if (!sb) sb = subagent_begin(r);
            code_durable_intent(calls.ptr[i], false);
            code_subagent_add(sb, r->rpc ? r->io : a, run, &msgs[i], &raws[i]); // rpc: built without its lock
            continue;
        }
        prepare_edit_in_place(a, calls.ptr[i]);
        r->call = calls.ptr[i];
        r->round_done = msgs;
        r->round_ndone = i;
        r->ahead_len = 0;
        code_durable_intent(calls.ptr[i], code_durable_safe(name));
        if (r->rpc) {
            CodeEnv env = r->env;
            code_rpc_unlock();
            err = code_tool_run(r->io, &env, calls.ptr[i], &msgs[i], &raws[i]);
            if (!err) feed_file(r, calls.ptr[i], msgs[i]);
            code_rpc_lock();
        } else {
            err = code_tool_run(a, &r->env, calls.ptr[i], &msgs[i], &raws[i]);
            if (!err) feed_file(r, calls.ptr[i], msgs[i]);
        }
        r->call = NULL;
        if (!err && at > 0 && !jbool(json_get(msgs[i], "isError"), false) && code_call_repeats(all, at - 1, calls.ptr[i], msgs[i]))
            code_repeat_note(r->rpc ? r->io : a, msgs[i]);
        if (!err) code_durable_result(calls.ptr[i], msgs[i]);
        if (!err && !json_get(msgs[i], "durationMs")) emit_tool_end(r, calls.ptr[i], msgs[i], raws[i]);
        // more calls to run: the results so far are read while they do
        if (!err && i + 1 < calls.len && !g_abort) ahead_post(r, msgs, i, msgs[i]);
    }
    // the request goes next: nothing more is read ahead for this round
    code_ahead_cancel(g_ahead);
    if (sb) {
        if (r->rpc) code_rpc_unlock();
        Err se = code_subagent_wait(sb);
        if (r->rpc) code_rpc_lock();
        if (!err) err = se;
        for (size_t i = 0; i < started && !err; i++)
            if (str_eqz(json_strs(json_get(calls.ptr[i], "name")), SUBAGENT_TOOL) && msgs[i]) code_durable_result(calls.ptr[i], msgs[i]);
    }
    r->recover = NULL; // the plan is for the resumed round only
    // pi runs the executed calls concurrently and ends each as it settles; a call that throws
    // (a missing file, say) settles before one that completes its I/O, so errors end first
    calls.len = started;
    for (int pass = 0; pass < 2; pass++)
        for (size_t i = 0; i < calls.len && !err; i++) {
            if (!json_get(msgs[i], "durationMs")) continue;
            bool failed = jbool(json_get(msgs[i], "isError"), false);
            if (failed == (pass == 0)) emit_tool_end(r, calls.ptr[i], msgs[i], raws[i]);
        }
    for (size_t i = 0; i < calls.len && !err; i++) {
        err = add_message(r, msgs[i]);
        json_push(a, results, msgs[i]);
    }
    vec_free(&calls);
    return err;
}

// ---- retries (ai/src/utils/retry.ts isRetryableAssistantError, agent-session.ts _prepareRetry) -----

// A case-insensitive match of pat anywhere in hay, where pat has literal characters, '.' (any
// character) and '?' after an item (optional): the subset of regex pi's patterns use.
static bool pm_here(const char *h, const char *p) {
    if (!*p) return true;
    bool opt = p[1] == '?';
    const char *next = p + (opt ? 2 : 1);
    bool one = *h && (*p == '.' || tolower((unsigned char)*h) == tolower((unsigned char)*p));
    if (one && pm_here(h + 1, next)) return true;
    return opt && pm_here(h, next);
}

static bool pm(const char *hay, const char *pat) {
    for (const char *h = hay;; h++) {
        if (pm_here(h, pat)) return true;
        if (!*h) return false;
    }
}

// an HTTP status code not touching a letter or digit: (?<![a-z0-9])(?:429|500|...)(?![a-z0-9])
static bool status_code(const char *m) {
    static const char *const codes[] = {"429", "500", "502", "503", "504", "520", "524"};
    for (size_t k = 0; k < COUNT(codes); k++)
        for (const char *p = strstr(m, codes[k]); p; p = strstr(p + 1, codes[k])) {
            bool before = p > m && isalnum((unsigned char)p[-1]);
            bool after = isalnum((unsigned char)p[3]);
            if (!before && !after) return true;
        }
    return false;
}

// agent-session.ts _isRetryableError: a context overflow goes to compaction, never to a retry;
// else isRetryableAssistantError. window: the model's contextWindow (_modelForMessage ?? model).
static bool retryable(const JValue *msg, uint64_t window) {
    if (code_context_overflow(msg, window)) return false;
    if (!str_eqz(json_strs(json_get(msg, "stopReason")), "error")) return false;
    const char *m = json_str(json_get(msg, "errorMessage"));
    if (!m || !*m) return false;
    static const char *const never[] = {"GoUsageLimitError", "FreeUsageLimitError", "Monthly usage limit reached", "available balance",
                                        "insufficient_quota", "out of budget", "quota exceeded", "billing",
                                        "subscription_sharing_usage_limit_exceeded",
                                        "subscription_sharing_workplace_individual_usage_limit_exceeded"};
    for (size_t k = 0; k < COUNT(never); k++)
        if (pm(m, never[k])) return false;
    // '"code"\s*:\s*"?1308(?![0-9])'
    for (const char *p = strcasestr(m, "\"code\""); p; p = strcasestr(p + 1, "\"code\"")) {
        const char *t = p + 6;
        while (isspace((unsigned char)*t)) t++;
        if (*t != ':') continue;
        t++;
        while (isspace((unsigned char)*t)) t++;
        if (*t == '"') t++;
        if (!strncmp(t, "1308", 4) && !isdigit((unsigned char)t[4])) return false;
    }
    if (status_code(m)) return true;
    static const char *const yes[] = {
        "overloaded", "server_busy", "servers are currently busy", "currently experiencing high demand", "model is at capacity",
        "rate.?limit", "too many requests", "service.?unavailable", "service.?is.?unavailable", "service.?temporarily.?unavailable",
        "service.?is.?temporarily.?unavailable", "server.?error", "internal.?error", "provider.?returned.?error",
        "provider.?returned.?an.?error", "exceeded request buffer limit while retrying upstream", "unable to forward upstream",
        "upstream.?request.?failed", "upstream_stream_read_error", "stream was interrupted", "http/?2 stream failed",
        "network.?error", "connection.?error", "connection.?refused", "connection.?lost", "other side closed", "fetch failed",
        "getaddrinfo", "ENOTFOUND", "EAI_AGAIN", "upstream.?connect", "reset before headers", "socket hang up",
        "socket connection was closed", "timed? out", "timeout", "terminated", "websocket.?closed", "websocket.?error",
        "ended without", "stream ended before message_stop", "stream ended before a terminal response event",
        "http2 request did not get a response", "stream disconnected before completion", "cut short after the reply had begun",
        "pending stream has been canceled", "retry delay", "you can retry your request", "try your request again",
        "please retry your request", "ResourceExhausted", "subscription_sharing_usage_unavailable",
        "subscription_sharing_user_unavailable"};
    for (size_t k = 0; k < COUNT(yes); k++)
        if (pm(m, yes[k])) return true;
    // "request to \S+ failed, reason:"
    const char *q = strcasestr(m, "request to ");
    if (q) {
        const char *t = q + 11;
        if (*t && !isspace((unsigned char)*t)) {
            while (*t && !isspace((unsigned char)*t)) t++;
            if (!strncasecmp(t, " failed, reason:", 16)) return true;
        }
    }
    return false;
}

// settings.retry with pi's defaults (settings-defaults.ts): enabled, 3 retries, 2 s doubling, 60 s cap
typedef struct {
    bool enabled;
    int64_t max_retries, base_ms, cap_ms;
} RetryPolicy;

static RetryPolicy g_retry = {true, 3, 2000, 60000};

static Err run_agent(Run *r, bool started);
static bool finish_agent(Run *r, bool will_retry, const JValue *last, const char *last_id);
static Err run_turns(Run *r, JValue **last_out, const char **last_id);

// The queued messages (the interactive mode's or the rpc mode's): the next one for the run, NULL
// when none; more: a further one in the same turn (rpc's queue mode "all").
// Queued messages a resumed run restored in print and json mode (the screen and the rpc mode
// restore theirs into their own queues).
typedef struct {
    char *text;
    bool steer;
} Restored;
static VEC(Restored) g_restored;

static char *take_restored(bool steering) {
    for (size_t i = 0; i < g_restored.len; i++)
        if (g_restored.ptr[i].steer || !steering) {
            char *t = g_restored.ptr[i].text;
            memmove(g_restored.ptr + i, g_restored.ptr + i + 1, (g_restored.len - i - 1) * sizeof *g_restored.ptr);
            g_restored.len--;
            return t;
        }
    return NULL;
}

static char *take_queued(Run *r, bool steering, bool more) {
    char *t = r->rpc         ? code_rpc_take_queued(steering, more)
              : r->ui && !more ? code_ui_take_queued(steering)
              : !r->ui && !more ? take_restored(steering)
                                : NULL;
    if (t) code_durable_take(t);
    return t;
}

static volatile int g_retry_waiting; // a retry's backoff is running (the rpc mode's abort_retry)

static void sleep_abortable(int64_t ms) {
    for (int64_t t = 0; t < ms && !g_abort; t += 50) {
        struct timespec ts = {0, 50 * 1000000L};
        nanosleep(&ts, NULL);
    }
}

// A user message of this text, as pi records it.
static JValue *user_message(Arena *a, const char *text) {
    JValue *user = json_new(a, J_OBJECT);
    json_put(a, user, S("role"), json_string(a, S("user")));
    JValue *content = json_new(a, J_ARRAY);
    JValue *block = json_new(a, J_OBJECT);
    json_put(a, block, S("type"), json_string(a, S("text")));
    json_put(a, block, S("text"), json_string(a, code_utf8_clean(a, str(text))));
    json_push(a, content, block);
    json_put(a, user, S("content"), content);
    json_put(a, user, S("timestamp"), json_int(a, (int64_t)wall_ms()));
    return user;
}

// The tools of this prompt: the built-in ones, then the MCP tools declared now (the first prompt
// waits for their servers first, pi's before_agent_start).
static void mcp_tools(Run *r) {
    code_mcp_before_prompt();
    const char **m;
    size_t nm = code_mcp_declared(r->a, &m);
    const char **all = arena_alloc(r->a, (r->nbase_tools + nm + 1) * sizeof *all);
    for (size_t i = 0; i < r->nbase_tools; i++) all[i] = r->base_tools[i];
    for (size_t i = 0; i < nm; i++) all[r->nbase_tools + i] = m[i];
    r->tools = all;
    r->ntools = r->nbase_tools + nm;
    // the modes as the prompt started (--no-tools: none changes the set)
    r->env.mode_prompt = NULL;
    bool goal = r->goal_mode && !r->plan_mode;
    code_subagent_enable(r->subagents_cfg || (goal && r->nbase_tools));
    if (!r->nbase_tools) return;
    if (r->plan_mode) {
        // plan mode: read-only tools and submit_plan, and its instructions
        r->ntools = code_plan_tools(r->a, r->tools, r->ntools, &r->tools);
        r->env.mode_prompt = code_plan_prompt();
    } else if (goal && !declared(r, str(SUBAGENT_TOOL))) {
        // a goal's runs may hand work to subagents: the model decides (code_goal_directive)
        const char **t = arena_alloc(r->a, (r->ntools + 1) * sizeof *t);
        memcpy(t, r->tools, r->ntools * sizeof *t);
        t[r->ntools++] = SUBAGENT_TOOL;
        r->tools = t;
    }
    if (goal) r->env.mode_prompt = code_goal_prompt(); // whether to hand parts to subagents
}

// declareToolChanges before a later turn's request: the MCP tools registered or dropped since the
// prompt began (a server's tools/list_changed, a sign-in) become a system message with
// toolsAdded / toolsRemoved, ahead of the turn's queued messages, as pi's agent loop declares the
// difference between its executable tools and the transcript's.
// true when r->tools differ from the names last declared (and records them)
static bool tools_changed(Run *r) {
    Buf k = {0};
    for (size_t i = 0; i < r->ntools; i++) {
        buf_adds(&k, r->tools[i]);
        buf_addc(&k, '\n');
    }
    bool same = k.len == r->tools_key.len && (k.len == 0 || memcmp(k.ptr, r->tools_key.ptr, k.len) == 0) && r->tools_key.ptr;
    if (!same) {
        buf_free(&r->tools_key);
        r->tools_key = k;
        if (!r->tools_key.ptr) buf_adds(&r->tools_key, "");
    } else
        buf_free(&k);
    return !same;
}

static Err declare_tool_changes(Run *r) {
    mcp_tools(r);
    r->tools_declared = true;
    if (!tools_changed(r)) return OK; // what was declared last is still the set: no delta
    JValue *sys;
    TRY(pending_system(r, code_session_messages(r->session), false, &sys));
    if (sys) TRY(add_message(r, sys));
    return OK;
}

// The automatic compaction's view of the run (code_autocompact.c).
static void ac_emit(void *ctx, JValue *ev) { emit(ctx, ev); }

static bool ac_has_queued(void *ctx) {
    Run *r = ctx;
    return r->rpc ? code_rpc_has_queued() : r->ui && code_ui_has_queued();
}

static void ac_bind(Run *r) {
    r->ac.a = r->a;
    r->ac.session = &r->session;
    r->ac.model = &r->model;
    r->ac.env = &r->env;
    r->ac.emit = ac_emit;
    r->ac.has_queued = ac_has_queued;
    r->ac.ctx = r;
}

static void goal_event(Run *r, const char *state, const char *reason);

// One prompt: agent_start, the turns, agent_end (agentLoop + AgentSession.prompt).
static Err prompt(Run *r, const char *text) {
    Arena *a = r->a;
    ac_bind(r);
    // _prepareRun: compact first when needed (catches aborted responses)
    code_autocompact_before_prompt(&r->ac);
    r->plan_done = false;
    r->goal_next = NULL;
    r->plan_mode = code_plan_on();
    GoalInfo gi;
    code_goal_info(&gi);
    r->goal_mode = gi.active;
    r->goal_gen = gi.gen;
    if (gi.active) code_goal_note_tools(true); // a prompt of the user's resumes a stopped goal
    mcp_tools(r);
    if (r->rpc) code_rpc_prompt_started(); // the rpc mode's response to the prompt (preflightResult)
    r->new_messages = json_new(a, J_ARRAY);
    // the run's journal (code_durable.c), before anything of it reaches the session
    code_durable_begin(r->session, r->rpc ? "rpc" : r->ui ? "interactive" : r->json ? "json" : "print", text);
    emit(r, ev_new(a, "agent_start"));
    emit(r, ev_new(a, "turn_start"));
    JValue *sys;
    TRY(pending_system(r, code_session_messages(r->session), true, &sys));
    if (sys) TRY(add_message(r, sys));
    tools_changed(r); // the prompt's system message declared this set
    r->tools_declared = true;
    TRY(add_message(r, user_message(a, code_skill_expand(a, &r->env, text, NULL)))); // /skill:name
    Err re = run_agent(r, true);
    if (re && r->goal_mode && code_goal_clear_gen(r->goal_gen)) // a run that fails ends its goal
        goal_event(r, "impossible", arena_printf(a, "the run failed: %s", re));
    TRY(re);
    code_durable_end(); // the run settled: answered, aborted or failed as pi records it
    return OK;
}

// The agent loop until it ends, then the retry policy: a retryable error is kept in the file,
// omitted from the model's context with a context_edit entry, and the turn runs again after
// the backoff (agent_start .. agent_end each time, as pi's continue does).
// /goal (code_goal.c): after a run, the evaluator's verdict; true when another run starts
// (r->goal_next set). The events tell the screen (type "goal", state checking, not_met, met,
// impossible, stopped).
static void goal_event(Run *r, const char *state, const char *reason) {
    Arena *a = r->a;
    GoalInfo g;
    code_goal_info(&g);
    JValue *ev = ev_new(a, "goal");
    json_put(a, ev, S("state"), json_string(a, str(state)));
    if (reason) json_put(a, ev, S("reason"), json_string(a, str(reason)));
    json_put(a, ev, S("runs"), json_int(a, g.runs));
    json_put(a, ev, S("seconds"), json_int(a, g.started_ns ? (int64_t)((now_ns() - g.started_ns) / 1000000000ull) : 0));
    emit(r, ev);
}

static bool goal_after_run(Run *r, const JValue *last) {
    if (!r->goal_mode || r->plan_mode || r->plan_done) return false;
    GoalInfo g;
    code_goal_info(&g);
    if (!g.active || g.gen != r->goal_gen) return false; // cleared or replaced during the run
    Arena *a = r->a;
    if (g_abort) {
        goal_event(r, "stopped", "interrupted; the goal stays set and resumes with your next prompt");
        return false;
    }
    if (last && str_eqz(json_strs(json_get(last, "stopReason")), "error")) {
        const char *em = json_str(json_get(last, "errorMessage"));
        if (code_goal_clear_gen(g.gen)) goal_event(r, "impossible", arena_printf(a, "the run failed: %s", em ? em : "error"));
        return false;
    }
    bool used = false;
    for (size_t i = 0; r->new_messages && i < r->new_messages->arr.len; i++)
        used |= str_eqz(json_strs(json_get(r->new_messages->arr.items[i], "role")), "toolResult");
    uint32_t idle = code_goal_note_tools(used);
    char *reason = NULL;
    GoalVerdict v = GOAL_UNKNOWN;
    for (int k = 0; k < GOAL_EVAL_FAILS && v == GOAL_UNKNOWN && !g_abort; k++) {
        goal_event(r, "checking", NULL);
        r->env.now_ms = wall_ms();
        // the agent's next request plus the question (stream_assistant's system, messages and tools)
        const JValue *all = code_session_messages(r->session);
        JValue *system = current_system(a, all), *conv = json_new(a, J_ARRAY);
        for (size_t i = 0; i < all->arr.len; i++)
            if (!str_eqz(json_strs(json_get(all->arr.items[i], "role")), "system")) json_push(a, conv, all->arr.items[i]);
        v = code_goal_evaluate(a, &r->model, &r->env, g.condition, system, conv, current_tools(a, system), &reason);
        if (v == GOAL_UNKNOWN) code_goal_note_eval_fail();
    }
    if (g_abort) {
        goal_event(r, "stopped", "interrupted; the goal stays set and resumes with your next prompt");
        return false;
    }
    if (v == GOAL_UNKNOWN) {
        goal_event(r, "stopped", arena_printf(a, "%s; the goal stays set and resumes with your next prompt", reason ? reason : "the check failed"));
        return false;
    }
    if (!code_goal_record(g.gen, v, reason)) {
        goal_event(r, "changed", NULL); // cleared or replaced during the check: its verdict is dropped
        return false;
    }
    if (v == GOAL_MET) {
        goal_event(r, "met", reason);
        return false;
    }
    if (v == GOAL_IMPOSSIBLE) {
        goal_event(r, "impossible", reason);
        return false;
    }
    if (idle >= GOAL_IDLE_RUNS) {
        goal_event(r, "stopped",
                   arena_printf(a, "%s (no tool used in %u runs in a row; the goal stays set and resumes with your next prompt)", reason ? reason : "not met", idle));
        return false;
    }
    goal_event(r, "not_met", reason);
    r->goal_next = code_goal_continue(a, g.condition, reason);
    return true;
}

static Err run_agent(Run *r, bool started) {
    Arena *a = r->a;
    r->retry_attempt = 0;
    for (;;) {
        if (!started) {
            r->new_messages = json_new(a, J_ARRAY);
            emit(r, ev_new(a, "agent_start"));
            emit(r, ev_new(a, "turn_start"));
            // agent.continue() after an auto-compaction with messages queued: they start the run
            char *queued = r->deliver_queued ? take_queued(r, true, false) : NULL;
            if (!queued && r->goal_next) queued = strdup(r->goal_next); // the next run toward the goal
            r->goal_next = NULL;
            if (r->deliver_queued && !queued) queued = take_queued(r, false, false);
            r->deliver_queued = false;
            // the retry's or continue's first request declares tool changes too, before its messages
            Err de = declare_tool_changes(r);
            if (de) {
                free(queued);
                return de;
            }
            if (queued) {
                JValue *user = user_message(a, code_skill_expand(a, &r->env, queued, NULL));
                free(queued);
                TRY(add_message(r, user));
            }
        }
        started = false;
        JValue *last = NULL;
        const char *last_id = NULL;
        TRY(run_turns(r, &last, &last_id));
        bool again = false;
        if (last && retryable(last, r->model.context_window) && g_retry.enabled && !g_abort && r->retry_attempt < g_retry.max_retries) {
            int64_t attempt = ++r->retry_attempt;
            // baseDelayMs * 2^(attempt-1), capped (and never shifted past the cap)
            int64_t delay = g_retry.base_ms;
            for (int64_t k = 1; k < attempt && delay < g_retry.cap_ms; k++) delay = delay > INT64_MAX / 2 ? INT64_MAX : delay * 2;
            if (delay > g_retry.cap_ms) delay = g_retry.cap_ms;
            JValue *e = ev_new(a, "auto_retry_start");
            json_put(a, e, S("attempt"), json_int(a, attempt));
            json_put(a, e, S("maxAttempts"), json_int(a, g_retry.max_retries));
            json_put(a, e, S("delayMs"), json_int(a, delay));
            const char *em = json_str(json_get(last, "errorMessage"));
            json_put(a, e, S("errorMessage"), json_string(a, str(em ? em : "Unknown error")));
            // agent_end (willRetry) is emitted before the retry starts
            finish_agent(r, true, NULL, NULL);
            emit(r, e);
            JValue *f = json_new(a, J_OBJECT);
            json_put(a, f, S("targetId"), json_string(a, str(last_id)));
            json_put(a, f, S("replacement"), json_new(a, J_NULL));
            TRY(code_session_append(r->session, "context_edit", f));
            JValue *ea = ev_new(a, "entry_appended");
            json_put(a, ea, S("entry"), (JValue *)code_session_entry_last(r->session));
            emit(r, ea);
            g_retry_waiting = 1;
            if (r->rpc) code_rpc_unlock();
            sleep_abortable(delay);
            if (r->rpc) code_rpc_lock();
            g_retry_waiting = 0;
            again = !g_abort;
            if (!again) {
                JValue *end = ev_new(a, "auto_retry_end");
                json_put(a, end, S("success"), json_bool(a, false));
                json_put(a, end, S("attempt"), json_int(a, r->retry_attempt));
                json_put(a, end, S("finalError"), json_string(a, S("Retry cancelled")));
                emit(r, end);
                JValue *settled = ev_new(a, "agent_settled");
                json_put(a, settled, S("aborted"), json_bool(a, true));
                emit(r, settled);
                return OK;
            }
            continue;
        }
        if (finish_agent(r, false, last, last_id)) continue; // the overflow retry, or queued messages
        (void)again;
        if (goal_after_run(r, last)) continue; // /goal: not met yet, another run
        return OK;
    }
}

// ---- a run a crash interrupted (code_durable.c) ----------------------------------------------------------

static void ui_note(Run *r, const char *type, const char *msg) {
    if (r->ui) {
        JValue *ev = ev_new(r->a, type);
        json_put(r->a, ev, S("message"), json_string(r->a, str(msg)));
        emit(r, ev);
    } else if (!r->rpc) dbg("saetta code: %s\n", msg);
}

// Resumes rec on r->session (reconciled): the journal adopted, the queued messages put back, the
// open round settled (journalled results kept, read-only calls run again, the others run again
// only when the user said so, else reported as interrupted), then the turn loop goes on. go false
// (Open without resuming): the round is settled with nothing run and no request is sent. Past the
// restart limit the same, with the reason shown.
static Err resume_run(Run *r, DurRecovery *rec, bool go) {
    Arena *a = r->a;
    if (rec->prompt && !go) { // nothing of the run reached the session: nothing to settle
        code_durable_drop(rec);
        return OK;
    }
    ac_bind(r);
    mcp_tools(r);
    code_durable_adopt(rec, r->session);
    if (rec->prompt) { // the prompt never reached the session: it runs again, with a journal of its own
        code_durable_end();
        return prompt(r, rec->prompt);
    }
    bool stop = !go || rec->limit;
    if (!stop)
        for (size_t i = 0; i < rec->nqueued; i++) {
            if (r->ui) code_ui_queue_restore(rec->queued[i], rec->queued_steer[i]);
            else vec_push(&g_restored, ((Restored){strdup(rec->queued[i]), rec->queued_steer[i]}));
        }
    if (!go) rec->limit = true; // every open call settled without running
    r->new_messages = json_new(a, J_ARRAY);
    emit(r, ev_new(a, "agent_start"));
    emit(r, ev_new(a, "turn_start"));
    // what happens to each open call, said once
    Buf note = {0};
    buf_adds(&note, go && !rec->limit ? "Resuming the interrupted run." : "The interrupted run is not resumed.");
    for (size_t i = 0; i < rec->ncalls; i++) {
        const DurCall *c = &rec->calls[i];
        if (c->state == DC_HAVE) continue;
        const char *what = c->state == DC_RECORDED ? "finished before the interruption, its result kept"
                           : rec->limit           ? "reported as interrupted"
                           : c->state == DC_ASK && !c->rerun ? "reported as interrupted"
                           : c->state == DC_NOT_STARTED ? "not started yet, runs now"
                                                        : "runs again";
        buf_printf(&note, "\n%s: %s", code_durable_call_summary(a, c->call), what);
    }
    if (rec->limit && go)
        buf_printf(&note, "\nIt was interrupted %lld times in a row; the model is not asked again.", (long long)rec->interruptions);
    if (go) ui_note(r, rec->limit ? "ui_error" : "ui_status", note.ptr); // Open: the transcript shows it
    buf_free(&note);
    const JValue *msgs = code_session_messages(r->session);
    JValue *assistant = NULL;
    for (size_t i = msgs->arr.len; i-- > 0;)
        if (str_eqz(json_strs(json_get(msgs->arr.items[i], "role")), "assistant")) {
            assistant = msgs->arr.items[i];
            break;
        }
    bool open_round = false;
    for (size_t i = 0; i < rec->ncalls; i++) open_round |= rec->calls[i].state != DC_HAVE;
    if (open_round && assistant && rec->limit) {
        r->recover = rec;
        JValue *results = json_new(a, J_ARRAY);
        TRY(run_tools(r, assistant, results));
        JValue *te = ev_new(a, "turn_end");
        json_put(a, te, S("message"), assistant);
        json_put(a, te, S("toolResults"), results);
        emit(r, te);
        finish_agent(r, false, NULL, NULL);
    } else if (open_round && assistant) {
        r->recover = rec;
        r->resume_msg = assistant;
        TRY(run_agent(r, true));
    } else if (rec->waiting_model && !stop) {
        TRY(run_agent(r, true));
    } else
        finish_agent(r, false, NULL, NULL);
    r->recover = NULL;
    code_durable_end();
    return OK;
}

// The interactive startup's questions: the run, then each call that may have had effects.
// 0 leave it for later, 1 resume, 2 open without resuming, 3 discard.
static int ask_recovery(Arena *a, DurRecovery *rec, const JValue *settings) {
    const char *theme = json_str(json_get(settings, "theme"));
    const char *running = code_durable_running(a, rec);
    const char *title = arena_printf(a, "The last run in this folder was interrupted %s ago (session \"%s\").\n%s",
                                     code_durable_ago(a, rec->started_ms), rec->name, running);
    static const char *const opts[] = {"Resume the run", "Open the session without resuming", "Discard the run"};
    int sel = code_trust_select(title, opts, COUNT(opts), theme);
    return sel < 0 ? 0 : sel + 1;
}

static void ask_calls(Arena *a, DurRecovery *rec, const JValue *settings) {
    const char *theme = json_str(json_get(settings, "theme"));
    for (size_t i = 0; i < rec->ncalls && !rec->limit; i++) {
        DurCall *c = &rec->calls[i];
        if (c->state != DC_ASK) continue;
        const char *title = arena_printf(a, "This call was running when Saetta Code stopped:\n  %s\n%s%sRun it again?",
                                         code_durable_call_summary(a, c->call), c->hint ? c->hint : "", c->hint ? "\n" : "");
        static const char *const opts[] = {"Report it as interrupted", "Run it again"};
        c->rerun = code_trust_select(title, opts, COUNT(opts), theme) == 1;
    }
}

// agent_end, then _handlePostAgentRun's end of the retries and _checkCompaction: true when the
// run continues (agent.continue()), else agent_settled. In process, the conversation's state is
// saved to the SSD here (in the background), so a later process resumes it without reading the
// history again.
static bool finish_agent(Run *r, bool will_retry, const JValue *last, const char *last_id) {
    Arena *a = r->a;
    JValue *ae = ev_new(a, "agent_end");
    json_put(a, ae, S("messages"), r->new_messages);
    json_put(a, ae, S("willRetry"), json_bool(a, will_retry));
    emit(r, ae);
    if (!will_retry && r->model.engine) server_engine_state_save(r->model.engine);
    if (will_retry) return false;
    // retries used up on an error (_handlePostAgentRun)
    if (r->retry_attempt > 0 && last && str_eqz(json_strs(json_get(last, "stopReason")), "error")) {
        JValue *end = ev_new(a, "auto_retry_end");
        json_put(a, end, S("success"), json_bool(a, false));
        json_put(a, end, S("attempt"), json_int(a, r->retry_attempt));
        json_put(a, end, S("finalError"), (JValue *)json_get(last, "errorMessage"));
        emit(r, end);
        r->retry_attempt = 0;
    }
    if (last && !g_abort && code_autocompact_check(&r->ac, last, last_id, true)) {
        // the overflow retry continues from the context (the failed answer left out of it);
        // after an answer, the queued messages start the run
        const JValue *msgs = code_session_messages(r->session);
        r->deliver_queued = msgs->arr.len && str_eqz(json_strs(json_get(msgs->arr.items[msgs->arr.len - 1], "role")), "assistant");
        return true;
    }
    JValue *settled = ev_new(a, "agent_settled");
    json_put(a, settled, S("aborted"), json_bool(a, g_abort != 0));
    emit(r, settled);
    return false;
}

// The turns of one agent run (runLoop): *last the final assistant message and its entry id.
static bool switch_model(Run *r, const char *provider, const char *id);
static void use_adapter(Run *r, const char *name);
static void apply_thinking(Run *r, const char *level);

// What the user chose in the interactive mode while the run went on: applied here, between turns,
// on this thread (pi's setModel takes effect at the next request).
static void ui_requests(Run *r) {
    if (!r->ui) return;
    char *p, *m;
    if (code_ui_take_model(&p, &m)) {
        if (!switch_model(r, p, m)) {
            Arena t = {0};
            JValue *ev = ev_new(&t, "ui_error");
            json_put(&t, ev, S("message"), json_string(&t, str(arena_printf(&t, "Could not switch to %s/%s", p, m))));
            code_ui_event(ev);
            arena_reset(&t);
        }
        free(p);
        free(m);
    }
    char *lv = code_ui_take_thinking();
    if (lv) {
        apply_thinking(r, lv);
        free(lv);
    }
}

// The repetition guard's cap: how many turns in a row an identical assistant message may repeat
// before the run is stopped (env SAETTA_REPEAT_LIMIT, default 2). A small model on a long,
// self-similar context can fall into a fixed point and re-emit the same tool call forever; the
// guard breaks the loop rather than feeding the identical output back into the prompt.
// 0: off (the guard and the note on a repeated call's result); unset or not a number: 2.
int code_repeat_limit(void) {
    const char *v = getenv("SAETTA_REPEAT_LIMIT");
    if (!v || *v < '0' || *v > '9') return 2;
    return atoi(v);
}

// The assistant message's signature for the repetition guard: the tool calls' name and arguments
// joined in order, or the text when there is none. Two turns with the same signature emitted the
// same thing; a run that repeats one several times over is degenerate, not progressing.
void turn_signature(const JValue *msg, Buf *out) {
    const JValue *content = json_get(msg, "content");
    bool any = content && content->arr.len > 0;
    for (size_t i = 0; any && i < content->arr.len; i++) {
        const JValue *b = content->arr.items[i];
        Str type = json_strs(json_get(b, "type"));
        if (str_eqz(type, "toolCall")) {
            Str nm = json_strs(json_get(b, "name"));
            buf_adds(out, "call:");
            buf_addstr(out, nm);
            buf_addc(out, '=');
            const JValue *args = json_get(b, "arguments");
            if (args) {
                Buf js = {0};
                code_oai_js_write(&js, args); // stable JSON of the arguments
                buf_addstr(out, buf_str(&js));
                buf_free(&js);
            }
            buf_addc(out, ';');
        } else if (str_eqz(type, "text")) {
            Str t = json_strs(json_get(b, "text"));
            buf_printf(out, "text:%.*s;", (int)t.len, t.ptr);
        } else if (str_eqz(type, "thinking")) {
            buf_adds(out, "thinking");
        }
    }
    if (!any) buf_adds(out, "(empty)");
}

// The repetition guard's verdict for this turn's message: advance or reset the repeat count (*count:
// how many turns in a row repeated the signature in *store) and whether the run has hit limit (0:
// never). A differing turn stores its signature and clears the count; an identical one keeps the
// stored signature, so the next turn compares against it again.
bool turn_repeat_step(Buf *store, int *count, const JValue *msg, int limit) {
    Buf sig = {0};
    turn_signature(msg, &sig);
    Str s = buf_str(&sig), rs = buf_str(store);
    bool same = s.len > 0 && rs.len > 0 && s.len == rs.len && memcmp(s.ptr, rs.ptr, s.len) == 0;
    if (same) {
        buf_free(&sig);
        (*count)++;
    } else {
        buf_free(store);
        *count = 0;
        *store = sig;
    }
    return limit > 0 && *count >= limit;
}

static bool repeat_guard_step(Run *r, const JValue *msg) {
    return turn_repeat_step(&r->repeat_sig, &r->repeat_count, msg, code_repeat_limit());
}

static Err run_turns(Run *r, JValue **last_out, const char **last_id) {
    Arena *a = r->a;
    bool turn_started = false;
    r->repeat_count = 0; // a fresh run (or one after the guard stopped the last) starts clean
    buf_free(&r->repeat_sig);
    for (bool first = true;; first = false) {
        if (!first && !turn_started) emit(r, ev_new(a, "turn_start"));
        turn_started = false;
        ui_requests(r);
        if (code_mcp_turn_start()) mcp_tools(r); // turn_start: MCP sign-ins done elsewhere meanwhile (code_mcp.c)
        if (!r->tools_declared) TRY(declare_tool_changes(r)); // one declaration per request
        r->tools_declared = false;
        JValue *msg;
        if (r->resume_msg) { // a resumed run: its open round's answer is in the session already
            msg = r->resume_msg;
            r->resume_msg = NULL;
        } else
            TRY(stream_assistant(r, &msg));
        *last_out = msg;
        *last_id = code_session_leaf(r->session);
        Str stop = json_strs(json_get(msg, "stopReason"));
        JValue *results = json_new(a, J_ARRAY);
        bool more = false;
        bool capped = false;
        if (!str_eqz(stop, "error") && !str_eqz(stop, "aborted")) {
            const JValue *c = json_get(msg, "content");
            for (size_t i = 0; c && i < c->arr.len; i++) more |= str_eqz(json_strs(json_get(c->arr.items[i], "type")), "toolCall");
            // the repetition guard: an identical answer repeated several turns in a row is a
            // degenerate model (a fixed point on a self-similar context), not progress. Stop it
            // before the same tool call and its identical result are fed back into the prompt.
            capped = more && repeat_guard_step(r, msg);
            if (capped) {
                JValue *ev = ev_new(a, "ui_error");
                json_put(a, ev, S("message"), json_string(
                   a, str(arena_printf(
                   a, "Stopped: the model gave the same response %d times in a row (a repetition "
                      "loop). The run ended; start a new turn to steer it in a different direction.",
                   r->repeat_count + 1))));
                emit(r, ev);
                TRY(fail_repeating(r, msg, results));
                more = false;
            } else if (more && str_eqz(stop, "length")) TRY(fail_truncated(r, msg, results));
            else if (more) TRY(run_tools(r, msg, results));
        } else {
            // a non-repeating turn clears the guard's stored signature
            r->repeat_count = 0;
            buf_free(&r->repeat_sig);
        }
        JValue *te = ev_new(a, "turn_end");
        json_put(a, te, S("message"), msg);
        json_put(a, te, S("toolResults"), results);
        emit(r, te);
        if (g_abort || str_eqz(stop, "error") || str_eqz(stop, "aborted") || capped) break;
        if (r->plan_done) break; // submit_plan: the user decides next
        // the interactive mode's queues (runLoop's getSteeringMessages, then getFollowUpMessages
        // when the run would end): the message joins the run before its next turn
        bool steering = true;
        char *queued = take_queued(r, true, false);
        if (!queued && !more) queued = take_queued(r, steering = false, false);
        if (!more && !queued) break;
        // prepareNextTurn: _compactBeforeNextAssistantResponse
        code_autocompact_before_turn(&r->ac);
        if (queued) {
            emit(r, ev_new(a, "turn_start"));
            Err de = declare_tool_changes(r); // the declaration goes before the queued messages
            if (de) {
                free(queued);
                return de;
            }
            // steering or follow-up mode "all": every queued message joins this turn
            for (; queued; queued = take_queued(r, steering, true)) {
                JValue *user = user_message(a, code_skill_expand(a, &r->env, queued, NULL));
                free(queued);
                TRY(add_message(r, user));
            }
            turn_started = true;
            continue;
        }
    }
    return OK;
}

// ---- interactive mode (code_ui.c draws pi's screen; this is the agent's side) ----------------------

static struct termios g_cooked;
static volatile sig_atomic_t g_tty_saved;

// SIGTERM / SIGHUP: the terminal back as it was, the running bash commands stopped, then the exit
// pi makes: 0 from the interactive mode (interactive-mode.ts), 143 / 129 from print and json
// mode (print-mode.ts)
static volatile sig_atomic_t g_interactive;

static void on_term(int sig) {
    // everything the screen turned on (mouse, keyboard protocols, the alternate screen, raw mode)
    screen_restore_signal_safe();
    if (g_tty_saved) tcsetattr(0, TCSANOW, &g_cooked);
    code_tools_kill_detached();
    _exit(g_interactive ? 0 : sig == SIGHUP ? 129 : 143);
}

struct CodeUiHost {
    Run *r;
};

static void host_prompt(CodeUiHost *h, const char *text) {
    Run *r = h->r;
    g_abort = 0;
    Err e = prompt(r, text);
    if (e) {
        Arena a = {0};
        JValue *ev = ev_new(&a, "ui_error");
        json_put(&a, ev, S("message"), json_string(&a, str(arena_printf(&a, "saetta code: %s", e))));
        code_ui_event(ev);
        arena_reset(&a);
    }
}

static void host_new_session(CodeUiHost *h) {
    Run *r = h->r;
    Arena *a = r->a;
    if (code_session_open(a, &r->env, false, false, &r->session)) return;
    r->env.session_id = json_str(json_get(code_session_header(r->session), "id"));
    r->env.session_file = code_session_path(r->session);
    JValue *f = json_new(a, J_OBJECT);
    json_put(a, f, S("provider"), json_string(a, str(r->model.provider)));
    json_put(a, f, S("modelId"), json_string(a, str(r->model.id)));
    (void)code_session_append(r->session, "model_change", f);
    f = json_new(a, J_OBJECT);
    json_put(a, f, S("thinkingLevel"), json_string(a, str(r->model.thinking)));
    (void)code_session_append(r->session, "thinking_level_change", f);
}

static void host_set_thinking(CodeUiHost *h, const char *level) { apply_thinking(h->r, level); }

static void host_recover(CodeUiHost *h) {
    Run *r = h->r;
    DurRecovery *rec = r->pending;
    r->pending = NULL;
    if (!rec) return;
    g_abort = 0;
    Err e = resume_run(r, rec, true);
    if (e) ui_note(r, "ui_error", arena_printf(r->a, "saetta code: %s", e));
}

static void apply_thinking(Run *r, const char *level) {
    Arena *a = r->a;
    if (r->model.thinking && !strcmp(r->model.thinking, level)) return;
    r->model.thinking = arena_strdup(a, level);
    r->env.thinking = r->model.thinking;
    JValue *f = json_new(a, J_OBJECT);
    json_put(a, f, S("thinkingLevel"), json_string(a, str(level)));
    (void)code_session_append(r->session, "thinking_level_change", f);
}

static const JValue *host_entries(CodeUiHost *h, const char **leaf) {
    *leaf = code_session_leaf(h->r->session);
    return code_session_entries(h->r->session);
}

static const JValue *host_messages(CodeUiHost *h) { return code_session_messages(h->r->session); }

static void host_set_leaf(CodeUiHost *h, const char *id) { code_session_set_leaf(h->r->session, id); }

static bool host_set_model(CodeUiHost *h, const char *provider, const char *id) { return switch_model(h->r, provider, id); }

// ---- the session commands' side (code_sessions_ui.c draws them; code_sessions.c does the work) ----

static CodeSession *host_session(CodeUiHost *h) { return h->r->session; }

// createAgentSession for a session made current (/fork, /clone, /resume): its thinking level
// restored from the branch (or recorded when the branch has none), the model and thinking level
// recorded in a session without messages.
static void use_session(Run *r, CodeSession *s) {
    Arena *a = r->a;
    r->session = s;
    r->env.session_id = json_str(json_get(code_session_header(s), "id"));
    r->env.session_file = code_session_path(s);
    bool existing = code_session_messages(s)->arr.len > 0;
    const char *recorded = json_str(code_session_last(s, "thinking_level_change", "thinkingLevel"));
    const char *level = r->model.thinking ? r->model.thinking : "medium";
    if (existing && recorded) level = recorded;
    else if (existing) {
        JValue *settings = read_json(a, path_join(a, r->env.agent_dir, "settings.json"));
        const char *d = json_str(json_get(settings, "defaultThinkingLevel"));
        level = d ? d : "medium";
    }
    if (!r->model.reasoning) level = "off";
    level = arena_strdup(a, level);
    if (!existing) {
        JValue *f = json_new(a, J_OBJECT);
        json_put(a, f, S("provider"), json_string(a, str(r->model.provider)));
        json_put(a, f, S("modelId"), json_string(a, str(r->model.id)));
        (void)code_session_append(s, "model_change", f);
    }
    if (!existing || !recorded) {
        JValue *f = json_new(a, J_OBJECT);
        json_put(a, f, S("thinkingLevel"), json_string(a, str(level)));
        (void)code_session_append(s, "thinking_level_change", f);
    }
    r->model.thinking = level;
    r->env.thinking = level;
}

// A session loaded after the start lives in an arena of its own, freed when the next one replaces
// it (a long session that resumes and imports many keeps one tree in memory, not all of them).
static Arena *session_arena_new(void) { return xcalloc(1, sizeof(Arena)); }

static void session_arena_drop(Arena *sa) {
    if (!sa) return;
    arena_reset(sa);
    free(sa);
}

// The session in sa made current; the previous loaded one's arena freed.
static void session_arena_use(Run *r, Arena *sa) {
    Arena *old = r->session_arena;
    r->session_arena = sa;
    if (old != sa) session_arena_drop(old);
}

// A fork may share its parent's entries: it stays in the run's arena, and the parent's arena (a
// loaded session's) is kept until the next /resume or /import replaces them both.
static const char *host_fork(CodeUiHost *h, const char *entry_id, bool at, char **selected) {
    Run *r = h->r;
    CodeSession *s;
    const char *err = code_sessions_fork(r->a, r->session, json_str(json_get(code_session_header(r->session), "cwd")), entry_id, at, &s, selected);
    if (!err) use_session(r, s);
    return err;
}

// AgentSessionRuntime.switchSession: the session file opened; the process moves to its folder, as
// pi's runtime does, unless it stays here (cwdOverride: the session's folder is gone).
static const char *host_resume(CodeUiHost *h, const char *path, bool stay) {
    Run *r = h->r;
    CodeSession *s;
    Arena *sa = session_arena_new();
    Err e = code_session_open_path(sa, path, &s);
    if (e) {
        const char *m = arena_printf(r->a, "Failed to resume session: %s", e);
        session_arena_drop(sa);
        return m;
    }
    const char *cwd = json_str(json_get(code_session_header(s), "cwd"));
    if (!stay && cwd && *cwd && strcmp(cwd, r->env.cwd)) {
        if (chdir(cwd) != 0) {
            const char *m = arena_printf(r->a, "Failed to resume session: %s", strerror(errno));
            session_arena_drop(sa);
            return m;
        }
        r->env.cwd = arena_strdup(r->a, cwd);
        // createRuntime in another folder: its own project trust, then its resources under it,
        // and the MCP servers of that folder (code_mcp.c)
        (void)code_trust_trusted(&r->env);
        code_resources_reload(&r->env);
        code_mcp_restart(&r->env);
    }
    use_session(r, s);
    session_arena_use(r, sa);
    return NULL;
}

// AgentSession.compact (manual), on the agent thread: compaction_start, then compaction_end with
// the result, the error or the abort, as pi emits them.
static void host_compact(CodeUiHost *h, const char *instructions) {
    Run *r = h->r;
    Arena *a = r->a;
    g_abort = 0;
    JValue *ev = ev_new(a, "compaction_start");
    json_put(a, ev, S("reason"), json_string(a, S("manual")));
    code_ui_event(ev);
    // settingsManager.getCompactionKeepRecentTokens(model): the merged settings, the model's override
    int64_t keep = code_compaction_settings(code_settings_merged(a, &r->env), r->model.provider, r->model.id).keep_recent_tokens;
    const JValue *entry = NULL;
    const char *err = code_sessions_compact(a, r->session, &r->model, &r->env, instructions && *instructions ? instructions : NULL, keep, &entry);
    bool aborted = g_abort || (err && !strcmp(err, "aborted"));
    JValue *end = ev_new(a, "compaction_end");
    json_put(a, end, S("reason"), json_string(a, S("manual")));
    if (!err && entry) {
        JValue *res = json_new(a, J_OBJECT);
        json_put(a, res, S("summary"), json_get(entry, "summary"));
        json_put(a, res, S("firstKeptEntryId"), json_get(entry, "firstKeptEntryId"));
        json_put(a, res, S("tokensBefore"), json_get(entry, "tokensBefore"));
        if (json_get(entry, "usage")) json_put(a, res, S("usage"), json_get(entry, "usage"));
        json_put(a, res, S("details"), json_get(entry, "details"));
        json_put(a, end, S("result"), res);
    }
    json_put(a, end, S("aborted"), json_bool(a, !entry && aborted));
    json_put(a, end, S("willRetry"), json_bool(a, false));
    if (err && !aborted) json_put(a, end, S("errorMessage"), json_string(a, str(arena_printf(a, "Compaction failed: %s", err))));
    code_ui_event(end);
}

// Whether two paths name the same folder.
static bool same_dir(const char *x, const char *y) {
    char rx[PATH_MAX], ry[PATH_MAX];
    if (!strcmp(x, y)) return true;
    return realpath(x, rx) && realpath(y, ry) && !strcmp(rx, ry);
}

// Whether key (a download name or a folder) is the pack this process runs.
static bool key_is_current(Arena *a, const Run *r, const char *key) {
    if (!r->pack) return false;
    if (!strcmp(r->pack, key)) return true;
    const DownloadPack *p = download_find(key);
    char *dir = (char *)key;
    if (p && download_pack_dir(a, p, &dir)) return false;
    const DownloadPack *q = download_find(r->pack);
    char *cur = (char *)r->pack;
    if (q && download_pack_dir(a, q, &cur)) return false;
    return same_dir(dir, cur);
}

// The adapter loaded with the engine whose folder is the one key names (as --lora-modules takes
// it), or -1.
static ptrdiff_t loaded_adapter(Arena *a, const Run *r, const char *key) {
    char *dir;
    if (!r->lora_dirs || download_lora_dir(a, key, &dir)) return -1;
    for (size_t i = 0; i < r->nloras; i++)
        if (same_dir(r->lora_dirs[i], dir)) return (ptrdiff_t)i;
    return -1;
}

// /model's ids of the models the engine in this process runs (with adapters loaded): the pack
// (its base model) and "<pack>+<adapter>". *name: the adapter's name, NULL for the base model.
static bool inplace_model(Arena *a, const Run *r, const char *id, const char **name) {
    *name = NULL;
    if (!r->nloras || !r->pack) return false;
    const char *plus = strchr(id, '+');
    if (!plus) return key_is_current(a, r, id);
    if (!key_is_current(a, r, arena_strndup(a, id, (size_t)(plus - id)))) return false;
    ptrdiff_t k = loaded_adapter(a, r, plus + 1);
    if (k < 0) return false;
    *name = r->lora_names[k];
    return true;
}

static bool switch_model(Run *r, const char *provider, const char *id) {
    const char *lora;
    if (!strcmp(provider, "saetta") && inplace_model(r->a, r, id, &lora)) {
        // the same engine: the base model or one of its adapters, picked by the request's model
        use_adapter(r, lora);
        r->env.model = r->model.id;
        JValue *f = json_new(r->a, J_OBJECT);
        json_put(r->a, f, S("provider"), json_string(r->a, str(r->model.provider)));
        json_put(r->a, f, S("modelId"), json_string(r->a, str(r->model.id)));
        (void)code_session_append(r->session, "model_change", f);
        return true;
    }
    if (r->model.engine) return !strcmp(provider, r->model.provider) && !strcmp(id, r->model.id);
    Arena *a = r->a;
    CodeModel keep = r->model;
    Args o = {.provider = arena_strdup(a, provider), .model = arena_strdup(a, id)};
    JValue *settings = read_json(a, path_join(a, r->env.agent_dir, "settings.json"));
    if (find_model(r, &o, settings)) {
        r->model = keep;
        return false;
    }
    r->model.thinking = r->model.reasoning ? keep.thinking : "off";
    r->model.engine = NULL;
    r->env.provider = r->model.provider;
    r->env.model = r->model.id;
    r->env.thinking = r->model.thinking;
    code_monitor_set_model(NULL, r->model.provider, r->model.base_url);
    JValue *f = json_new(a, J_OBJECT);
    json_put(a, f, S("provider"), json_string(a, str(r->model.provider)));
    json_put(a, f, S("modelId"), json_string(a, str(r->model.id)));
    (void)code_session_append(r->session, "model_change", f);
    return true;
}

// What /model lists: the model packs this Mac can run in process (downloaded or not; the ones that
// need more memory than it has marked), each downloaded one followed by the LoRA adapters that fit
// it, then the adapters not downloaded or without their base model, then the openai-completions
// models of pi's models.json.
static bool pack_is_current(Arena *a, const Run *r, const DownloadPack *p) {
    if (!r->pack) return false;
    if (!strcmp(r->pack, p->name)) return true;
    char *dir;
    return !download_pack_dir(a, p, &dir) && !strcmp(dir, r->pack);
}

// The adapters that fit the downloaded pack `key` (title, label as the footer shows it, model id
// mid), after it in out: the ones found on this Mac and those loaded with the engine.
static void list_adapters(Arena *a, const Run *r, const DownloadAdapter *ads, size_t nads, const CodeUiModel *pk,
                          const char *key, const char *mid, bool cur, CodeUiModel *out, size_t *n, CodeUiModel *current) {
    bool *shown = ARENA_ARRAY(a, bool, r->nloras + 1);
    const char *plabel = pk->label ? pk->label : pk->name, *pbrief = pk->label_brief ? pk->label_brief : plabel;
    for (size_t i = 0; i < nads + (cur ? r->nloras : 0); i++) {
        const char *akey, *title, *adir;
        if (i < nads) {
            if (!ads[i].have || download_lora_check(a, ads[i].dir, mid)) continue;
            akey = ads[i].key, title = ads[i].title, adir = ads[i].dir;
        } else { // loaded from a folder not found by the scan
            size_t k = i - nads;
            if (shown[k]) continue;
            akey = r->lora_dirs[k], title = r->lora_names[k], adir = r->lora_dirs[k];
        }
        ptrdiff_t k = cur ? loaded_adapter(a, r, adir) : -1;
        if (k >= 0) shown[k] = true;
        const char *served = k >= 0 ? r->lora_names[k] : download_lora_name(a, akey);
        CodeUiModel m = {.provider = "saetta", .id = arena_printf(a, "%s+%s", key, akey), .name = title, .reasoning = true,
                         .context_window = 204800, .pack = true, .adapter = true, .too_big = pk->too_big,
                         .min_ram_gb = pk->min_ram_gb, .note = arena_printf(a, "adapter of %s", pk->name), .inplace = k >= 0,
                         .label = arena_printf(a, "%s + %s", plabel, served), .label_brief = arena_printf(a, "%s + %s", pbrief, served)};
        if (k >= 0) m.context_window = r->model.context_window;
        // a session that uses another one's model: adapters load with the model, in that session
        if (code_share_joined()) m.blocked = "loads with the model: pick it in the session that loaded the model";
        if (k >= 0 && r->lora_cur && !strcmp(r->lora_cur, served)) *current = m;
        out[(*n)++] = m;
    }
}

// An adapter's base model for /model: the last part of the name its config gives.
static const char *base_title(Arena *a, const char *base) {
    if (!base) return "its base model";
    const char *sl = strrchr(base, '/');
    return arena_strdup(a, sl && sl[1] ? sl + 1 : base);
}

static CodeUiModel *list_models(Arena *a, const Run *r, size_t *n, CodeUiModel *current) {
    *n = 0;
    JValue *models = read_json(a, path_join(a, r->env.agent_dir, "models.json"));
    const JValue *providers = json_get(models, "providers");
    DownloadAdapter *ads;
    size_t nads = download_adapters(a, &ads);
    size_t cap = 2 * DOWNLOAD_NPACKS + 1 + (nads + r->nloras + 1) * (DOWNLOAD_NPACKS + 2); // packs, Inkling's drafter, adapters
    for (size_t i = 0; providers && json_is(providers, J_OBJECT) && i < providers->obj.len; i++) {
        const JValue *list = json_get(providers->obj.items[i].val, "models");
        cap += json_is(list, J_ARRAY) ? list->arr.len : 0;
    }
    CodeUiModel *out = arena_alloc(a, (cap + 1) * sizeof *out);
    const uint64_t ram = fit_ram_bytes();
    // the downloaded packs' model ids, for the adapters without a pack that fits
    const char *have_id[DOWNLOAD_NPACKS] = {0};
    // where each pack's rows end in out (its drafter and adapters included), so that an adapter
    // listed apart goes right after its base model's rows; SIZE_MAX: the pack is not listed
    size_t group_end[DOWNLOAD_NPACKS];
    for (size_t i = 0; i < DOWNLOAD_NPACKS; i++) group_end[i] = SIZE_MAX;
    for (size_t i = 0; i < download_npacks(); i++) {
        const DownloadPack *p = &download_packs[i];
        if (!p->min_ram_gb) continue; // adapters are listed under their base model
        char *dir;
        bool have = !download_pack_dir(a, p, &dir) && download_dir_has_pack(a, dir);
        CodeUiModel m = {.provider = "saetta", .id = p->name, .name = p->title ? p->title : p->name, .reasoning = true,
                         .context_window = have ? download_default_ctx(a, dir) : SESSION_CTX_START, .pack = true, .unavailable = !have,
                         .too_big = ram && ((uint64_t)p->min_ram_gb << 30) > ram, .disk_gb = p->disk_gb, .min_ram_gb = p->min_ram_gb};
        if (have) cfg_pack_label(a, m.name, p->gguf_file, dir, &m.label, &m.label_brief);
        // Inkling's DSpark drafter (src/inkling.c ds_load uses it when downloaded): a word on the
        // model's row, and a row of its own that downloads it
        const DownloadPack *dr = !strcmp(p->name, "inkling") ? download_find("inkling-dspark") : NULL;
        char *ddir;
        const bool dhave = dr && !download_pack_dir(a, dr, &ddir) && file_exists(path_join(a, ddir, "mtp.safetensors"));
        if (dr) m.drafter_note = dhave ? "DSpark drafter: downloaded" : "DSpark drafter: not downloaded (0.6 GB)";
        bool cur = pack_is_current(a, r, p);
        if (cur) {
            m.unavailable = false;
            m.context_window = r->model.context_window;
            m.inplace = r->nloras > 0;
            if (!r->lora_cur) *current = m;
        }
        out[(*n)++] = m;
        if (dr)
            out[(*n)++] = (CodeUiModel){.provider = "saetta", .id = dr->name, .name = dr->title, .pack = true, .drafter = true,
                                        .unavailable = !dhave, .too_big = m.too_big, .disk_gb = dr->disk_gb, .min_ram_gb = p->min_ram_gb};
        group_end[i] = *n;
        if (!have) continue;
        const ModelInfo *mi = model_info_dir(a, dir);
        have_id[i] = mi ? mi->id : NULL;
        if (!m.too_big) list_adapters(a, r, ads, nads, &m, p->name, have_id[i], cur, out, n, current);
        group_end[i] = *n;
    }
    if (r->pack && !current->id) { // a pack folder that is not a known download
        CodeUiModel m = {.provider = "saetta", .id = r->pack, .name = r->base_id ? r->base_id : r->model.id, .reasoning = true,
                         .context_window = r->model.context_window, .pack = true, .inplace = r->nloras > 0};
        cfg_pack_label(a, NULL, NULL, r->pack, &m.label, &m.label_brief);
        if (!r->lora_cur) *current = m;
        out[(*n)++] = m;
        const ModelInfo *mi = model_info_dir(a, r->pack);
        list_adapters(a, r, ads, nads, &m, r->pack, mi ? mi->id : NULL, true, out, n, current);
    }
    // the adapters not downloaded (a download from the list, then a switch to it on a base model
    // here), and those whose base model is not here (greyed)
    // Each goes right after the rows of its base model: the pack it would run on, else (a catalog
    // adapter) where the catalog lists it, else the listed pack whose repository name is closest to
    // that base model's; else at the end of the packs.
    CodeUiModel *late = ARENA_ARRAY(a, CodeUiModel, nads + 1);
    size_t *late_at = ARENA_ARRAY(a, size_t, nads + 1), nlate = 0;
    for (size_t k = 0; k < nads; k++) {
        const DownloadAdapter *ad = &ads[k];
        // the base pack it would run on: the current one when it fits, else the first that does
        const char *then = NULL;
        size_t anchor = SIZE_MAX;
        for (int pass = 0; pass < 2 && !then; pass++)
            for (size_t i = 0; i < download_npacks() && !then; i++) {
                const DownloadPack *p = &download_packs[i];
                if (!have_id[i] || (ram && ((uint64_t)p->min_ram_gb << 30) > ram) || (pass == 0 && !pack_is_current(a, r, p)))
                    continue;
                if (ad->have ? !download_lora_check(a, ad->dir, have_id[i]) : download_lora_base_fits(ad->base, have_id[i])) {
                    then = p->name;
                    anchor = i;
                }
            }
        if (ad->have && then) continue; // listed under its base models
        // a catalog adapter: after the last listed pack before its own catalog entry (27b-pi
        // follows 27b-4bit)
        if (anchor == SIZE_MAX && ad->dl)
            for (size_t i = (size_t)(ad->dl - download_packs); i-- > 0 && anchor == SIZE_MAX;)
                if (group_end[i] != SIZE_MAX) anchor = i;
        // else the pack whose repository name is closest to the base model's: it starts with it,
        // the shortest such (Qwen3.8-27B-4bit before Qwen3.8-27B-TURBO-...)
        if (anchor == SIZE_MAX && ad->base) {
            size_t best = SIZE_MAX;
            for (size_t i = 0; i < download_npacks(); i++) {
                const DownloadPack *p = &download_packs[i];
                if (!p->min_ram_gb || group_end[i] == SIZE_MAX || !p->repo) continue;
                const char *bl = strrchr(ad->base, '/'), *rl = strrchr(p->repo, '/');
                bl = bl ? bl + 1 : ad->base;
                rl = rl ? rl + 1 : p->repo;
                if (bl[0] && !strncasecmp(rl, bl, strlen(bl)) && strlen(rl) < best) best = strlen(rl), anchor = i;
            }
        }
        const char *bt = base_title(a, ad->base);
        CodeUiModel m = {.provider = "saetta", .id = ad->key, .name = ad->title, .reasoning = true, .context_window = 204800,
                         .pack = true, .adapter = true, .unavailable = !ad->have, .disk_gb = ad->disk_gb,
                         .note = arena_printf(a, "adapter of %s", bt), .then = then ? arena_printf(a, "%s+%s", then, ad->key) : NULL,
                         .blocked = then ? NULL : arena_printf(a, "needs %s, not on this Mac", bt)};
        late[nlate] = m;
        late_at[nlate++] = anchor != SIZE_MAX && group_end[anchor] != SIZE_MAX ? group_end[anchor] : *n;
    }
    // inserted in place, stable: the ones at the same position keep their order
    if (nlate) {
        size_t total = *n + nlate;
        CodeUiModel *merged = ARENA_ARRAY(a, CodeUiModel, cap + 1);
        size_t w = 0;
        for (size_t pos = 0; pos <= *n; pos++) {
            for (size_t k = 0; k < nlate; k++)
                if (late_at[k] == pos) merged[w++] = late[k];
            if (pos < *n) merged[w++] = out[pos];
        }
        memcpy(out, merged, total * sizeof *out);
        *n = total;
    }
    for (size_t i = 0; providers && json_is(providers, J_OBJECT) && i < providers->obj.len; i++) {
        const JMember *p = &providers->obj.items[i];
        const JValue *list = json_get(p->val, "models");
        for (size_t k = 0; json_is(list, J_ARRAY) && k < list->arr.len; k++) {
            const JValue *m = list->arr.items[k];
            const char *api = json_str(json_get(m, "api")) ? json_str(json_get(m, "api")) : json_str(json_get(p->val, "api"));
            if (!api || strcmp(api, "openai-completions") || !json_str(json_get(m, "id"))) continue;
            out[(*n)++] = (CodeUiModel){.provider = str_z(a, p->key), .id = json_str(json_get(m, "id")), .name = json_str(json_get(m, "name")),
                                        .reasoning = jbool(json_get(m, "reasoning"), false),
                                        .context_window = juint(json_get(m, "contextWindow"), 128000)};
        }
    }
    return out;
}

// The interactive mode chose a model this process cannot switch to in place (another pack, or
// away from the engine): saetta code starts again on it once the UI has ended, the session
// continued (-c), the other options kept.
static void host_restart(CodeUiHost *h, const char *provider, const char *id) {
    Run *r = h->r;
    free(r->restart_provider);
    free(r->restart_id);
    r->restart_provider = strdup(provider);
    r->restart_id = strdup(id);
}

static void restart_on(Run *r) {
    Arena *a = r->a;
    char self[PATH_MAX];
    uint32_t sz = sizeof self;
    if (_NSGetExecutablePath(self, &sz) != 0) return;
    VEC(const char *) v = {0};
    vec_push(&v, self);
    vec_push(&v, "code");
    for (size_t i = 0; i < r->argc; i++) {
        const char *x = r->argv[i];
        bool more = i + 1 < r->argc;
        if (!strcmp(x, "--lora-modules")) { // the adapters go with the pack they were given for
            while (i + 1 < r->argc && r->argv[i + 1][0] != '-') i++;
            continue;
        }
        bool takes = !strcmp(x, "--provider") || !strcmp(x, "--model") || !strcmp(x, "--pack") || !strcmp(x, "--thinking") ||
                     !strcmp(x, "--mode") || !strcmp(x, "--system-prompt") || !strcmp(x, "--append-system-prompt") ||
                     !strcmp(x, "--tools") || !strcmp(x, "--ctx") || !strcmp(x, "--session") || !strcmp(x, "--skill") ||
                     !strcmp(x, "--lora") || !strcmp(x, "--default-chat-template-kwargs");
        if (takes && more) {
            if (strcmp(x, "--provider") && strcmp(x, "--model") && strcmp(x, "--pack") && strcmp(x, "--session") &&
                strcmp(x, "--lora")) {
                vec_push(&v, x);
                vec_push(&v, r->argv[i + 1]);
            }
            i++;
        } else if (x[0] == '-' && strcmp(x, "-c") && strcmp(x, "--continue")) vec_push(&v, x);
        // prompts are not run again
    }
    // a LoRA adapter on a pack: "<pack>+<adapter>"
    const char *plus = !strcmp(r->restart_provider, "saetta") ? strchr(r->restart_id, '+') : NULL;
    const char *rpack = plus ? arena_strndup(a, r->restart_id, (size_t)(plus - r->restart_id)) : r->restart_id;
    if (plus) {
        const char *served = download_lora_name(a, plus + 1);
        vec_push(&v, "--pack");
        vec_push(&v, rpack);
        vec_push(&v, "--lora-modules");
        vec_push(&v, arena_printf(a, "%s=%s", served, plus + 1));
        vec_push(&v, "--model");
        vec_push(&v, served);
    } else if (!strcmp(r->restart_provider, "saetta")) {
        vec_push(&v, "--pack");
        vec_push(&v, r->restart_id);
    } else {
        vec_push(&v, "--provider");
        vec_push(&v, r->restart_provider);
        vec_push(&v, "--model");
        vec_push(&v, r->restart_id);
    }
    // the current folder's project trust goes on, for that folder only (never --approve: the
    // next process resolves every other folder by its own decision, as pi's projectTrustByCwd)
    code_trust_export_restart(&r->env);
    // the conversation goes on in this session's own file (never "the latest in the folder"); one
    // not written yet (no conversation) starts fresh; --no-session stays as it was
    if (code_session_written(r->session)) {
        vec_push(&v, "--session");
        vec_push(&v, code_session_path(r->session));
    }
    vec_push(&v, NULL);
    code_tools_kill_detached();
    // the holder keeps the lock across the exec: the record says restarting (with the pack's folder)
    // before the sessions that use it are let go, so no other session loads a model in between;
    // the next image takes the lock, or gives it up
    if (code_share_holding()) {
        char *dir = NULL;
        if (!strcmp(r->restart_provider, "saetta")) {
            const DownloadPack *pk = download_find(rpack);
            char rp[PATH_MAX];
            if (!pk || download_pack_dir(a, pk, &dir)) dir = realpath(rpack, rp) ? arena_strdup(a, rp) : (char *)rpack;
        }
        (void)instance_inproc_restarting(dir ? dir : "");
    }
    code_share_end(true); // a shared model: this session leaves it, or (its holder) lets the others go (confirmed)
    fflush(NULL);
    execv(self, (char *const *)v.ptr);
    int e = errno;
    code_trust_cancel_restart();
    errno = e;
    fprintf(stderr, "saetta code: cannot start again on %s/%s: %s\n", r->restart_provider, r->restart_id, strerror(errno));
    (void)a;
    vec_free(&v);
}

// /model's list after /model added, edited or removed a provider of models.json: built in an arena
// of its own (the UI thread calls it, maybe while the agent thread uses r->a). Two arenas take
// turns: the list before stays valid (the UI may still hold its strings until it takes the new
// one), the one before that is freed.
static const CodeUiModel *host_reload_models(CodeUiHost *h, size_t *n) {
    static Arena lists[2];
    static int shown = 1; // the arena of the list the UI holds now
    int next = shown ^ 1;
    arena_reset(&lists[next]);
    CodeUiModel cur = {0};
    const CodeUiModel *m = list_models(&lists[next], h->r, n, &cur);
    if (m) shown = next;
    return m;
}

// Each Esc counts (any nonzero value aborts): an automatic compaction gives back only the presses
// that stopped it (code_autocompact.c run_auto), so a later one still stops the run.
static void host_abort(CodeUiHost *h) {
    (void)h;
    __atomic_fetch_add(&g_abort, 1, __ATOMIC_SEQ_CST);
}

// ---- for /export, /share and /import (code_cmds.c) ---------------------------------------------------

static const char *host_session_file(CodeUiHost *h) { return code_session_path(h->r->session); }

// getSessionDir: the folder of the session file, else the default one for the cwd
// (agent_dir/sessions/--<cwd with / and : as ->--)
static const char *host_session_dir(CodeUiHost *h) {
    Run *r = h->r;
    const char *p = code_session_path(r->session);
    if (p && strrchr(p, '/')) return arena_strndup(r->a, p, (size_t)(strrchr(p, '/') - p));
    const char *c = r->env.cwd;
    while (*c == '/') c++;
    char *safe = arena_printf(r->a, "--%s--", c);
    for (char *q = safe + 2; *q; q++)
        if (*q == '/' || *q == '\\' || *q == ':') *q = '-';
    return path_join(r->a, path_join(r->a, r->env.agent_dir, "sessions"), safe);
}

static const char *host_session_cwd(CodeUiHost *h) { return h->r->env.cwd; }

// state.systemPrompt: the transcript's system prompt, else the one the next prompt starts with
// (pi's agent holds it from its creation)
static const char *host_system_prompt(CodeUiHost *h) {
    Run *r = h->r;
    const JValue *msgs = code_session_messages(r->session);
    bool have = false;
    for (size_t i = 0; msgs && i < msgs->arr.len && !have; i++)
        have = str_eqz(json_strs(json_get(msgs->arr.items[i], "role")), "system");
    JValue *sys = NULL;
    if (have) sys = current_system(r->a, msgs);
    else if (code_system_message(r->a, &r->env, r->tools, r->ntools, &sys)) return NULL;
    return str_z(r->a, code_system_text(r->a, sys));
}

// state.tools as the export lists them: name, description, parameters
static const JValue *host_tool_decls(CodeUiHost *h) {
    Run *r = h->r;
    Arena *a = r->a;
    JValue *schemas = code_tool_schemas(a, r->tools, r->ntools), *out = json_new(a, J_ARRAY);
    for (size_t i = 0; i < schemas->arr.len; i++) {
        const JValue *f = json_get(schemas->arr.items[i], "function");
        JValue *d = json_new(a, J_OBJECT);
        json_put(a, d, S("name"), (JValue *)json_get(f, "name"));
        json_put(a, d, S("description"), (JValue *)json_get(f, "description"));
        json_put(a, d, S("parameters"), (JValue *)json_get(f, "parameters"));
        json_push(a, out, d);
    }
    return out;
}

// The agent on another session file (AgentSessionRuntime createRuntime for a resume): its entries,
// id and file, run in cwd; the thinking level it recorded, when the model reasons.
static Err host_open_session(CodeUiHost *h, const char *path, const char *cwd) {
    Run *r = h->r;
    Arena *a = r->a;
    CodeSession *s;
    Arena *sa = session_arena_new();
    Err e = code_session_open_path(sa, path, &s);
    if (e) {
        e = arena_strdup(a, e);
        session_arena_drop(sa);
        return e;
    }
    r->session = s;
    session_arena_use(r, sa);
    bool moved = strcmp(cwd, r->env.cwd) != 0;
    r->env.cwd = arena_strdup(a, cwd);
    r->env.session_id = json_str(json_get(code_session_header(s), "id"));
    r->env.session_file = code_session_path(s);
    if (moved) {
        // createRuntime in another folder: its own project trust, then its resources under it,
        // and the MCP servers of that folder (code_mcp.c)
        (void)code_trust_trusted(&r->env);
        code_resources_reload(&r->env);
        code_mcp_restart(&r->env);
    }
    // the session's thinking level when it recorded one; else the current level, recorded (as the
    // start of a resumed session does)
    const char *lv = json_str(code_session_last(s, "thinking_level_change", "thinkingLevel"));
    if (lv && r->model.reasoning) {
        r->model.thinking = arena_strdup(a, lv);
        r->env.thinking = r->model.thinking;
    } else if (!lv) {
        JValue *f = json_new(a, J_OBJECT);
        json_put(a, f, S("thinkingLevel"), json_string(a, str(level_of(r))));
        (void)code_session_append(s, "thinking_level_change", f);
    }
    return OK;
}

// fd for the "@" completion: on PATH, else pi's managed copy in the agent folder
static const char *find_fd(Arena *a, const char *agent_dir) {
    const char *path = getenv("PATH");
    for (Str rest = str(path ? path : ""); rest.len;) {
        ptrdiff_t c = str_find_char(rest, ':', 0);
        Str dir = c >= 0 ? str_sub(rest, 0, (size_t)c) : rest;
        rest = c >= 0 ? str_sub(rest, (size_t)c + 1, rest.len) : S("");
        char *cand = path_join(a, str_z(a, dir), "fd");
        if (access(cand, X_OK) == 0) return cand;
    }
    char *managed = path_join(a, path_join(a, agent_dir, "bin"), "fd");
    return access(managed, X_OK) == 0 ? managed : NULL;
}

static const char *self_exe(Arena *a) {
    char self[PATH_MAX];
    uint32_t sz = sizeof self;
    return _NSGetExecutablePath(self, &sz) == 0 ? arena_strdup(a, self) : NULL;
}

// ---- the rpc mode's side (code_rpc.c runs the protocol) ---------------------------------------------

static CodeModel *rpc_model(CodeUiHost *h) { return &h->r->model; }
static CodeEnv *rpc_env(CodeUiHost *h) { return &h->r->env; }
static Arena *rpc_arena(CodeUiHost *h) { return h->r->a; }

static Err rpc_prompt(CodeUiHost *h, const char *text) {
    g_abort = 0;
    return prompt(h->r, text);
}

// setThinkingLevel's recording: the level set, an entry when it changes from before
static void rpc_set_thinking(CodeUiHost *h, const char *level, const char *before) {
    Run *r = h->r;
    Arena *a = r->a;
    const char *prev = before ? before : level_of(r);
    bool changing = strcmp(prev, level) != 0;
    r->model.thinking = arena_strdup(a, level);
    r->env.thinking = r->model.thinking;
    if (!changing) return;
    JValue *f = json_new(a, J_OBJECT);
    json_put(a, f, S("thinkingLevel"), json_string(a, str(level)));
    (void)code_session_append(r->session, "thinking_level_change", f);
}

// AgentSessionRuntime.newSession: SessionManager.create (inMemory for a session not persisted),
// newSession({parentSession}), then createRuntime's model and thinking level entries
static Err rpc_new_session(CodeUiHost *h, const char *parent) {
    Run *r = h->r;
    Arena *a = r->a;
    r->env.now_ms = wall_ms();
    CodeSession *s;
    TRY(code_session_open(a, &r->env, false, code_session_path(r->session) == NULL, &s));
    if (parent) json_put(a, (JValue *)code_session_header(s), S("parentSession"), json_string(a, str(parent)));
    use_session(r, s);
    return OK;
}

// AgentSessionRuntime.switchSession: SessionManager.open(path); a file that does not exist is a
// new session kept at that path (written at its first message)
static const char *rpc_switch_session(CodeUiHost *h, const char *path) {
    Run *r = h->r;
    char *abs = path[0] == '/' ? arena_strdup(r->a, path) : path_join(r->a, r->env.cwd, path);
    if (access(abs, F_OK) == 0) return host_resume(h, abs, false);
    Arena *sa = session_arena_new();
    r->env.now_ms = wall_ms();
    CodeSession *fresh, *s;
    Err e = code_session_open(sa, &r->env, false, true, &fresh);
    if (!e) e = code_session_from_entries(sa, abs, (JValue *)code_session_entries(fresh), &s);
    if (e) {
        session_arena_drop(sa);
        return arena_printf(r->a, "%s", e);
    }
    use_session(r, s);
    session_arena_use(r, sa);
    return NULL;
}

static void rpc_set_auto_retry(CodeUiHost *h, bool enabled) {
    (void)h;
    g_retry.enabled = enabled;
}

static void rpc_abort_retry(CodeUiHost *h) {
    if (g_retry_waiting) host_abort(h);
}

static Err rpc_mode(Run *r) {
    r->rpc = true;
    r->io = xcalloc(1, sizeof(Arena));
    r->env.abort = &g_abort;
    static CodeUiOps ui;
    ui = (CodeUiOps){host_prompt, host_new_session, host_set_thinking, host_entries, host_messages, host_set_leaf, host_set_model, host_abort,
                     host_restart, host_reload_models, .session_file = host_session_file, .session_dir = host_session_dir,
                     .session_cwd = host_session_cwd, .system_prompt = host_system_prompt, .tool_decls = host_tool_decls,
                     .open_session = host_open_session, .session = host_session, .fork = host_fork, .resume = host_resume,
                     .compact = host_compact};
    static CodeRpcOps ops;
    ops = (CodeRpcOps){.ui = &ui, .model = rpc_model, .env = rpc_env, .arena = rpc_arena, .prompt = rpc_prompt,
                       .set_thinking = rpc_set_thinking, .new_session = rpc_new_session, .switch_session = rpc_switch_session,
                       .set_auto_retry = rpc_set_auto_retry, .abort_retry = rpc_abort_retry};
    static CodeUiHost host;
    host.r = r;
    return code_rpc_run(&ops, &host);
}

// code_share.c's messages while the screen is up: a warning there.
static void share_notice(const char *msg) {
    Arena t = {0};
    JValue *ev = ev_new(&t, "ui_warning");
    json_put(&t, ev, S("message"), json_string(&t, str(msg)));
    code_ui_event(ev);
    arena_reset(&t);
}

static Err interactive(Run *r, const Args *o, const JValue *settings) {
    Arena *a = r->a;
    r->ui = true;
    tcgetattr(0, &g_cooked);
    g_tty_saved = 1;
    g_interactive = 1;
    r->env.abort = &g_abort;
    signal(SIGINT, SIG_IGN); // Ctrl-C is a key in raw mode
    const JValue *compaction = json_get(settings, "compaction");
    size_t nmodels;
    CodeUiModel cur = {0};
    CodeUiModel *models = list_models(a, r, &nmodels, &cur);
    CodeUiConfig cfg = {
        .cwd = r->env.cwd,
        .home = r->env.home,
        .agent_dir = r->env.agent_dir,
        .model = cur.id ? cur
                        : (CodeUiModel){.provider = r->model.provider, .id = r->model.id, .name = r->model.name, .reasoning = r->model.reasoning,
                                        .context_window = r->model.context_window},
        .thinking = r->model.thinking,
        .auto_compact = jbool(json_get(compaction, "enabled"), true),
        .fd_path = find_fd(a, r->env.agent_dir),
        .models = models,
        .nmodels = nmodels,
        .default_provider = json_str(json_get(settings, "defaultProvider")),
        .default_model = json_str(json_get(settings, "defaultModel")),
        .settings = settings,
        .resumed = (o->cont || o->session || r->recovered) && code_session_messages(r->session)->arr.len > 0,
        .recover = r->pending != NULL,
        .version = code_version,
    };
    cfg.engine = r->model.engine != NULL || code_share_holding(); // (the tests' stand-in holds no engine)
    cfg.self_exe = self_exe(a);
    CodeUiOps ops = {host_prompt, host_new_session, host_set_thinking, host_entries, host_messages,
                     host_set_leaf, host_set_model, host_abort, host_restart, host_reload_models,
                     .session_file = host_session_file, .session_dir = host_session_dir, .session_cwd = host_session_cwd,
                     .system_prompt = host_system_prompt, .tool_decls = host_tool_decls, .open_session = host_open_session,
                     .session = host_session, .fork = host_fork, .resume = host_resume, .compact = host_compact,
                     .recover = host_recover};
    CodeUiHost host = {r};
    // a stand-in for a slow model load, for the loader's test scenario: SAETTA_CODE_LOAD_DEMO_MS
    const char *demo = getenv("SAETTA_CODE_LOAD_DEMO_MS");
    if (demo && atoi(demo) > 0) {
        Splash *sp = splash_start(arena_printf(a, "Loading %s ...", r->model.name ? r->model.name : r->model.id));
        struct timespec ts = {atoi(demo) / 1000, (long)(atoi(demo) % 1000) * 1000000L};
        nanosleep(&ts, NULL);
        splash_stop(sp);
    }
    code_monitor_set_model(r->model.engine, r->model.provider, r->model.base_url);
    code_share_set_notice(share_notice); // the shared model's messages on the screen, never stderr under it
    Err e = code_ui_run(&cfg, &ops, &host, o->prompts.ptr, o->prompts.len);
    g_tty_saved = 0;
    code_share_set_notice(NULL);
    if (e && !strcmp(e, "AgentBusy")) {
        // the run ignored the abort: leave without touching what it uses
        code_tools_kill_detached();
        _exit(0);
    }
    if (!e && r->restart_id) restart_on(r);
    return e;
}

// ---- entry ---------------------------------------------------------------------------------------

// pi's package folder for the <docs> section: $SAETTA_CODE_PI_DOCS, else the managed install the
// `pi` on PATH belongs to (<agent>/bin/pi, <agent>/install/current-version), else none.
static const char *find_pi_docs(Arena *a) {
    const char *e = getenv("SAETTA_CODE_PI_DOCS");
    if (e) return e[0] ? e : NULL;
    const char *path = getenv("PATH");
    if (!path) return NULL;
    for (Str rest = str(path); rest.len;) {
        ptrdiff_t c = str_find_char(rest, ':', 0);
        Str dir = c >= 0 ? str_sub(rest, 0, (size_t)c) : rest;
        rest = c >= 0 ? str_sub(rest, (size_t)c + 1, rest.len) : S("");
        char *cand = path_join(a, str_z(a, dir), "pi");
        char real[PATH_MAX];
        if (!realpath(cand, real)) continue;
        char *bin = strrchr(real, '/');
        if (!bin || strcmp(bin, "/pi")) return NULL;
        *bin = 0;
        char *agent = strrchr(real, '/');
        if (!agent || strcmp(agent, "/bin")) return NULL;
        *agent = 0;
        char *install = path_join(a, real, "install");
        char *ver;
        size_t len;
        if (read_file(path_join(a, install, "current-version"), 256, &ver, &len)) return NULL;
        Str v = str_trim(str_n(ver, len));
        char *docs = arena_printf(a, "%s/releases/%.*s/node_modules/@earendil-works/pi-coding-agent", install, (int)v.len, v.ptr);
        free(ver);
        return file_exists(path_join(a, docs, "README.md")) ? docs : NULL;
    }
    return NULL;
}

// The engine whose conversation state a run saves: a save in progress ends before the process does.
static Engine *g_state_engine;
static void state_flush(void) {
    if (g_state_engine) server_engine_state_flush(g_state_engine);
}

// --lora-modules with --pack: each adapter's folder, and whether it fits the pack in dir as its
// adapter_config.json tells (saetta serve's check, download_lora_check), before the load.
static Err check_adapters(Arena *a, Run *r, const char *dir) {
    if (!r->nloras || r->lora_names) return OK;
    const ModelInfo *mi = model_info_dir(a, dir);
    const char *mid = mi ? mi->id : NULL;
    const char **names = ARENA_ARRAY(a, const char *, r->nloras), **dirs = ARENA_ARRAY(a, const char *, r->nloras);
    for (size_t i = 0; i < r->nloras; i++) {
        const char *spec = r->loras[i], *eq = strchr(spec, '=');
        names[i] = arena_strndup(a, spec, (size_t)(eq - spec));
        bool taken = mid && !strcmp(names[i], mid);
        for (size_t k = 0; k < i; k++) taken |= !strcmp(names[k], names[i]);
        if (taken) {
            fprintf(stderr, "saetta code: the LoRA name %s is taken (the base model or another adapter)\n", names[i]);
            return "BadLoraModule";
        }
        char *ad;
        TRY(download_lora_dir(a, eq + 1, &ad));
        dirs[i] = ad;
        const DownloadPack *dp = download_find(eq + 1);
        if (!file_exists(path_join(a, ad, "adapter_config.json"))) {
            fprintf(stderr, "saetta code: no LoRA adapter at %s%s%s\n", ad, dp ? "; download it with: saetta download " : "",
                    dp ? dp->name : "");
            return "NoAdapter";
        }
        const char *why = download_lora_check(a, ad, mid);
        if (why) {
            fprintf(stderr, "saetta code: the LoRA adapter %s (%s) does not fit %s: %s\n", names[i], ad, dir, why);
            return "LoraDoesNotFit";
        }
    }
    r->lora_names = names;
    r->lora_dirs = dirs;
    return OK;
}

// The model the session runs on, the engine described: the base model, or one of its adapters (a
// request whose model is an adapter's name runs with it): --model's (the base id or an adapter's
// name), else the first adapter.
static void use_adapter(Run *r, const char *name) {
    r->lora_cur = name;
    r->model.id = r->model.name = name ? name : r->base_id;
}

static Err pick_adapter(Run *r) {
    r->base_id = r->model.id;
    r->lora_cur = NULL;
    if (!r->nloras) return OK;
    const char *sel = r->lora_names[0], *want = r->want_model;
    if (want) {
        bool found = !strcmp(want, r->base_id);
        if (found) sel = NULL;
        for (size_t i = 0; i < r->nloras && !found; i++)
            if (!strcmp(want, r->lora_names[i])) sel = r->lora_names[i], found = true;
        if (!found) {
            fprintf(stderr, "saetta code: --model %s is neither the base model (%s) nor one of the adapters given\n", want,
                    r->base_id);
            return "UnknownModel";
        }
    }
    use_adapter(r, sel);
    // {"enable_thinking": false}: the session starts with thinking off (each request sets it)
    JValue *kw = NULL;
    Arena t = {0};
    if (r->kwargs && !json_parse(&t, str(r->kwargs), true, &kw)) {
        const JValue *et = json_get(kw, "enable_thinking");
        if (et && et->kind == J_BOOL && !et->b) r->model.thinking = "off";
    }
    arena_reset(&t);
    dbg("saetta code: %zu LoRA adapter%s loaded; the session runs on %s\n", r->nloras, r->nloras == 1 ? "" : "s", r->model.id);
    return OK;
}

// --pack: the engine in this process, described as `saetta start pi` describes the server to pi
// (launch.c pi_setup), so the requests stay byte for byte the same. The engine's own log lines
// go to ~/.saetta/code.log.
static Err open_engine(Arena *a, Run *r, const char *arg, const char *ctx, bool splash, bool interactive) {
    const DownloadPack *pk = download_find(arg);
    char *dir = (char *)arg;
    if (pk) TRY(download_pack_dir(a, pk, &dir));
    // a folder given by path (saetta start code passes one): the known pack in it, for its name
    for (size_t i = 0; !pk && i < download_npacks(); i++) {
        char *d;
        if (!download_pack_dir(a, &download_packs[i], &d) && !strcmp(d, dir)) pk = &download_packs[i];
    }
    if (!download_dir_has_pack(a, dir)) {
        dbg("saetta code: no model at %s%s%s\n", dir, pk ? "; download it with: saetta download " : "", pk ? arg : "");
        return "NoModel";
    }
    char *logdir = path_join(a, r->env.home, ".saetta");
    mkdir_p(logdir);
    FILE *log = fopen(path_join(a, logdir, "code.log"), "ae");
    if (log) {
        setvbuf(log, NULL, _IOLBF, 0);
        dbg_out = log;
    }
    TRY(check_adapters(a, r, dir));
    // adapters load with the model: not on one another Saetta Code runs
    int hpid = 0;
    if (r->nloras && !code_share_holding() && instance_inproc_running(&hpid) && hpid != getpid()) {
        if (!(g_share_recovering && interactive))
            fprintf(stderr, "saetta code: another Saetta Code (pid %d) runs the model in its process; LoRA adapters load with\n"
                            "the model: close it first.\n", hpid);
        return "EngineBusy";
    }
    // another Saetta Code runs the engine on this Mac: this one uses it (code_share.c)
    int joined = g_share_recovering ? code_share_join_until(a, dir, &r->model, g_share_deadline, r->env.abort)
                                    : code_share_join(a, dir, &r->model);
    if (joined) return joined > 0 ? OK : "EngineBusy";
    Err stub_err;
    if (code_share_stub(a, dir, &r->model, interactive, &stub_err)) { // the tests' stand-in
        if (!stub_err) stub_err = pick_adapter(r);
        return stub_err;
    }
    // the context saetta start gives a server (204800 tokens, Qwen4-35B-A3B 1M: download_default_ctx),
    // unless --ctx or SAETTA_CTX says otherwise; the engine lowers it to what this Mac's memory holds
    if (ctx) setenv("SAETTA_CTX", ctx, 1);
    else if (!getenv("SAETTA_CTX")) setenv("SAETTA_CTX", arena_printf(a, "%u", download_default_ctx(a, dir)), 1);
    uint64_t t0 = now_ns();
    // the loader while the engine loads (interactive runs only); the load itself runs here at full speed
    Splash *sp = splash ? splash_start(arena_printf(a, "Loading %s ...", pk && pk->title ? pk->title : (strrchr(arg, '/') && strrchr(arg, '/')[1] ? strrchr(arg, '/') + 1 : arg))) : NULL;
    if (!sp && !interactive && isatty(2)) fprintf(stderr, "saetta code: loading %s ...\r", pk ? arg : dir);
    Engine *e;
    Err err = server_engine_open(a, dir, r->loras, r->nloras, r->kwargs, &e);
    splash_stop(sp);
    if (!sp && !interactive && isatty(2)) fprintf(stderr, "\x1b[K");
    if (err && !strcmp(err, "EngineBusy") && g_share_recovering) return err; // another session took the model: join it
    if (err && g_share_recovering && interactive) { // under the screen: no stderr
        dbg("saetta code: cannot load %s: %s\n", dir, err);
        return err;
    }
    if (err && !strcmp(err, "EngineBusy")) {
        Server srv;
        int pid = 0;
        if (instance_running(&srv))
            fprintf(stderr, "saetta code: a saetta server is running (pid %d, port %u); one model runs at a time.\n"
                            "Use it: saetta start code (or saetta code without --pack), or stop it first (saetta stop).\n",
                    srv.pid, srv.port);
        else if (instance_inproc_running(&pid))
            fprintf(stderr, "saetta code: another Saetta Code (pid %d) is running the model; one model runs at a time.\n", pid);
        return err;
    }
    if (err && r->nloras && download_lora_error(err)) {
        fprintf(stderr, "saetta code: a LoRA adapter does not load on %s: %s (%s; log: ~/.saetta/code.log)\n", dir,
                download_lora_error(err), err);
        return err;
    }
    if (err) {
        fprintf(stderr, "saetta code: cannot load %s: %s (log: ~/.saetta/code.log)\n", dir, err);
        return err;
    }
    dbg("saetta code: %s loaded in process in %llu ms\n", dir, (unsigned long long)((now_ns() - t0) / 1000000));
    download_note_last(a, dir); // the pack saetta start and Saetta Code pick next time none is named
    // conversation state on the SSD (~/.saetta/state; SAETTA_STATE=0 turns it off): a resumed
    // session reads it instead of its history
    const char *sv = getenv("SAETTA_STATE");
    if (!(sv && !strcmp(sv, "0"))) {
        Err se = server_engine_state_enable(e, path_join(a, path_join(a, r->env.home, ".saetta"), "state"), code_version);
        if (se) dbg("saetta code: no conversation state on disk (%s)\n", se);
        else {
            g_state_engine = e;
            atexit(state_flush);
        }
    }
    CodeModel *m = &r->model;
    code_share_describe(a, m, server_engine_model(e), server_engine_context(e), "in-process");
    m->engine = e;
    // other Saetta Codes started later use this engine (code_share.c): from an interactive run only
    Err se = code_share_serve(m, interactive);
    if (se) dbg("saetta code: the model is not shared with other sessions: %s\n", se);
    return pick_adapter(r);
}

// --tools a,b,c (pi's order as given), --no-tools, else the defaults
static void pick_tools(Arena *a, const Args *o, Run *r) {
    if (o->no_tools) {
        r->tools = NULL;
        r->ntools = 0;
        return;
    }
    if (!o->tools) {
        r->tools = (const char **)default_tools;
        r->ntools = COUNT(default_tools);
        return;
    }
    size_t cap = 1;
    for (const char *p = o->tools; *p; p++) cap += *p == ',';
    r->tools = arena_alloc(a, cap * sizeof *r->tools);
    for (Str rest = str(o->tools); rest.len;) {
        ptrdiff_t c = str_find_char(rest, ',', 0);
        Str t = str_trim(c >= 0 ? str_sub(rest, 0, (size_t)c) : rest);
        rest = c >= 0 ? str_sub(rest, (size_t)c + 1, rest.len) : S("");
        if (t.len) r->tools[r->ntools++] = str_z(a, t);
    }
}

// ---- the first run (first-time-setup.ts, Saetta's way: a model pack on this Mac, or an
// OpenAI-compatible server in pi's models.json) ----------------------------------------------------

static bool ask_yes(const char *q, bool dflt) {
    printf("%s %s ", q, dflt ? "[Y/n]" : "[y/N]");
    fflush(stdout);
    char line[64];
    if (!fgets(line, sizeof line, stdin)) return false;
    Str t = str_trim(str(line));
    if (!t.len) return dflt;
    return t.ptr[0] == 'y' || t.ptr[0] == 'Y';
}

// The best downloaded pack that fits this Mac (saetta start's choice, download_preferred), or NULL.
static const DownloadPack *downloaded_pack(Arena *a) { return download_preferred(a, NULL); }

// Whether the server of base_url accepts a connection (1 s).
static bool server_answers(const char *base_url) {
    if (!base_url) return false;
    const char *h = strstr(base_url, "://");
    h = h ? h + 3 : base_url;
    char host[256] = {0};
    size_t n = strcspn(h, ":/");
    snprintf(host, sizeof host, "%.*s", (int)MIN(n, sizeof host - 1), h);
    int port = strncmp(base_url, "https", 5) ? 80 : 443;
    if (h[n] == ':') port = atoi(h + n + 1);
    char ps[16];
    snprintf(ps, sizeof ps, "%d", port);
    struct addrinfo hints = {.ai_socktype = SOCK_STREAM}, *res = NULL;
    if (getaddrinfo(host, ps, &hints, &res) || !res) return false;
    bool ok = false;
    for (struct addrinfo *ai = res; ai && !ok; ai = ai->ai_next) {
        int fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        fcntl(fd, F_SETFL, O_NONBLOCK);
        if (connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) ok = true;
        else if (errno == EINPROGRESS) {
            struct pollfd pf = {fd, POLLOUT, 0};
            int err = 0;
            socklen_t el = sizeof err;
            if (poll(&pf, 1, 1000) == 1 && !getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &el) && !err) ok = true;
        }
        close(fd);
    }
    freeaddrinfo(res);
    return ok;
}

// No model to talk to: guide the user to one (in a terminal only). Sets *pack to a download name
// to run in process, or returns false to stop (the reason printed).
// The nearest existing folder's free space (the models folder may not exist yet).
static uint64_t free_bytes(const char *dir) {
    char probe[PATH_MAX];
    snprintf(probe, sizeof probe, "%s", dir);
    struct statfs st;
    while (statfs(probe, &st) != 0) {
        char *sl = strrchr(probe, '/');
        if (!sl || sl == probe) return 0;
        *sl = 0;
    }
    return (uint64_t)st.f_bavail * st.f_bsize;
}

static bool first_run(Arena *a, const char *agent_dir, bool server_down, const char *base_url, const char **pack) {
    *pack = NULL;
    // the models.json this run reads, ~ for the home folder
    const char *home = getenv("HOME");
    const char *mj = path_join(a, agent_dir, "models.json");
    if (home && *home && !strncmp(mj, home, strlen(home)) && mj[strlen(home)] == '/') mj = arena_printf(a, "~%s", mj + strlen(home));
    const DownloadPack *have = downloaded_pack(a);
    printf("\x1b[1m\xe2\x86\xaf Saetta Code\x1b[0m\n\n");
    if (server_down) printf("The server at %s does not answer.\n", base_url);
    else printf("No model is set up yet. Saetta Code runs a model on this Mac, or talks to an OpenAI-compatible\nserver listed in %s.\n", mj);
    if (have) {
        printf("\n%s is downloaded on this Mac.\n", have->title ? have->title : have->name);
        if (ask_yes(arena_printf(a, "Run %s here?", have->title ? have->title : have->name), true)) {
            *pack = have->name;
            return true;
        }
        return false;
    }
    const char *rec = fit_default_pack();
    const DownloadPack *p = rec ? download_find(rec) : NULL;
    if (!p) {
        printf("\nThis Mac has %llu GB of memory: no saetta model fits it (they need 32 GB or more).\n",
               (unsigned long long)(fit_ram_bytes() >> 30));
        printf("Add an OpenAI-compatible server to %s to use Saetta Code here.\n", mj);
        return false;
    }
    char *mdir = NULL;
    uint64_t freeb = !download_models_dir(a, &mdir) ? free_bytes(mdir) : 0;
    if (getenv("SAETTA_CODE_FREE_GB")) freeb = (uint64_t)atoll(getenv("SAETTA_CODE_FREE_GB")) * 1000000000ull; // tests
    printf("\nFor this Mac (%llu GB of memory): %s, about %u GB to download (%llu GB free on that disk).\n",
           (unsigned long long)(fit_ram_bytes() >> 30), p->title ? p->title : p->name, p->disk_gb, (unsigned long long)(freeb / 1000000000ull));
    if (freeb && freeb < (uint64_t)p->disk_gb * 1000000000ull) {
        printf("Not enough free disk for it. Free some space, or add a server to %s.\n", mj);
        return false;
    }
    if (!ask_yes("Download it now (resumable)?", true)) {
        printf("Later: saetta download %s, then saetta code.\n", p->name);
        return false;
    }
    const char *test = getenv("SAETTA_CODE_DOWNLOAD"); // a stand-in for the tests
    Err de;
    if (test && *test) {
        char *cmd = arena_printf(a, "'%s' %s", test, p->name);
        de = system(cmd) == 0 ? OK : "DownloadFailed";
    } else {
        const char *dargs[] = {p->name};
        de = download_run(dargs, 1);
    }
    if (de) {
        printf("The download stopped (%s); run saetta download %s to resume it.\n", de, p->name);
        return false;
    }
    *pack = p->name;
    return true;
}

Err code_run(const char *const *args, size_t n, int *code) {
    // first of all: a lock handed over by a /model restart, out of the environment (no child ever
    // sees it), kept only when it checks out (instance.c)
    instance_inproc_take_inherited();
    *code = 1;
    // the package commands (pi install / remove / update / list)
    int pc = code_pkg_cli(args, n);
    if (pc >= 0) {
        *code = pc;
        return NULL;
    }
    Arena arena = {0};
    Arena *a = &arena;
    Args o = {.approve = -1};
    Err e = parse_args(a, args, n, &o);
    if (e) goto done;
    // a /model restart of the holder handed its lock over: kept with --pack, given up without
    if (!o.pack) instance_inproc_release_inherited();
    Run r = {.a = a, .json = o.mode && !strcmp(o.mode, "json"), .pack = o.pack, .argv = args, .argc = n,
             .loras = o.loras.v, .nloras = o.loras.n, .kwargs = o.kwargs, .want_model = o.pack ? o.model : NULL};
    char cwd[PATH_MAX];
    if (!getcwd(cwd, sizeof cwd)) {
        e = "NoCwd";
        goto done;
    }
    r.env.cwd = arena_strdup(a, cwd);
    r.env.home = getenv("HOME") ? getenv("HOME") : "/";
    const char *ad = getenv("PI_CODING_AGENT_DIR");
    if (ad && ad[0] == '~') ad = arena_printf(a, "%s%s", r.env.home, ad + 1);
    r.env.agent_dir = ad && ad[0] ? ad : path_join(a, path_join(a, r.env.home, ".pi"), "agent");
    r.env.now_ms = wall_ms();
    {
        struct sigaction st = {0};
        st.sa_handler = on_term;
        sigaction(SIGTERM, &st, NULL);
        sigaction(SIGHUP, &st, NULL);
    }
    r.env.pi_docs = find_pi_docs(a);
    r.env.system_prompt = o.system_prompt;
    r.env.append_system_prompt = o.append.ptr;
    r.env.nappend_system_prompt = o.append.len;
    pick_tools(a, &o, &r);
    r.env.on_partial = on_tool_partial;
    r.env.partial_ctx = &r;
    JValue *settings = read_json(a, path_join(a, r.env.agent_dir, "settings.json"));
    // subagents (code_subagent.c): off unless asked for; the tool joins the built-in ones
    code_subagent_enable(o.subagents || jbool(json_get(settings, "subagents"), false));
    r.subagents_cfg = code_subagent_enabled();
    if (!code_subagent_enabled()) {
        // off: not a tool at all, even when --tools names it (pi's prompt and tools)
        size_t k = 0;
        const char **t = arena_alloc(a, (r.ntools + 1) * sizeof *t);
        for (size_t i = 0; i < r.ntools; i++)
            if (strcmp(r.tools[i], SUBAGENT_TOOL)) t[k++] = r.tools[i];
        r.tools = t;
        r.ntools = k;
    } else if (!o.no_tools) {
        bool have = false;
        for (size_t i = 0; i < r.ntools; i++) have |= !strcmp(r.tools[i], SUBAGENT_TOOL);
        if (!have) {
            const char **t = arena_alloc(a, (r.ntools + 1) * sizeof *t);
            memcpy(t, r.tools, r.ntools * sizeof *t);
            t[r.ntools++] = SUBAGENT_TOOL;
            r.tools = t;
        }
    }
    const JValue *rs = json_get(settings, "retry");
    g_retry.enabled = jbool(json_get(rs, "enabled"), true);
    g_retry.max_retries = (int64_t)juint(json_get(rs, "maxRetries"), 3);
    g_retry.base_ms = (int64_t)juint(json_get(rs, "baseDelayMs"), 2000);
    g_retry.cap_ms = (int64_t)juint(json_get(rs, "maxAgentDelayMs"), 60000);
    // piped stdin (readPipedStdin, buildInitialMessage): trimmed, joined to the first prompt with
    // nothing between, and it makes the run a print run
    bool piped = false;
    bool rpc = o.mode && !strcmp(o.mode, "rpc");
    if (!isatty(0) && !rpc) { // rpc mode reads its commands from stdin
        Buf in = {0};
        char chunk[65536];
        ssize_t got;
        while ((got = read(0, chunk, sizeof chunk)) > 0) buf_add(&in, chunk, (size_t)got);
        Str t = str_trim(buf_str(&in));
        if (t.len) {
            piped = true;
            Str first = o.prompts.len ? str(o.prompts.ptr[0]) : S("");
            char *joined = arena_printf(a, "%.*s%.*s", (int)t.len, t.ptr, (int)first.len, first.ptr);
            if (o.prompts.len) o.prompts.ptr[0] = joined;
            else vec_push(&o.prompts, joined);
        }
        buf_free(&in);
    }
    bool tty = !o.print && !piped && !r.json && !rpc && isatty(0) && isatty(1);
    if (!o.pack) {
        e = find_model(&r, &o, settings);
        // the first run: nothing configured, or a server that does not answer
        bool down = !e && tty && r.model.base_url && !server_answers(r.model.base_url);
        if (tty && (e || down)) {
            const char *p;
            if (first_run(a, r.env.agent_dir, down, r.model.base_url, &p)) {
                o.pack = p;
                r.pack = p;
                r.model = (CodeModel){0};
                e = OK;
            } else if (e) {
                *code = 0;
                e = OK;
                goto done;
            } else e = OK; // the server stays (pi's behavior: the request reports the error)
        }
    }
    if (o.pack) {
        r.ctx = o.ctx;
        r.interactive = tty;
        e = open_engine(a, &r, o.pack, o.ctx, tty, tty);
        if (e) goto done;
        if (o.thinking) r.model.thinking = o.thinking;
    }
    if (e && !o.pack) {
        dbg("saetta code: no model %s%s%s in %s/models.json (Saetta Code runs openai-completions providers)\n",
            o.provider ? o.provider : "", o.provider ? "/" : "", o.model ? o.model : "", r.env.agent_dir);
        goto done;
    }
    e = o.session ? code_session_open_path(a, o.session, &r.session) : code_session_open(a, &r.env, o.cont, o.no_session, &r.session);
    if (e) goto done;
    // a run a crash interrupted (code_durable.c): offered at an interactive start (this session's,
    // else the most recent one in its folder), resumed with --recover; SAETTA_DURABLE=0: no journal
    DurRecovery *rec = NULL;
    int rchoice = 0; // 0 none (or later), 1 resume, 2 open without resuming, 3 discard
    const char *dur_env = getenv("SAETTA_DURABLE");
    if (!o.no_session && !(dur_env && !strcmp(dur_env, "0"))) {
        code_durable_init(); // every mode journals its runs; only the screen and --recover resume them
        const char *sp = code_session_path(r.session);
        if (sp && !rpc && (tty || o.recover)) {
            const char *slash = strrchr(sp, '/');
            const char *dir = slash ? arena_strndup(a, sp, (size_t)(slash - sp)) : ".";
            rec = code_durable_find(a, dir, code_session_written(r.session) ? sp : NULL);
        }
        if (rec) rchoice = tty ? ask_recovery(a, rec, settings) : 1;
        if (rec && rchoice == 0) {
            code_durable_release(rec);
            rec = NULL;
        } else if (rec && rchoice == 3) {
            code_durable_drop(rec);
            rec = NULL;
        } else if (rec) {
            CodeSession *s2 = NULL;
            Err re = code_durable_reconcile(a, rec, &s2);
            if (re) {
                dbg("saetta code: the interrupted run cannot be resumed (%s)\n", re);
                code_durable_release(rec);
                rec = NULL;
            } else {
                if (s2) {
                    r.session = s2;
                    r.recovered = true;
                }
                if (tty && rchoice == 1) ask_calls(a, rec, settings);
            }
        }
        if (!rec && o.recover && !tty) dbg("saetta code: no interrupted run to resume here\n");
    }
    // thinking level: the flag, else the session's, else the settings' default, else medium
    const JValue *recorded = code_session_last(r.session, "thinking_level_change", "thinkingLevel");
    const char *level = o.thinking            ? o.thinking
                        : r.model.thinking    ? r.model.thinking
                        : json_str(recorded)  ? json_str(recorded)
                        : json_str(json_get(settings, "defaultThinkingLevel")) ? json_str(json_get(settings, "defaultThinkingLevel"))
                                                                               : "medium";
    if (!r.model.reasoning) level = "off";
    r.model.thinking = level;
    if (code_session_is_new(r.session)) {
        JValue *f = json_new(a, J_OBJECT);
        json_put(a, f, S("provider"), json_string(a, str(r.model.provider)));
        json_put(a, f, S("modelId"), json_string(a, str(r.model.id)));
        if ((e = code_session_append(r.session, "model_change", f))) goto done;
        f = json_new(a, J_OBJECT);
        json_put(a, f, S("thinkingLevel"), json_string(a, str(level)));
        if ((e = code_session_append(r.session, "thinking_level_change", f))) goto done;
    } else if (!json_str(recorded) || strcmp(json_str(recorded), level)) {
        JValue *f = json_new(a, J_OBJECT);
        json_put(a, f, S("thinkingLevel"), json_string(a, str(level)));
        if ((e = code_session_append(r.session, "thinking_level_change", f))) goto done;
    }
    r.env.session_id = json_str(json_get(code_session_header(r.session), "id"));
    r.env.session_file = code_session_path(r.session);
    r.env.provider = r.model.provider;
    r.env.model = r.model.id;
    r.env.thinking = level;
    // project trust (the startup prompt in the interactive mode), then the skills and context files
    code_skills_options(o.no_skills, o.skills.ptr, o.skills.len);
    code_prompts_options(o.no_prompt_templates, o.prompt_templates.ptr, o.prompt_templates.len);
    code_trust_override(o.approve);
    code_trust_resolve(&r.env, tty);
    (void)code_resources(&r.env);
    r.base_tools = r.tools;
    r.nbase_tools = r.ntools;
    code_mcp_start(&r.env, !o.no_mcp, r.tools, r.ntools, o.tools || o.no_tools);
    if (rpc) {
        e = rpc_mode(&r);
        if (!e) *code = 0;
        goto done;
    }
    if (rec && rchoice == 2) { // Open without resuming: the open calls reported, nothing sent
        e = resume_run(&r, rec, false);
        rec = NULL;
        if (e) goto done;
    }
    if (!o.print && !piped && !r.json && isatty(0) && isatty(1)) {
        r.pending = rec;
        e = interactive(&r, &o, settings);
        if (!e) *code = 0;
        goto done;
    }
    if (r.json) emit(&r, (JValue *)code_session_header(r.session));
    if (rec) e = resume_run(&r, rec, true); // --recover
    for (size_t i = 0; i < o.prompts.len && !e; i++) e = prompt(&r, o.prompts.ptr[i]);
    if (e) goto done;
    *code = 0;
    if (!r.json) {
        const JValue *msgs = code_session_messages(r.session);
        const JValue *last = msgs->arr.len ? msgs->arr.items[msgs->arr.len - 1] : NULL;
        if (last && str_eqz(json_strs(json_get(last, "role")), "assistant")) {
            Str stop = json_strs(json_get(last, "stopReason"));
            if (str_eqz(stop, "error") || str_eqz(stop, "aborted")) {
                const char *m = json_str(json_get(last, "errorMessage"));
                fprintf(stderr, "%s\n", m ? m : arena_printf(a, "Request %.*s", (int)stop.len, stop.ptr));
                *code = 1;
            } else {
                const JValue *c = json_get(last, "content");
                for (size_t i = 0; c && i < c->arr.len; i++)
                    if (str_eqz(json_strs(json_get(c->arr.items[i], "type")), "text")) {
                        Str t = json_strs(json_get(c->arr.items[i], "text"));
                        fwrite(t.ptr, 1, t.len, stdout);
                        fputc('\n', stdout);
                    }
                if (str_eqz(stop, "length")) {
                    fprintf(stderr, "Response was truncated: the model reached its output token limit.\n");
                    *code = 1;
                }
            }
        }
    }
done:
    code_ahead_free(g_ahead);
    g_ahead = NULL;
    g_ahead_engine = NULL;
    state_flush();
    code_share_end(false);
    code_mcp_shutdown();
    code_tools_kill_detached();
    vec_free(&o.prompts);
    vec_free(&o.append);
    vec_free(&o.skills);
    vec_free(&o.prompt_templates);
    arena_reset(a);
    return e;
}

// getCurrentSystemMessage for code_sessions.c (compaction's system message and estimates).
JValue *code_current_system(Arena *a, const JValue *messages) { return current_system(a, messages); }
