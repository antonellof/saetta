// `saetta start` (see launch.h).
#include "launch.h"

#include <dirent.h>
#include <pthread.h>
#include <sys/event.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <netinet/in.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "code_cfg.h"
#include "ctxlimits.h"
#include "fit.h"
#include "download.h"
#include "instance.h"
#include "metal/shim.h"
#include "model_ids.h"

extern char **environ;

#define MODEL_ID "qwen3.8-flash-next"

// The model id the agent asks for and its display name: the server's base model, or with
// --lora the adapter's name (the server picks the adapter by the request's model).
static const char *model_id = MODEL_ID;
static const char *model_label = "Qwen3.8-Flash-Next (saetta)";
// --lora-modules name=path ... (or --lora name=path): LoRA adapters, passed to serve or to
// Saetta Code's engine as --lora-modules, with --default-chat-template-kwargs (on Qwen3.8-27B
// thinking off by default, as its pi adapter was trained; Inkling 2 Mini's pi adapter was trained
// at the template's default effort, high, so it gets none)
static DownloadLoras loras;
static const char *kwargs_arg = NULL;
static const char *lora_kwargs = "{\"enable_thinking\":false}"; // NULL: none
// the kwargs to pass: --default-chat-template-kwargs, else with adapters lora_kwargs
static const char *kwargs_to_pass(void) { return kwargs_arg ? kwargs_arg : loras.n ? lora_kwargs : NULL; }

const char *launch_usage(void) {
    return "usage: saetta start <claude|pi|opencode|code> [<pack> | --pack coder|full|27b-turbo|27b-coder390|27b-fable5|27b-qwopus|27b-8bit|27b-4bit|bonsai-27b|<dir>]\n"
           "       [--lora-modules name=path [name=path ...]] [--default-chat-template-kwargs JSON] [--port N] [--ctx N] [--dspark] [--keep] [--join] [-- <agent args>]\n";
}

typedef enum { AGENT_CLAUDE, AGENT_PI, AGENT_OPENCODE, AGENT_CODE } Agent;
static const char *agent_names[] = {"claude", "pi", "opencode", "code"};

// A copy of the environment ("K=V" strings in the arena), as std.process.Environ.Map.
typedef struct {
    Arena *a;
    VEC(char *) kv;
} Env;

static void env_clone(Env *e, Arena *a) {
    *e = (Env){.a = a};
    for (char **p = environ; *p; p++) vec_push(&e->kv, *p);
}

static ptrdiff_t env_find(const Env *e, const char *k) {
    size_t n = strlen(k);
    for (size_t i = 0; i < e->kv.len; i++)
        if (strncmp(e->kv.ptr[i], k, n) == 0 && e->kv.ptr[i][n] == '=') return (ptrdiff_t)i;
    return -1;
}

static void env_put(Env *e, const char *k, const char *v) {
    char *s = arena_printf(e->a, "%s=%s", k, v);
    ptrdiff_t i = env_find(e, k);
    if (i >= 0) e->kv.ptr[i] = s;
    else vec_push(&e->kv, s);
}

static void env_swap_remove(Env *e, const char *k) {
    ptrdiff_t i = env_find(e, k);
    if (i < 0) return;
    e->kv.ptr[i] = e->kv.ptr[e->kv.len - 1];
    e->kv.len--;
}

// NULL terminated, for posix_spawn.
static char **env_block(Env *e) {
    char **b = ARENA_ARRAY(e->a, char *, e->kv.len + 1);
    memcpy(b, e->kv.ptr, e->kv.len * sizeof(char *));
    b[e->kv.len] = NULL;
    return b;
}

static void env_free(Env *e) { vec_free(&e->kv); }

static void sleep_ms(long ms) {
    struct timespec ts = {ms / 1000, (ms % 1000) * 1000000};
    nanosleep(&ts, NULL);
}

const char *launch_install_command(const char *agent) {
    if (strcmp(agent, "claude") == 0) return "curl -fsSL https://claude.ai/install.sh | bash";
    if (strcmp(agent, "pi") == 0) return "curl -fsSL https://pi.dev/install.sh | sh";
    if (strcmp(agent, "opencode") == 0) return "curl -fsSL https://opencode.ai/install | bash";
    return NULL;
}

static const char *install_hint(Agent agent) {
    static char b[160];
    static const char *const label[] = {"Claude Code", "pi", "opencode", "Saetta Code"};
    const char *cmd = launch_install_command(agent_names[agent]);
    snprintf(b, sizeof b, "Install %s: %s", label[agent], cmd ? cmd : "it is part of saetta");
    return b;
}

// A model pack in dir: an MLX pack's config.json or a GGUF pack's shards.
static bool has_config(Arena *a, const char *dir) { return download_dir_has_pack(a, dir); }

// The pack folder: --pack (name or path), else download_preferred's (qwen4-35b when downloaded
// and fitting, else the first downloaded pack that fits, in table order).
// *out NULL (after a message) when there is none.
static Err pack_for(Arena *a, const char *arg, const char **out) {
    *out = NULL;
    if (arg) {
        const DownloadPack *pk = download_find(arg);
        char *dir = (char *)arg;
        if (pk) TRY(download_pack_dir(a, pk, &dir));
        if (has_config(a, dir)) {
            *out = dir;
            return OK;
        }
        dbg("saetta: no model at %s; download it with: saetta download %s\n", dir, pk ? arg : (fit_default_pack() ? fit_default_pack() : "27b-4bit"));
        return OK;
    }
    const uint64_t ram = fit_ram_bytes();
    bool any = false;
    const DownloadPack *pk = download_preferred(a, &any);
    if (pk) {
        char *dir;
        TRY(download_pack_dir(a, pk, &dir));
        *out = dir;
        return OK;
    }
    const char *rec = fit_default_pack();
    if (any) dbg("saetta: no downloaded model fits this Mac's memory (%llu GB).\n", (unsigned long long)(ram >> 30));
    if (rec)
        dbg("saetta: %s Run: saetta download %s\n", any ? "" : "no model downloaded yet.", rec);
    else
        fit_suggest(ram);
    return OK;
}

// Whether any model pack that fits this Mac is downloaded.
static bool any_pack(Arena *a) {
    const uint64_t ram = fit_ram_bytes();
    for (size_t i = 0; i < download_npacks(); i++) {
        const DownloadPack *p = &download_packs[i];
        char *dir;
        if (!p->min_ram_gb || (ram && ((uint64_t)p->min_ram_gb << 30) > ram)) continue;
        if (!download_pack_dir(a, p, &dir) && has_config(a, dir)) return true;
    }
    return false;
}

typedef struct {
    char b[256];
    size_t n;
    bool overflow;
} Sink;

static int sink_fixed(void *ctx, int status, const void *p, size_t n) {
    Sink *s = ctx;
    // keeps what fits; the rest stops the transfer
    size_t room = sizeof s->b - s->n, k = n < room ? n : room;
    memcpy(s->b + s->n, p, k);
    s->n += k;
    if (k < n) {
        s->overflow = true;
        return 1;
    }
    return 0;
}

static bool healthy_within(const char *base, double timeout_s) {
    char url[256];
    if ((size_t)snprintf(url, sizeof url, "%s/health", base) >= sizeof url) return false;
    Sink s = {0};
    int status = 0;
    char err[256];
    if (sx_http("GET", url, NULL, 0, NULL, 0, timeout_s, sink_fixed, &s, &status, err, sizeof err) != 0) return false;
    return status == 200;
}

// The context a running server serves: "ctx" in its metrics file (~/.saetta/run/metrics.json,
// written after the memory cap, readable while the server is busy), else max_model_len from
// GET /v1/models; 0 when unknown.
static uint32_t server_context(Arena *a, const char *base) {
    const char *home = getenv("HOME");
    char *path = path_join(a, path_join(a, path_join(a, home ? home : "", ".saetta"), "run"), "metrics.json");
    char *text;
    size_t len;
    if (!read_file(path, 1 << 20, &text, &len)) {
        // only the running server's file (a stopped one leaves its last)
        Server srv;
        uint64_t v = 0, pid = 0;
        const char *k = strstr(text, "\"ctx\":"), *kp = strstr(text, "\"pid\":");
        if (k)
            for (const char *c = k + 6; *c >= '0' && *c <= '9'; c++) v = v * 10 + (uint64_t)(*c - '0');
        if (kp)
            for (const char *c = kp + 6; *c >= '0' && *c <= '9'; c++) pid = pid * 10 + (uint64_t)(*c - '0');
        free(text);
        if (v > 0 && v <= UINT32_MAX && instance_running(&srv) && pid == (uint64_t)srv.pid) return (uint32_t)v;
    }
    char url[256];
    if ((size_t)snprintf(url, sizeof url, "%s/v1/models", base) >= sizeof url) return 0;
    Sink s = {0};
    int status = 0;
    char err[256];
    // the sink keeps the first 256 bytes, which hold the base model's entry
    (void)sx_http("GET", url, NULL, 0, NULL, 0, 10.0, sink_fixed, &s, &status, err, sizeof err);
    if (status != 200 && !s.overflow) return 0;
    const char *k = "\"max_model_len\":";
    size_t kl = strlen(k);
    for (size_t i = 0; i + kl < s.n; i++)
        if (memcmp(s.b + i, k, kl) == 0) {
            uint64_t v = 0;
            for (size_t j = i + kl; j < s.n && s.b[j] >= '0' && s.b[j] <= '9'; j++) v = v * 10 + (uint64_t)(s.b[j] - '0');
            return v > UINT32_MAX ? 0 : (uint32_t)v;
        }
    return 0;
}

// The pack folder of the running server: "pack" in its metrics file (the folder's last
// component), matched against the download table's folders, else <models>/<org>/<pack>; NULL
// when no server runs or it is not found.
static const char *running_pack_dir(Arena *a) {
    Server srv;
    if (!instance_running(&srv)) return NULL;
    const char *home = getenv("HOME");
    char *path = path_join(a, path_join(a, path_join(a, home ? home : "", ".saetta"), "run"), "metrics.json");
    char *text;
    size_t len;
    if (read_file(path, 1 << 20, &text, &len)) return NULL;
    JValue *m = NULL;
    Str t = str_n(arena_dup(a, text, len + 1), len);
    free(text);
    if (json_parse(a, t, true, &m) || !m) return NULL;
    const JValue *pid = json_get(m, "pid");
    const char *pack = json_str(json_get(m, "pack"));
    if (!pid || pid->kind != J_INTEGER || pid->i != srv.pid || !pack || !pack[0]) return NULL;
    for (size_t i = 0; i < download_npacks(); i++) {
        char *dir;
        if (download_pack_dir(a, &download_packs[i], &dir)) continue;
        const char *sl = strrchr(dir, '/');
        if (!strcmp(sl ? sl + 1 : dir, pack) && has_config(a, dir)) return dir;
    }
    char *md;
    if (download_models_dir(a, &md)) return NULL;
    DIR *d = opendir(md);
    const char *found = NULL;
    for (struct dirent *e; d && !found && (e = readdir(d));) {
        if (e->d_name[0] == '.') continue;
        char *dir = path_join(a, path_join(a, md, e->d_name), pack);
        if (has_config(a, dir)) found = dir;
    }
    if (d) closedir(d);
    return found;
}

// The id of the base model a running server serves (the first entry of GET /v1/models), NULL
// when unknown.
static const char *server_model_id(Arena *a, const char *base) {
    char url[256];
    if ((size_t)snprintf(url, sizeof url, "%s/v1/models", base) >= sizeof url) return NULL;
    Sink s = {0};
    int status = 0;
    char err[256];
    (void)sx_http("GET", url, NULL, 0, NULL, 0, 10.0, sink_fixed, &s, &status, err, sizeof err);
    if (status != 200 && !s.overflow) return NULL;
    const char *k = "\"id\":\"";
    size_t kl = strlen(k);
    for (size_t i = 0; i + kl < s.n; i++)
        if (memcmp(s.b + i, k, kl) == 0) {
            size_t j = i + kl;
            while (j < s.n && s.b[j] != '"') j++;
            return j < s.n && j > i + kl ? arena_strndup(a, (const char *)s.b + i + kl, j - i - kl) : NULL;
        }
    return NULL;
}

// A running server: no timeout, a busy server answers after its current request.
static bool healthy(const char *base) { return healthy_within(base, 86400.0); }

// Whether 127.0.0.1:port can be bound (the server binds it the same way, with SO_REUSEADDR).
static bool port_free(uint16_t port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return true; // let the server report it
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in sa = {0};
    sa.sin_family = AF_INET;
    sa.sin_port = htons(port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bool ok = bind(fd, (struct sockaddr *)&sa, sizeof sa) == 0 || errno != EADDRINUSE;
    close(fd);
    return ok;
}

// The last non-empty line of a small log file, into out ("" if none).
static void last_line(const char *path, char *out, size_t cap) {
    out[0] = 0;
    char *data;
    size_t len;
    if (read_file(path, 1 << 20, &data, &len)) return;
    while (len > 0 && (data[len - 1] == '\n' || data[len - 1] == '\r')) len--;
    size_t start = len;
    while (start > 0 && data[start - 1] != '\n') start--;
    snprintf(out, cap, "%.*s", (int)(len - start), data + start);
    free(data);
}

static Err exe_path(Arena *a, char **out) {
    char sym[PATH_MAX + 1];
    uint32_t n = sizeof sym;
    if (_NSGetExecutablePath(sym, &n) != 0) return "NameTooLong";
    char real[PATH_MAX];
    if (!realpath(sym, real)) return err_errno(errno);
    *out = arena_strdup(a, real);
    return OK;
}

static Err start_server(Arena *a, const char *dir, uint16_t port, uint32_t ctx, pid_t *pid, char **log_out) {
    char *exe;
    TRY(exe_path(a, &exe));
    const char *home = getenv("HOME");
    if (!home) return "NoHome";
    char *log_dir = path_join(a, path_join(a, path_join(a, home, "Library"), "Logs"), "saetta");
    TRY(mkdir_p(log_dir));
    char *log_path = arena_printf(a, "%s/serve-%u.log", log_dir, port);
    *log_out = log_path;
    int log = open(log_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
    if (log < 0) return err_errno(errno);
    Env senv;
    env_clone(&senv, a);
    env_put(&senv, "SAETTA_CTX", arena_printf(a, "%u", ctx));
    env_put(&senv, "SAETTA_AUTOSTOP", "1"); // stopped by the last `saetta start` session
    char *port_s = arena_printf(a, "%u", port);
    const char **argv = ARENA_ARRAY(a, const char *, loras.n + 10);
    size_t na = 0;
    argv[na++] = exe, argv[na++] = "serve", argv[na++] = dir, argv[na++] = "--port", argv[na++] = port_s;
    if (loras.n) {
        argv[na++] = "--lora-modules";
        for (size_t i = 0; i < loras.n; i++) argv[na++] = loras.v[i];
    }
    if (kwargs_to_pass()) {
        argv[na++] = "--default-chat-template-kwargs";
        argv[na++] = kwargs_to_pass();
    }
    argv[na] = NULL;
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_adddup2(&fa, log, 1);
    posix_spawn_file_actions_adddup2(&fa, log, 2);
    posix_spawnattr_t at;
    posix_spawnattr_init(&at);
    posix_spawnattr_setflags(&at, POSIX_SPAWN_SETPGROUP);
    posix_spawnattr_setpgroup(&at, 0); // its own process group: the terminal's Ctrl-C goes to the agent only
    int rc = posix_spawn(pid, exe, &fa, &at, (char *const *)argv, env_block(&senv));
    posix_spawnattr_destroy(&at);
    posix_spawn_file_actions_destroy(&fa);
    env_free(&senv);
    close(log);
    if (rc != 0) return err_errno(rc);
    return OK;
}

static int wait_child(pid_t pid) {
    int st;
    while (waitpid(pid, &st, 0) < 0)
        if (errno != EINTR) return -1;
    return st;
}

static void stop_server(pid_t pid) {
    kill(pid, SIGTERM);
    wait_child(pid);
}

// After the agent is running: Ctrl-C is the agent's, and a closed terminal (SIGHUP) ends the
// agent while this process survives to stop the server (the server's watchdog covers a
// launcher killed any other way).
static void ignore_interrupt(void) {
    struct sigaction act = {0};
    act.sa_handler = SIG_IGN;
    sigemptyset(&act.sa_mask);
    act.sa_flags = 0;
    sigaction(SIGINT, &act, NULL);
    sigaction(SIGHUP, &act, NULL);
}

// The agent dies with this process's parent and with a SIGTERM sent here: Saetta.app stops a
// session by terminating this launcher, and an app that quits or crashes would otherwise leave
// the agent running with no one to talk to (seen with Claude Code in the middle of a turn).
static volatile pid_t agent_child;

static void forward_term(int sig) {
    if (agent_child > 0) kill(agent_child, sig);
}

static void *watch_parent(void *arg) {
    pid_t parent = (pid_t)(intptr_t)arg;
    int kq = kqueue();
    if (kq < 0) return NULL;
    struct kevent ev;
    EV_SET(&ev, (uintptr_t)parent, EVFILT_PROC, EV_ADD | EV_ONESHOT, NOTE_EXIT, 0, NULL);
    struct kevent out;
    bool gone = kevent(kq, &ev, 1, &out, 1, NULL) == 1 || errno == ESRCH;
    close(kq);
    if (gone || getppid() != parent) forward_term(SIGTERM);
    return NULL;
}

static void tie_agent(pid_t child) {
    agent_child = child;
    struct sigaction act = {0};
    act.sa_handler = forward_term;
    sigemptyset(&act.sa_mask);
    sigaction(SIGTERM, &act, NULL);
    pid_t parent = getppid();
    if (parent <= 1) return;
    pthread_t t;
    if (pthread_create(&t, NULL, watch_parent, (void *)(intptr_t)parent) == 0) pthread_detach(t);
}

typedef VEC(const char *) Argv;

static void claude_setup(Arena *a, Env *env, Argv *argv, const char *base, uint32_t ctx) {
    const char *ctx_s = arena_printf(a, "%u", ctx);
    const char *vars[][2] = {
        {"ANTHROPIC_BASE_URL", base},
        {"ANTHROPIC_AUTH_TOKEN", "saetta"},
        {"ANTHROPIC_MODEL", model_id},
        {"ANTHROPIC_DEFAULT_OPUS_MODEL", model_id},
        {"ANTHROPIC_DEFAULT_SONNET_MODEL", model_id},
        {"ANTHROPIC_DEFAULT_HAIKU_MODEL", model_id},
        {"ANTHROPIC_DEFAULT_FABLE_MODEL", model_id},
        {"CLAUDE_CODE_SUBAGENT_MODEL", model_id},
        {"CLAUDE_CODE_MAX_CONTEXT_TOKENS", ctx_s},
        {"CLAUDE_CODE_MAX_OUTPUT_TOKENS", "32000"},
        {"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"},
        {"CLAUDE_CODE_DISABLE_TERMINAL_TITLE", "1"},
        {"CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS", "1"},
        {"CLAUDE_CODE_ATTRIBUTION_HEADER", "0"},
        {"DISABLE_AUTOUPDATER", "1"},
        {"DISABLE_TELEMETRY", "1"},
    };
    // an Anthropic key in the environment would be sent too and could prompt for approval
    env_swap_remove(env, "ANTHROPIC_API_KEY");
    Buf settings = {0};
    buf_adds(&settings, "{\"env\":{");
    for (size_t k = 0; k < COUNT(vars); k++) {
        env_put(env, vars[k][0], vars[k][1]);
        if (k > 0) buf_addc(&settings, ',');
        buf_printf(&settings, "\"%s\":\"%s\"", vars[k][0], vars[k][1]);
    }
    buf_adds(&settings, "}}");
    const char *s = arena_strndup(a, settings.ptr, settings.len);
    buf_free(&settings);
    const char *args[] = {"claude", "--model", model_id, "--settings", s};
    for (size_t k = 0; k < COUNT(args); k++) vec_push(argv, args[k]);
}

static Err write_in(Arena *a, const char *dir, const char *name, const char *data) {
    return write_file(path_join(a, dir, name), data, strlen(data));
}

static Err pi_setup(Arena *a, Env *env, Argv *argv, const char *base, uint32_t ctx) {
    const char *home = getenv("HOME");
    if (!home) return "NoHome";
    char *dir = path_join(a, path_join(a, home, ".saetta"), "pi");
    TRY(mkdir_p(dir));
    // models.json: only the "saetta" provider is ours (the user's other providers stay);
    // settings.json: only defaultProvider and defaultModel (theme and the rest stay). A file that
    // does not parse is left alone, with a warning (pi gets the model on its command line).
    Buf q[3] = {0};
    json_write_string(&q[0], str(arena_printf(a, "%s/v1", base)));
    json_write_string(&q[1], str(model_id));
    json_write_string(&q[2], str(model_label));
    const char *entry = arena_printf(a,
        "{\"baseUrl\":%s,\"api\":\"openai-completions\",\"apiKey\":\"saetta\","
        "\"compat\":{\"supportsDeveloperRole\":false,\"supportsStore\":false,\"supportsReasoningEffort\":false,"
        "\"maxTokensField\":\"max_tokens\",\"thinkingFormat\":\"qwen-chat-template\"},"
        "\"models\":[{\"id\":%s,\"name\":%s,\"reasoning\":%s,\"input\":[\"text\"],\"contextWindow\":%u,"
        "\"maxTokens\":32768,\"cost\":{\"input\":0,\"output\":0,\"cacheRead\":0,\"cacheWrite\":0}}]}",
        q[0].ptr, q[1].ptr, q[2].ptr, loras.n && lora_kwargs ? "false" : "true", ctx); // thinking off only with the 27B adapters
    for (int k = 0; k < 3; k++) buf_free(&q[k]);
    JValue *ev;
    TRY(json_parse(a, str(entry), false, &ev));
    Buf why = {0};
    if (!cfg_put_provider(dir, "saetta", NULL, ev, &why)) dbg("saetta start: warning: %s\n", why.ptr);
    why.len = 0;
    if (!cfg_set_default_model(dir, "saetta", model_id, &why)) dbg("saetta start: warning: %s\n", why.ptr);
    buf_free(&why);
    env_put(env, "PI_CODING_AGENT_DIR", dir);
    env_put(env, "PI_SKIP_VERSION_CHECK", "1");
    const char *args[] = {"pi", "--provider", "saetta", "--model", model_id};
    for (size_t k = 0; k < COUNT(args); k++) vec_push(argv, args[k]);
    return OK;
}

static Err code_in_process(Arena *a, const char *dir, uint32_t ctx, const char *const *extra, size_t n_extra, int *code);

// Saetta Code (`saetta code`, this binary): pi's configuration, so the two share settings,
// models and sessions under ~/.saetta/pi.
static Err code_setup(Arena *a, Env *env, Argv *argv, const char *base, uint32_t ctx) {
    TRY(pi_setup(a, env, argv, base, ctx));
    char self[PATH_MAX];
    uint32_t len = sizeof self;
    if (_NSGetExecutablePath(self, &len) != 0) return "NoExecutablePath";
    argv->ptr[0] = arena_strdup(a, self);
    // pi_setup pushed {"pi", "--provider", "saetta", "--model", id}: insert "code" after the binary
    vec_push(argv, NULL);
    memmove(&argv->ptr[2], &argv->ptr[1], (argv->len - 2) * sizeof argv->ptr[0]);
    argv->ptr[1] = "code";
    return OK;
}

// saetta code --pack <dir> [extra], the engine in its own process, waited for.
static Err code_in_process(Arena *a, const char *dir, uint32_t ctx, const char *const *extra, size_t n_extra, int *code) {
    const char *home = getenv("HOME");
    if (!home) return "NoHome";
    char *cfg = path_join(a, path_join(a, home, ".saetta"), "pi");
    TRY(mkdir_p(cfg));
    char self[PATH_MAX];
    uint32_t len = sizeof self;
    if (_NSGetExecutablePath(self, &len) != 0) return "NoExecutablePath";
    Env env;
    env_clone(&env, a);
    env_put(&env, "PI_CODING_AGENT_DIR", cfg);
    Argv argv = {0};
    vec_push(&argv, arena_strdup(a, self));
    vec_push(&argv, "code");
    if (dir) {
        vec_push(&argv, "--pack");
        vec_push(&argv, dir);
        vec_push(&argv, "--ctx");
        vec_push(&argv, arena_printf(a, "%u", ctx));
        if (loras.n) {
            vec_push(&argv, "--lora-modules");
            for (size_t i = 0; i < loras.n; i++) vec_push(&argv, loras.v[i]);
        }
        if (kwargs_to_pass()) {
            vec_push(&argv, "--default-chat-template-kwargs");
            vec_push(&argv, kwargs_to_pass());
        }
    }
    for (size_t k = 0; k < n_extra; k++) vec_push(&argv, extra[k]);
    vec_push(&argv, NULL);
    pid_t child;
    int rc = posix_spawn(&child, argv.ptr[0], NULL, NULL, (char *const *)argv.ptr, env_block(&env));
    if (rc != 0) {
        vec_free(&argv);
        return err_errno(rc);
    }
    ignore_interrupt(); // Ctrl-C belongs to Saetta Code now
    int st = wait_child(child);
    vec_free(&argv);
    if (st < 0) return err_errno(errno);
    *code = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
    return OK;
}

static Err opencode_setup(Arena *a, Env *env, Argv *argv, const char *base, uint32_t ctx) {
    const char *home = getenv("HOME");
    if (!home) return "NoHome";
    char *dir = path_join(a, path_join(a, home, ".saetta"), "opencode");
    TRY(mkdir_p(dir));
    const char *cfg = arena_printf(a,
        "{\n"
        "  \"$schema\": \"https://opencode.ai/config.json\",\n"
        "  \"model\": \"saetta/%s\",\n"
        "  \"small_model\": \"saetta/%s\",\n"
        "  \"provider\": {\n"
        "    \"saetta\": {\n"
        "      \"npm\": \"@ai-sdk/openai-compatible\",\n"
        "      \"name\": \"saetta (local)\",\n"
        "      \"options\": { \"baseURL\": \"%s/v1\", \"timeout\": false },\n"
        "      \"models\": {\n"
        "        \"%s\": {\n"
        "          \"name\": \"%s\",\n"
        "          \"limit\": { \"context\": %u, \"output\": 8192 },\n"
        "          \"options\": { \"temperature\": 0 }\n"
        "        }\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "}\n",
        model_id, model_id, base, model_id, model_label, ctx);
    TRY(write_in(a, dir, "opencode.json", cfg));
    env_put(env, "OPENCODE_CONFIG", path_join(a, dir, "opencode.json"));
    vec_push(argv, "opencode");
    return OK;
}

static Err parse_u16(const char *s, uint16_t *out) {
    uint64_t v;
    TRY(parse_u64(str(s), &v));
    if (v > UINT16_MAX) return "Overflow";
    *out = (uint16_t)v;
    return OK;
}

static Err parse_u32(const char *s, uint32_t *out) {
    uint64_t v;
    TRY(parse_u64(str(s), &v));
    if (v > UINT32_MAX) return "Overflow";
    *out = (uint32_t)v;
    return OK;
}

// What the session needs after the server part, for the deferred cleanup.
typedef struct {
    bool keep;
    pid_t server; // 0: none started here
} Session;

// --join: only join a running server (Saetta.app's agent tabs), never start one.
static bool join_only;
// The running server's pack folder that run_in took the model id and context from (no --pack):
// if that server stops before this session joins it, the new one starts on the same pack.
static const char *joined_dir;
// --ctx or SAETTA_CTX given: kept, even when joining a server with another context.
static bool ctx_given;

// The part of run after registering (the Zig `defer` covers it: cleanup runs on every exit).
static Err session(Arena *a, Session *ss, Agent agent, const char *pack_arg, uint16_t port, bool port_set,
                   uint32_t ctx, const char *const *extra, size_t n_extra, const char *base, int *code) {
    // join the running server; if it is stopping (its last session just exited), start anew
    bool joined = false;
    Server s;
    if (instance_running(&s)) {
        dbg("saetta: a server is already running (pid %d); this session shares it at %s\n", s.pid, base);
        // a busy server answers /health after its current request; one still loading refuses
        joined = true;
        if (!healthy(base)) {
            while (!healthy(base)) {
                if (!instance_running(NULL)) {
                    dbg("saetta: that server has just stopped; starting a new one\n");
                    joined = false;
                    break;
                }
                sleep_ms(500);
            }
        }
    }
    if (!joined) {
        int ipid = 0;
        Inproc in;
        // --join: a running model to join, never one to load. A Saetta Code that holds the model in
        // its process counts for Saetta Code, which shares it (Saetta.app's sessions beside it).
        if (join_only && !(agent == AGENT_CODE && instance_inproc_info(&in))) {
            dbg("saetta: no server is running; --join needs one (start it with saetta serve, or from Saetta.app)\n");
            *code = 1;
            return OK;
        }
        if (agent == AGENT_CODE && instance_inproc_info(&in)) {
            // Saetta Code runs the model in its process (or is still loading it, or is exiting):
            // this Saetta Code shares it, waits for it, or loads it after it (code_share.c; another
            // pack asked for is refused there, at once: the record names the pack from the start;
            // so is a LoRA adapter the holder did not load, once it serves)
            const char *dir = in.dir[0] ? in.dir : NULL;
            if (pack_arg || !dir) TRY(pack_for(a, pack_arg, &dir));
            if (dir) return code_in_process(a, dir, ctx, extra, n_extra, code);
        }
        if (instance_inproc_running(&ipid)) {
            dbg("saetta: Saetta Code (pid %d) is running the model in its own process; one model runs at a time. Close it "
                "first, or run it against a server (start the server first, then saetta start code joins it).\n", ipid);
            *code = 1;
            return OK;
        }
        const char *dir;
        // Saetta Code in a terminal with nothing downloaded: it guides the first run itself (the
        // model that fits this Mac, downloaded on confirmation), or uses a server of its models.json
        if (agent == AGENT_CODE && !pack_arg && !loras.n && isatty(0) && isatty(1) && !any_pack(a))
            return code_in_process(a, NULL, ctx, extra, n_extra, code);
        if (!pack_arg && joined_dir) dir = joined_dir;
        else TRY(pack_for(a, pack_arg, &dir));
        if (!dir) {
            *code = 1;
            return OK;
        }
        download_note_last(a, dir); // the pack picked next time none is named (download_preferred)
        // Saetta Code without a server: the model runs inside it (saetta code --pack), with the
        // configuration and sessions `saetta start pi` uses, and the adapters loaded with it
        if (agent == AGENT_CODE) return code_in_process(a, dir, ctx, extra, n_extra, code);
        // another program on the port: the default moves to the next free one, a chosen one is an error
        if (!port_free(port)) {
            if (port_set) {
                dbg("saetta: port %u is in use by another program; choose another with --port N or SAETTA_PORT\n", port);
                *code = 1;
                return OK;
            }
            uint16_t p = port;
            while (p < port + 100 && p < UINT16_MAX && !port_free(p)) p++;
            if (!port_free(p)) {
                dbg("saetta: ports %u to %u are in use; choose one with --port N\n", port, p);
                *code = 1;
                return OK;
            }
            dbg("saetta: warning: port %u is in use by another program; using port %u\n", port, p);
            port = p;
            base = arena_printf(a, "http://127.0.0.1:%u", port);
        }
        char *log_path;
        TRY(start_server(a, dir, port, ctx, &ss->server, &log_path));
        // std.fs.path.basename: the last component, trailing slashes ignored
        size_t end = strlen(dir);
        while (end > 1 && dir[end - 1] == '/') end--;
        size_t start = end;
        while (start > 0 && dir[start - 1] != '/') start--;
        bool tty = isatty(2);
        uint64_t t0 = now_ns();
        dbg("saetta: loading %.*s (context %u tokens)...%s", (int)(end - start), dir + start, ctx, tty ? "" : "\n");
        // a loading server refuses connections; the short timeout covers a listener that never answers
        while (!healthy_within(base, 2.0)) {
            unsigned secs = (unsigned)((now_ns() - t0) / 1000000000ull);
            int st;
            if (waitpid(ss->server, &st, WNOHANG) == ss->server) {
                ss->server = 0;
                char line[512];
                last_line(log_path, line, sizeof line);
                dbg("%ssaetta: the server stopped while loading%s%s\nsaetta: log: %s\n", tty ? "\n" : "",
                    line[0] ? ": " : "", line, log_path);
                *code = 1;
                return OK;
            }
            if (secs >= 300) {
                dbg("%ssaetta: the server did not come up in 5 minutes; see %s\n", tty ? "\n" : "", log_path);
                stop_server(ss->server);
                ss->server = 0;
                *code = 1;
                return OK;
            }
            if (tty) dbg("\rsaetta: loading %.*s (context %u tokens)... %u s", (int)(end - start), dir + start, ctx, secs);
            sleep_ms(500);
        }
        if (tty) dbg("\n");
        dbg("saetta: ready at %s (%.1f s)\n", base, (double)(now_ns() - t0) / 1e9);
    }

    // the context the server actually serves (it can be smaller than asked: this Mac's memory)
    uint32_t served = server_context(a, base);
    if (!served) dbg("saetta: warning: could not read the server's context; the agent is told %u tokens\n", ctx);
    if (served && served < ctx) {
        dbg("saetta: the server's context is %u tokens (this Mac's memory); the agent is told so\n", served);
        ctx = served;
    } else if (served && joined && !ctx_given && served != ctx) {
        // a running server's context, as it was started (larger than this agent's default too)
        ctx = served;
    }

    // the agent
    Env cenv;
    env_clone(&cenv, a);
    Argv argv = {0};
    Err e = OK;
    switch (agent) {
    case AGENT_CLAUDE: claude_setup(a, &cenv, &argv, base, ctx); break;
    case AGENT_PI: e = pi_setup(a, &cenv, &argv, base, ctx); break;
    case AGENT_OPENCODE: e = opencode_setup(a, &cenv, &argv, base, ctx); break;
    case AGENT_CODE: e = code_setup(a, &cenv, &argv, base, ctx); break;
    }
    if (e) goto out;
    for (size_t k = 0; k < n_extra; k++) vec_push(&argv, extra[k]);
    vec_push(&argv, NULL);
    pid_t child;
    // PATH search as std.process.spawn does, with this process's PATH (the child's is the same)
    int rc = posix_spawnp(&child, argv.ptr[0], NULL, NULL, (char *const *)argv.ptr, env_block(&cenv));
    if (rc != 0) {
        if (rc == ENOENT) {
            dbg("saetta: '%s' is not installed or not on PATH. %s\n", argv.ptr[0], install_hint(agent));
            *code = 127;
        } else e = err_errno(rc);
        goto out;
    }
    // the terminal's Ctrl-C belongs to the agent now; this process only waits for it
    ignore_interrupt();
    tie_agent(child);
    int st = wait_child(child);
    if (st < 0) {
        e = err_errno(errno);
        goto out;
    }
    *code = WIFEXITED(st) ? WEXITSTATUS(st) : 1;
out:
    vec_free(&argv);
    env_free(&cenv);
    return e;
}

static Err run_in(Arena *a, const char *const *args, size_t n, int *code) {
    if (n == 0) {
        dbg("%s", launch_usage());
        *code = 64;
        return OK;
    }
    Agent agent;
    size_t ai = 0;
    while (ai < COUNT(agent_names) && strcmp(args[0], agent_names[ai]) != 0) ai++;
    if (ai == COUNT(agent_names)) {
        dbg("saetta start: unknown agent '%s'\n%s", args[0], launch_usage());
        *code = 64;
        return OK;
    }
    agent = (Agent)ai;
    const char *pack_arg = NULL;
    uint16_t port = 8080;
    bool port_set = false; // chosen by the user: never moved to another port
    const char *v = getenv("SAETTA_PORT");
    if (v) {
        uint16_t p;
        if (!parse_u16(v, &p)) port = p, port_set = true;
    }
    uint32_t ctx = (uint32_t)SESSION_CTX_START;
    bool ctx_set = false; // --ctx or SAETTA_CTX: kept as given
    v = getenv("SAETTA_CTX");
    if (v) {
        uint32_t c;
        if (!parse_u32(v, &c)) ctx = c, ctx_set = true;
    }
    bool keep = false;
    const char *const *extra = NULL;
    size_t n_extra = 0;
    for (size_t i = 1; i < n; i++) {
        const char *x = args[i];
        if (strcmp(x, "--") == 0) {
            extra = args + i + 1;
            n_extra = n - i - 1;
            break;
        } else if (strcmp(x, "--keep") == 0) {
            keep = true;
        } else if (strcmp(x, "--join") == 0) {
            join_only = true; // only join a running server, never start one
        } else if (strcmp(x, "--dspark") == 0) {
            // Inkling 2 Mini's DSpark drafter: the server or Saetta Code's engine reads it (inkling.c)
            setenv("SAETTA_DSPARK", "1", 1);
        } else if (i + 1 < n && strcmp(x, "--pack") == 0) {
            i += 1;
            pack_arg = args[i];
        } else if (i + 1 < n && strcmp(x, "--lora") == 0) {
            if (download_lora_add(a, args[++i], &loras)) {
                *code = 64;
                return OK;
            }
        } else if (strcmp(x, "--lora-modules") == 0) {
            if (download_lora_args(a, args, n, &i, &loras)) {
                *code = 64;
                return OK;
            }
        } else if (i + 1 < n && strcmp(x, "--default-chat-template-kwargs") == 0) {
            kwargs_arg = args[++i];
        } else if (i == 1 && !pack_arg && download_find(x) && download_find(x)->min_ram_gb) {
            pack_arg = x; // saetta start code 27b-8bit: a download name right after the agent
        } else if (i + 1 < n && strcmp(x, "--port") == 0) {
            i += 1;
            TRY(parse_u16(args[i], &port));
            port_set = true;
        } else if (i + 1 < n && strcmp(x, "--ctx") == 0) {
            i += 1;
            TRY(parse_u32(args[i], &ctx));
            ctx_set = true;
        } else {
            extra = args + i; // anything else goes to the agent
            n_extra = n - i;
            break;
        }
    }
    ctx_given = ctx_set;
    // the model the agent asks for: the adapter's name with --lora, else the pack's base id
    bool is27 = false, inkling = false, dsv41 = false, qwen4 = false;
    const char *moe35_id = NULL, *moe35_name = NULL; // Ornith-1.5, DeepSeek-V4.1, Ternary Bonsai, Qwen4: their own id and name
    {
        // the pack named, else the one session() will pick (download_preferred), so that the
        // context, the limits and the model id follow it
        const char *dir = NULL;
        if (pack_arg) TRY(pack_for(a, pack_arg, &dir));
        else if ((dir = running_pack_dir(a))) {
            joined_dir = dir; // joining a running server: its model, whatever was used last
        } else {
            const DownloadPack *pk = download_preferred(a, NULL);
            char *d;
            if (pk && !download_pack_dir(a, pk, &d)) dir = d;
        }
        if (dir) {
            char *cfg;
            size_t cl;
            if (!read_file(path_join(a, dir, "config.json"), 4u << 20, &cfg, &cl)) {
                // Ternary Bonsai's config holds the 27B's text_config: its own id first
                const bool bonsai = strstr(cfg, "\"prism_hadamard_qwen35\"") != NULL;
                if (bonsai) model_ids_dir(a, dir, &moe35_id, &moe35_name);
                is27 = !bonsai && strstr(cfg, "\"qwen3_5_text\"") != NULL;
                inkling = strstr(cfg, "\"inkling2_loop_text\"") != NULL;
                qwen4 = strstr(cfg, "\"qwen4_moe_text\"") != NULL;
                if (qwen4) model_ids_dir(a, dir, &moe35_id, &moe35_name);
                if (strstr(cfg, "\"qwen3_5_moe_text\"") != NULL) model_ids_dir(a, dir, &moe35_id, &moe35_name);
                free(cfg);
            } else if (model_ids_dir(a, dir, &moe35_id, &moe35_name)) {
                // a GGUF pack read in place (no config.json): DeepSeek-V4.1-Flash
                dsv41 = strcmp(moe35_id, "deepseek-v4.1-flash") == 0;
            }
        }
    }
    // the server's rule (session_ctx_parse in src/model.h, limits in src/ctxlimits.h): the pack's
    // largest context (Inkling 2 Mini, DeepSeek-V4.1 and Qwen4-35B-A3B 1M tokens, the Qwen3.8 models 256K)
    const size_t ctx_max = inkling ? SESSION_CTX_INKLING_MAX
                           : dsv41 ? SESSION_CTX_DSV41_MAX
                           : qwen4 ? SESSION_CTX_QWEN4_MAX
                                   : SESSION_CTX_QWEN_MAX;
    // the 1M models (Qwen4-35B-A3B, Inkling 2 Mini, DeepSeek-V4.1-Flash) ask for all of it unless
    // --ctx or SAETTA_CTX says otherwise (download_default_ctx); the server lowers it to memory
    if (!ctx_set && ctx_max > SESSION_CTX_QWEN_MAX) ctx = (uint32_t)ctx_max;
    ctx -= ctx % SESSION_CTX_ALIGN;
    if (ctx < SESSION_CTX_MIN || ctx > ctx_max) {
        dbg("saetta: --ctx / SAETTA_CTX wants %d to %zu tokens\n", SESSION_CTX_MIN, ctx_max);
        *code = 64;
        return OK;
    }
    if (loras.n) {
        if (!pack_arg) {
            dbg("saetta: LoRA adapters need their base model: --pack P (such as 27b-8bit)\n");
            *code = 64;
            return OK;
        }
        const char *dir;
        TRY(pack_for(a, pack_arg, &dir));
        if (!dir) {
            *code = 1;
            return OK;
        }
        // what the server or Saetta Code's engine checks again when they load (download_lora_check)
        const char *mid = NULL, *mname = NULL;
        download_model_of(a, dir, &mid, &mname);
        for (size_t i = 0; i < loras.n; i++) {
            const char *eq = strchr(loras.v[i], '=');
            char *ad;
            TRY(download_lora_dir(a, eq + 1, &ad));
            const DownloadPack *dp = download_find(eq + 1);
            if (!file_exists(path_join(a, ad, "adapter_config.json"))) {
                dbg("saetta: no LoRA adapter at %s%s%s\n", ad, dp ? "; download it with: saetta download " : "", dp ? dp->name : "");
                *code = 1;
                return OK;
            }
            const char *why = download_lora_check(a, ad, mid);
            if (why) {
                dbg("saetta: the LoRA adapter %.*s (%s) does not fit %s: %s\n", (int)(eq - loras.v[i]), loras.v[i], ad, dir, why);
                *code = 1;
                return OK;
            }
        }
        if (inkling) lora_kwargs = NULL;
        const char *eq = strchr(loras.v[0], '=');
        model_id = arena_strndup(a, loras.v[0], (size_t)(eq - loras.v[0]));
        model_label = arena_printf(a, "%s (%s LoRA, saetta)", model_id, mname ? mname : "Qwen3.8-27B");
    } else if (is27) {
        model_id = "qwen3.8-27b";
        model_label = "Qwen3.8-27B (saetta)";
    } else if (moe35_id) {
        model_id = moe35_id;
        model_label = arena_printf(a, "%s (saetta)", moe35_name);
    }
    // the server: join the one running on this machine, else start one
    TRY(instance_register(agent_names[agent]));
    // --join leaves the keep flag of the server it joins alone, unless it asks for --keep itself
    if (!join_only) instance_set_keep(keep);
    else if (keep && instance_running(NULL)) instance_set_keep(true);
    Server s;
    if (instance_running(&s)) {
        if (s.port != port) dbg("saetta: note: the running server is on port %u, not %u\n", s.port, port);
        port = s.port;
        if (pack_arg) dbg("saetta: note: --pack ignored, the running server keeps its model\n");
        // the agent asks for the model the server runs (its pack may be one not found above)
        const char *sid = loras.n ? NULL : server_model_id(a, arena_printf(a, "http://127.0.0.1:%u", s.port));
        if (sid && strcmp(sid, model_id) != 0) {
            model_id = sid;
            model_label = arena_printf(a, "%s (saetta)", sid);
        }
        if (loras.n) {
            // the agent would ask for an adapter the running server may not have
            dbg("saetta: a server is already running (pid %d); LoRA adapters need a new one: stop it first (saetta stop)\n", s.pid);
            (void)instance_unregister();
            *code = 1;
            return OK;
        }
    }
    const char *base = arena_printf(a, "http://127.0.0.1:%u", port);
    Session ss = {.keep = keep};
    Err e = session(a, &ss, agent, pack_arg, port, port_set, ctx, extra, n_extra, base, code);
    // deferred: leave, and stop an auto-started server nobody else uses
    size_t others = instance_unregister();
    bool up = instance_running(&s);
    if (keep || !up || !s.autostop) {
        if (keep && up) dbg("saetta: server left running at http://127.0.0.1:%u (pid %d)\n", s.port, s.pid);
    } else if (others > 0) {
        dbg("saetta: %zu other session(s) still use the server; it keeps running\n", others);
    } else {
        kill(s.pid, SIGTERM);
        if (ss.server) wait_child(ss.server);
    }
    return e;
}

Err launch_run(const char *const *args, size_t n, int *code) {
    Arena a = {0};
    Err e = run_in(&a, args, n, code);
    arena_reset(&a);
    return e;
}
