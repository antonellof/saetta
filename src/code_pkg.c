// Saetta Code's packages (see code_pkg.h): sources, install folders, the npm and git runs, the
// settings.json "packages" entries and the package commands.
// Adapted from pi (MIT, Copyright (c) 2025 Mario Zechner; github.com/earendil-works/pi at v1.5.2,
// b4afddd): packages/coding-agent/src/core/package-manager.ts, utils/git.ts,
// src/package-manager-cli.ts.
//
// Not ported: hosted-git-info's full shortcut grammar (github:, gitlab:, bitbucket: and
// "user/repo" with git: are handled; their clone URL is the host's https one), temporary
// (-e) sources, the pnpm global-root lookup of legacy installs (npm root -g is used), the git
// update marker file (dependencies are installed again after each reset), the parallel update
// checks (packages are checked one at a time), pi's self-update and model-catalog targets of
// `update` (`saetta code update` updates packages; saetta updates itself through its installer).
#include "code_pkg.h"

#include "code_cfg.h"
#include "code_res.h"

#include <errno.h>
#include <limits.h>
#include <fcntl.h>
#include <ftw.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

// ---- sources (parseSource, utils/git.ts) ----------------------------------------------------------

bool code_pkg_offline(void) {
    const char *v = getenv("PI_OFFLINE");
    if (!v || !v[0]) return false;
    return !strcmp(v, "1") || !strcasecmp(v, "true") || !strcasecmp(v, "yes");
}

// isLocalPath: everything but the known non-local prefixes.
static bool is_local_path(const char *v) {
    while (*v == ' ' || *v == '\t' || *v == '\n') v++;
    static const char *const non_local[] = {"npm:", "git:", "github:", "http:", "https:", "ssh:", "builtin:"};
    for (size_t i = 0; i < COUNT(non_local); i++)
        if (!strncmp(v, non_local[i], strlen(non_local[i]))) return false;
    return true;
}

// semver.valid: [v|=]MAJOR.MINOR.PATCH[-pre][+build], numbers without leading zeros.
static bool semver_valid(const char *v) {
    if (!v) return false;
    while (*v == ' ') v++;
    if (*v == 'v' || *v == '=') v++;
    for (int part = 0; part < 3; part++) {
        if (*v < '0' || *v > '9') return false;
        if (*v == '0' && v[1] >= '0' && v[1] <= '9') return false;
        while (*v >= '0' && *v <= '9') v++;
        if (part < 2 && *v++ != '.') return false;
    }
    if (*v == '-') {
        v++;
        if (!*v || *v == '+') return false;
        while (*v && *v != '+') {
            char c = *v++;
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '-' || c == '.')) return false;
        }
    }
    if (*v == '+') {
        v++;
        if (!*v) return false;
        while (*v) {
            char c = *v++;
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '-' || c == '.')) return false;
        }
    }
    while (*v == ' ') v++;
    return !*v;
}

// hasUnsafeGitInstallPart (the value and its percent-decoded form)
static bool unsafe_part(Arena *a, const char *v, bool allow_slash) {
    char *dec = arena_strdup(a, v), *o = dec;
    for (const char *p = v; *p; p++) {
        if (*p == '%') {
            int hi, lo;
            char h = p[1], l = h ? p[2] : 0;
            hi = h >= '0' && h <= '9' ? h - '0' : (h | 32) >= 'a' && (h | 32) <= 'f' ? (h | 32) - 'a' + 10 : -1;
            lo = l >= '0' && l <= '9' ? l - '0' : (l | 32) >= 'a' && (l | 32) <= 'f' ? (l | 32) - 'a' + 10 : -1;
            if (hi < 0 || lo < 0) return true; // decodeURIComponent throws
            *o++ = (char)(hi * 16 + lo);
            p += 2;
        } else *o++ = *p;
    }
    *o = 0;
    const char *cands[2] = {v, dec};
    for (int i = 0; i < 2; i++) {
        const char *c = cands[i];
        if (strchr(c, '\\') || c[0] == '/') return true;
        if (strlen(dec) != (size_t)(o - dec)) return true; // a decoded NUL
        if (!allow_slash && strchr(c, '/')) return true;
        for (const char *s = c; *s;) {
            const char *e = strchr(s, '/');
            size_t len = e ? (size_t)(e - s) : strlen(s);
            if (len == 2 && s[0] == '.' && s[1] == '.') return true;
            s += len + (e ? 1 : 0);
            if (!e) break;
        }
    }
    return false;
}

// buildGitSource
static bool build_git(Arena *a, const char *repo, const char *host, const char *path, const char *ref, PkgSource *out) {
    if (path[0] == '/') return false;
    while (*path == '/') path++;
    char *p = arena_strdup(a, path);
    size_t n = strlen(p);
    if (n >= 4 && !strcmp(p + n - 4, ".git")) p[n - 4] = 0;
    if (!host[0] || !p[0] || !strchr(p, '/')) return false;
    if (unsafe_part(a, host, false) || unsafe_part(a, p, true)) return false;
    *out = (PkgSource){.type = PKG_GIT, .repo = repo, .host = host, .path = p, .ref = ref && ref[0] ? ref : NULL, .pinned = ref && ref[0]};
    return true;
}

// splitRef: "repo@ref" after the host part (scp-like, URL, or host/path).
static void split_ref(Arena *a, const char *url, const char **repo, const char **ref) {
    *repo = url;
    *ref = NULL;
    const char *path_start;
    const char *prefix_end;
    if (!strncmp(url, "git@", 4) && strchr(url, ':') && !strstr(url, "://")) {
        path_start = strchr(url, ':') + 1;
        prefix_end = path_start;
    } else if (strstr(url, "://")) {
        const char *h = strstr(url, "://") + 3;
        path_start = strchr(h, '/');
        if (!path_start) return;
        while (*path_start == '/') path_start++;
        prefix_end = path_start;
    } else {
        path_start = strchr(url, '/');
        if (!path_start) return;
        path_start++;
        prefix_end = path_start;
    }
    const char *at = strchr(path_start, '@');
    if (!at || at == path_start || !at[1]) return;
    // a URL keeps its form without the trailing slash; the others "<prefix><path>"
    char *r = arena_strndup(a, url, (size_t)(at - url));
    size_t rl = strlen(r);
    while (rl > (size_t)(prefix_end - url) && r[rl - 1] == '/') r[--rl] = 0;
    *repo = r;
    *ref = arena_strdup(a, at + 1);
}

// hosted-git-info's shortcuts: "github:u/r", "gitlab:u/r", "bitbucket:u/r", and "u/r" for GitHub.
static bool hosted_shortcut(Arena *a, const char *url, const char *ref, PkgSource *out) {
    static const struct {
        const char *prefix, *host;
    } hosts[] = {{"github:", "github.com"}, {"gitlab:", "gitlab.com"}, {"bitbucket:", "bitbucket.org"}};
    const char *host = NULL, *rest = NULL;
    for (size_t i = 0; i < COUNT(hosts); i++)
        if (!strncmp(url, hosts[i].prefix, strlen(hosts[i].prefix))) host = hosts[i].host, rest = url + strlen(hosts[i].prefix);
    if (!host) {
        // "user/repo": exactly one slash, no dot in the user part, no scheme
        const char *sl = strchr(url, '/');
        if (!sl || strchr(sl + 1, '/') || strchr(url, ':') || memchr(url, '.', (size_t)(sl - url))) return false;
        host = "github.com";
        rest = url;
    }
    char *path = arena_strdup(a, rest);
    char *hash = strchr(path, '#');
    if (hash) {
        *hash = 0;
        if (!ref && hash[1]) ref = hash + 1;
    }
    return build_git(a, arena_printf(a, "https://%s/%s", host, path), host, path, ref, out);
}

// parseGenericGitUrl
static bool generic_git(Arena *a, const char *url, PkgSource *out) {
    const char *repo, *ref;
    split_ref(a, url, &repo, &ref);
    const char *host = "", *path = "";
    if (!strncmp(repo, "git@", 4) && strchr(repo, ':') && !strstr(repo, "://")) {
        const char *c = strchr(repo, ':');
        host = arena_strndup(a, repo + 4, (size_t)(c - repo - 4));
        path = c + 1;
    } else if (!strncmp(repo, "https://", 8) || !strncmp(repo, "http://", 7) || !strncmp(repo, "ssh://", 6) || !strncmp(repo, "git://", 6)) {
        const char *h = strstr(repo, "://") + 3;
        const char *at = strchr(h, '@'), *sl = strchr(h, '/');
        if (at && (!sl || at < sl)) h = at + 1; // user info
        sl = strchr(h, '/');
        const char *colon = strchr(h, ':');
        size_t hl = sl ? (size_t)(sl - h) : strlen(h);
        if (colon && (!sl || colon < sl)) hl = (size_t)(colon - h); // a port
        host = arena_strndup(a, h, hl);
        path = sl ? sl + 1 : "";
        char *p = arena_strdup(a, path), *q = strpbrk(p, "?#");
        if (q) *q = 0;
        path = p;
    } else {
        const char *sl = strchr(repo, '/');
        if (!sl) return false;
        host = arena_strndup(a, repo, (size_t)(sl - repo));
        path = sl + 1;
        if (!strchr(host, '.') && strcmp(host, "localhost")) return false;
        repo = arena_printf(a, "https://%s", repo);
    }
    return build_git(a, repo, host, path, ref, out);
}

// parseGitUrl: with "git:" every shorthand; without, explicit protocol URLs only.
static bool parse_git(Arena *a, const char *source, PkgSource *out) {
    Str t = str_trim(str(source));
    char *s = arena_strndup(a, t.ptr, t.len);
    bool prefixed = !strncmp(s, "git:", 4);
    char *url = prefixed ? s + 4 : s;
    while (*url == ' ') url++;
    if (!prefixed && strncasecmp(url, "https://", 8) && strncasecmp(url, "http://", 7) && strncasecmp(url, "ssh://", 6) &&
        strncasecmp(url, "git://", 6))
        return false;
    if (prefixed && hosted_shortcut(a, url, NULL, out)) return true;
    return generic_git(a, url, out);
}

PkgSource code_pkg_parse(Arena *a, const char *source) {
    PkgSource s = {0};
    if (!strncmp(source, "npm:", 4)) {
        Str t = str_trim(str(source + 4));
        char *spec = arena_strndup(a, t.ptr, t.len);
        s.type = PKG_NPM;
        s.spec = spec;
        s.name = spec;
        // /^(@?[^@]+(?:\/[^@]+)?)(?:@(.+))?$/
        const char *at = strchr(spec + (spec[0] == '@'), '@');
        if (at && at[1] && at > spec + (spec[0] == '@')) {
            s.name = arena_strndup(a, spec, (size_t)(at - spec));
            s.version = at + 1;
        }
        s.pinned = semver_valid(s.version);
        return s;
    }
    if (is_local_path(source)) return (PkgSource){.type = PKG_LOCAL, .local = source};
    if (parse_git(a, source, &s)) return s;
    return (PkgSource){.type = PKG_LOCAL, .local = source};
}

// resolvePath(input, base, {trim, expandTilde})
static char *resolve_from(Arena *a, const char *input, const char *base, const char *home) {
    Str t = str_trim(str(input));
    char *p = arena_strndup(a, t.ptr, t.len);
    if (!strcmp(p, "~")) p = arena_strdup(a, home);
    else if (!strncmp(p, "~/", 2)) p = code_path_join(a, home, p + 2);
    else if (!strncmp(p, "file://", 7)) p += 7;
    return code_path_resolve(a, base, p);
}

const char *code_pkg_identity(Arena *a, const PkgSource *s, const char *base, const char *home) {
    if (s->type == PKG_NPM) return arena_printf(a, "npm:%s", s->name);
    if (s->type == PKG_GIT) return arena_printf(a, "git:%s/%s", s->host, s->path);
    return arena_printf(a, "local:%s", code_path_real(a, resolve_from(a, s->local, base, home)));
}

// ---- install folders ----------------------------------------------------------------------------

static const char *agent_dir_of(Arena *a, const CodeEnv *env) {
    return code_path_resolve(a, code_path_resolve(a, "/", env->cwd), env->agent_dir);
}

static const char *scope_base(Arena *a, const CodeEnv *env, bool project) {
    return project ? code_path_join(a, code_path_resolve(a, "/", env->cwd), ".pi") : agent_dir_of(a, env);
}

// resolveManagedPath: root/parts, refused when it leaves root
static const char *managed(Arena *a, const char *root, const char *rel) {
    char *p = code_path_resolve(a, root, rel);
    size_t n = strlen(root);
    if (strcmp(p, root) && !(strncmp(p, root, n) == 0 && p[n] == '/')) return NULL;
    return p;
}

static const char *npm_root(Arena *a, const CodeEnv *env, bool project) { return code_path_join(a, scope_base(a, env, project), "npm"); }
static const char *git_root(Arena *a, const CodeEnv *env, bool project) { return code_path_join(a, scope_base(a, env, project), "git"); }

static const char *managed_npm_path(Arena *a, const CodeEnv *env, const PkgSource *s, bool project) {
    return code_path_join(a, code_path_join(a, npm_root(a, env, project), "node_modules"), s->name);
}

static bool run_capture(Arena *a, const char *const *argv, const char *cwd, Str *out, Str *err);
static const char *const *npm_argv(Arena *a, const CodeEnv *env, const char *const *args, size_t n);

const char *code_pkg_install_path(Arena *a, const CodeEnv *env, const PkgSource *s, bool project) {
    if (s->type == PKG_NPM) {
        const char *m = managed_npm_path(a, env, s, project);
        if (project || code_path_exists(m)) return m;
        // getLegacyGlobalNpmInstallPath: an install made with npm install -g
        static const char *const root_args[] = {"root", "-g"};
        Str out = {0};
        if (run_capture(a, npm_argv(a, env, root_args, 2), NULL, &out, NULL)) {
            Str t = str_trim(out);
            const char *legacy = code_path_join(a, arena_strndup(a, t.ptr, t.len), s->name);
            if (t.len && code_path_exists(legacy)) return legacy;
        }
        return m;
    }
    if (s->type == PKG_GIT) return managed(a, git_root(a, env, project), arena_printf(a, "%s/%s", s->host, s->path));
    return resolve_from(a, s->local, scope_base(a, env, project), env->home);
}

// ---- running npm and git (spawnCommand, runCommandCapture) -----------------------------------------

typedef enum { RUN_INHERIT, RUN_QUIET } RunMode;

static bool g_quiet_cli; // the commands' output goes to the terminal (CLI) or nowhere (startup)

// argv[0] found on PATH; out and err (may be NULL) get the captured streams in RUN_QUIET mode.
// true when it ran and exited 0.
static bool run_cmd(Arena *a, const char *const *argv, const char *cwd, RunMode mode, Str *out, Str *err, int *status) {
    int po[2] = {-1, -1}, pe[2] = {-1, -1};
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
    if (mode == RUN_QUIET) {
        if (pipe(po) || pipe(pe)) {
            posix_spawn_file_actions_destroy(&fa);
            return false;
        }
        posix_spawn_file_actions_adddup2(&fa, po[1], 1);
        posix_spawn_file_actions_adddup2(&fa, pe[1], 2);
        posix_spawn_file_actions_addclose(&fa, po[0]);
        posix_spawn_file_actions_addclose(&fa, pe[0]);
    }
    if (cwd) posix_spawn_file_actions_addchdir(&fa, cwd);
    pid_t pid;
    int rc = posix_spawnp(&pid, argv[0], &fa, NULL, (char *const *)argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    if (mode == RUN_QUIET) {
        close(po[1]);
        close(pe[1]);
    }
    if (rc) {
        if (mode == RUN_QUIET) {
            close(po[0]);
            close(pe[0]);
        }
        if (err) *err = str(arena_printf(a, "%s: %s", argv[0], strerror(rc)));
        if (status) *status = -1;
        return false;
    }
    Buf bo = {0}, be = {0};
    if (mode == RUN_QUIET) {
        // both pipes drained without a deadlock: poll-free alternation on non-blocking fds
        fcntl(po[0], F_SETFL, O_NONBLOCK);
        fcntl(pe[0], F_SETFL, O_NONBLOCK);
        bool open_o = true, open_e = true;
        char chunk[8192];
        while (open_o || open_e) {
            fd_set rs;
            FD_ZERO(&rs);
            int mx = -1;
            if (open_o) FD_SET(po[0], &rs), mx = po[0];
            if (open_e) FD_SET(pe[0], &rs), mx = pe[0] > mx ? pe[0] : mx;
            if (select(mx + 1, &rs, NULL, NULL, NULL) < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (open_o && FD_ISSET(po[0], &rs)) {
                ssize_t k = read(po[0], chunk, sizeof chunk);
                if (k > 0) buf_add(&bo, chunk, (size_t)k);
                else if (k == 0 || errno != EAGAIN) open_o = false;
            }
            if (open_e && FD_ISSET(pe[0], &rs)) {
                ssize_t k = read(pe[0], chunk, sizeof chunk);
                if (k > 0) buf_add(&be, chunk, (size_t)k);
                else if (k == 0 || errno != EAGAIN) open_e = false;
            }
        }
        close(po[0]);
        close(pe[0]);
    }
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    int code = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
    if (status) *status = code;
    if (out) *out = str(arena_strndup(a, bo.ptr ? bo.ptr : "", bo.len));
    if (err) {
        if (code) {
            Buf m = {0};
            for (size_t i = 0; argv[i]; i++) buf_printf(&m, "%s%s", i ? " " : "", argv[i]);
            Str detail = str_trim(be.len ? buf_str(&be) : buf_str(&bo));
            buf_printf(&m, " failed with code %d", code);
            if (detail.len) buf_printf(&m, ": %.*s", (int)detail.len, detail.ptr);
            *err = str(arena_strndup(a, m.ptr, m.len));
            buf_free(&m);
        } else *err = str(arena_strndup(a, be.ptr ? be.ptr : "", be.len));
    }
    buf_free(&bo);
    buf_free(&be);
    return code == 0;
}

static bool run_capture(Arena *a, const char *const *argv, const char *cwd, Str *out, Str *err) {
    return run_cmd(a, argv, cwd, RUN_QUIET, out, err, NULL);
}

// runCommand: the terminal sees the tool's output (CLI), else it is captured for the error.
static bool run(Arena *a, const char *const *argv, const char *cwd, const char **why) {
    Str err = {0};
    int status = 0;
    bool ok = run_cmd(a, argv, cwd, g_quiet_cli ? RUN_QUIET : RUN_INHERIT, NULL, &err, &status);
    if (!ok && why) {
        if (g_quiet_cli || status == -1) *why = err.len ? str_z(a, err) : "command failed";
        else {
            Buf m = {0};
            for (size_t i = 0; argv[i]; i++) buf_printf(&m, "%s%s", i ? " " : "", argv[i]);
            buf_printf(&m, " failed with code %d", status);
            *why = arena_strndup(a, m.ptr, m.len);
            buf_free(&m);
        }
    }
    return ok;
}

// settings "npmCommand" (the global settings' argv array), else npm
static JValue *g_settings_global;

static const char *const *npm_argv(Arena *a, const CodeEnv *env, const char *const *args, size_t n) {
    (void)env;
    const JValue *cmd = json_get(g_settings_global, "npmCommand");
    size_t base = json_is(cmd, J_ARRAY) && cmd->arr.len ? cmd->arr.len : 1;
    const char **v = ARENA_ARRAY(a, const char *, base + n + 1);
    if (json_is(cmd, J_ARRAY) && cmd->arr.len)
        for (size_t i = 0; i < cmd->arr.len; i++) v[i] = json_str(cmd->arr.items[i]) ? json_str(cmd->arr.items[i]) : "";
    else v[0] = "npm";
    for (size_t i = 0; i < n; i++) v[base + i] = args[i];
    v[base + n] = NULL;
    return v;
}

// getPackageManagerName: npm, pnpm or bun (the command's base name), else the command's.
static const char *pm_name(Arena *a, const CodeEnv *env) {
    const char *const *v = npm_argv(a, env, NULL, 0);
    const char *b = code_path_basename(v[0]);
    if (!strcmp(b, "npx") && v[1]) return "npm";
    return b;
}

static void ensure_gitignore(Arena *a, const char *dir) {
    mkdir_p(dir);
    const char *p = code_path_join(a, dir, ".gitignore");
    if (!code_path_exists(p)) write_file(p, "*\n!.gitignore\n", 14);
}

// ensureNpmProject
static void ensure_npm_project(Arena *a, const char *root) {
    mkdir_p(root);
    ensure_gitignore(a, root);
    const char *pj = code_path_join(a, root, "package.json");
    static const char body[] = "{\n  \"name\": \"pi-extensions\",\n  \"private\": true\n}";
    if (!code_path_exists(pj)) write_file(pj, body, sizeof body - 1);
}

// getNpmInstallArgs
static const char *const *npm_install_argv(Arena *a, const CodeEnv *env, const char *const *specs, size_t nspecs, const char *root) {
    const char *real = code_path_exists(root) ? code_path_real(a, root) : root;
    const char *pm = pm_name(a, env);
    const char **args = ARENA_ARRAY(a, const char *, nspecs + 8);
    size_t k = 0;
    args[k++] = "install";
    for (size_t i = 0; i < nspecs; i++) args[k++] = specs[i];
    if (!strcmp(pm, "bun")) {
        args[k++] = "--cwd", args[k++] = real, args[k++] = "--omit=peer";
    } else if (!strcmp(pm, "pnpm")) {
        args[k++] = "--prefix", args[k++] = real, args[k++] = "--config.auto-install-peers=false";
        args[k++] = "--config.strict-peer-dependencies=false", args[k++] = "--config.strict-dep-builds=false";
    } else {
        args[k++] = "--prefix", args[k++] = real, args[k++] = "--legacy-peer-deps", args[k++] = "--no-audit", args[k++] = "--no-fund";
    }
    return npm_argv(a, env, args, k);
}

static bool install_npm(Arena *a, const CodeEnv *env, const PkgSource *s, const char *spec, bool project, const char **why) {
    const char *root = npm_root(a, env, project);
    ensure_npm_project(a, root);
    const char *specs[1] = {spec ? spec : s->spec};
    return run(a, npm_install_argv(a, env, specs, 1, root), NULL, why);
}

static bool uninstall_npm(Arena *a, const CodeEnv *env, const PkgSource *s, bool project, const char **why) {
    const char *root = npm_root(a, env, project);
    if (!code_path_exists(root)) return true;
    const char *real = code_path_real(a, root);
    const char *pm = pm_name(a, env);
    if (!strcmp(pm, "bun")) {
        const char *args[] = {"uninstall", s->name, "--cwd", real};
        return run(a, npm_argv(a, env, args, 4), NULL, why);
    }
    if (!strcmp(pm, "pnpm")) {
        const char *args[] = {"uninstall", s->name, "--prefix", real};
        return run(a, npm_argv(a, env, args, 4), NULL, why);
    }
    const char *args[] = {"uninstall", s->name, "--prefix", real, "--legacy-peer-deps", "--no-audit", "--no-fund"};
    return run(a, npm_argv(a, env, args, 7), NULL, why);
}

// getGitDependencyInstallArgs, run when the checkout has a package.json
static bool git_deps(Arena *a, const CodeEnv *env, const char *dir, const char **why) {
    if (!code_path_exists(code_path_join(a, dir, "package.json"))) return true;
    const char *pm = pm_name(a, env);
    if (!strcmp(pm, "bun")) {
        const char *args[] = {"install", "--omit=dev", "--omit=peer"};
        return run(a, npm_argv(a, env, args, 3), dir, why);
    }
    if (!strcmp(pm, "pnpm")) {
        const char *args[] = {"install", "--prod", "--config.auto-install-peers=false", "--config.strict-peer-dependencies=false",
                              "--config.strict-dep-builds=false"};
        return run(a, npm_argv(a, env, args, 5), dir, why);
    }
    if (!strcmp(pm, "npm")) {
        const char *args[] = {"install", "--omit=dev", "--legacy-peer-deps", "--no-audit", "--no-fund"};
        return run(a, npm_argv(a, env, args, 5), dir, why);
    }
    const char *args[] = {"install"};
    return run(a, npm_argv(a, env, args, 1), dir, why);
}

static int rm_entry(const char *p, const struct stat *sb, int flag, struct FTW *ftw) {
    (void)sb, (void)flag, (void)ftw;
    remove(p);
    return 0;
}

static void rm_rf(const char *p) {
    struct stat sb;
    if (lstat(p, &sb)) return;
    nftw(p, rm_entry, 32, FTW_DEPTH | FTW_PHYS);
}

// pruneEmptyGitParents
static void prune_parents(Arena *a, const char *dir, const char *root) {
    const char *cur = code_path_dirname(a, dir);
    size_t n = strlen(root);
    while (!strncmp(cur, root, n) && strcmp(cur, root)) {
        if (rmdir(cur) && errno != ENOENT) break;
        cur = code_path_dirname(a, cur);
    }
}

static const char *git_head(Arena *a, const char *dir) {
    if (!code_path_exists(dir)) return NULL;
    Str out;
    const char *argv[] = {"git", "rev-parse", "HEAD", NULL};
    if (!run_capture(a, argv, dir, &out, NULL)) return NULL;
    Str t = str_trim(out);
    return arena_strndup(a, t.ptr, t.len);
}

// ensureGitRef: fetch, then reset to ref when HEAD differs; the dependencies installed again.
static bool ensure_git_ref(Arena *a, const CodeEnv *env, const char *dir, const char *const *fetch, const char *ref, const char **why) {
    if (!run(a, fetch, dir, why)) return false;
    const char *local = git_head(a, dir);
    const char *commit = arena_printf(a, "%s^{commit}", ref);
    const char *argv[] = {"git", "rev-parse", commit, NULL};
    Str out = {0}, err = {0};
    if (!run_capture(a, argv, dir, &out, &err)) {
        *why = str_z(a, err);
        return false;
    }
    Str target = str_trim(out);
    if (local && str_eqz(target, local)) return true;
    const char *reset[] = {"git", "reset", "--hard", commit, NULL};
    if (!run(a, reset, dir, why)) return false;
    return git_deps(a, env, dir, why);
}

// getLocalGitUpdateTarget: the upstream branch of origin
static bool git_update_target(Arena *a, const char *dir, const char ***fetch, const char **ref) {
    Str out = {0};
    const char *argv[] = {"git", "rev-parse", "--abbrev-ref", "@{upstream}", NULL};
    const char *branch = NULL;
    if (run_capture(a, argv, dir, &out, NULL)) {
        Str t = str_trim(out);
        if (str_starts(t, S("origin/")) && t.len > 7) branch = arena_strndup(a, t.ptr + 7, t.len - 7);
    }
    if (!branch) {
        // no upstream: the remote's default branch
        const char *argv2[] = {"git", "symbolic-ref", "--short", "refs/remotes/origin/HEAD", NULL};
        if (run_capture(a, argv2, dir, &out, NULL)) {
            Str t = str_trim(out);
            if (str_starts(t, S("origin/")) && t.len > 7) branch = arena_strndup(a, t.ptr + 7, t.len - 7);
        }
    }
    if (!branch) return false;
    const char **f = ARENA_ARRAY(a, const char *, 8);
    f[0] = "git", f[1] = "fetch", f[2] = "--prune", f[3] = "--no-tags", f[4] = "origin";
    f[5] = arena_printf(a, "+refs/heads/%s:refs/remotes/origin/%s", branch, branch);
    f[6] = NULL;
    *fetch = f;
    *ref = arena_printf(a, "refs/remotes/origin/%s", branch);
    return true;
}

static bool update_git(Arena *a, const CodeEnv *env, const PkgSource *s, bool project, const char **why);

static bool install_git(Arena *a, const CodeEnv *env, const PkgSource *s, bool project, const char **why) {
    const char *dir = code_pkg_install_path(a, env, s, project);
    if (!dir) {
        *why = "Refusing to use path outside package install root";
        return false;
    }
    if (code_path_exists(dir)) return update_git(a, env, s, project, why);
    const char *root = git_root(a, env, project);
    ensure_gitignore(a, root);
    mkdir_p(code_path_dirname(a, dir));
    const char *clone[] = {"git", "clone", s->repo, dir, NULL};
    bool ok = run(a, clone, NULL, why);
    if (ok && s->ref) {
        const char *co[] = {"git", "checkout", s->ref, NULL};
        ok = run(a, co, dir, why);
    }
    if (ok) ok = git_deps(a, env, dir, why);
    if (!ok) {
        rm_rf(dir);
        prune_parents(a, dir, root);
    }
    return ok;
}

static bool update_git(Arena *a, const CodeEnv *env, const PkgSource *s, bool project, const char **why) {
    const char *dir = code_pkg_install_path(a, env, s, project);
    if (!dir) {
        *why = "Refusing to use path outside package install root";
        return false;
    }
    if (!code_path_exists(dir)) return install_git(a, env, s, project, why);
    if (s->ref) {
        const char *fetch[] = {"git", "fetch", "origin", s->ref, NULL};
        return ensure_git_ref(a, env, dir, fetch, "FETCH_HEAD", why);
    }
    const char **fetch, *ref;
    if (!git_update_target(a, dir, &fetch, &ref)) {
        *why = "Missing upstream branch name";
        return false;
    }
    return ensure_git_ref(a, env, dir, fetch, ref, why);
}

static bool remove_git(Arena *a, const CodeEnv *env, const PkgSource *s, bool project, const char **why) {
    const char *dir = code_pkg_install_path(a, env, s, project);
    if (!dir) {
        *why = "Refusing to use path outside package install root";
        return false;
    }
    rm_rf(dir);
    prune_parents(a, dir, git_root(a, env, project));
    return true;
}

static bool install_source(Arena *a, const CodeEnv *env, const PkgSource *s, bool project, const char **why) {
    if (s->type == PKG_NPM) return install_npm(a, env, s, NULL, project, why);
    if (s->type == PKG_GIT) return install_git(a, env, s, project, why);
    const char *p = resolve_from(a, s->local, code_path_resolve(a, "/", env->cwd), env->home);
    if (!code_path_exists(p)) {
        *why = arena_printf(a, "Path does not exist: %s", p);
        return false;
    }
    return true;
}

static JValue *read_settings(Arena *a, const char *path) {
    JValue *v = code_read_json_object(a, path);
    return v ? v : json_new(a, J_OBJECT);
}

bool code_pkg_install_missing(Arena *a, const CodeEnv *env, const PkgSource *s, bool project, const char **why) {
    if (code_pkg_offline()) {
        *why = "offline mode";
        return false;
    }
    bool was = g_quiet_cli;
    g_quiet_cli = true;
    if (!g_settings_global) g_settings_global = read_settings(a, code_path_join(a, agent_dir_of(a, env), "settings.json"));
    bool ok = install_source(a, env, s, project, why);
    g_quiet_cli = was;
    return ok;
}

// ---- settings entries (addSourceToSettings, removeSourceFromSettings) ----------------------------

static const char *entry_source(const JValue *e) {
    if (json_is(e, J_STRING)) return json_str(e);
    return json_str(json_get(e, "source"));
}

typedef struct {
    const CodeEnv *env;
    Arena *a;
    const char *source; // as typed
    bool project, changed;
} SettingsEdit;

// the match key of a settings entry (relative to its scope's folder) and of the input (to cwd)
static const char *key_settings(Arena *a, const CodeEnv *env, const char *src, bool project) {
    PkgSource s = code_pkg_parse(a, src);
    return code_pkg_identity(a, &s, scope_base(a, env, project), env->home);
}
static const char *key_input(Arena *a, const CodeEnv *env, const char *src) {
    PkgSource s = code_pkg_parse(a, src);
    return code_pkg_identity(a, &s, code_path_resolve(a, "/", env->cwd), env->home);
}

// normalizePackageSourceForSettings: a local path relative to the scope's folder
static const char *normalized(Arena *a, const CodeEnv *env, const char *src, bool project) {
    PkgSource s = code_pkg_parse(a, src);
    if (s.type != PKG_LOCAL) return src;
    const char *base = scope_base(a, env, project);
    const char *abs = resolve_from(a, s.local, code_path_resolve(a, "/", env->cwd), env->home);
    // path.relative(base, abs)
    const char *f = base, *t = abs;
    size_t fi = 0, ti = 0, fc = 0, tc = 0;
    for (;;) {
        while (f[fi] == '/') fi++;
        while (t[ti] == '/') ti++;
        size_t fe = fi, te = ti;
        while (f[fe] && f[fe] != '/') fe++;
        while (t[te] && t[te] != '/') te++;
        if (fe == fi || te == ti || fe - fi != te - ti || memcmp(f + fi, t + ti, fe - fi)) break;
        fi = fc = fe;
        ti = tc = te;
    }
    Buf b = {0};
    for (const char *p = f + fc; *p;) {
        while (*p == '/') p++;
        if (!*p) break;
        buf_adds(&b, b.len ? "/.." : "..");
        while (*p && *p != '/') p++;
    }
    const char *tail = t + tc;
    while (*tail == '/') tail++;
    if (*tail) {
        if (b.len) buf_addc(&b, '/');
        buf_adds(&b, tail);
    }
    const char *r = b.len ? arena_strndup(a, b.ptr, b.len) : ".";
    buf_free(&b);
    return r;
}

static bool edit_add(Arena *a, JValue *root, void *ctx) {
    SettingsEdit *e = ctx;
    JValue *pk = json_get(root, "packages");
    JValue *next = json_new(a, J_ARRAY);
    const char *norm = normalized(a, e->env, e->source, e->project);
    const char *in_key = key_input(a, e->env, e->source);
    bool found = false;
    for (size_t i = 0; json_is(pk, J_ARRAY) && i < pk->arr.len; i++) {
        JValue *x = pk->arr.items[i];
        const char *src = entry_source(x);
        if (!found && src && !strcmp(key_settings(a, e->env, src, e->project), in_key)) {
            found = true;
            if (!strcmp(src, norm)) return false;
            if (json_is(x, J_STRING)) x = json_string(a, str(norm));
            else {
                JValue *c = json_new(a, J_OBJECT);
                for (size_t k = 0; k < x->obj.len; k++) json_put(a, c, x->obj.items[k].key, x->obj.items[k].val);
                json_put(a, c, S("source"), json_string(a, str(norm)));
                x = c;
            }
        }
        json_push(a, next, x);
    }
    if (!found) json_push(a, next, json_string(a, str(norm)));
    json_put(a, root, S("packages"), next);
    e->changed = true;
    return true;
}

static bool edit_remove(Arena *a, JValue *root, void *ctx) {
    SettingsEdit *e = ctx;
    JValue *pk = json_get(root, "packages");
    if (!json_is(pk, J_ARRAY)) return false;
    JValue *next = json_new(a, J_ARRAY);
    const char *in_key = key_input(a, e->env, e->source);
    for (size_t i = 0; i < pk->arr.len; i++) {
        const char *src = entry_source(pk->arr.items[i]);
        if (src && !strcmp(key_settings(a, e->env, src, e->project), in_key)) continue;
        json_push(a, next, pk->arr.items[i]);
    }
    if (next->arr.len == pk->arr.len) return false;
    json_put(a, root, S("packages"), next);
    e->changed = true;
    return true;
}

static const char *settings_path(Arena *a, const CodeEnv *env, bool project) {
    return code_path_join(a, scope_base(a, env, project), "settings.json");
}

// ---- update (updateConfiguredSources) -------------------------------------------------------------

static const char *npm_installed_version(Arena *a, const char *dir) {
    JValue *pj = code_read_json_object(a, code_path_join(a, dir, "package.json"));
    return json_str(json_get(pj, "version"));
}

// getLatestNpmVersion: npm view <name>[@range] version --json (the highest when a range lists several)
static const char *npm_latest(Arena *a, const CodeEnv *env, const PkgSource *s) {
    const char *spec = s->version ? arena_printf(a, "%s@%s", s->name, s->version) : s->name;
    const char *args[] = {"view", spec, "version", "--json"};
    Str out = {0};
    if (!run_capture(a, npm_argv(a, env, args, 4), NULL, &out, NULL)) return NULL;
    JValue *v = NULL;
    if (json_parse(a, str_trim(out), false, &v)) return NULL;
    if (json_is(v, J_STRING)) return json_str(v);
    if (json_is(v, J_ARRAY) && v->arr.len) return json_str(v->arr.items[v->arr.len - 1]);
    return NULL;
}

typedef struct {
    const char *source;
    bool project;
} Configured;
typedef VEC(Configured) VecConfigured;

static void color(const char *sgr, FILE *f, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void color(const char *sgr, FILE *f, const char *fmt, ...) {
    bool tty = isatty(fileno(f)) && !getenv("NO_COLOR");
    if (tty && sgr) fprintf(f, "\x1b[%sm", sgr);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(f, fmt, ap);
    va_end(ap);
    if (tty && sgr) fprintf(f, "\x1b[%sm", !strcmp(sgr, "1") ? "22" : !strcmp(sgr, "2") ? "22" : "39");
    fputc('\n', f);
    fflush(f);
}
#define GREEN "32"
#define RED "31"
#define YELLOW "33"
#define DIM "2"
#define BOLD "1"

// update(): the configured packages (or the one matching source), each brought to its latest
// allowed version or commit; *updated lists "source from -> to"; *warnings counts failures.
static bool update_packages(Arena *a, const CodeEnv *env, const VecConfigured *all, const char *source, VecStr *updated, int *warnings) {
    const char *want = source ? key_input(a, env, source) : NULL;
    bool matched = false;
    for (size_t i = 0; i < all->len; i++) {
        const Configured *c = &all->ptr[i];
        if (want && strcmp(key_settings(a, env, c->source, c->project), want)) continue;
        matched = true;
        if (code_pkg_offline()) continue;
        PkgSource s = code_pkg_parse(a, c->source);
        const char *scope = c->project ? " (project)" : "";
        const char *why = NULL;
        if (s.type == PKG_NPM) {
            if (s.pinned) continue;
            const char *dir = managed_npm_path(a, env, &s, c->project);
            const char *from = code_path_exists(dir) ? npm_installed_version(a, dir) : NULL;
            const char *latest = npm_latest(a, env, &s);
            if (from && latest && !strcmp(from, latest)) continue;
            color(DIM, stdout, "Updating %s...", c->source);
            const char *spec = s.version ? s.spec : arena_printf(a, "%s@latest", s.name);
            if (!install_npm(a, env, &s, spec, c->project, &why)) {
                color(YELLOW, stdout, "%s: %s", c->source, why);
                (*warnings)++;
                continue;
            }
            const char *to = code_path_exists(dir) ? npm_installed_version(a, dir) : NULL;
            if (latest && to && strcmp(to, latest)) {
                color(YELLOW, stdout, "%s is still %s (registry reports %s); npm registry metadata may be stale, try again in a few minutes",
                      c->source, to, latest);
                (*warnings)++;
            }
            if ((from || to) && (!from || !to || strcmp(from, to)))
                vec_push(updated, str(arena_printf(a, "%s%s %s -> %s", c->source, scope, from ? from : "(none)", to ? to : "(none)")));
        } else if (s.type == PKG_GIT) {
            const char *dir = code_pkg_install_path(a, env, &s, c->project);
            const char *from = dir ? git_head(a, dir) : NULL;
            color(DIM, stdout, "Updating %s...", c->source);
            if (!update_git(a, env, &s, c->project, &why)) {
                color(YELLOW, stdout, "%s: %s", c->source, why);
                (*warnings)++;
                continue;
            }
            const char *to = dir ? git_head(a, dir) : NULL;
            if ((from || to) && (!from || !to || strcmp(from, to)))
                vec_push(updated, str(arena_printf(a, "%s%s %.7s -> %.7s", c->source, scope, from ? from : "(none)", to ? to : "(none)")));
        }
    }
    return matched || !source;
}

// ---- the commands (handlePackageCommand) ----------------------------------------------------------

static void usage(const char *cmd) {
    if (!strcmp(cmd, "install")) printf("saetta code install <source> [-l] [--approve|--no-approve]\n");
    else if (!strcmp(cmd, "remove") || !strcmp(cmd, "uninstall")) printf("saetta code remove <source> [-l] [--approve|--no-approve]\n");
    else if (!strcmp(cmd, "update")) printf("saetta code update [source] [--extensions] [--extension <source>] [--approve|--no-approve]\n");
    else printf("saetta code list [--approve|--no-approve]\n");
}

static void help(const char *cmd) {
    printf("Usage:\n  ");
    usage(cmd);
    if (!strcmp(cmd, "install"))
        printf("\nInstall a package and add it to settings. Packages are pi's (npm, git or a local folder);\n"
               "Saetta Code loads their skills, prompt templates and themes, and lists their extensions\n"
               "without running them. pi sees the same installs.\n\n"
               "Options:\n"
               "  -l, --local       Install project-locally (.pi/settings.json)\n"
               "  -a, --approve     Trust project-local files for this command\n"
               "  -na, --no-approve Ignore project-local files for this command\n\n"
               "Examples:\n"
               "  saetta code install npm:@foo/bar\n"
               "  saetta code install git:github.com/user/repo\n"
               "  saetta code install git:git@github.com:user/repo\n"
               "  saetta code install https://github.com/user/repo\n"
               "  saetta code install ssh://git@github.com/user/repo\n"
               "  saetta code install ./local/path\n");
    else if (!strcmp(cmd, "remove") || !strcmp(cmd, "uninstall"))
        printf("\nRemove a package and its source from settings.\nAlias: saetta code uninstall <source> [-l]\n\n"
               "Options:\n"
               "  -l, --local       Remove from project settings (.pi/settings.json)\n"
               "  -a, --approve     Trust project-local files for this command\n"
               "  -na, --no-approve Ignore project-local files for this command\n\n"
               "Examples:\n"
               "  saetta code remove npm:@foo/bar\n"
               "  saetta code uninstall npm:@foo/bar\n");
    else if (!strcmp(cmd, "update"))
        printf("\nUpdate installed packages: unpinned npm packages to their latest version, git packages to\n"
               "their branch's head or their pinned ref. Without a source, every configured package.\n"
               "(saetta itself updates with its installer.)\n");
    else printf("\nList the packages configured in settings, user and project.\n");
}

int code_pkg_cli(const char *const *args, size_t n) {
    if (!n) return -1;
    const char *cmd = args[0];
    if (strcmp(cmd, "install") && strcmp(cmd, "remove") && strcmp(cmd, "uninstall") && strcmp(cmd, "update") && strcmp(cmd, "list")) return -1;
    Arena arena = {0};
    Arena *a = &arena;
    const char *source = NULL;
    bool local = false;
    int approve = -1;
    for (size_t i = 1; i < n; i++) {
        const char *x = args[i];
        if (!strcmp(x, "-h") || !strcmp(x, "--help")) {
            help(cmd);
            arena_reset(a);
            return 0;
        } else if ((!strcmp(x, "-l") || !strcmp(x, "--local")) && strcmp(cmd, "update") && strcmp(cmd, "list")) local = true;
        else if (!strcmp(x, "-a") || !strcmp(x, "--approve")) approve = 1;
        else if (!strcmp(x, "-na") || !strcmp(x, "--no-approve")) approve = 0;
        else if (!strcmp(cmd, "update") && !strcmp(x, "--extensions")) {
        } else if (!strcmp(cmd, "update") && !strcmp(x, "--extension")) {
            if (i + 1 >= n) {
                color(RED, stderr, "Missing value for --extension.");
                fprintf(stderr, "Usage: ");
                usage(cmd);
                return 1;
            }
            source = args[++i];
        } else if (!strcmp(cmd, "update") && (!strcmp(x, "--self") || !strcmp(x, "self") || !strcmp(x, "pi") || !strcmp(x, "--all") ||
                                              !strcmp(x, "--models"))) {
            color(RED, stderr, "saetta code update updates packages only; saetta updates with its installer (see `saetta help`).");
            return 1;
        } else if (x[0] == '-') {
            color(RED, stderr, "Unknown option %s for \"%s\".", x, cmd);
            color(DIM, stderr, "Use \"saetta code --help\" or \"%s\".", "saetta code <command> --help");
            return 1;
        } else if (!source && strcmp(cmd, "list")) source = x;
        else {
            color(RED, stderr, "Unexpected argument %s.", x);
            fprintf(stderr, "Usage: ");
            usage(cmd);
            return 1;
        }
    }
    if (!source && (!strcmp(cmd, "install") || !strcmp(cmd, "remove") || !strcmp(cmd, "uninstall"))) {
        color(RED, stderr, "Missing %s source.", cmd);
        fprintf(stderr, "Usage: ");
        usage(cmd);
        return 1;
    }
    char cwd[PATH_MAX];
    if (!getcwd(cwd, sizeof cwd)) return 1;
    CodeEnv env = {.cwd = arena_strdup(a, cwd), .home = getenv("HOME") ? getenv("HOME") : "/"};
    const char *ad = getenv("PI_CODING_AGENT_DIR");
    if (ad && ad[0] == '~') ad = arena_printf(a, "%s%s", env.home, ad + 1);
    env.agent_dir = ad && ad[0] ? ad : code_path_join(a, env.home, ".pi/agent");
    code_trust_override(approve);
    // createCommandSettingsManager: the trust question when both ends are a terminal (getCommandAppMode),
    // update with the saved decision only
    code_trust_resolve(&env, strcmp(cmd, "update") && isatty(0) && isatty(1));
    bool trusted = code_trust_trusted(&env);
    if (local && !trusted) {
        color(RED, stderr, "Project is not trusted. Use --approve to modify local package config.");
        return 1;
    }
    g_settings_global = read_settings(a, settings_path(a, &env, false));
    int rc = 0;
    const char *why = NULL;
    if (!strcmp(cmd, "install")) {
        PkgSource s = code_pkg_parse(a, source);
        color(DIM, stdout, "Installing %s...", source);
        if (!install_source(a, &env, &s, local, &why)) {
            color(RED, stderr, "Error: %s", why ? why : "install failed");
            rc = 1;
        } else {
            SettingsEdit e = {.env = &env, .a = a, .source = source, .project = local};
            Buf w = {0};
            if (local) mkdir_p(scope_base(a, &env, true));
            if (!cfg_json_update(settings_path(a, &env, local), edit_add, &e, &w) && w.len) {
                color(RED, stderr, "Error: %.*s", (int)w.len, w.ptr);
                rc = 1;
            } else color(GREEN, stdout, "Installed %s", source);
            buf_free(&w);
        }
    } else if (!strcmp(cmd, "remove") || !strcmp(cmd, "uninstall")) {
        PkgSource s = code_pkg_parse(a, source);
        color(DIM, stdout, "Removing %s...", source);
        bool ok = s.type == PKG_NPM ? uninstall_npm(a, &env, &s, local, &why) : s.type == PKG_GIT ? remove_git(a, &env, &s, local, &why) : true;
        if (!ok) {
            color(RED, stderr, "Error: %s", why ? why : "remove failed");
            rc = 1;
        } else {
            SettingsEdit e = {.env = &env, .a = a, .source = source, .project = local};
            Buf w = {0};
            cfg_json_update(settings_path(a, &env, local), edit_remove, &e, &w);
            if (w.len) {
                color(RED, stderr, "Error: %.*s", (int)w.len, w.ptr);
                rc = 1;
            } else if (!e.changed) {
                color(RED, stderr, "No matching package found for %s", source);
                rc = 1;
            } else color(GREEN, stdout, "Removed %s", source);
            buf_free(&w);
        }
    } else {
        VecConfigured all = {0};
        JValue *sets[2] = {g_settings_global, trusted ? code_read_json_object(a, settings_path(a, &env, true)) : NULL};
        for (int p = 0; p < 2; p++) {
            const JValue *pk = json_get(sets[p], "packages");
            for (size_t i = 0; json_is(pk, J_ARRAY) && i < pk->arr.len; i++) {
                const char *src = entry_source(pk->arr.items[i]);
                if (src) vec_push(&all, ((Configured){src, p == 1}));
            }
        }
        if (!strcmp(cmd, "list")) {
            if (!all.len) color(DIM, stdout, "No packages installed.");
            for (int p = 0; p < 2; p++) {
                bool any = false;
                for (size_t i = 0; i < all.len; i++) any |= all.ptr[i].project == (p == 1);
                if (!any) continue;
                if (p == 1 && all.len && !all.ptr[0].project) printf("\n");
                color(BOLD, stdout, p ? "Project packages:" : "User packages:");
                const JValue *pk = json_get(sets[p], "packages");
                for (size_t i = 0; json_is(pk, J_ARRAY) && i < pk->arr.len; i++) {
                    const char *src = entry_source(pk->arr.items[i]);
                    if (!src) continue;
                    bool filtered = json_is(pk->arr.items[i], J_OBJECT);
                    printf("  %s%s\n", src, filtered ? " (filtered)" : "");
                    PkgSource s = code_pkg_parse(a, src);
                    const char *path = code_pkg_install_path(a, &env, &s, p == 1);
                    if (path && code_path_exists(path)) color(DIM, stdout, "    %s", path);
                }
            }
        } else {
            VecStr updated = {0};
            int warnings = 0;
            if (!update_packages(a, &env, &all, source, &updated, &warnings)) {
                color(RED, stderr, "Error: No matching package found for %s", source);
                rc = 1;
            } else if (code_pkg_offline()) color(YELLOW, stdout, "Skipped package updates (offline mode)");
            else if (!updated.len && warnings)
                color(YELLOW, stdout, source ? "%s was not updated, see the warnings above" : "No packages were updated, see the warnings above",
                      source);
            else if (!updated.len) {
                if (source) color(GREEN, stdout, "%s is already up to date", source);
                else color(GREEN, stdout, "Packages are already up to date");
            } else {
                color(GREEN, stdout, "Updated %zu package%s:", updated.len, updated.len == 1 ? "" : "s");
                for (size_t i = 0; i < updated.len; i++) printf("  %.*s\n", (int)updated.ptr[i].len, updated.ptr[i].ptr);
            }
            vec_free(&updated);
        }
        vec_free(&all);
    }
    arena_reset(a);
    return rc;
}
