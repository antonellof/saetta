// Saetta Code's skills (see code_res.h): which skills load and from where, the /skill:name
// commands, the loaded-resources listing at startup, and /reload.
// Adapted from pi (MIT, Copyright (c) 2025 Mario Zechner; github.com/earendil-works/pi at v1.5.2,
// b4afddd): packages/coding-agent/src/core/package-manager.ts (resolve, resolveLocalEntries,
// addAutoDiscoveredResources, applyPatterns, isEnabledByOverrides, matchesAnyPattern,
// matchesAnyExactPattern, toResolvedPaths, resourcePrecedenceRank), core/resource-loader.ts
// (reload's skill part, mergePaths, mapSkillPath, updateSkillsFromPaths, findSourceInfoForPath,
// getDefaultSourceInfoForPath), core/skills.ts (loadSkills, loadSkillFromFile, validateName,
// validateDescription, createSkillSourceInfo), core/source-info.ts, core/settings-manager.ts
// (migrateSettings' skills part, getEnableSkillCommands), core/agent-session.ts
// (_expandSkillCommand, parseSkillBlock), modes/interactive/interactive-mode.ts
// (showLoadedResources, buildScopeGroups, formatScopeGroups, formatDiagnostics,
// formatPathWithSource, getDisplaySourceInfo, getScopeGroup, formatDisplayPath,
// formatContextPath, getAutocompleteSourceTag, prefixAutocompleteDescription, the skill
// commands of createBaseAutocompleteProvider, handleReloadCommand), components/
// skill-invocation-message.ts, utils/paths.ts (resolvePath, shortenHomePath).
//
// Not ported: settings "packages" entries (npm and git packages and their skills), extension
// skill paths, the [Prompts], [Extensions] and [Theme conflicts] sections (Saetta Code has no
// prompt templates, extensions or theme files), minimatch's full glob syntax (fnmatch, with "**"
// across folders, is used), a YAML parse error's own message (a generic one is shown), and the
// reload box pi draws for the moment a reload takes.
#include "code_res.h"
#include "code_pkg.h"
#include "code_res_ui.h"
#include "code_tui_theme.h"

#include <dirent.h>
#include <fnmatch.h>
#include <stdlib.h>
#include <sys/stat.h>

// ---- options and state ----------------------------------------------------------------------------

static bool g_no_skills;
static const char *const *g_skill_paths;
static size_t g_nskill_paths;
static CodeResources g_res;
static Arena *g_res_arena; // the current load's strings
static const CodeEnv *g_env;

void code_skills_options(bool no_skills, const char *const *paths, size_t n) {
    g_no_skills = no_skills;
    g_skill_paths = paths;
    g_nskill_paths = n;
}

// ---- paths (utils/paths.ts) -------------------------------------------------------------------------

// normalizePath(input, {trim, expandTilde}) then resolvePath against base.
static char *resolve_input(Arena *a, const char *input, const char *base, const char *home) {
    Str t = code_js_trim(str(input));
    char *p = arena_strndup(a, t.ptr, t.len);
    if (!strcmp(p, "~")) p = arena_strdup(a, home);
    else if (!strncmp(p, "~/", 2)) p = code_path_join(a, home, p + 2);
    else if (!strncmp(p, "file://", 7)) p = p + 7;
    return code_path_resolve(a, base, p);
}

// path.relative(from, to) for absolute, resolved paths.
static char *path_relative(Arena *a, const char *from, const char *to) {
    // the common leading folders, then ".." for each of from's other ones, then to's rest
    const char *f = from, *t = to;
    size_t fi = 0, ti = 0, fcommon = 0, tcommon = 0;
    for (;;) {
        while (f[fi] == '/') fi++;
        while (t[ti] == '/') ti++;
        size_t fe = fi, te = ti;
        while (f[fe] && f[fe] != '/') fe++;
        while (t[te] && t[te] != '/') te++;
        if (fe == fi || te == ti || fe - fi != te - ti || memcmp(f + fi, t + ti, fe - fi)) break;
        fi = fcommon = fe;
        ti = tcommon = te;
    }
    Buf b = {0};
    for (const char *p = f + fcommon; *p;) {
        while (*p == '/') p++;
        if (!*p) break;
        buf_adds(&b, b.len ? "/.." : "..");
        while (*p && *p != '/') p++;
    }
    const char *tail = t + tcommon;
    while (*tail == '/') tail++;
    if (*tail) {
        if (b.len) buf_addc(&b, '/');
        buf_adds(&b, tail);
    }
    char *out = arena_strndup(a, b.ptr ? b.ptr : "", b.len);
    buf_free(&b);
    return out;
}

// shortenHomePath: a leading home folder as "~".
static const char *display_path(Arena *a, const char *p, const char *home) {
    if (!home || !home[0] || p[0] != '/' || !code_path_within(home, p)) return p;
    const char *rel = path_relative(a, code_path_resolve(a, "/", home), p);
    return rel[0] ? arena_printf(a, "~/%s", rel) : "~";
}

// formatContextPath: relative to cwd inside it, else the display path.
static const char *context_path(Arena *a, const char *p, const char *cwd, const char *home) {
    const char *abs = code_path_resolve(a, cwd, p);
    const char *rel = path_relative(a, cwd, abs);
    bool inside = !rel[0] || (strcmp(rel, "..") && strncmp(rel, "../", 3) && rel[0] != '/');
    if (inside) return rel[0] ? rel : ".";
    return display_path(a, abs, home);
}

// getResourcePathKey: the real path.
static char *path_key(Arena *a, const char *p) { return code_path_real(a, code_path_resolve(a, "/", p)); }

// ---- settings (settings-manager.ts) ----------------------------------------------------------------

typedef struct {
    JValue *global, *project; // project only when trusted
} Settings;

// migrateSettings: the old {enableSkillCommands, customDirectories} skills object.
static void migrate_skills(Arena *a, JValue *s) {
    JValue *sk = (JValue *)json_get(s, "skills");
    if (!json_is(sk, J_OBJECT)) return;
    const JValue *esc = json_get(sk, "enableSkillCommands");
    if (esc && !json_get(s, "enableSkillCommands")) json_put(a, s, S("enableSkillCommands"), (JValue *)esc);
    const JValue *dirs = json_get(sk, "customDirectories");
    if (json_is(dirs, J_ARRAY) && dirs->arr.len) json_put(a, s, S("skills"), (JValue *)dirs);
    else json_put(a, s, S("skills"), NULL);
}

static Settings load_settings(Arena *a, const char *cwd, const char *agent_dir, bool trusted) {
    Settings st = {code_read_json_object(a, code_path_join(a, agent_dir, "settings.json")), NULL};
    if (trusted) st.project = code_read_json_object(a, code_path_join(a, cwd, ".pi/settings.json"));
    if (st.global) migrate_skills(a, st.global);
    if (st.project) migrate_skills(a, st.project);
    return st;
}

// isMergeableObject, deepMergeObjects (settings-manager.ts): base's keys, each override's value
// in place (both objects: merged), into a new object.
static JValue *deep_merge(Arena *a, const JValue *base, const JValue *over) {
    JValue *r = json_new(a, J_OBJECT);
    for (size_t i = 0; json_is(base, J_OBJECT) && i < base->obj.len; i++) json_put(a, r, base->obj.items[i].key, base->obj.items[i].val);
    for (size_t i = 0; json_is(over, J_OBJECT) && i < over->obj.len; i++) {
        JValue *ov = over->obj.items[i].val;
        const JValue *bv = json_get(base, over->obj.items[i].key.ptr);
        json_put(a, r, over->obj.items[i].key, json_is(bv, J_OBJECT) && json_is(ov, J_OBJECT) ? deep_merge(a, bv, ov) : ov);
    }
    return r;
}

// SettingsManager.create's settings: deepMergeSettings(global, project), the project's only when
// the folder is trusted.
JValue *code_settings_merged(Arena *a, const CodeEnv *env) {
    const char *cwd = code_path_resolve(a, "/", env->cwd);
    Settings st = load_settings(a, cwd, code_path_resolve(a, cwd, env->agent_dir), code_trust_trusted(env));
    return deep_merge(a, st.global, st.project);
}

// the string entries of a settings array ("skills")
static void string_entries(const JValue *arr, VecStr *out) {
    for (size_t i = 0; json_is(arr, J_ARRAY) && i < arr->arr.len; i++)
        if (json_is(arr->arr.items[i], J_STRING)) vec_push(out, arr->arr.items[i]->s);
}

// ---- patterns (package-manager.ts) -------------------------------------------------------------

// minimatch(path, pattern) with fnmatch: "*" stays in one folder, "**" crosses folders, a leading
// dot is matched only by a pattern that names it.
static bool mm(const char *path, Str pattern) {
    char pat[4096];
    if (pattern.len >= sizeof pat) return false;
    memcpy(pat, pattern.ptr, pattern.len);
    pat[pattern.len] = 0;
    // normalizePath, then "./" dropped
    const char *p = pat;
    if (!strncmp(p, "./", 2)) p += 2;
    int flags = strstr(p, "**") ? FNM_PERIOD : FNM_PATHNAME | FNM_PERIOD;
    return fnmatch(p, path, flags) == 0;
}

// matchesAnyPattern: the relative path, the name, the full path, and for a SKILL.md its folder's.
static bool matches_any(Arena *a, const char *file, const Str *pats, size_t n, const char *base) {
    const char *rel = path_relative(a, base, file), *name = code_path_basename(file);
    bool skill = !strcmp(name, "SKILL.md");
    const char *pdir = skill ? code_path_dirname(a, file) : NULL;
    const char *prel = skill ? path_relative(a, base, pdir) : NULL, *pname = skill ? code_path_basename(pdir) : NULL;
    for (size_t i = 0; i < n; i++) {
        if (mm(rel, pats[i]) || mm(name, pats[i]) || mm(file, pats[i])) return true;
        if (skill && (mm(prel, pats[i]) || mm(pname, pats[i]) || mm(pdir, pats[i]))) return true;
    }
    return false;
}

// matchesAnyExactPattern
static bool matches_exact(Arena *a, const char *file, const Str *pats, size_t n, const char *base) {
    if (!n) return false;
    const char *rel = path_relative(a, base, file), *name = code_path_basename(file);
    bool skill = !strcmp(name, "SKILL.md");
    const char *pdir = skill ? code_path_dirname(a, file) : NULL;
    const char *prel = skill ? path_relative(a, base, pdir) : NULL;
    for (size_t i = 0; i < n; i++) {
        Str p = pats[i];
        if (str_starts(p, S("./"))) p = str_sub(p, 2, p.len);
        if (str_eqz(p, rel) || str_eqz(p, file)) return true;
        if (skill && (str_eqz(p, prel) || str_eqz(p, pdir))) return true;
    }
    return false;
}

typedef struct {
    VecStr inc, exc, force_inc, force_exc;
} Patterns;

static void split_patterns(const VecStr *entries, Patterns *p, VecStr *plain) {
    for (size_t i = 0; i < entries->len; i++) {
        Str e = entries->ptr[i];
        bool pattern = str_starts(e, S("!")) || str_starts(e, S("+")) || str_starts(e, S("-")) || str_find_char(e, '*', 0) >= 0 ||
                       str_find_char(e, '?', 0) >= 0;
        if (!pattern) {
            if (plain) vec_push(plain, e);
            continue;
        }
        if (str_starts(e, S("+"))) vec_push(&p->force_inc, str_sub(e, 1, e.len));
        else if (str_starts(e, S("-"))) vec_push(&p->force_exc, str_sub(e, 1, e.len));
        else if (str_starts(e, S("!"))) vec_push(&p->exc, str_sub(e, 1, e.len));
        else vec_push(&p->inc, e);
    }
}

static void patterns_free(Patterns *p) {
    vec_free(&p->inc);
    vec_free(&p->exc);
    vec_free(&p->force_inc);
    vec_free(&p->force_exc);
}

// isEnabledByOverrides: only the "!", "+" and "-" entries count.
static bool enabled_by_overrides(Arena *a, const char *file, const VecStr *entries, const char *base) {
    Patterns p = {0};
    split_patterns(entries, &p, NULL);
    bool on = true;
    if (p.exc.len && matches_any(a, file, p.exc.ptr, p.exc.len, base)) on = false;
    if (p.force_inc.len && matches_exact(a, file, p.force_inc.ptr, p.force_inc.len, base)) on = true;
    if (p.force_exc.len && matches_exact(a, file, p.force_exc.ptr, p.force_exc.len, base)) on = false;
    patterns_free(&p);
    return on;
}

// ---- the package manager's resolution (resolve) -----------------------------------------------------

typedef VEC(CodeDiag) VecDiag;

typedef struct {
    const char *path;
    CodeSourceInfo meta; // PathMetadata: source, scope, origin, baseDir
    bool enabled;
} Res;
typedef VEC(Res) VecRes;

// RESOURCE_TYPES, in pi's order
enum { RT_EXT, RT_SKILLS, RT_PROMPTS, RT_THEMES, RT_N };
static const char *const RT_NAME[RT_N] = {"extensions", "skills", "prompts", "themes"};

// addResource: the first of a path wins.
static void add_resource(VecRes *acc, const char *path, CodeSourceInfo meta, bool enabled) {
    if (!path || !path[0]) return;
    for (size_t i = 0; i < acc->len; i++)
        if (!strcmp(acc->ptr[i].path, path)) return;
    vec_push(acc, ((Res){path, meta, enabled}));
}

static int cmp_cstr(const void *x, const void *y) { return strcmp(*(const char *const *)x, *(const char *const *)y); }

// readdirSync's entries of dir (name order), without "." and ".."; is_dir / is_file follow links.
typedef struct {
    const char *name, *path;
    bool is_dir, is_file;
} Dirent;
typedef VEC(Dirent) VecDirent;

static void read_dir(Arena *a, const char *dir, VecDirent *out) {
    DIR *d = opendir(dir);
    if (!d) return;
    CodePaths names = {0};
    for (struct dirent *e; (e = readdir(d));)
        if (strcmp(e->d_name, ".") && strcmp(e->d_name, "..")) vec_push(&names, arena_strdup(a, e->d_name));
    closedir(d);
    qsort(names.ptr, names.len, sizeof *names.ptr, cmp_cstr);
    for (size_t i = 0; i < names.len; i++) {
        const char *p = code_path_join(a, dir, names.ptr[i]);
        struct stat st;
        if (stat(p, &st)) continue;
        vec_push(out, ((Dirent){names.ptr[i], p, S_ISDIR(st.st_mode), S_ISREG(st.st_mode)}));
    }
    vec_free(&names);
}

static bool ends_with(const char *s, const char *suffix) {
    size_t n = strlen(s), k = strlen(suffix);
    return n >= k && !strcmp(s + n - k, suffix);
}

// collectFiles(dir, /\.md$/ or /\.json$/): every matching file below dir, hidden entries and
// node_modules skipped (.gitignore / .ignore / .fdignore rules are not applied).
static void collect_ext_files(Arena *a, const char *dir, const char *ext, bool recursive, CodePaths *out) {
    VecDirent es = {0};
    read_dir(a, dir, &es);
    for (size_t i = 0; i < es.len; i++) {
        const Dirent *e = &es.ptr[i];
        if (e->name[0] == '.' || !strcmp(e->name, "node_modules")) continue;
        if (e->is_dir && recursive) collect_ext_files(a, e->path, ext, true, out);
        else if (e->is_file && ends_with(e->name, ext)) vec_push(out, (char *)e->path);
    }
    vec_free(&es);
}

// readPiManifest's extensions (package.json "pi"), or NULL
static const JValue *pi_manifest(Arena *a, const char *dir) {
    const JValue *pkg = code_read_json_object(a, code_path_join(a, dir, "package.json"));
    const JValue *pi = json_get(pkg, "pi");
    return json_is(pi, J_OBJECT) ? pi : NULL;
}

// resolveExtensionEntries: package.json pi.extensions that exist, else index.ts, else index.js
static bool extension_entries(Arena *a, const char *dir, CodePaths *out) {
    const JValue *ex = json_get(pi_manifest(a, dir), "extensions");
    size_t before = out->len;
    for (size_t i = 0; json_is(ex, J_ARRAY) && i < ex->arr.len; i++) {
        const char *p = json_str(ex->arr.items[i]);
        if (p && code_path_exists(code_path_resolve(a, dir, p))) vec_push(out, code_path_resolve(a, dir, p));
    }
    if (out->len > before) return true;
    const char *ts = code_path_join(a, dir, "index.ts"), *js = code_path_join(a, dir, "index.js");
    if (code_path_exists(ts)) vec_push(out, (char *)ts);
    else if (code_path_exists(js)) vec_push(out, (char *)js);
    else return false;
    return true;
}

// collectAutoExtensionEntries
static void collect_extensions(Arena *a, const char *dir, CodePaths *out) {
    if (!code_path_exists(dir) || extension_entries(a, dir, out)) return;
    VecDirent es = {0};
    read_dir(a, dir, &es);
    for (size_t i = 0; i < es.len; i++) {
        const Dirent *e = &es.ptr[i];
        if (e->name[0] == '.' || !strcmp(e->name, "node_modules")) continue;
        if (e->is_file && (ends_with(e->name, ".ts") || ends_with(e->name, ".js"))) vec_push(out, (char *)e->path);
        else if (e->is_dir) extension_entries(a, e->path, out);
    }
    vec_free(&es);
}

// collectResourceFiles(dir, type)
static void resource_files(Arena *a, const char *dir, int type, CodePaths *out) {
    if (type == RT_SKILLS) code_collect_skill_entries(a, dir, false, out);
    else if (type == RT_EXT) collect_extensions(a, dir, out);
    else collect_ext_files(a, dir, type == RT_PROMPTS ? ".md" : ".json", true, out);
}

// collectFilesFromPaths(paths, type)
static void collect_files(Arena *a, const char *const *paths, size_t n, int type, CodePaths *out) {
    for (size_t i = 0; i < n; i++) {
        if (!code_path_exists(paths[i])) continue;
        if (code_path_isfile(paths[i])) vec_push(out, (char *)paths[i]);
        else if (code_path_isdir(paths[i])) resource_files(a, paths[i], type, out);
    }
}

// applyPatterns for one of the files: includes (all without any), excludes, force-includes,
// force-excludes.
static bool patterns_on(Arena *a, const char *f, const Patterns *p, const char *base) {
    bool on = !p->inc.len || matches_any(a, f, p->inc.ptr, p->inc.len, base);
    if (on && p->exc.len && matches_any(a, f, p->exc.ptr, p->exc.len, base)) on = false;
    if (!on && p->force_inc.len && matches_exact(a, f, p->force_inc.ptr, p->force_inc.len, base)) on = true;
    if (on && p->force_exc.len && matches_exact(a, f, p->force_exc.ptr, p->force_exc.len, base)) on = false;
    return on;
}

// applyPatterns' split of a pattern list: every entry is a pattern ("+", "-", "!" or an include)
static void all_patterns(const VecStr *entries, Patterns *p) {
    for (size_t i = 0; i < entries->len; i++) {
        Str e = entries->ptr[i];
        if (str_starts(e, S("+"))) vec_push(&p->force_inc, str_sub(e, 1, e.len));
        else if (str_starts(e, S("-"))) vec_push(&p->force_exc, str_sub(e, 1, e.len));
        else if (str_starts(e, S("!"))) vec_push(&p->exc, str_sub(e, 1, e.len));
        else vec_push(&p->inc, e);
    }
}

// resolveLocalEntries: the settings entries of one scope, relative to its folder.
static void resolve_local(Arena *a, const VecStr *entries, int type, CodeSourceInfo meta, const char *base, const char *home, VecRes *acc) {
    if (!entries->len) return;
    VecStr plain = {0};
    Patterns p = {0};
    split_patterns(entries, &p, &plain);
    CodePaths resolved = {0}, files = {0};
    for (size_t i = 0; i < plain.len; i++) vec_push(&resolved, resolve_input(a, arena_strndup(a, plain.ptr[i].ptr, plain.ptr[i].len), base, home));
    collect_files(a, (const char *const *)resolved.ptr, resolved.len, type, &files);
    for (size_t i = 0; i < files.len; i++) add_resource(acc, files.ptr[i], meta, patterns_on(a, files.ptr[i], &p, base));
    vec_free(&plain);
    patterns_free(&p);
    vec_free(&resolved);
    vec_free(&files);
}

static void add_files(Arena *a, const CodePaths *files, CodeSourceInfo meta, const VecStr *overrides, VecRes *acc) {
    for (size_t i = 0; i < files->len; i++) add_resource(acc, files->ptr[i], meta, enabled_by_overrides(a, files->ptr[i], overrides, meta.base_dir));
}

static void add_auto(Arena *a, const char *dir, bool mode_agents, CodeSourceInfo meta, const VecStr *overrides, VecRes *acc) {
    CodePaths files = {0};
    code_collect_skill_entries(a, dir, mode_agents, &files);
    add_files(a, &files, meta, overrides, acc);
    vec_free(&files);
}

// resourcePrecedenceRank: project settings, project auto, user settings, user auto, packages.
static int rank(const CodeSourceInfo *m) {
    if (m->origin && !strcmp(m->origin, "package")) return 4;
    return (!strcmp(m->scope, "project") ? 0 : 2) + (!strcmp(m->source, "local") ? 0 : 1);
}

// ---- packages (resolvePackageSources, collectPackageResources) -------------------------------------

// The package's resource lists: saetta-plugin.json (Saetta Code's own manifest: "skills",
// "prompts", "themes", "extensions"), else package.json's "pi" (readPiManifest). has[type]: the
// field is an array of strings.
typedef struct {
    VecStr list[RT_N];
    bool has[RT_N], any;
} Manifest;

static void read_manifest(Arena *a, const char *root, Manifest *m) {
    *m = (Manifest){0};
    const JValue *obj = code_read_json_object(a, code_path_join(a, root, "saetta-plugin.json"));
    if (!obj) obj = pi_manifest(a, root);
    for (int t = 0; obj && t < RT_N; t++) {
        const JValue *v = json_get(obj, RT_NAME[t]);
        if (!json_is(v, J_ARRAY)) continue;
        bool strings = true;
        for (size_t i = 0; i < v->arr.len; i++) strings &= json_is(v->arr.items[i], J_STRING);
        if (!strings) continue;
        m->has[t] = m->any = true;
        string_entries(v, &m->list[t]);
    }
}

static void manifest_free(Manifest *m) {
    for (int t = 0; t < RT_N; t++) vec_free(&m->list[t]);
}

static bool is_override(Str e) { return str_starts(e, S("!")) || str_starts(e, S("+")) || str_starts(e, S("-")); }

// collectFilesFromManifestEntries: the entries that are not overrides, resolved from root, a glob
// expanded over the package's files.
static void manifest_files(Arena *a, const VecStr *entries, const char *root, int type, CodePaths *out) {
    CodePaths paths = {0};
    for (size_t i = 0; i < entries->len; i++) {
        Str e = entries->ptr[i];
        if (is_override(e)) continue;
        const char *ez = arena_strndup(a, e.ptr, e.len);
        if (!strpbrk(ez, "*?[{")) {
            vec_push(&paths, code_path_resolve(a, root, ez));
            continue;
        }
        // expandPackageGlob: the package's files (and folders) matching the pattern
        CodePaths all = {0};
        collect_ext_files(a, root, "", true, &all);
        for (size_t k = 0; k < all.len; k++) {
            const char *rel = all.ptr[k] + strlen(root) + 1;
            if (mm(rel, str(ez))) vec_push(&paths, all.ptr[k]);
            // a folder that matches (skills/*)
            for (const char *d = code_path_dirname(a, all.ptr[k]); strlen(d) > strlen(root); d = code_path_dirname(a, d))
                if (mm(d + strlen(root) + 1, str(ez))) {
                    bool dup = false;
                    for (size_t j = 0; j < paths.len && !dup; j++) dup = !strcmp(paths.ptr[j], d);
                    if (!dup) vec_push(&paths, (char *)d);
                }
        }
        vec_free(&all);
    }
    collect_files(a, (const char *const *)paths.ptr, paths.len, type, out);
    vec_free(&paths);
}

// collectManifestFiles: the files the manifest enables (its overrides applied), else the
// conventional folder's.
static void package_all_files(Arena *a, const char *root, const Manifest *m, int type, CodePaths *out) {
    if (m->has[type] && m->list[type].len) {
        CodePaths all = {0};
        manifest_files(a, &m->list[type], root, type, &all);
        VecStr ov = {0};
        for (size_t i = 0; i < m->list[type].len; i++)
            if (is_override(m->list[type].ptr[i])) vec_push(&ov, m->list[type].ptr[i]);
        Patterns p = {0};
        all_patterns(&ov, &p);
        for (size_t i = 0; i < all.len; i++)
            if (!ov.len || patterns_on(a, all.ptr[i], &p, root)) vec_push(out, all.ptr[i]);
        patterns_free(&p);
        vec_free(&ov);
        vec_free(&all);
        return;
    }
    const char *conv = code_path_join(a, root, RT_NAME[type]);
    if (code_path_exists(conv)) resource_files(a, conv, type, out);
}

// collectPackageResources: true when the package has any resource. filter: the settings entry's
// object form ({source, skills: [...], ..., autoload}), or NULL.
static bool collect_package(Arena *a, const char *root, const JValue *filter, CodeSourceInfo meta, VecRes acc[RT_N]) {
    Manifest m;
    read_manifest(a, root, &m);
    bool any = false;
    if (filter) {
        bool delta = json_is(json_get(filter, "autoload"), J_BOOL) && !json_get(filter, "autoload")->b;
        for (int t = 0; t < RT_N; t++) {
            const JValue *pats = json_get(filter, RT_NAME[t]);
            VecStr user = {0};
            string_entries(pats, &user);
            if (delta) {
                // applyPackageDeltaFilter / applyAutoloadDisabledPatterns: each pattern sets the files it names
                if (user.len) {
                    CodePaths all = {0};
                    package_all_files(a, root, &m, t, &all);
                    for (size_t i = 0; i < all.len; i++) {
                        int state = -1;
                        for (size_t k = 0; k < user.len; k++) {
                            Str u = user.ptr[k];
                            bool pre = is_override(u), on = !str_starts(u, S("-")) && !str_starts(u, S("!"));
                            bool exact = str_starts(u, S("+")) || str_starts(u, S("-"));
                            Str target = pre ? str_sub(u, 1, u.len) : u;
                            if (exact ? matches_exact(a, all.ptr[i], &target, 1, root) : matches_any(a, all.ptr[i], &target, 1, root)) state = on;
                        }
                        if (state >= 0) add_resource(&acc[t], all.ptr[i], meta, state);
                    }
                    vec_free(&all);
                }
            } else if (json_is(pats, J_ARRAY)) {
                // applyPackageFilter: [] disables every file of the type
                CodePaths all = {0};
                package_all_files(a, root, &m, t, &all);
                Patterns p = {0};
                all_patterns(&user, &p);
                for (size_t i = 0; i < all.len; i++) add_resource(&acc[t], all.ptr[i], meta, user.len && patterns_on(a, all.ptr[i], &p, root));
                patterns_free(&p);
                vec_free(&all);
            } else {
                CodePaths all = {0};
                package_all_files(a, root, &m, t, &all);
                for (size_t i = 0; i < all.len; i++) add_resource(&acc[t], all.ptr[i], meta, true);
                vec_free(&all);
            }
            vec_free(&user);
        }
        manifest_free(&m);
        return true;
    }
    for (int t = 0; t < RT_N; t++) {
        if (m.any && !m.has[t]) continue;
        CodePaths all = {0};
        if (m.any) {
            // addManifestEntries: the listed files the manifest's overrides keep
            package_all_files(a, root, &m, t, &all);
            any = true;
        } else {
            const char *conv = code_path_join(a, root, RT_NAME[t]);
            if (code_path_exists(conv)) {
                resource_files(a, conv, t, &all);
                any = true;
            }
        }
        for (size_t i = 0; i < all.len; i++) add_resource(&acc[t], all.ptr[i], meta, true);
        vec_free(&all);
    }
    manifest_free(&m);
    return any || m.any;
}

typedef VEC(CodePkgMcp) VecPkgMcp;

// a package's MCP servers (saetta-plugin.json "mcpServers"), once per manifest
static void add_pkg_mcp(Arena *a, const char *root, const char *source, bool project, const JValue *filter, VecPkgMcp *out) {
    const char *manifest = code_path_join(a, root, "saetta-plugin.json");
    const JValue *obj = code_read_json_object(a, manifest);
    if (!json_is(json_get(obj, "mcpServers"), J_OBJECT)) return;
    for (size_t i = 0; i < out->len; i++)
        if (!strcmp(out->ptr[i].manifest, manifest)) return;
    CodePkgMcp m = {.manifest = manifest, .root = root, .source = source, .project = project};
    const JValue *f = json_get(filter, "mcpServers");
    if (json_is(f, J_ARRAY)) {
        const char **names = ARENA_ARRAY(a, const char *, f->arr.len + 1);
        for (size_t i = 0; i < f->arr.len; i++)
            if (json_str(f->arr.items[i])) names[m.nfilter++] = json_str(f->arr.items[i]);
        m.filter = names;
        m.filtered = true;
    }
    vec_push(out, m);
}

typedef struct {
    const JValue *pkg;
    bool project;
} PkgEntry;
typedef VEC(PkgEntry) VecPkgEntry;

static const char *pkg_source(const JValue *pkg) {
    return json_is(pkg, J_STRING) ? json_str(pkg) : json_str(json_get(pkg, "source"));
}

static bool autoload_off(const JValue *pkg) {
    const JValue *v = json_get(pkg, "autoload");
    return json_is(pkg, J_OBJECT) && json_is(v, J_BOOL) && !v->b;
}

// resolve's packages: project entries first, deduplicated by identity (the project's wins, an
// autoload:false project entry is a delta over the user's), each installed when missing, then
// its resources collected.
static void resolve_packages(Arena *a, const CodeEnv *env, const char *cwd, const char *agent_dir, const char *home, const Settings *st,
                             VecRes acc[RT_N], VecDiag *diags, VecPkgMcp *mcp) {
    VecPkgEntry all = {0}, list = {0};
    CodePaths ids = {0}, list_ids = {0};
    for (int p = 1; p >= 0; p--) {
        const JValue *arr = json_get(p ? st->project : st->global, "packages");
        for (size_t i = 0; json_is(arr, J_ARRAY) && i < arr->arr.len; i++)
            if (pkg_source(arr->arr.items[i])) vec_push(&all, ((PkgEntry){arr->arr.items[i], p == 1}));
    }
    const char *project_base = code_path_join(a, cwd, ".pi");
    for (size_t i = 0; i < all.len; i++) {
        PkgSource s = code_pkg_parse(a, pkg_source(all.ptr[i].pkg));
        char *id = (char *)code_pkg_identity(a, &s, all.ptr[i].project ? project_base : agent_dir, home);
        vec_push(&ids, id);
        ptrdiff_t seen = -1;
        for (size_t k = 0; k < list.len && seen < 0; k++)
            if (!strcmp(list_ids.ptr[k], id)) seen = (ptrdiff_t)k;
        if (seen < 0) {
            vec_push(&list, all.ptr[i]);
            vec_push(&list_ids, id);
        } else if (list.ptr[seen].project && !all.ptr[i].project) {
            if (autoload_off(list.ptr[seen].pkg)) {
                vec_push(&list, all.ptr[i]);
                vec_push(&list_ids, id);
            }
        } else if (all.ptr[i].project) list.ptr[seen] = all.ptr[i];
    }
    for (size_t i = 0; i < list.len; i++) {
        const PkgEntry *e = &list.ptr[i];
        const char *src = pkg_source(e->pkg);
        const JValue *filter = json_is(e->pkg, J_OBJECT) ? e->pkg : NULL;
        // findAutoloadDeltaBase: an autoload:false project entry resolves to the user's package
        const char *rsrc = src;
        bool rproject = e->project;
        if (e->project && autoload_off(e->pkg))
            for (size_t k = 0; k < list.len; k++)
                if (!list.ptr[k].project && !strcmp(list_ids.ptr[k], list_ids.ptr[i])) {
                    rsrc = pkg_source(list.ptr[k].pkg);
                    rproject = false;
                    break;
                }
        PkgSource s = code_pkg_parse(a, rsrc);
        CodeSourceInfo meta = {src, e->project ? "project" : "user", "package", NULL};
        if (s.type == PKG_LOCAL) {
            const char *p = code_pkg_install_path(a, env, &s, rproject);
            if (!code_path_exists(p)) continue;
            if (code_path_isfile(p)) {
                meta.base_dir = code_path_dirname(a, p);
                add_resource(&acc[RT_EXT], p, meta, true);
            } else if (code_path_isdir(p)) {
                meta.base_dir = p;
                add_pkg_mcp(a, p, src, e->project, filter, mcp);
                if (!collect_package(a, p, filter, meta, acc) && !code_path_isfile(code_path_join(a, p, "saetta-plugin.json")))
                    add_resource(&acc[RT_EXT], p, meta, true);
            }
            continue;
        }
        const char *dir = code_pkg_install_path(a, env, &s, rproject);
        if (!dir) continue;
        bool need = !code_path_exists(dir);
        if (!need && s.type == PKG_NPM && s.pinned) {
            // installedNpmMatchesConfiguredVersion, for an exact version
            const JValue *pj = code_read_json_object(a, code_path_join(a, dir, "package.json"));
            const char *v = json_str(json_get(pj, "version")), *want = s.version + (s.version[0] == 'v' || s.version[0] == '=');
            need = !v || strcmp(v, want);
        }
        if (need) {
            const char *why = NULL;
            if (code_pkg_offline()) continue;
            if (!code_pkg_install_missing(a, env, &s, rproject, &why)) {
                vec_push(diags, ((CodeDiag){.type = "warning", .message = why ? why : "install failed", .path = rsrc}));
                continue;
            }
            dir = code_pkg_install_path(a, env, &s, rproject);
        }
        meta.base_dir = dir;
        add_pkg_mcp(a, dir, src, e->project, filter, mcp);
        collect_package(a, dir, filter, meta, acc);
    }
    vec_free(&all);
    vec_free(&list);
    vec_free(&ids);
    vec_free(&list_ids);
}

// DefaultPackageManager.resolve: every type's resources in precedence order, the first of a real
// path kept. Packages first (installed when missing), then each scope's settings entries, then
// the folders found by convention.
static void resolve_all(Arena *a, const CodeEnv *env, const char *cwd, const char *agent_dir, const char *home, bool trusted,
                        const Settings *st, VecRes out[RT_N], VecDiag *pkg_diags, VecPkgMcp *mcp) {
    VecRes acc[RT_N] = {0};
    resolve_packages(a, env, cwd, agent_dir, home, st, acc, pkg_diags, mcp);
    const char *project_base = code_path_join(a, cwd, ".pi");
    VecStr g[RT_N] = {0}, p[RT_N] = {0};
    for (int t = 0; t < RT_N; t++) {
        string_entries(json_get(st->global, RT_NAME[t]), &g[t]);
        string_entries(json_get(st->project, RT_NAME[t]), &p[t]);
        resolve_local(a, &p[t], t, (CodeSourceInfo){"local", "project", "top-level", NULL}, project_base, home, &acc[t]);
        resolve_local(a, &g[t], t, (CodeSourceInfo){"local", "user", "top-level", NULL}, agent_dir, home, &acc[t]);
    }
    // addAutoDiscoveredResources
    CodeSourceInfo pmeta = {"auto", "project", "top-level", project_base}, umeta = {"auto", "user", "top-level", agent_dir};
    const char *user_agents = code_path_join(a, home, ".agents/skills");
    if (trusted) {
        CodePaths ex = {0};
        collect_extensions(a, code_path_join(a, project_base, "extensions"), &ex);
        add_files(a, &ex, pmeta, &p[RT_EXT], &acc[RT_EXT]);
        vec_free(&ex);
        add_auto(a, code_path_join(a, project_base, "skills"), false, pmeta, &p[RT_SKILLS], &acc[RT_SKILLS]);
        // collectAncestorAgentsSkillDirs: cwd up to the git repository's root (or /)
        const char *git_root = NULL;
        for (const char *d = cwd;;) {
            if (code_path_exists(code_path_join(a, d, ".git"))) {
                git_root = d;
                break;
            }
            const char *up = code_path_dirname(a, d);
            if (!strcmp(up, d)) break;
            d = up;
        }
        for (const char *d = cwd;;) {
            const char *sd = code_path_join(a, d, ".agents/skills");
            if (strcmp(sd, user_agents)) {
                const char *base = code_path_dirname(a, sd);
                add_auto(a, sd, true, (CodeSourceInfo){"auto", "project", "top-level", base}, &p[RT_SKILLS], &acc[RT_SKILLS]);
            }
            if (git_root && !strcmp(d, git_root)) break;
            const char *up = code_path_dirname(a, d);
            if (!strcmp(up, d)) break;
            d = up;
        }
        CodePaths pr = {0}, th = {0};
        collect_ext_files(a, code_path_join(a, project_base, "prompts"), ".md", false, &pr);
        add_files(a, &pr, pmeta, &p[RT_PROMPTS], &acc[RT_PROMPTS]);
        collect_ext_files(a, code_path_join(a, project_base, "themes"), ".json", false, &th);
        add_files(a, &th, pmeta, &p[RT_THEMES], &acc[RT_THEMES]);
        vec_free(&pr);
        vec_free(&th);
    }
    {
        CodePaths ex = {0}, pr = {0}, th = {0};
        collect_extensions(a, code_path_join(a, agent_dir, "extensions"), &ex);
        add_files(a, &ex, umeta, &g[RT_EXT], &acc[RT_EXT]);
        add_auto(a, code_path_join(a, agent_dir, "skills"), false, umeta, &g[RT_SKILLS], &acc[RT_SKILLS]);
        add_auto(a, user_agents, true, (CodeSourceInfo){"auto", "user", "top-level", code_path_dirname(a, user_agents)}, &g[RT_SKILLS],
                 &acc[RT_SKILLS]);
        collect_ext_files(a, code_path_join(a, agent_dir, "prompts"), ".md", false, &pr);
        add_files(a, &pr, umeta, &g[RT_PROMPTS], &acc[RT_PROMPTS]);
        collect_ext_files(a, code_path_join(a, agent_dir, "themes"), ".json", false, &th);
        add_files(a, &th, umeta, &g[RT_THEMES], &acc[RT_THEMES]);
        vec_free(&ex);
        vec_free(&pr);
        vec_free(&th);
    }
    // toResolvedPaths: a stable sort by rank, then the first of each real path
    for (int t = 0; t < RT_N; t++) {
        Res *v = acc[t].ptr;
        for (size_t i = 1; i < acc[t].len; i++) // insertion sort keeps the order of equal ranks
            for (size_t k = i; k > 0 && rank(&v[k - 1].meta) > rank(&v[k].meta); k--) {
                Res tmp = v[k];
                v[k] = v[k - 1];
                v[k - 1] = tmp;
            }
        CodePaths seen = {0};
        for (size_t i = 0; i < acc[t].len; i++) {
            char *key = path_key(a, v[i].path);
            bool dup = false;
            for (size_t k = 0; k < seen.len && !dup; k++) dup = !strcmp(seen.ptr[k], key);
            if (dup) continue;
            vec_push(&seen, key);
            vec_push(&out[t], v[i]);
        }
        vec_free(&seen);
        vec_free(&acc[t]);
        vec_free(&g[t]);
        vec_free(&p[t]);
    }
}

// ---- loading the skills (skills.ts loadSkills, includeDefaults false) -----------------------------

typedef VEC(CodeSkill) VecSkill;

static void diag(Arena *a, VecDiag *d, const char *type, const char *message, const char *path) {
    vec_push(d, ((CodeDiag){.type = type, .message = arena_strdup(a, message), .path = path}));
}

// validateName
static void validate_name(Arena *a, Str name, const char *path, VecDiag *d) {
    if (name.len > 64) diag(a, d, "warning", arena_printf(a, "name exceeds 64 characters (%zu)", tui_js_len(name)), path);
    bool ok = name.len > 0;
    for (size_t i = 0; i < name.len; i++) {
        char c = name.ptr[i];
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-')) ok = false;
    }
    if (!ok) diag(a, d, "warning", "name contains invalid characters (must be lowercase a-z, 0-9, hyphens only)", path);
    if (str_starts(name, S("-")) || str_ends(name, S("-"))) diag(a, d, "warning", "name must not start or end with a hyphen", path);
    if (str_find(name, S("--"), 0) >= 0) diag(a, d, "warning", "name must not contain consecutive hyphens", path);
}

// createSkillSourceInfo
static CodeSourceInfo skill_source(const char *source, const char *base_dir) {
    if (!strcmp(source, "user")) return (CodeSourceInfo){"local", "user", "top-level", base_dir};
    if (!strcmp(source, "project")) return (CodeSourceInfo){"local", "project", "top-level", base_dir};
    return (CodeSourceInfo){"local", "temporary", "top-level", base_dir};
}

// loadSkillFromFile: a skill, or false (with its diagnostics).
static bool load_skill_file(Arena *a, const char *path, const char *source, CodeSkill *out, VecDiag *d) {
    bool declared = !strcmp(code_path_basename(path), "SKILL.md");
    Str raw;
    if (!code_read_text(a, path, &raw)) {
        diag(a, d, "warning", "failed to read skill file", path);
        return false;
    }
    CodeFrontmatter fm;
    if (!code_frontmatter(a, raw, &fm)) {
        if (declared) diag(a, d, "warning", "failed to parse skill file", path);
        return false;
    }
    bool has_desc = fm.has_description && !code_js_blank(fm.description);
    if (!declared && !has_desc) return false;
    char *dir = code_path_dirname(a, path);
    // validateDescription
    if (!has_desc) diag(a, d, "warning", "description is required", path);
    else if (tui_js_len(fm.description) > 1024)
        diag(a, d, "warning", arena_printf(a, "description exceeds 1024 characters (%zu)", tui_js_len(fm.description)), path);
    Str name = fm.has_name && fm.name.len ? fm.name : str(code_path_basename(dir));
    validate_name(a, name, path, d);
    if (!has_desc) return false;
    *out = (CodeSkill){name, fm.description, path, dir, fm.disable, skill_source(source, dir)};
    return true;
}

typedef struct {
    VecSkill skills;
    VecDiag diags, collisions;
    CodePaths reals;
} Loaded;

// loadSkills' addSkills: the first of a real path, the first of a name (later ones collide).
static void add_skill(Arena *a, Loaded *l, CodeSkill s) {
    char *real = path_key(a, s.file);
    for (size_t i = 0; i < l->reals.len; i++)
        if (!strcmp(l->reals.ptr[i], real)) return;
    for (size_t i = 0; i < l->skills.len; i++)
        if (str_eq(l->skills.ptr[i].name, s.name)) {
            vec_push(&l->collisions, ((CodeDiag){"collision", arena_printf(a, "name \"%.*s\" collision", (int)s.name.len, s.name.ptr),
                                                 s.file, s.name, l->skills.ptr[i].file, s.file}));
            return;
        }
    vec_push(&l->skills, s);
    vec_push(&l->reals, real);
}

static void load_skills(Arena *a, const char *cwd, const char *agent_dir, const char *home, const CodePaths *paths, Loaded *l) {
    const char *user_dir = code_path_join(a, agent_dir, "skills"), *project_dir = code_path_join(a, cwd, ".pi/skills");
    for (size_t i = 0; i < paths->len; i++) {
        const char *p = resolve_input(a, paths->ptr[i], cwd, home);
        if (!code_path_exists(p)) {
            diag(a, &l->diags, "warning", "skill path does not exist", p);
            continue;
        }
        // getSource (includeDefaults false)
        const char *source = code_path_within(user_dir, p) ? "user" : code_path_within(project_dir, p) ? "project" : "path";
        if (code_path_isdir(p)) {
            CodePaths files = {0};
            code_collect_skill_entries(a, p, false, &files);
            for (size_t k = 0; k < files.len; k++) {
                CodeSkill s;
                if (load_skill_file(a, files.ptr[k], source, &s, &l->diags)) add_skill(a, l, s);
            }
            vec_free(&files);
        } else if (code_path_isfile(p) && str_ends(str(p), S(".md"))) {
            CodeSkill s;
            if (load_skill_file(a, p, source, &s, &l->diags)) add_skill(a, l, s);
        } else
            diag(a, &l->diags, "warning", "skill path is not a markdown file", p);
    }
}

// resource-loader.ts findSourceInfoForPath over the resolved resources' metadata, then the
// skill's own, then getDefaultSourceInfoForPath.
static CodeSourceInfo source_for(Arena *a, const CodeSkill *s, const VecRes *meta) {
    const char *norm = code_path_resolve(a, "/", s->file);
    for (size_t i = 0; i < meta->len; i++)
        if (!strcmp(meta->ptr[i].path, norm) || !strcmp(meta->ptr[i].path, s->file)) return meta->ptr[i].meta;
    for (size_t i = 0; i < meta->len; i++)
        if (code_path_within(meta->ptr[i].path, norm)) return meta->ptr[i].meta;
    return s->si;
}

// ---- prompt templates (prompt-templates.ts) ----------------------------------------------------------

static bool g_no_prompts;
static const char *const *g_prompt_paths;
static size_t g_nprompt_paths;

void code_prompts_options(bool no_prompts, const char *const *paths, size_t n) {
    g_no_prompts = no_prompts;
    g_prompt_paths = paths;
    g_nprompt_paths = n;
}

typedef VEC(CodePrompt) VecPrompt;

// The first n code points of s (String.prototype.slice on text that is mostly BMP).
static Str first_chars(Str s, size_t n, bool *cut) {
    size_t i = 0, k = 0;
    while (i < s.len && k < n) {
        unsigned char c = (unsigned char)s.ptr[i];
        i += c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
        k++;
    }
    if (i > s.len) i = s.len;
    *cut = i < s.len;
    return str_sub(s, 0, i);
}

// loadTemplateFromFile
static void load_prompt_file(Arena *a, const char *path, CodeSourceInfo si, VecPrompt *out, VecDiag *d) {
    Str content, body;
    CodeFrontmatter fm;
    if (!code_read_text(a, path, &content)) {
        vec_push(d, ((CodeDiag){.type = "warning", .message = "failed to read prompt template file", .path = path}));
        return;
    }
    if (!code_frontmatter(a, content, &fm) || !code_frontmatter_body(a, content, &body)) {
        vec_push(d, ((CodeDiag){.type = "warning", .message = "failed to parse prompt template file", .path = path}));
        return;
    }
    const char *base = code_path_basename(path);
    size_t bl = strlen(base);
    Str name = str_n(base, bl >= 3 && !strcmp(base + bl - 3, ".md") ? bl - 3 : bl);
    Str description = fm.has_description ? fm.description : S("");
    if (!description.len) {
        // the first line that is not blank, its first 60 characters
        for (size_t i = 0; i <= body.len;) {
            size_t e = i;
            while (e < body.len && body.ptr[e] != '\n') e++;
            Str line = str_sub(body, i, e);
            if (!code_js_blank(line)) {
                bool cut;
                Str head = first_chars(line, 60, &cut);
                description = cut ? str(arena_printf(a, "%.*s...", (int)head.len, head.ptr)) : head;
                break;
            }
            i = e + 1;
        }
    }
    vec_push(out, ((CodePrompt){.name = str(arena_strndup(a, name.ptr, name.len)), .description = description,
                                .argument_hint = fm.has_argument_hint ? fm.argument_hint : S(""), .content = body, .file = path, .si = si}));
}

// loadPromptTemplates({includeDefaults: false, promptPaths}): a folder's top-level .md files, or
// a .md file; each with the resolved resource's source, else a local one.
static void load_prompts(Arena *a, const CodePaths *paths, const VecRes *meta, VecPrompt *out, VecDiag *d) {
    for (size_t i = 0; i < paths->len; i++) {
        const char *p = paths->ptr[i];
        if (!code_path_exists(p)) continue;
        CodePaths files = {0};
        if (code_path_isdir(p)) collect_ext_files(a, p, ".md", false, &files);
        else if (code_path_isfile(p) && ends_with(p, ".md")) vec_push(&files, (char *)p);
        for (size_t k = 0; k < files.len; k++) {
            CodeSourceInfo si = {"local", NULL, "top-level", code_path_dirname(a, files.ptr[k])};
            for (size_t m = 0; m < meta->len; m++)
                if (!strcmp(meta->ptr[m].path, files.ptr[k]) || code_path_within(meta->ptr[m].path, files.ptr[k])) {
                    si = meta->ptr[m].meta;
                    break;
                }
            load_prompt_file(a, files.ptr[k], si, out, d);
        }
        vec_free(&files);
    }
}

// parseCommandArgs: whitespace-separated, '...' and "..." quoted (\" inside); an unterminated
// quote makes its quote character an ordinary one.
void code_prompt_args(Arena *a, Str s, VecStr *out) {
    Buf cur = {0};
    bool has = false;
    char in_quote = 0;
    size_t quote_start = 0;
    for (size_t i = 0; i < s.len; i++) {
        char c = s.ptr[i];
        if (in_quote) {
            if (c == '\\' && i + 1 < s.len && s.ptr[i + 1] == in_quote) {
                buf_addc(&cur, in_quote);
                i++;
            } else if (c == in_quote) in_quote = 0;
            else buf_addc(&cur, c);
        } else if ((c == '"' || c == '\'') && !has) {
            in_quote = c;
            quote_start = i;
            has = true;
        } else if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v') {
            if (has) {
                vec_push(out, str(arena_strndup(a, cur.ptr ? cur.ptr : "", cur.len)));
                cur.len = 0;
                has = false;
            }
        } else {
            buf_addc(&cur, c);
            has = true;
        }
        if (in_quote && i == s.len - 1) {
            in_quote = 0;
            cur.len = 0;
            buf_addc(&cur, s.ptr[quote_start]);
            i = quote_start;
        }
    }
    if (has) vec_push(out, str(arena_strndup(a, cur.ptr ? cur.ptr : "", cur.len)));
    buf_free(&cur);
}

static void join_args(Buf *b, const Str *args, size_t from, size_t to) {
    for (size_t i = from; i < to; i++) {
        if (i > from) buf_addc(b, ' ');
        buf_addstr(b, args[i]);
    }
}

static bool digits(Str s, size_t i, size_t *end) {
    size_t k = i;
    while (k < s.len && s.ptr[k] >= '0' && s.ptr[k] <= '9') k++;
    *end = k;
    return k > i;
}

static size_t num(Str s, size_t from, size_t to) {
    size_t v = 0;
    for (size_t i = from; i < to; i++) v = v * 10 + (size_t)(s.ptr[i] - '0');
    return v;
}

// substituteArgs: ${N:-default}, ${@:-default}, ${ARGUMENTS:-default}, ${@:N}, ${@:N:L}, $ARGUMENTS,
// $@, $N (one-based).
Str code_prompt_substitute(Arena *a, Str c, const Str *args, size_t n) {
    Buf b = {0};
    for (size_t i = 0; i < c.len;) {
        if (c.ptr[i] != '$' || i + 1 >= c.len) {
            buf_addc(&b, c.ptr[i++]);
            continue;
        }
        size_t j = i + 1, e;
        if (c.ptr[j] == '{') {
            size_t k = j + 1;
            // \$\{(\d+|ARGUMENTS|@):-([^}]*)\}
            size_t tend = 0;
            int kind = 0; // 1 number, 2 all
            if (digits(c, k, &e)) tend = e, kind = 1;
            else if (str_starts(str_sub(c, k, c.len), S("ARGUMENTS"))) tend = k + 9, kind = 2;
            else if (k < c.len && c.ptr[k] == '@') tend = k + 1, kind = 2;
            if (kind && tend + 1 < c.len && c.ptr[tend] == ':' && c.ptr[tend + 1] == '-') {
                size_t d0 = tend + 2, d1 = d0;
                while (d1 < c.len && c.ptr[d1] != '}') d1++;
                if (d1 < c.len) {
                    Buf v = {0};
                    if (kind == 2) join_args(&v, args, 0, n);
                    else {
                        size_t idx = num(c, k, tend);
                        if (idx >= 1 && idx <= n) buf_addstr(&v, args[idx - 1]);
                    }
                    if (v.len) buf_addstr(&b, buf_str(&v));
                    else buf_addstr(&b, str_sub(c, d0, d1));
                    buf_free(&v);
                    i = d1 + 1;
                    continue;
                }
            }
            // \$\{@:(\d+)(?::(\d+))?\}
            if (k + 1 < c.len && c.ptr[k] == '@' && c.ptr[k + 1] == ':' && digits(c, k + 2, &e)) {
                size_t start = num(c, k + 2, e);
                size_t len = SIZE_MAX, e2 = e;
                bool ok = false;
                if (e < c.len && c.ptr[e] == '}') ok = true, e2 = e;
                else if (e + 1 < c.len && c.ptr[e] == ':' && digits(c, e + 1, &e2) && e2 < c.len && c.ptr[e2] == '}') {
                    len = num(c, e + 1, e2);
                    ok = true;
                }
                if (ok) {
                    size_t s0 = start ? start - 1 : 0;
                    if (s0 > n) s0 = n;
                    size_t s1 = len == SIZE_MAX || s0 + len > n ? n : s0 + len;
                    join_args(&b, args, s0, s1);
                    i = e2 + 1;
                    continue;
                }
            }
            buf_addc(&b, c.ptr[i++]);
            continue;
        }
        // \$(ARGUMENTS|@|\d+)
        if (str_starts(str_sub(c, j, c.len), S("ARGUMENTS"))) {
            join_args(&b, args, 0, n);
            i = j + 9;
        } else if (c.ptr[j] == '@') {
            join_args(&b, args, 0, n);
            i = j + 1;
        } else if (digits(c, j, &e)) {
            size_t idx = num(c, j, e);
            if (idx >= 1 && idx <= n) buf_addstr(&b, args[idx - 1]);
            i = e;
        } else buf_addc(&b, c.ptr[i++]);
    }
    Str r = str(arena_strndup(a, b.ptr ? b.ptr : "", b.len));
    buf_free(&b);
    return r;
}

// expandPromptTemplate: "/name args" (^\/([^\s]+)(?:\s+([\s\S]*))?$) as the template's body
static const char *prompt_expand(Arena *a, const CodeEnv *env, const char *text) {
    if (text[0] != '/') return text;
    const char *p = text + 1;
    size_t nl = strcspn(p, " \t\n\r\f\v");
    if (!nl) return text;
    Str name = str_n(p, nl), rest = S("");
    if (p[nl]) {
        const char *q = p + nl;
        while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r' || *q == '\f' || *q == '\v') q++;
        rest = str(q);
    }
    const CodeResources *res = code_resources(env);
    for (size_t i = 0; i < res->nprompts; i++) {
        if (!str_eq(res->prompts[i].name, name)) continue;
        VecStr args = {0};
        code_prompt_args(a, rest, &args);
        Str out = code_prompt_substitute(a, res->prompts[i].content, args.ptr, args.len);
        vec_free(&args);
        return str_z(a, out);
    }
    return text;
}

// resource-loader.ts reload: the skills, prompt templates, themes, extensions and context files.
static void load_all(Arena *a, const CodeEnv *env, CodeResources *res) {
    const char *cwd = code_path_resolve(a, "/", env->cwd);
    const char *agent_dir = code_path_resolve(a, cwd, env->agent_dir);
    const char *home = env->home;
    bool trusted = code_trust_trusted(env);
    Settings st = load_settings(a, cwd, agent_dir, trusted);
    VecRes all[RT_N] = {0};
    VecDiag pkg_diags = {0};
    VecPkgMcp pkg_mcp = {0};
    resolve_all(a, env, cwd, agent_dir, home, trusted, &st, all, &pkg_diags, &pkg_mcp);
    res->npkg_mcp = pkg_mcp.len;
    res->pkg_mcp = ARENA_ARRAY(a, CodePkgMcp, pkg_mcp.len + 1);
    for (size_t i = 0; i < pkg_mcp.len; i++) res->pkg_mcp[i] = pkg_mcp.ptr[i];
    vec_free(&pkg_mcp);
    VecRes resolved = all[RT_SKILLS];
    // mergePaths(enabled, --skill paths): resolved, the first of a real path
    CodePaths paths = {0}, keys = {0};
    for (size_t pass = 0; pass < 2; pass++) {
        size_t n = pass ? g_nskill_paths : (g_no_skills ? 0 : resolved.len);
        for (size_t i = 0; i < n; i++) {
            if (!pass && !resolved.ptr[i].enabled) continue;
            const char *p = pass ? resolve_input(a, g_skill_paths[i], cwd, home) : resolved.ptr[i].path;
            char *key = path_key(a, p);
            bool dup = false;
            for (size_t k = 0; k < keys.len && !dup; k++) dup = !strcmp(keys.ptr[k], key);
            if (dup) continue;
            vec_push(&keys, key);
            vec_push(&paths, (char *)p);
        }
    }
    Loaded l = {0};
    if (!(g_no_skills && !paths.len)) load_skills(a, cwd, agent_dir, home, &paths, &l);
    // --skill paths that do not exist: an error unless already a diagnostic
    for (size_t i = 0; i < g_nskill_paths; i++) {
        const char *p = resolve_input(a, g_skill_paths[i], cwd, home);
        if (code_path_exists(p)) continue;
        bool known = false;
        for (size_t k = 0; k < l.diags.len && !known; k++) known = l.diags.ptr[k].path && !strcmp(l.diags.ptr[k].path, p);
        for (size_t k = 0; k < l.collisions.len && !known; k++) known = !strcmp(l.collisions.ptr[k].path, p);
        if (!known) vec_push(&l.collisions, ((CodeDiag){.type = "error", .message = "Skill path does not exist", .path = p}));
    }
    res->nskills = l.skills.len;
    res->skills = ARENA_ARRAY(a, CodeSkill, l.skills.len + 1);
    for (size_t i = 0; i < l.skills.len; i++) {
        res->skills[i] = l.skills.ptr[i];
        res->skills[i].si = source_for(a, &l.skills.ptr[i], &resolved);
    }
    res->ndiags = l.diags.len + l.collisions.len;
    res->diags = ARENA_ARRAY(a, CodeDiag, res->ndiags + 1);
    for (size_t i = 0; i < l.diags.len; i++) res->diags[i] = l.diags.ptr[i];
    for (size_t i = 0; i < l.collisions.len; i++) res->diags[l.diags.len + i] = l.collisions.ptr[i];
    // prompt templates: the enabled ones, then the --prompt-template paths (mergePaths)
    {
        CodePaths pp = {0}, pk = {0};
        for (size_t pass = 0; pass < 2; pass++) {
            size_t n = pass ? g_nprompt_paths : (g_no_prompts ? 0 : all[RT_PROMPTS].len);
            for (size_t i = 0; i < n; i++) {
                if (!pass && !all[RT_PROMPTS].ptr[i].enabled) continue;
                const char *p = pass ? resolve_input(a, g_prompt_paths[i], cwd, home) : all[RT_PROMPTS].ptr[i].path;
                char *key = path_key(a, p);
                bool dup = false;
                for (size_t k = 0; k < pk.len && !dup; k++) dup = !strcmp(pk.ptr[k], key);
                if (dup) continue;
                vec_push(&pk, key);
                vec_push(&pp, (char *)p);
            }
        }
        VecPrompt pr = {0};
        VecDiag pd = {0};
        load_prompts(a, &pp, &all[RT_PROMPTS], &pr, &pd);
        // dedupePrompts: the first of a name wins
        res->prompts = ARENA_ARRAY(a, CodePrompt, pr.len + 1);
        for (size_t i = 0; i < pr.len; i++) {
            const CodePrompt *winner = NULL;
            for (size_t k = 0; k < res->nprompts && !winner; k++)
                if (str_eq(res->prompts[k].name, pr.ptr[i].name)) winner = &res->prompts[k];
            if (winner)
                vec_push(&pd, ((CodeDiag){.type = "collision",
                                          .message = arena_printf(a, "name \"/%.*s\" collision", (int)pr.ptr[i].name.len, pr.ptr[i].name.ptr),
                                          .path = pr.ptr[i].file, .name = pr.ptr[i].name, .winner = winner->file, .loser = pr.ptr[i].file}));
            else res->prompts[res->nprompts++] = pr.ptr[i];
        }
        res->nprompt_diags = pd.len;
        res->prompt_diags = ARENA_ARRAY(a, CodeDiag, pd.len + 1);
        for (size_t i = 0; i < pd.len; i++) res->prompt_diags[i] = pd.ptr[i];
        vec_free(&pr);
        vec_free(&pd);
        vec_free(&pp);
        vec_free(&pk);
    }
    // themes and extensions: the enabled files
    for (int t = RT_EXT; t <= RT_THEMES; t += RT_THEMES - RT_EXT) {
        CodeResFile *v = ARENA_ARRAY(a, CodeResFile, all[t].len + 1);
        size_t n = 0;
        for (size_t i = 0; i < all[t].len; i++)
            if (all[t].ptr[i].enabled) v[n++] = (CodeResFile){all[t].ptr[i].path, all[t].ptr[i].meta};
        if (t == RT_EXT) res->extensions = v, res->nextensions = n;
        else res->themes = v, res->nthemes = n;
    }
    // the theme files, by their "name" (code_tui_theme.c: /theme and settings "theme")
    {
        const char **names = ARENA_ARRAY(a, const char *, res->nthemes + 1), **tpaths = ARENA_ARRAY(a, const char *, res->nthemes + 1);
        size_t n = 0;
        for (size_t i = 0; i < res->nthemes; i++) {
            char *nm = theme_file_name(res->themes[i].path);
            if (!nm) continue;
            names[n] = arena_strdup(a, nm);
            tpaths[n++] = res->themes[i].path;
            free(nm);
        }
        theme_set_files(names, tpaths, n);
    }
    res->npackage_diags = pkg_diags.len;
    res->package_diags = ARENA_ARRAY(a, CodeDiag, pkg_diags.len + 1);
    for (size_t i = 0; i < pkg_diags.len; i++) res->package_diags[i] = pkg_diags.ptr[i];
    res->context = (CodePaths){0};
    code_prompt_context_paths(a, env, trusted, &res->context);
    res->loaded = true;
    vec_free(&l.skills);
    vec_free(&l.diags);
    vec_free(&l.collisions);
    vec_free(&l.reals);
    vec_free(&paths);
    vec_free(&keys);
    for (int t = 0; t < RT_N; t++) vec_free(&all[t]);
    vec_free(&pkg_diags);
}

const CodeResources *code_resources(const CodeEnv *env) {
    if (!g_res.loaded) {
        g_env = env;
        g_res_arena = xcalloc(1, sizeof *g_res_arena);
        load_all(g_res_arena, env, &g_res);
    }
    return &g_res;
}

void code_resources_reload(const CodeEnv *env) {
    Arena *old = g_res_arena;
    CodePaths old_ctx = g_res.context;
    g_res = (CodeResources){0};
    g_env = env;
    g_res_arena = xcalloc(1, sizeof *g_res_arena);
    load_all(g_res_arena, env, &g_res);
    vec_free(&old_ctx);
    // the previous load's strings stay valid until the next reload (the autocomplete list
    // pointed at them until it was rebuilt)
    static Arena *older;
    if (older) {
        arena_reset(older);
        free(older);
    }
    older = old;
}

// ---- /skill:name (agent-session.ts) ----------------------------------------------------------------

static const char *skill_expand(Arena *a, const CodeEnv *env, const char *text, const char **error) {
    if (error) *error = NULL;
    if (strncmp(text, "/skill:", 7)) return text;
    const char *sp = strchr(text, ' ');
    Str name = sp ? str_n(text + 7, (size_t)(sp - text - 7)) : str(text + 7);
    Str args = sp ? code_js_trim(str(sp + 1)) : S("");
    const CodeResources *res = code_resources(env);
    const CodeSkill *skill = NULL;
    for (size_t i = 0; i < res->nskills && !skill; i++)
        if (str_eq(res->skills[i].name, name)) skill = &res->skills[i];
    if (!skill) return text; // an unknown skill passes through
    Str content, body;
    if (!code_read_text(a, skill->file, &content)) {
        if (error) *error = "failed to read skill file";
        return text;
    }
    if (!code_frontmatter_body(a, content, &body)) {
        if (error) *error = "failed to parse skill file";
        return text;
    }
    body = code_js_trim(body);
    char *block = arena_printf(a, "<skill name=\"%.*s\" location=\"%s\">\nReferences are relative to %s.\n\n%.*s\n</skill>", (int)skill->name.len,
                               skill->name.ptr, skill->file, skill->base_dir, (int)body.len, body.ptr);
    return args.len ? arena_printf(a, "%s\n\n%.*s", block, (int)args.len, args.ptr) : block;
}

// AgentSession.prompt: the skill command, then the prompt templates.
const char *code_skill_expand(Arena *a, const CodeEnv *env, const char *text, const char **error) {
    return prompt_expand(a, env, skill_expand(a, env, text, error));
}

// parseSkillBlock: the regex
// ^<skill name="([^"]+)" location="([^"]+)">\n([\s\S]*?)\n<\/skill>(?:\n\n([\s\S]+))?$
static bool parse_skill_block(Str t, Str *name, Str *content, Str *user) {
    if (!str_starts(t, S("<skill name=\""))) return false;
    size_t i = 13, n0 = i;
    while (i < t.len && t.ptr[i] != '"') i++;
    if (i == n0 || i >= t.len) return false;
    *name = str_sub(t, n0, i);
    if (!str_starts(str_sub(t, i, t.len), S("\" location=\""))) return false;
    i += 12;
    size_t l0 = i;
    while (i < t.len && t.ptr[i] != '"') i++;
    if (i == l0 || i >= t.len || !str_starts(str_sub(t, i, t.len), S("\">\n"))) return false;
    size_t c0 = i + 3;
    // the lazy content: the first "\n</skill>" the rest of the text accepts
    for (ptrdiff_t e = str_find(t, S("\n</skill>"), c0 > 0 ? c0 - 1 : 0); e >= 0; e = str_find(t, S("\n</skill>"), (size_t)e + 1)) {
        if ((size_t)e < c0 - 1) continue;
        size_t after = (size_t)e + 9;
        Str rest = str_sub(t, after, t.len);
        *content = (size_t)e >= c0 ? str_sub(t, c0, (size_t)e) : S("");
        if (!rest.len) {
            *user = S("");
            return true;
        }
        if (str_starts(rest, S("\n\n")) && rest.len > 2) {
            *user = code_js_trim(str_sub(rest, 2, rest.len));
            return true;
        }
    }
    return false;
}

// ---- the skill block in the transcript (SkillInvocationMessageComponent) ---------------------------

typedef struct {
    Comp base;
    Buf name, content;
    int cache_w;
    int cache_exp;
    char *cache_theme;
    Lines lines;
} SkillView;

static void skill_box(Lines *kids, int width, Lines *out) {
    // Box(outputPad 1, 1, customMessageBg)
    for (int k = 0; k < 1; k++) {
        Buf l = {0};
        th_bg_line(&l, TH_BG_CUSTOM_MESSAGE, S(""), width);
        lines_addb(out, &l);
    }
    for (size_t i = 0; i < kids->n; i++) {
        Buf p = {0}, l = {0};
        tui_spaces(&p, 1);
        buf_adds(&p, kids->v[i]);
        th_bg_line(&l, TH_BG_CUSTOM_MESSAGE, buf_str(&p), width);
        lines_addb(out, &l);
        buf_free(&p);
    }
    Buf l = {0};
    th_bg_line(&l, TH_BG_CUSTOM_MESSAGE, S(""), width);
    lines_addb(out, &l);
}

static void text_into(Str text, int px, int width, Lines *out) {
    Comp *c = comp_text(text, px, 0);
    comp_render(c, width, out);
    comp_free(c);
}

static void skill_render(Comp *c, int width, Lines *out) {
    SkillView *v = (SkillView *)c;
    bool expanded = code_ui_expanded();
    const char *theme_key = th_open(T_CUSTOM_LABEL);
    if (v->cache_w != width || v->cache_exp != (int)expanded || !v->cache_theme || strcmp(v->cache_theme, theme_key)) {
        lines_free(&v->lines);
        free(v->cache_theme);
        v->cache_theme = strdup(theme_key);
        v->cache_w = width;
        v->cache_exp = expanded;
        int cw = MAX(1, width - 2);
        Lines kids = {0};
        Buf t = {0};
        if (expanded) {
            th_fgz(&t, T_CUSTOM_LABEL, "\x1b[1m[skill]\x1b[22m");
            text_into(buf_str(&t), 0, cw, &kids);
            Buf md = {0};
            buf_printf(&md, "**%.*s**\n\n", (int)v->name.len, v->name.ptr);
            buf_addstr(&md, buf_str(&v->content));
            MdStyle st = {.has_color = true, .color = T_CUSTOM_TEXT};
            md_render(buf_str(&md), 0, 0, &st, cw, &kids);
            buf_free(&md);
        } else {
            th_fgz(&t, T_CUSTOM_LABEL, "\x1b[1m[skill]\x1b[22m ");
            th_fg(&t, T_CUSTOM_TEXT, buf_str(&v->name));
            th_fgz(&t, T_DIM, " (ctrl+o to expand)");
            text_into(buf_str(&t), 0, cw, &kids);
        }
        buf_free(&t);
        skill_box(&kids, width, &v->lines);
        lines_free(&kids);
    }
    for (size_t i = 0; i < v->lines.n; i++) lines_addz(out, v->lines.v[i]);
}

static void skill_destroy(Comp *c) {
    SkillView *v = (SkillView *)c;
    buf_free(&v->name);
    buf_free(&v->content);
    free(v->cache_theme);
    lines_free(&v->lines);
    free(v);
}

static const CompVt skill_vt = {skill_render, skill_destroy, true};

Comp *code_skill_block_comp(Str text, Str *user_message) {
    Str name, content, user;
    if (!parse_skill_block(text, &name, &content, &user)) return NULL;
    SkillView *v = xcalloc(1, sizeof *v);
    v->base.vt = &skill_vt;
    v->cache_w = -1;
    buf_addstr(&v->name, name);
    buf_addstr(&v->content, content);
    *user_message = user;
    return &v->base;
}

// ---- the "/" list (createBaseAutocompleteProvider) -------------------------------------------------

// getAutocompleteSourceTag: the scope's letter, with an npm or git package's source.
static const char *source_tag_a(Arena *a, const CodeSourceInfo *si) {
    if (!si->source || !strcmp(si->source, "builtin")) return NULL;
    const char *scope = !si->scope ? "t" : !strcmp(si->scope, "user") ? "u" : !strcmp(si->scope, "project") ? "p" : "t";
    Str src = code_js_trim(str(si->source));
    if (str_eqz(src, "auto") || str_eqz(src, "local") || str_eqz(src, "cli")) return scope;
    if (str_starts(src, S("npm:"))) return arena_printf(a, "%s:%.*s", scope, (int)src.len, src.ptr);
    PkgSource g = code_pkg_parse(a, str_z(a, src));
    if (g.type == PKG_GIT) return arena_printf(a, "%s:git:%s/%s%s%s", scope, g.host, g.path, g.ref ? "@" : "", g.ref ? g.ref : "");
    return scope;
}

static bool enable_skill_commands(Arena *a, const CodeEnv *env) {
    const char *cwd = code_path_resolve(a, "/", env->cwd);
    Settings st = load_settings(a, cwd, code_path_resolve(a, cwd, env->agent_dir), code_trust_trusted(env));
    const JValue *v = json_get(st.project, "enableSkillCommands");
    if (!json_is(v, J_BOOL)) v = json_get(st.global, "enableSkillCommands");
    return json_is(v, J_BOOL) ? v->b : true;
}

static Arena g_cmd_arena;
static SlashCmd *g_cmds;

bool code_prompt_template_exists(const char *name) {
    const CodeResources *res = g_env ? code_resources(g_env) : NULL;
    for (size_t i = 0; res && i < res->nprompts; i++)
        if (str_eqz(res->prompts[i].name, name)) return true;
    return false;
}

const SlashCmd *code_skill_commands(const SlashCmd *builtin, size_t n, size_t *out_n) {
    const CodeEnv *env = g_env;
    Arena *a = &g_cmd_arena;
    Arena tmp = {0};
    bool on = env && enable_skill_commands(&tmp, env);
    arena_reset(&tmp);
    const CodeResources *res = env ? code_resources(env) : NULL;
    size_t k = on && res ? res->nskills : 0, np = res ? res->nprompts : 0;
    free(g_cmds);
    arena_reset(a);
    g_cmds = xcalloc(n + np + k + 1, sizeof *g_cmds);
    memcpy(g_cmds, builtin, n * sizeof *g_cmds);
    // the prompt templates (with their argument hint), then the skill commands
    for (size_t i = 0; i < np; i++) {
        const CodePrompt *p = &res->prompts[i];
        const char *tag = source_tag_a(a, &p->si);
        g_cmds[n + i].name = arena_strndup(a, p->name.ptr, p->name.len);
        g_cmds[n + i].description = tag ? arena_printf(a, "[%s] %.*s", tag, (int)p->description.len, p->description.ptr)
                                        : arena_strndup(a, p->description.ptr, p->description.len);
        if (p->argument_hint.len) g_cmds[n + i].hint = arena_strndup(a, p->argument_hint.ptr, p->argument_hint.len);
    }
    for (size_t i = 0; i < k; i++) {
        const CodeSkill *s = &res->skills[i];
        const char *tag = source_tag_a(a, &s->si);
        g_cmds[n + np + i].name = arena_printf(a, "skill:%.*s", (int)s->name.len, s->name.ptr);
        g_cmds[n + np + i].description = tag ? arena_printf(a, "[%s] %.*s", tag, (int)s->description.len, s->description.ptr)
                                             : arena_strndup(a, s->description.ptr, s->description.len);
    }
    *out_n = n + np + k;
    return g_cmds;
}

// ---- the loaded resources (showLoadedResources) -----------------------------------------------------

// String.prototype.localeCompare with ICU's root collation, close enough for paths and names:
// punctuation and symbols first (in ICU's order), then digits, then letters case-insensitively;
// ties go to lowercase first.
static int coll_key(unsigned char c) {
    static const char order[] = "_-,;:!?.'\"()[]{}@*/\\&#%`^+<=>|~$";
    if (c == ' ' || c == '\t' || c == '\n') return 0;
    const char *p = c ? strchr(order, c) : NULL;
    if (p) return 1 + (int)(p - order);
    if (c >= '0' && c <= '9') return 100 + (c - '0');
    if (c >= 'a' && c <= 'z') return 200 + (c - 'a');
    if (c >= 'A' && c <= 'Z') return 200 + (c - 'A');
    return 300 + c;
}

static int locale_cmp(const char *x, const char *y) {
    for (size_t i = 0;; i++) {
        unsigned char a = (unsigned char)x[i], b = (unsigned char)y[i];
        if (!a || !b) {
            if (a || b) return a ? 1 : -1;
            break;
        }
        int d = coll_key(a) - coll_key(b);
        if (d) return d;
    }
    for (size_t i = 0; x[i] && y[i]; i++) {
        unsigned char a = (unsigned char)x[i], b = (unsigned char)y[i];
        if (a != b) {
            bool la = a >= 'a' && a <= 'z', lb = b >= 'a' && b <= 'z';
            if (la != lb) return la ? -1 : 1;
            return a < b ? -1 : 1;
        }
    }
    return 0;
}

static int cmp_strs(const void *x, const void *y) { return locale_cmp(*(const char *const *)x, *(const char *const *)y); }

// getScopeGroup
static const char *scope_group(const CodeSourceInfo *si) {
    const char *source = si->source ? si->source : "local", *scope = si->scope ? si->scope : "project";
    if (!strcmp(source, "cli") || !strcmp(scope, "temporary")) return "path";
    if (!strcmp(scope, "user")) return "user";
    if (!strcmp(scope, "project")) return "project";
    return "path";
}

// formatPathWithSource with getDisplaySourceInfo (no package sources here)
static const char *path_with_source(Arena *a, const char *p, const CodeSourceInfo *si, const char *home) {
    if (!si) return display_path(a, p, home);
    const char *source = si->source ? si->source : "local", *scope = si->scope ? si->scope : "project";
    const char *label, *scope_label = NULL;
    if (!strcmp(source, "local")) {
        label = !strcmp(scope, "user") ? "user" : !strcmp(scope, "project") ? "project" : "path";
        if (!strcmp(scope, "temporary")) scope_label = "temp";
    } else if (!strcmp(source, "cli")) {
        label = "path";
        if (!strcmp(scope, "temporary")) scope_label = "temp";
    } else {
        label = source;
        scope_label = !strcmp(scope, "user") ? "user" : !strcmp(scope, "project") ? "project" : !strcmp(scope, "temporary") ? "temp" : NULL;
    }
    const char *shown = display_path(a, p, home);
    return scope_label ? arena_printf(a, "%s (%s) %s", label, scope_label, shown) : arena_printf(a, "%s %s", label, shown);
}

// interactive-mode.ts findSourceInfoForPath: the exact path, else the nearest parent.
static const CodeSourceInfo *diag_source(Arena *a, const CodeResources *res, const char *p) {
    for (char *cur = arena_strdup(a, p);;) {
        for (size_t i = 0; i < res->nskills; i++)
            if (!strcmp(res->skills[i].file, cur)) return &res->skills[i].si;
        char *s = strrchr(cur, '/');
        if (!s) return NULL;
        *s = 0;
    }
}

static void fg_line(Buf *b, ThemeColor c, const char *text) {
    if (b->len) buf_addc(b, '\n');
    th_fgz(b, c, text);
}

// formatDiagnostics
static void format_diags(Arena *a, const CodeResources *res, const char *home, Buf *b) {
    // the collisions, by name in order of first appearance
    for (size_t i = 0; i < res->ndiags; i++) {
        const CodeDiag *d = &res->diags[i];
        if (strcmp(d->type, "collision")) continue;
        bool first = true;
        for (size_t k = 0; k < i; k++)
            if (!strcmp(res->diags[k].type, "collision") && str_eq(res->diags[k].name, d->name)) first = false;
        if (!first) continue;
        fg_line(b, T_WARNING, arena_printf(a, "  \"%.*s\" collision:", (int)d->name.len, d->name.ptr));
        Buf w = {0};
        buf_adds(&w, "    ");
        th_fgz(&w, T_SUCCESS, "\xe2\x9c\x93");
        buf_printf(&w, " %s", path_with_source(a, d->winner, diag_source(a, res, d->winner), home));
        fg_line(b, T_DIM, buf_str(&w).ptr);
        buf_free(&w);
        for (size_t k = i; k < res->ndiags; k++) {
            const CodeDiag *e = &res->diags[k];
            if (strcmp(e->type, "collision") || !str_eq(e->name, d->name)) continue;
            Buf l = {0};
            buf_adds(&l, "    ");
            th_fgz(&l, T_WARNING, "\xe2\x9c\x97");
            buf_printf(&l, " %s (skipped)", path_with_source(a, e->loser, diag_source(a, res, e->loser), home));
            fg_line(b, T_DIM, buf_str(&l).ptr);
            buf_free(&l);
        }
    }
    for (size_t i = 0; i < res->ndiags; i++) {
        const CodeDiag *d = &res->diags[i];
        if (!strcmp(d->type, "collision")) continue;
        ThemeColor c = !strcmp(d->type, "error") ? T_ERROR : T_WARNING;
        if (d->path) {
            fg_line(b, c, arena_printf(a, "  %s", path_with_source(a, d->path, diag_source(a, res, d->path), home)));
            fg_line(b, c, arena_printf(a, "    %s", d->message));
        } else
            fg_line(b, c, arena_printf(a, "  %s", d->message));
    }
}

static void section(Lines *out, int width, const char *name, ThemeColor color, Str body) {
    Buf t = {0};
    Buf h = {0};
    buf_printf(&h, "[%s]", name);
    th_fg(&t, color, buf_str(&h));
    buf_addc(&t, '\n');
    buf_addstr(&t, body);
    text_into(buf_str(&t), 0, width, out);
    lines_addz(out, ""); // Spacer(1)
    buf_free(&t);
    buf_free(&h);
}

// isPackageSource
static bool is_package(const CodeSourceInfo *si) { return si && si->origin && !strcmp(si->origin, "package"); }

// getShortPath for a package's file: relative to the package folder
static const char *short_path(Arena *a, const char *p, const CodeSourceInfo *si, const char *home) {
    if (is_package(si) && si->base_dir && code_path_within(si->base_dir, p) && strcmp(si->base_dir, p))
        return path_relative(a, si->base_dir, p);
    return display_path(a, p, home);
}

typedef struct {
    const char *path;
    const CodeSourceInfo *si;
    const char *label; // what the line shows (NULL: the path for display)
} GroupItem;

static int cmp_items(const void *x, const void *y) { return locale_cmp(((const GroupItem *)x)->path, ((const GroupItem *)y)->path); }

// buildScopeGroups and formatScopeGroups: project, user, path; in each the plain paths sorted,
// then each package's (its source in the link color, sorted), its files below it.
static void scope_groups(Arena *a, GroupItem *items, size_t n, const char *home, bool extensions, Buf *body) {
    static const char *const groups[] = {"project", "user", "path"};
    for (size_t g = 0; g < COUNT(groups); g++) {
        GroupItem *plain = ARENA_ARRAY(a, GroupItem, n + 1), *pk = ARENA_ARRAY(a, GroupItem, n + 1);
        size_t np = 0, nk = 0;
        for (size_t i = 0; i < n; i++) {
            if (strcmp(scope_group(items[i].si), groups[g])) continue;
            if (is_package(items[i].si)) pk[nk++] = items[i];
            else plain[np++] = items[i];
        }
        if (!np && !nk) continue;
        if (body->len) buf_addc(body, '\n');
        buf_adds(body, "  ");
        th_fgz(body, T_ACCENT, groups[g]);
        qsort(plain, np, sizeof *plain, cmp_items);
        for (size_t i = 0; i < np; i++) {
            const char *shown = plain[i].label ? plain[i].label : display_path(a, plain[i].path, home);
            if (extensions) {
                size_t l = strlen(shown);
                if (l > 9 && (!strcmp(shown + l - 9, "/index.ts") || !strcmp(shown + l - 9, "/index.js"))) shown = arena_strndup(a, shown, l - 9);
            }
            fg_line(body, T_DIM, arena_printf(a, "    %s", shown));
        }
        // the packages by source, sorted
        const char **srcs = ARENA_ARRAY(a, const char *, nk + 1);
        size_t ns = 0;
        for (size_t i = 0; i < nk; i++) {
            bool seen = false;
            for (size_t k = 0; k < ns && !seen; k++) seen = !strcmp(srcs[k], pk[i].si->source);
            if (!seen) srcs[ns++] = pk[i].si->source;
        }
        qsort(srcs, ns, sizeof *srcs, cmp_strs);
        for (size_t k = 0; k < ns; k++) {
            buf_adds(body, "\n    ");
            th_fgz(body, T_MD_LINK, srcs[k]);
            GroupItem *mine = ARENA_ARRAY(a, GroupItem, nk + 1);
            size_t nm = 0;
            for (size_t i = 0; i < nk; i++)
                if (!strcmp(pk[i].si->source, srcs[k])) mine[nm++] = pk[i];
            qsort(mine, nm, sizeof *mine, cmp_items);
            for (size_t i = 0; i < nm; i++) {
                const char *shown = mine[i].label ? mine[i].label : short_path(a, mine[i].path, mine[i].si, home);
                if (extensions) {
                    size_t l = strlen(shown);
                    if (l > 9 && (!strcmp(shown + l - 9, "/index.ts") || !strcmp(shown + l - 9, "/index.js"))) shown = arena_strndup(a, shown, l - 9);
                }
                fg_line(body, T_DIM, arena_printf(a, "      %s", shown));
            }
        }
    }
}

// formatCompactList: the names sorted, comma separated
static void compact_list(Arena *a, const char **names, size_t n, Buf *body) {
    qsort(names, n, sizeof *names, cmp_strs);
    Buf l = {0};
    for (size_t i = 0; i < n; i++) {
        if (i) buf_adds(&l, ", ");
        buf_adds(&l, names[i]);
    }
    th_fgz(body, T_DIM, arena_printf(a, "  %.*s", (int)l.len, l.ptr ? l.ptr : ""));
    buf_free(&l);
}

// an extension's compact label: a package's source, else the file's name (index.ts: its folder's)
static const char *extension_label(Arena *a, const CodeResFile *f) {
    if (is_package(&f->si)) return f->si.source;
    const char *b = code_path_basename(f->path);
    if (!strcmp(b, "index.ts") || !strcmp(b, "index.js")) return code_path_basename(code_path_dirname(a, f->path));
    return b;
}

static Lines g_list_lines;
static int g_list_w = -1, g_list_exp = -1;
static char *g_list_theme;
static const CodeResources *g_list_res;

void code_res_invalidate(void) { g_list_w = -1; }

// showLoadedResources({force: false, showDiagnosticsWhenQuiet: true}) with quietStartup false.
static void build_listing(int width, bool expanded, Lines *out) {
    const CodeEnv *env = g_env;
    if (!env) return;
    const CodeResources *res = code_resources(env);
    Arena a = {0};
    const char *cwd = code_path_resolve(&a, "/", env->cwd);
    const char *home = env->home;
    Buf body = {0};
    if (res->context.len) {
        lines_addz(out, "");
        if (expanded) {
            for (size_t i = 0; i < res->context.len; i++) {
                if (i) buf_addc(&body, '\n');
                th_fgz(&body, T_DIM, arena_printf(&a, "  %s", display_path(&a, res->context.ptr[i], home)));
            }
        } else {
            Buf l = {0};
            for (size_t i = 0; i < res->context.len; i++) {
                Str t = code_js_trim(str(context_path(&a, res->context.ptr[i], cwd, home)));
                if (!t.len) continue;
                if (l.len) buf_adds(&l, ", ");
                buf_addstr(&l, t);
            }
            th_fgz(&body, T_DIM, arena_printf(&a, "  %.*s", (int)l.len, l.ptr ? l.ptr : ""));
            buf_free(&l);
        }
        section(out, width, "Context", T_MD_HEADING, buf_str(&body));
        body.len = 0;
    }
    if (res->nskills) {
        if (expanded) {
            GroupItem *items = ARENA_ARRAY(&a, GroupItem, res->nskills);
            for (size_t i = 0; i < res->nskills; i++) items[i] = (GroupItem){res->skills[i].file, &res->skills[i].si, NULL};
            scope_groups(&a, items, res->nskills, home, false, &body);
        } else {
            const char **names = ARENA_ARRAY(&a, const char *, res->nskills);
            size_t n = 0;
            for (size_t i = 0; i < res->nskills; i++) {
                Str t = code_js_trim(res->skills[i].name);
                if (t.len) names[n++] = arena_strndup(&a, t.ptr, t.len);
            }
            compact_list(&a, names, n, &body);
        }
        section(out, width, "Skills", T_MD_HEADING, buf_str(&body));
        body.len = 0;
    }
    if (res->nprompts) {
        if (expanded) {
            GroupItem *items = ARENA_ARRAY(&a, GroupItem, res->nprompts);
            for (size_t i = 0; i < res->nprompts; i++)
                items[i] = (GroupItem){res->prompts[i].file, &res->prompts[i].si,
                                       arena_printf(&a, "/%.*s", (int)res->prompts[i].name.len, res->prompts[i].name.ptr)};
            scope_groups(&a, items, res->nprompts, home, false, &body);
        } else {
            const char **names = ARENA_ARRAY(&a, const char *, res->nprompts);
            for (size_t i = 0; i < res->nprompts; i++) names[i] = arena_printf(&a, "/%.*s", (int)res->prompts[i].name.len, res->prompts[i].name.ptr);
            compact_list(&a, names, res->nprompts, &body);
        }
        section(out, width, "Prompts", T_MD_HEADING, buf_str(&body));
        body.len = 0;
    }
    if (res->nextensions) {
        if (expanded) {
            GroupItem *items = ARENA_ARRAY(&a, GroupItem, res->nextensions);
            for (size_t i = 0; i < res->nextensions; i++) items[i] = (GroupItem){res->extensions[i].path, &res->extensions[i].si, NULL};
            scope_groups(&a, items, res->nextensions, home, true, &body);
        } else {
            // a package's extensions under its source, once
            const char **names = ARENA_ARRAY(&a, const char *, res->nextensions);
            size_t n = 0;
            for (size_t i = 0; i < res->nextensions; i++) {
                const char *l = extension_label(&a, &res->extensions[i]);
                bool seen = false;
                for (size_t k = 0; k < n && !seen; k++) seen = !strcmp(names[k], l);
                if (!seen) names[n++] = l;
            }
            compact_list(&a, names, n, &body);
        }
        // Saetta Code's difference: pi's TypeScript extensions are listed, not run
        fg_line(&body, T_MUTED, "  (not run: Saetta Code runs no pi extensions)");
        section(out, width, "Extensions", T_MD_HEADING, buf_str(&body));
        body.len = 0;
    }
    if (res->ndiags) {
        format_diags(&a, res, home, &body);
        section(out, width, "Skill warnings", T_WARNING, buf_str(&body));
        body.len = 0;
    }
    if (res->nprompt_diags) {
        CodeResources only = {.diags = res->prompt_diags, .ndiags = res->nprompt_diags};
        format_diags(&a, &only, home, &body);
        section(out, width, "Prompt conflicts", T_WARNING, buf_str(&body));
        body.len = 0;
    }
    if (res->npackage_diags) {
        for (size_t i = 0; i < res->npackage_diags; i++) {
            const CodeDiag *d = &res->package_diags[i];
            fg_line(&body, T_WARNING, arena_printf(&a, "  %s", d->path));
            fg_line(&body, T_WARNING, arena_printf(&a, "    %s", d->message));
        }
        section(out, width, "Extension issues", T_WARNING, buf_str(&body));
        body.len = 0;
    }
    buf_free(&body);
    arena_reset(&a);
}

void code_res_render(int width, bool expanded, Lines *out) {
    const char *theme_key = th_open(T_MD_HEADING);
    const CodeResources *res = g_env ? code_resources(g_env) : NULL;
    if (g_list_w != width || g_list_exp != (int)expanded || g_list_res != res || !g_list_theme || strcmp(g_list_theme, theme_key)) {
        lines_free(&g_list_lines);
        free(g_list_theme);
        g_list_theme = strdup(theme_key);
        g_list_w = width;
        g_list_exp = expanded;
        g_list_res = res;
        build_listing(width, expanded, &g_list_lines);
    }
    for (size_t i = 0; i < g_list_lines.n; i++) lines_addz(out, g_list_lines.v[i]);
}

// ---- /reload (handleReloadCommand) ------------------------------------------------------------------

void code_reload_command(void) {
    if (code_ui_busy()) {
        code_ui_warning("Wait for the current response to finish before reloading.");
        return;
    }
    if (!g_env) return;
    code_resources_reload(g_env);
    code_res_invalidate();
    code_ui_rebuild_chat();
    code_ui_refresh_commands();
    bool saved = code_trust_after_reload(g_env);
    code_ui_status(saved ? "Reloaded keybindings, extensions, skills, prompts, themes, and context files; saved project trust"
                         : "Reloaded keybindings, extensions, skills, prompts, themes, and context files");
}
