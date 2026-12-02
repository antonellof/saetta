// Saetta Code's packages (code_pkg.c), prompt templates (code_skills.c) and theme files
// (code_tui_theme.c). Expected values are pi 1.5.2's own (parseGitUrl, parseCommandArgs and
// substituteArgs run under Node on the same inputs).
#include "../code_pkg.h"
#include "../code_res.h"
#include "../code_tui_theme.h"
#include "../test.h"

#include <stdlib.h>
#include <unistd.h>

static bool git_is(Arena *a, const char *src, const char *repo, const char *host, const char *path, const char *ref) {
    PkgSource s = code_pkg_parse(a, src);
    if (s.type != PKG_GIT) return false;
    if (strcmp(s.repo, repo) || strcmp(s.host, host) || strcmp(s.path, path)) return false;
    if (!ref) return !s.ref && !s.pinned;
    return s.ref && !strcmp(s.ref, ref) && s.pinned;
}

TEST(code_pkg_parse_git) {
    Arena a = {0};
    EXPECT(git_is(&a, "git:github.com/user/repo", "https://github.com/user/repo", "github.com", "user/repo", NULL));
    EXPECT(git_is(&a, "git:github.com/user/repo@v1", "https://github.com/user/repo", "github.com", "user/repo", "v1"));
    EXPECT(git_is(&a, "git:git@github.com:user/repo", "git@github.com:user/repo", "github.com", "user/repo", NULL));
    EXPECT(git_is(&a, "git:git@github.com:user/repo@main", "git@github.com:user/repo", "github.com", "user/repo", "main"));
    EXPECT(git_is(&a, "https://github.com/user/repo", "https://github.com/user/repo", "github.com", "user/repo", NULL));
    EXPECT(git_is(&a, "https://github.com/user/repo.git@abc123", "https://github.com/user/repo.git", "github.com", "user/repo", "abc123"));
    EXPECT(git_is(&a, "ssh://git@github.com/user/repo", "ssh://git@github.com/user/repo", "github.com", "user/repo", NULL));
    EXPECT(git_is(&a, "git:example.com/u/tools", "https://example.com/u/tools", "example.com", "u/tools", NULL));
    EXPECT(git_is(&a, "git:gitlab.com/g/sub/proj", "https://gitlab.com/g/sub/proj", "gitlab.com", "g/sub/proj", NULL));
    EXPECT(git_is(&a, "https://example.org/a/b/c@v2", "https://example.org/a/b/c", "example.org", "a/b/c", "v2"));
    EXPECT(git_is(&a, "http://localhost/u/r", "http://localhost/u/r", "localhost", "u/r", NULL));
    // not git: an unsafe path, no path, and github: without git: (pi takes them as local paths)
    EXPECT_EQ(code_pkg_parse(&a, "git:github.com/../etc").type, PKG_LOCAL);
    EXPECT_EQ(code_pkg_parse(&a, "git:noslash").type, PKG_LOCAL);
    EXPECT_EQ(code_pkg_parse(&a, "github:user/repo").type, PKG_LOCAL);
    arena_reset(&a);
}

TEST(code_pkg_parse_npm_local) {
    Arena a = {0};
    PkgSource s = code_pkg_parse(&a, "npm:@scope/pkg@1.2.3");
    EXPECT_EQ(s.type, PKG_NPM);
    EXPECT(!strcmp(s.name, "@scope/pkg") && !strcmp(s.version, "1.2.3") && s.pinned);
    s = code_pkg_parse(&a, "npm:pkg@^1.0");
    EXPECT(!strcmp(s.name, "pkg") && !strcmp(s.version, "^1.0") && !s.pinned);
    s = code_pkg_parse(&a, "npm:@scope/pkg");
    EXPECT(!strcmp(s.name, "@scope/pkg") && !s.version && !s.pinned);
    s = code_pkg_parse(&a, "./tools");
    EXPECT(s.type == PKG_LOCAL && !strcmp(s.local, "./tools"));
    EXPECT(!strcmp(code_pkg_identity(&a, &s, "/base", "/home"), "local:/base/tools"));
    s = code_pkg_parse(&a, "npm:@scope/pkg@2.0.0");
    EXPECT(!strcmp(code_pkg_identity(&a, &s, "/", "/"), "npm:@scope/pkg"));
    arena_reset(&a);
}

static bool args_are(Arena *a, const char *in, const char *const *want, size_t n) {
    VecStr v = {0};
    code_prompt_args(a, str(in), &v);
    bool ok = v.len == n;
    for (size_t i = 0; ok && i < n; i++) ok = str_eqz(v.ptr[i], want[i]);
    vec_free(&v);
    return ok;
}

TEST(code_prompt_args) {
    Arena a = {0};
    EXPECT(args_are(&a, "a b  c", (const char *[]){"a", "b", "c"}, 3));
    EXPECT(args_are(&a, "\"x y\" 'z w' q", (const char *[]){"x y", "z w", "q"}, 3));
    EXPECT(args_are(&a, "\"unterminated rest", (const char *[]){"\"unterminated", "rest"}, 2));
    EXPECT(args_are(&a, "a\"b c", (const char *[]){"a\"b", "c"}, 2));
    EXPECT(args_are(&a, "\"esc \\\" q\" t", (const char *[]){"esc \" q", "t"}, 2));
    EXPECT(args_are(&a, "", NULL, 0));
    EXPECT(args_are(&a, "  lead", (const char *[]){"lead"}, 1));
    arena_reset(&a);
}

TEST(code_prompt_substitute) {
    Arena a = {0};
    Str ab[] = {S("a"), S("b")}, abc[] = {S("a"), S("b"), S("c")}, abc2[] = {S("a"), S("b c")}, one[] = {S("a")};
    EXPECT_STR(code_prompt_substitute(&a, S("$1-$2-$3"), ab, 2), S("a-b-"));
    EXPECT_STR(code_prompt_substitute(&a, S("${2:-def} ${3:-x}"), ab, 2), S("b x"));
    EXPECT_STR(code_prompt_substitute(&a, S("$@|$ARGUMENTS"), abc2, 2), S("a b c|a b c"));
    EXPECT_STR(code_prompt_substitute(&a, S("${@:2}"), abc, 3), S("b c"));
    EXPECT_STR(code_prompt_substitute(&a, S("${@:2:1}|${@:0}"), abc, 3), S("b|a b c"));
    EXPECT_STR(code_prompt_substitute(&a, S("$10 $1"), one, 1), S(" a"));
    EXPECT_STR(code_prompt_substitute(&a, S("${@:-none}"), NULL, 0), S("none"));
    EXPECT_STR(code_prompt_substitute(&a, S("cost $5.00 ${x}"), one, 1), S("cost .00 ${x}"));
    arena_reset(&a);
}

TEST(code_theme_file) {
    char dir[] = "/tmp/saetta-theme-XXXXXX";
    EXPECT(mkdtemp(dir));
    Arena a = {0};
    const char *path = arena_printf(&a, "%s/t.json", dir);
    const char *json = "{\"name\":\"teal\",\"appearance\":\"light\",\"vars\":{\"t\":\"#008080\",\"u\":\"t\"},"
                       "\"colors\":{\"accent\":\"u\",\"text\":\"\",\"muted\":244,\"selectedBg\":\"#fff\","
                       "\"mdHeading\":\"okhsl(83 88% 67%)\"}}";
    EXPECT_OK(write_file(path, json, strlen(json)));
    char *name = theme_file_name(path);
    EXPECT(name && !strcmp(name, "teal"));
    free(name);
    const char *names[] = {"teal", "dark"}, *paths[] = {path, path};
    theme_set_files(names, paths, 2); // "dark" is built in: not registered
    const char *const *all;
    size_t n = theme_names(&all);
    EXPECT_EQ(n, 5);
    EXPECT(!strcmp(all[4], "teal"));
    ThemeSgr fg[THEME_NFG], bg[THEME_NBG];
    bool light = false;
    EXPECT(theme_named("teal", NULL, TC_TRUECOLOR, 0, fg, bg, &light));
    EXPECT(light);
    EXPECT(strstr(fg[TH_FG_ACCENT].open, "38;2;0;128;128"));
    EXPECT(strstr(fg[TH_FG_MUTED].open, "38;5;244"));
    EXPECT(strstr(fg[TH_FG_SCROLLBAR_TRACK].open, "38;5;244")); // falls back to muted
    EXPECT(strstr(bg[TH_BG_SELECTED].open, "48;2;255;255;255"));
    EXPECT(strstr(bg[TH_BG_SEARCH_MATCH].open, "48;2;255;255;255")); // falls back to selectedBg
    // a circular variable is not a theme
    const char *bad = "{\"name\":\"bad\",\"vars\":{\"a\":\"b\",\"b\":\"a\"},\"colors\":{\"accent\":\"a\"}}";
    EXPECT_OK(write_file(path, bad, strlen(bad)));
    EXPECT(!theme_file_name(path));
    theme_set_files(NULL, NULL, 0);
    unlink(path);
    rmdir(dir);
    arena_reset(&a);
}

// A local package (settings "packages") brings its skills, prompts and extensions; a package
// filter disables a prompt; the template expands with its arguments.
TEST(code_pkg_resources) {
    char dir[] = "/tmp/saetta-pkg-XXXXXX";
    EXPECT(mkdtemp(dir));
    Arena a = {0};
    const char *agent = arena_printf(&a, "%s/agent", dir), *proj = arena_printf(&a, "%s/proj", dir), *pkg = arena_printf(&a, "%s/pkg", dir);
    EXPECT_OK(mkdir_p(agent));
    EXPECT_OK(mkdir_p(proj));
    EXPECT_OK(mkdir_p(arena_printf(&a, "%s/skills/hi", pkg)));
    EXPECT_OK(mkdir_p(arena_printf(&a, "%s/prompts", pkg)));
    EXPECT_OK(mkdir_p(arena_printf(&a, "%s/extensions", pkg)));
    const char *skill = "---\nname: hi\ndescription: Greets\n---\nSay hi.\n";
    const char *p1 = "---\ndescription: Review\nargument-hint: <file>\n---\nReview $1 for ${2:-bugs}.\n";
    const char *p2 = "Second line ignored\n";
    const char *settings = "{\"packages\":[{\"source\":\"../pkg\",\"prompts\":[\"!prompts/off.md\"]}]}";
    EXPECT_OK(write_file(arena_printf(&a, "%s/skills/hi/SKILL.md", pkg), skill, strlen(skill)));
    EXPECT_OK(write_file(arena_printf(&a, "%s/prompts/review.md", pkg), p1, strlen(p1)));
    EXPECT_OK(write_file(arena_printf(&a, "%s/prompts/off.md", pkg), p2, strlen(p2)));
    EXPECT_OK(write_file(arena_printf(&a, "%s/extensions/gate.ts", pkg), "x", 1));
    EXPECT_OK(write_file(arena_printf(&a, "%s/settings.json", agent), settings, strlen(settings)));
    CodeEnv env = {.cwd = proj, .home = dir, .agent_dir = agent};
    code_trust_override(0);
    code_resources_reload(&env);
    const CodeResources *r = code_resources(&env);
    bool hi = false;
    for (size_t i = 0; i < r->nskills; i++) hi |= str_eqz(r->skills[i].name, "hi") && !strcmp(r->skills[i].si.origin, "package");
    EXPECT(hi);
    EXPECT_EQ(r->nprompts, 1);
    EXPECT_STR(r->prompts[0].name, S("review"));
    EXPECT_STR(r->prompts[0].argument_hint, S("<file>"));
    EXPECT(!strcmp(r->prompts[0].si.source, "../pkg"));
    EXPECT_EQ(r->nextensions, 1);
    const char *out = code_skill_expand(&a, &env, "/review main.c", NULL);
    EXPECT(!strcmp(out, "Review main.c for bugs."));
    EXPECT(!strcmp(code_skill_expand(&a, &env, "/unknown x", NULL), "/unknown x"));
    code_trust_override(-1);
    char *cmd = arena_printf(&a, "rm -rf '%s'", dir);
    EXPECT_EQ(system(cmd), 0);
    arena_reset(&a);
}

// A package's saetta-plugin.json "mcpServers" reaches the MCP loader with the package entry's
// filter; a package with only MCP servers is not taken for an extension.
TEST(code_pkg_mcp) {
    char dir[] = "/tmp/saetta-pkgmcp-XXXXXX";
    EXPECT(mkdtemp(dir));
    Arena a = {0};
    const char *agent = arena_printf(&a, "%s/agent", dir), *proj = arena_printf(&a, "%s/proj", dir), *pkg = arena_printf(&a, "%s/pkg", dir);
    EXPECT_OK(mkdir_p(agent));
    EXPECT_OK(mkdir_p(proj));
    EXPECT_OK(mkdir_p(pkg));
    const char *manifest = "{\"mcpServers\":{\"one\":{\"command\":\"./bin/one\"},\"two\":{\"url\":\"http://127.0.0.1:1/\"}}}";
    const char *settings = "{\"packages\":[{\"source\":\"../pkg\",\"mcpServers\":[\"!two\"]}]}";
    EXPECT_OK(write_file(arena_printf(&a, "%s/saetta-plugin.json", pkg), manifest, strlen(manifest)));
    EXPECT_OK(write_file(arena_printf(&a, "%s/settings.json", agent), settings, strlen(settings)));
    CodeEnv env = {.cwd = proj, .home = dir, .agent_dir = agent};
    code_trust_override(0);
    code_resources_reload(&env);
    const CodeResources *r = code_resources(&env);
    EXPECT_EQ(r->npkg_mcp, 1);
    EXPECT(!r->pkg_mcp[0].project && r->pkg_mcp[0].filtered);
    EXPECT_EQ(r->pkg_mcp[0].nfilter, 1);
    EXPECT(!strcmp(r->pkg_mcp[0].filter[0], "!two"));
    EXPECT(!strcmp(r->pkg_mcp[0].manifest, arena_printf(&a, "%s/saetta-plugin.json", pkg)));
    EXPECT_EQ(r->nextensions, 0);
    code_trust_override(-1);
    EXPECT_EQ(system(arena_printf(&a, "rm -rf '%s'", dir)), 0);
    arena_reset(&a);
}
