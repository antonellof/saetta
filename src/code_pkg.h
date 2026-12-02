// Saetta Code's packages: pi's package sources (npm, git, local folders) declared in settings.json
// "packages", installed where pi installs them (so pi and Saetta Code share one copy), and the
// `saetta code install | remove | uninstall | update | list` commands.
// Adapted from pi (MIT, Copyright (c) 2025 Mario Zechner; github.com/earendil-works/pi at v1.5.2,
// b4afddd): packages/coding-agent/src/core/package-manager.ts (parseSource, parseNpmSpec,
// getPackageIdentity, dedupePackages, addSourceToSettings, removeSourceFromSettings,
// listConfiguredPackages, install, remove, update, installNpm, uninstallNpm, installGit,
// updateGit, ensureGitRef, removeGit, pruneEmptyGitParents, ensureNpmProject, ensureGitIgnore,
// get*InstallPath, get*InstallRoot), utils/git.ts (splitRef, parseGitUrl, parseGenericGitUrl,
// buildGitSource, hasUnsafeGitInstallPart), src/package-manager-cli.ts (handlePackageCommand).
#ifndef SAETTA_CODE_PKG_H
#define SAETTA_CODE_PKG_H

#include "code.h"

typedef enum { PKG_NPM, PKG_GIT, PKG_LOCAL } PkgType;

typedef struct {
    PkgType type;
    // npm: the spec after "npm:", the package name, the version or range (NULL: none), pinned
    // when the version is exact (1.2.3)
    const char *spec, *name, *version;
    bool pinned;
    // git: the clone URL, host ("github.com"), path ("user/repo"), ref (NULL: the default branch)
    const char *repo, *host, *path, *ref;
    // local: the path as written
    const char *local;
} PkgSource;

// parseSource: "npm:..." is npm, a local path is local, a git URL (git: prefix, or an explicit
// https / http / ssh / git URL) is git, anything else local.
PkgSource code_pkg_parse(Arena *a, const char *source);

// getPackageIdentity: "npm:<name>", "git:<host>/<path>", "local:<resolved path>" (a local path
// resolved from base: the scope's folder, or the working directory for command-line input).
const char *code_pkg_identity(Arena *a, const PkgSource *s, const char *base, const char *home);

// Where a package of this scope (project: true) lives: <agent_dir>/npm/node_modules/<name>,
// <agent_dir>/git/<host>/<path>, and the same under <cwd>/.pi for project packages; a local
// package is its resolved path. NULL for a git source whose path would leave the install root.
const char *code_pkg_install_path(Arena *a, const CodeEnv *env, const PkgSource *s, bool project);

// Whether PI_OFFLINE is set (1, true, yes): no install or update touches the network.
bool code_pkg_offline(void);

// Installs a configured package that is missing (resolvePackageSources' installMissing), its
// tools' output to the log only. false and *why when it could not be installed.
bool code_pkg_install_missing(Arena *a, const CodeEnv *env, const PkgSource *s, bool project, const char **why);

// The package commands: args[0] is install, remove, uninstall, update or list. Returns the exit
// status; -1 when args[0] is not one of them (the caller goes on as Saetta Code).
int code_pkg_cli(const char *const *args, size_t n);

#endif
