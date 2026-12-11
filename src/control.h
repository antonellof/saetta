// `saetta status`, `saetta stop` and `saetta update`: the server on this machine
// (src/instance.h), whether it was started by `saetta start` or by hand, and the binary.
// Each writes its report to `out` (stdout; the caller flushes) and sets *code to the exit
// code. An Err is printed by the caller as "saetta <cmd>: <err>" with exit code 1.
#ifndef SAETTA_CONTROL_H
#define SAETTA_CONTROL_H

#include <stdio.h>

#include "base.h"

// Prints the running server and its sessions; *code 0 when one runs, 1 when none.
Err control_status(FILE *out, int *code);
// `saetta status --json`: the server, its sessions and the in-process engine as one JSON line.
Err control_status_json(FILE *out, int *code);
// Stops the running server (SIGTERM, then waits up to 30 s for it to release its lock).
Err control_stop(FILE *out, int *code);
// `saetta state [clear [<pack>] | --json]`: the conversation state on disk (~/.saetta/state) by pack, or
// clears it (every pack's, or one download name's or folder's). args: the arguments after "state".
// *code 0, or 64 for a usage error.
Err control_state(FILE *out, const char *const *args, size_t n, int *code);
// Replaces this binary with the latest GitHub release when it is newer than `current`
// (checksum verified, then an atomic rename over the running binary's path).
Err control_update(FILE *out, const char *current, int *code);
// The latest GitHub release (the API's releases/latest), as `saetta update` reads it: the HTTP
// status, and with 200 the tag without its leading v ("" when absent) and the release notes (the
// body, "" when absent), in a. timeout_s: the idle timeout. An Err on a transport failure or a
// reply that does not parse.
typedef struct {
    int status;
    const char *version;
    const char *notes;
} ControlRelease;
Err control_latest_release(Arena *a, double timeout_s, ControlRelease *r);

// std.SemanticVersion: major.minor.patch[-pre][+build].
typedef struct {
    size_t major, minor, patch;
    Str pre;   // ptr NULL when absent
    Str build; // ptr NULL when absent
} SemanticVersion;
// Errors: "InvalidVersion", "Overflow". pre and build point into text.
Err semver_parse(Str text, SemanticVersion *out);
// -1, 0, 1 as lhs is lower, equal or greater than rhs (precedence ignores build).
int semver_order(const SemanticVersion *lhs, const SemanticVersion *rhs);

#endif
