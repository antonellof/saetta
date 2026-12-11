// `saetta` (no arguments, in a terminal) and `saetta auto`: a guided start. Shows this Mac
// (chip, memory, free disk), lists every model of the download table and every other pack of a
// model saetta runs found in the models folder, in three sections: on this Mac (the last pack
// started first), to download (best first), does not fit (greyed out); downloads the chosen one
// if needed, finds the coding agents installed (Claude Code, pi, opencode) and offers the
// official installer for a missing one, then runs `saetta start <agent> --pack <name or folder>`.
// The cursor starts on the last pack and agent started (~/.saetta/last-pack, last-agent).
// Arrow keys (or j / k) move, Enter selects, q quits.
#ifndef SAETTA_WIZARD_H
#define SAETTA_WIZARD_H

#include <stdio.h>

#include "base.h"

// Sets *code to the process exit code (the agent's, or 1 / 0 when stopped early). Errors:
// "NotATerminal" when stdin or stdout is not a terminal.
Err wizard_run(int *code);

// `saetta download --list`: this Mac and the models the guided start lists, as one JSON line on out.
Err wizard_list_json(FILE *out);

#endif
