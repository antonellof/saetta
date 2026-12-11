# Saetta.app

Saetta.app is a Mac app for everything the `saetta` command does around the engine: it runs the server, downloads and manages models, shows the monitor, and runs coding agents in its window. It sits beside the command line. Both use the same server and the same files, so a server started in a terminal shows up in the app and the other way round.

It needs macOS 26 or later. This is the first version: build it from source (below); a signed download comes with a later release.

## What it does

- **Server.** Start, stop and switch the model. The app runs `saetta serve <pack>` and keeps it up until you stop it; agents that come and go do not stop it. After a crash it starts the server again (after 5, 10 and 20 s, at most three times). It asks for the context `saetta start` would ask for with that pack (1M tokens for Qwen4-35B-A3B, Inkling 2 Mini and DeepSeek-V4.1-Flash), and the server lowers it to what this Mac's memory holds. The server log is `~/Library/Logs/saetta/serve-app.log`.
- **Models.** Every model saetta runs, in three groups: on this Mac, to download, and does not fit this Mac. Downloads show their progress in the row; stopping one keeps the files fetched so far, and downloading again resumes them. A pack you remove goes to the Trash. The conversations saved on disk are listed per model, with a button to clear them.
- **Monitor.** The same data as `saetta monitor`: answer speed, GPU load and memory over the last two minutes, swap and thermal state, recent requests (prompt, reused tokens, time to the first token, reading and answering speed), and the conversations the server keeps.
- **Agents.** Saetta Code, pi and Claude Code run in the app's window: you type, and you see the agent's answer, its thinking and its tool calls with their output as they happen. You can steer a working Saetta Code or pi, and stop any of them. opencode, and any agent when you choose so, opens in your terminal app (Terminal, iTerm or Ghostty). The Agents page also lists the agents started from a terminal that use the same server. When a session finishes its turn while you are elsewhere, a notification says so.
- **Menu bar.** The bolt shows the engine's state: idle, reading a prompt, answering, or stopped. Its window shows the speed, the model and the sessions, with buttons for the server and the app.

## How agents connect

Each session runs `saetta start <agent> --join` in its folder, with the agent's own non-interactive protocol:

| agent | in the app | protocol |
|---|---|---|
| Saetta Code | native | `saetta code --mode rpc` ([RPC mode](print-json-rpc.md#rpc-mode)) |
| pi | native | `pi --mode rpc` (the same protocol) |
| Claude Code | native | `claude -p --input-format stream-json --output-format stream-json` |
| opencode | terminal | its own interface |

`--join` makes `saetta start` use the running server and never start a second one; with no server it stops. Joining, the agent is told the model and the context of the server it joined. Agents keep their own settings: `saetta start` does not edit them ([Claude Code](claude-code.md#what-saetta-start-sets), [pi](pi.md), [opencode](opencode.md)).

Claude Code in the app runs in its print mode, which cannot ask permission questions: a tool that would need approval is refused. The New Session sheet sets its permission mode instead (refuse, accept file edits, or allow everything: Claude Code's `--permission-mode`), or open it in your terminal to be asked as usual.

## Settings

| setting | what it sets |
|---|---|
| Port | the server's port (8080) |
| Context | `SAETTA_CTX`; default: what `saetta start` asks for with the pack |
| Conversations kept | `SAETTA_CONVERSATIONS` (4, up to 8): sessions beyond it read their whole prompt again on each turn |
| Batched decoding | `SAETTA_BATCH` |
| DSpark drafter | `--dspark` (Inkling 2 Mini) |
| Open Saetta at login | a login item |
| Stop the server when Saetta quits | off by default: the server is shared with the terminal |
| Terminal for agents | Terminal, iTerm or Ghostty |

Changes to the server's settings apply the next time it starts. The server listens on 127.0.0.1 only.

## Updates

Settings, Updates checks the latest GitHub release. When it is newer, the app downloads its DMG, checks it against the SHA-256 published with the release, and opens it for you to drag the new app over the old one. The `saetta` command inside the app is the one of the same release; `saetta update` updates the one in `~/.local/bin`.

## Build from source

Needs Xcode (the SwiftUI macros come with it, not with the Command Line Tools):

```sh
make app         # build/Saetta.app, with build/bin/saetta inside
make app-test    # the app's tests, including a run of the real binary
make app-dmg     # build/Saetta.dmg and its .sha256
```

`SAETTA_SIGN_ID="Developer ID Application: ..."` signs with the hardened runtime; with `SAETTA_NOTARY_PROFILE` (a profile saved with `xcrun notarytool store-credentials`), `make app-dmg` also notarizes the DMG and staples it. Without a signing identity the app is signed ad hoc: it runs on the Mac that built it, and elsewhere macOS asks before opening it.

The app is SwiftUI with no third-party code. It drives the `saetta` binary in `Saetta.app/Contents/Helpers` and reads `~/.saetta/run`; it never writes the server's files itself.
