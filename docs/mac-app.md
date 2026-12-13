# Saetta.app

Saetta.app is a Mac app for everything the `saetta` command does around the engine: it runs the server, downloads and manages models, shows the monitor, and runs coding agents in its window. It sits beside the command line. Both use the same server and the same files, so a server started in a terminal shows up in the app and the other way round.

![Saetta.app: a project with three agent sessions and a terminal; pi on Inkling 2 Mini adds a function to stats.py, a terminal split beside it runs the change, and Changes shows the diff](../web/assets/app/session.webp)

## Install

```sh
curl -fsSL https://saetta.dev/install.sh | sh -s -- --app
```

installs the `saetta` command and Saetta.app (into /Applications, or ~/Applications when that is not writable). Or download [Saetta.dmg](https://saetta.dev/download/mac) from the latest release and drag the app to Applications. The app carries its own `saetta` binary, so it works without the command installed. It needs an Apple Silicon Mac and macOS 26 or later.

The DMG is signed with a Developer ID and notarized by Apple, so it opens like any other Mac app. To build it yourself, see below.

## What it does

- **Quick setup.** On first launch a short setup walks through five steps: what this Mac can run (chip, memory, free disk, how many models fit); a model to download, with the recommended one first; the one you choose (once downloaded) is the server's default until you load another model; the coding agents, with the one the start panel opens on, Claude Code's approval mode, Saetta Code's trust preset, and each missing agent's official installer to run in your terminal; a few settings (notifications, open at login, stop the server on quit, updates, terminal app); then the server started and the new-session sheet, to pick a project folder. Every step can be skipped; closing the setup in any way counts as done. Open it again from Saetta > Quick Setup.
- **Server.** Start, stop and switch the model. The app runs `saetta serve <pack>` and keeps it up until you stop it; agents that come and go do not stop it. After a crash it starts the server again (after 5, 10 and 20 s, at most three times). It asks for the context `saetta start` would ask for with that pack (1M tokens for Qwen4-35B-A3B, Inkling 2 Mini and DeepSeek-V4.1-Flash), and the server lowers it to what this Mac's memory holds. The server log is `~/Library/Logs/saetta/serve-app.log`.
- **Models.** Every model saetta runs, as cards in three groups: on this Mac, to download, and does not fit this Mac (folded). Each card shows the model's description, its size, the memory it needs, its context and the conversations saved for it. The running model and the default one are marked; the others have Run, or Switch while a server runs (it asks first when agents are connected), and Make Default. The ⋯ menu shows the pack in Finder, clears its saved conversations, or moves it to the Trash. Downloads show their progress in the card; stopping one keeps the files fetched so far, and the next download resumes them.
- **Monitor.** The same data as `saetta monitor`: answer speed, GPU load and memory over the last two minutes, swap and thermal state, recent requests (prompt, reused tokens, time to the first token, reading and answering speed), and the conversations the server keeps.
- **Agents.** The Agents page starts an agent from one box, as a coding agent's new-task box does: pick the agent at the top, the project folder in the box (recent folders in its menu and below the box), type what it should do or leave it empty, and Start (or Command-Return). With no model running, Start starts the server with the default model and opens the session when the model is loaded; the page says what Start will do before you press it. Run it in your terminal instead, below the box, shows the command in full (`cd` to the folder, then `saetta start <agent>`, new or continuing the last conversation with `-- --continue`), with Copy and Open (Terminal, iTerm or Ghostty). opencode only runs in the terminal, so its command is the main card. An agent that is not installed shows its official install command. Below are the sessions running on the server: the ones in this window, and the ones started from a terminal with their folder. A window session joins the server; Saetta Code also joins a Saetta Code that holds the model in its own process, and shares it.
- **Projects, tabs and terminals.** The sidebar lists each project folder with its sessions and terminals under it; + on a project starts another agent or a terminal there. A project shows its sessions and terminals as tabs. Split Right (⌘D, or right-click a tab) puts a tab in a pane beside it, so an agent and a terminal, or two agents, sit side by side; each pane has its own tabs and + button, and closing a pane moves its tabs to the one beside it. A terminal (⌃`) is your login shell in the project's folder, with colors and full-screen programs; it keeps running while you switch tabs or projects, and ends when you close its tab or quit. The Files, Changes and GitHub panel and the editor belong to the project.
- **A session.** Saetta Code, pi and Claude Code run in the window like the agent in a terminal, with more room:
  - the answer as formatted text, with code blocks you can copy;
  - each run of tool calls folded into one line ("Read 2 files, edited main.c, ran a command") that opens to every call: an edit shows its diff, a command its output;
  - "Thinking" while the model reasons, then "Thought for 4s", open to read it;
  - the composer: Return sends, and while the agent works it steers Saetta Code and pi (read at its next step). `!command` runs a shell command in the folder, as in the terminal, and its output goes into the conversation. `/` lists the session commands (`/compact`, `/new`, `/terminal`, `/changes`). Up arrow recalls what you sent. Escape stops the turn, also while you type. The paperclip attaches images (or paste them with ⌘V, or drop them on the composer): the app keeps a copy in `~/.saetta/attachments` and gives the agent its path. saetta's models read text only, so the agent uses the file with its tools; a pi session switched to a model that reads images also gets the image itself. A session takes its name from its first task; Rename (right-click it in the sidebar or its tab, or the ⋯ menu) changes it; Settings, Chat, Fonts picks the interface font (the system's, SF Mono, SF Pro Rounded or New York, for the sidebar, pages, side panels, menu bar and Settings), the conversation's font (the system's by default) and the code font for code, tool output, diffs and the editor (SF Mono by default), with a preview;
  - under it the model, the thinking effort (Saetta Code and pi) and the context used; click the context for its details: how full the window is and how much is free, the conversation's messages and tool calls, the session's tokens (read anew, reused, written), the model's window, and the server's largest context, kept conversations and last request's reuse, with Compact. The model menu switches this session among its models (Saetta Code and pi: the loaded model and the providers of your models.json) or the server's local model, for every agent: after asking, the app stops its sessions, loads the new model and continues their conversations on it;
  - Files, on the right (⌥⌘I, then Files; or `/files`): the project's tree, folders first, read as you open them. Files git ignores are dimmed; a changed file shows its status letter and a folder holding changes a dot. Go to file (⌘P) searches every file by name. Clicking a file opens it in a tab beside the conversation: code in an editor with line numbers, syntax colors, find (⌘F) and undo, saved with ⌘S in the encoding it was read in; Markdown as a page or its source; images shown. Binary files and files over 4 MB open in their default app instead. When the agent changes an open file, the tab reloads; if you have edits there too, it says so and offers Reload or Keep Mine. Closing a tab or quitting with unsaved edits asks first. Sessions in the same folder share the tabs;
  - Changes, also on the right: the project's Git state, refreshed as the agent edits. It shows the branch, how far it is ahead of or behind its upstream, and the last commit. Files come in groups: conflicts (during a merge: git's combined diff, numbered on the merged result, with the conflict markers marked; for a file deleted or added on one side, which side did what and the copy in the folder), staged, changes (unstaged) and untracked. Each file has its status letter and a diffstat bar. The selected file's diff has old and new line numbers. The app only reads; it never stages, commits or reverts;
  - GitHub, also on the right (⌥⌘G or `/github`): the pull requests and issues of the folder's GitHub repository, read through the GitHub CLI with your own sign-in (`gh auth login`; the app keeps no token). The branch the agent works on shows first, with its pull request or a button to create one (the branch is pushed to origin first, so the pull request has every commit; the default branch is never pushed). Lists filter by state and by title, number, author or label. A pull request's page shows its checks, files with their diffs, description and conversation; from there you comment, approve or request changes, merge (squash, merge commit or rebase, after a confirmation), close, reopen, mark a draft ready, or check its branch out in the folder. An issue's page lets you comment, close as completed or not planned, and reopen. Ask Agent to Fix (issues) or Ask Agent to Review (pull requests) puts the item in the composer for you to read and send;
  - Continue in Terminal App (⋯ menu): ends the session in the window and opens the same conversation in your terminal app (`--session` for Saetta Code and pi, `--resume` for Claude Code). A session that ended can also resume in the window.

  When a session finishes its turn while you are elsewhere, a notification says so.
- **Menu bar.** The bolt shows the engine's state: idle, reading a prompt, answering, or stopped. Its window shows the speed, the model and the sessions, with buttons for the server and the app.

## How agents connect

Each session in the window runs `saetta start <agent> --join` in its folder, with the agent's own non-interactive protocol (a session in your terminal runs the command the page shows):

| agent | in the app | protocol |
|---|---|---|
| Saetta Code | native | `saetta code --mode rpc` ([RPC mode](print-json-rpc.md#rpc-mode)) |
| pi | native | `pi --mode rpc` (the same protocol) |
| Claude Code | native | `claude -p --input-format stream-json --output-format stream-json` |
| opencode | terminal | its own interface |

`--join` makes `saetta start` use the running model and never start one: the server, or for Saetta Code a Saetta Code that holds the model in its own process (it shares it). With neither it stops. Joining, the agent is told the model and the context of the server it joined. Agents keep their own settings: `saetta start` does not edit them ([Claude Code](claude-code.md#what-saetta-start-sets), [pi](pi.md), [opencode](opencode.md)).

Claude Code in the window asks before a tool that needs approval, as in the terminal: the session shows what it wants to run or the edit it wants to make, with Deny, Allow, and Allow for This Session (the rule Claude Code suggests, or accepting file edits, until the session ends). The app passes `--permission-prompt-tool stdio`, so the questions come to the window over the same pipe. The sidebar says Needs your approval, and a notification tells you when you are not looking. The start panel can ask less: allow file edits without asking (commands still ask), or allow everything (Claude Code's `--permission-mode`). Stopping the turn denies what is still asked.

## Settings

Settings (⌘,) has six panes.

| pane | setting | what it does |
|---|---|---|
| General | Open Saetta at login | a login item |
| | Stop the server when Saetta quits | off by default: the server is shared with the terminal |
| | Ask before quitting while an agent is working | on by default; the alert's "Don't ask again" turns it off |
| | Open them in | the terminal for agents you run there: Terminal, iTerm or Ghostty |
| | Dock badge | counts sessions that finished while you were away; looking at the session clears it |
| Agents | Start panel opens on | the agent the start panel shows first (it then remembers the last one) |
| | Default arguments, per agent | added to every start of that agent, in the window and in the terminal command, e.g. `--thinking high` for Saetta Code; quoted as in a shell |
| | Trust new projects (Saetta Code) | presets `--approve`: load the project's AGENTS.md, skills and MCP servers |
| | Tools that need approval (Claude Code) | Ask (the default), Allow file edits or Allow all (`--permission-mode`), for sessions in the window |
| Chat | Size, Width | the conversation's text size and column width |
| | Tool calls | open while they run then folded, always folded, or always open |
| | Show thinking open, Scroll to the latest output | |
| Notifications | An agent finishes its turn, asks for your approval, A session ends | each can be turned off |
| | Only when I am not looking at that session | on by default |
| | Sound | Default, None or a system sound; Send a Test Notification shows one |
| Server | Port | the server's port (8080) |
| | Context | `SAETTA_CTX`; default: what `saetta start` asks for with the pack |
| | Conversations kept | `SAETTA_CONVERSATIONS` (4, up to 8): sessions beyond it read their whole prompt again on each turn |
| | Batched decoding | `SAETTA_BATCH` |
| | DSpark drafter | `--dspark` (Inkling 2 Mini) |
| Updates | Check for updates when Saetta opens | on by default; a newer release posts a notification |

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
