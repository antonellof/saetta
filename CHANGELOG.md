# Changelog

All notable changes to saetta and Saetta Code (`saetta code`), newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions are saetta's.

## [Unreleased]

## [0.44.1] - 2026-12-14

### Added

- Saetta.app: the Server screen has a Stop button for a Saetta Code running the model in its own process and for each agent started in a terminal. Start Server offers to stop that Saetta Code first instead of failing.

### Fixed

- Saetta.app: a crash when dragging the divider of the panel on the right (or the sidebar's) in a project: the width it reported changed during the layout pass and hid or showed a column in that same pass.
- Saetta.app: the Server screen no longer shows a "Server" header under its title, or the same message twice when the server cannot start.

## [0.44.0] - 2026-12-14

### Added

- Batched decoding for Inkling 2 Mini: the replies of up to 4 requests that arrive together decode in one pass on the GPU, as Qwen4-35B-A3B's do (on by default; `SAETTA_BATCH=0` turns it off). A batched reply computes the same bits as the request answered alone. Four recorded pi sessions run at once on one server finished in 228.3 s instead of 243.9 s, with turns 18% faster on average.

### Fixed

- Saetta.app on smaller screens: a project's columns no longer push the sidebar and the Files, Changes and GitHub panel out of the window. A narrow window hides the panel first, then the sidebar, and shows them again as it widens; the sidebar's button still shows it, taking its room from the panes. Panes need 300 points instead of 520 (the composer drops the effort and context labels when narrow), and the editor 300 instead of 420.
- Saetta.app: Monitor's "No server running" sits in the middle of the page.
- Saetta.app crashed when a split divider was dragged while an agent worked (seen on an M2 Pro, macOS 26.7): the menu bar icon changed inside the window's layout. The menu bar item is now AppKit's and changes its icon outside layout.

## [0.43.0] - 2026-12-13

### Added

- Saetta.app:
  - projects, tabs and terminals: the sidebar lists each project folder with its sessions and terminals; a project shows them as tabs, and Split Right (⌘D) puts a tab in a pane beside it, so an agent and a terminal or two agents sit side by side. A terminal (⌃`) is your login shell in the project's folder, inside the window (SwiftTerm), and keeps running while you switch tabs;
  - each session shows its agent's icon, takes its name from its first task, and can be renamed (right-click it in the sidebar, or the session's ⋯ menu);
  - attach images to a message with the paperclip, ⌘V or a drop. The app keeps a copy in `~/.saetta/attachments` and gives the agent its path; saetta's models read text only, so the agent uses the file with its tools, and a pi session on a model that reads images also gets the image itself;
  - Settings, Chat, Fonts: the interface font (system, SF Mono, SF Pro Rounded or New York), the conversation's font and the code font (SF Mono by default), with a preview;
  - Monitor draws smooth graphs: live answer speed, GPU and memory, and per request the answer speed, prompt reading speed and time to first token, with the value under the pointer;
  - once the server is up, its page offers a button per agent to start a session; New Session at the top of the sidebar's sessions and in the menu bar, and a Settings button at the foot of the sidebar.

### Changed

- `Saetta.dmg` is signed with a Developer ID and notarized by Apple: it opens without Open Anyway.

### Fixed

- `saetta serve <pack>` starts with the context `saetta start` uses (1M tokens on Qwen4-35B-A3B, Inkling 2 Mini and DeepSeek-V4.1-Flash, 200K on the others, lowered to what the Mac's memory holds) instead of 32K, which Claude Code's first prompt (about 27K tokens) filled until it stopped with "Autocompact is thrashing". `--ctx N` sets it, as `SAETTA_CTX` does.
- An agent started by `saetta start` ends when the launcher gets SIGTERM or the program that started it exits: quitting or force-quitting Saetta.app no longer leaves Claude Code running in the background.
- Saetta.app shows token counts as 4.4K, 30K and 1.0M, without the locale's thousands grouping ("4.623 of 1.0M" read as four and a bit).
- Saetta.app: Claude Code and pi failed to start ("not installed or not on PATH") when their folder, such as `~/.local/bin`, is added to PATH in `~/.zshrc`, which the app's login shell does not read. The app now adds the agents' usual install folders to the PATH of everything it starts.

## [0.42.0] - 2026-12-12

### Added

- **Saetta.app**, a native Mac app for the engine and your coding agents, as a release download (`Saetta.dmg`) and through the installer: `curl -fsSL https://saetta.dev/install.sh | sh -s -- --app`. It carries its own `saetta` binary. In one window:
  - the server: start, stop (asking first when agents use it) and switch the model, restarted after a crash;
  - Models: what runs and what is the default, what fits this Mac, downloads that resume, the conversations saved per model;
  - Monitor: answer speed, GPU, memory, every request and the conversations the server keeps;
  - sessions of Saetta Code, Claude Code and pi side by side on the one server (opencode opens in your terminal), with formatted answers, folded tool calls with their diffs and output, approval cards for Claude Code, steering, `!command`, context details and a per-session model menu;
  - beside each session: the project's files and an editor, the Git changes with diffs, and the repository's pull requests and issues through the GitHub CLI (comment, review, merge, check out, or hand one to the agent);
  - a quick setup on first launch (model, agents, settings), notifications when a turn ends, and a menu bar item.
- `install.sh --app` (or `SAETTA_APP=1`) also installs Saetta.app, checked against its SHA-256.

### Fixed

- A second Saetta Code started with `--lora-modules` (`saetta start code --pack inkling --lora-modules inkling-pi=inkling-pi`) joins a first one that loaded the same adapters, instead of being refused with "one model runs at a time". One that asks for an adapter the first did not load is still refused, and the message now names the adapters the first has.

## [0.41.10] - 2026-12-11

### Added

- `--dspark` on `saetta start`, `saetta serve` and `saetta code` turns on Inkling 2 Mini's DSpark drafter (`saetta download inkling-dspark`), as `SAETTA_DSPARK=1` does: `saetta start code --pack inkling --dspark`.

## [0.41.9] - 2026-12-11

### Fixed

- `saetta` (the guided start) lists every model saetta downloads: Ornith-1.5 (122B and 35B-A3B) and Inkling 2 Mini were missing, even when downloaded. It also lists any other pack in the models folder of a model saetta runs, as a local folder.

### Changed

- The guided start's model list has three sections: on this Mac (downloaded and fitting), to download (best first), and does not fit (greyed out). The cursor starts on the last model and the last coding agent started, marked "last used". Long names no longer run into the next column.

## [0.41.8] - 2026-12-10

### Fixed

- A reply whose reasoning falls into a word-for-word loop no longer ends there: the engine closes the reasoning, as at a thinking budget, and the model goes on to its answer and tool calls. Qwen4-35B-A3B could loop on lines like "OK. Let me go. Making the calls." until the loop stop ended the reply with no call.
- Saetta Code no longer compacts after a reply the loop stop ended. The engine marks such a reply and Saetta Code shows it as an error ("The model repeated the same block of text word for word"). Before, it read the stop as a truncated reply and compacted, at any context size, which threw away the files the model had just read.

### Changed

- `saetta monitor` and `/monitor` have a new layout: decode and prefill speed as large figures over their last two minutes, the Mac's GPU load and memory beside them, and tabs for recent requests (tokens per request, the last request, the best speeds, the totals), conversations, hardware and the server log, with a status line at the bottom. Tab goes to the next tab, `h` opens hardware, and `saetta monitor --once --hardware` prints that tab. The layout follows Basalt's web UI (github.com/jesdga95/basalt).

## [0.41.7] - 2026-12-10

### Added

- Saetta Code's `compaction.thresholdTokens` setting starts automatic compaction at a fixed context size when that is below the window less `reserveTokens` (0, the default: off, compaction near the window as before). `compaction.modelOverrides` sets it per model, for example `"saetta/qwen4-35b-a3b": {"thresholdTokens": 65536}` to compact Qwen4-35B-A3B at 64K tokens instead of near its 1M window. `/context` shows where compaction starts.

## [0.41.6] - 2026-12-10

### Fixed

- Saetta Code's repetition guard from 0.41.5 never fired: it dropped the stored answer on an identical turn, so the count of identical turns never passed 1 (a session on Qwen4-35B-A3B still ran 3 and 4 identical calls in a row). It now stops the run at `SAETTA_REPEAT_LIMIT` identical turns as documented, and `SAETTA_REPEAT_LIMIT=0` turns it off (0 was read as 2).
- Qwen4-35B-A3B no longer falls into a loop of one tool call in long Saetta Code sessions. Saetta Code skipped the reasoning after successful tool results on every model; on Qwen4 the history then held hundreds of replies without reasoning, the model stopped reasoning even when allowed to, and from about 100K tokens it re-ran one command for good (111 times in one session). Replayed on a fresh server, the same prompt re-ran it 13 times out of 13, whatever the sampling: the loop is in the conversation, not in the engine or its 1M context. Two changes: the shorter reasoning (`SAETTA_EFFORT=auto`) is now on by default only for Qwen3.8-Flash-Next, where it was measured, and every other model reasons on every turn (`SAETTA_EFFORT=auto` still asks for it); and a tool call that repeats, word for word and with the same output, one made since your last message gets a note on its result that it already ran, with full reasoning on the next turn. On the replayed prompt the model then reasoned and took a different step 3 times out of 3.

## [0.41.5] - 2026-12-07

### Added

- Saetta Code stops a reply that repeats itself across turns. The existing loop stop (`SAETTA_LOOP_STOP`) only catches a runaway **within one reply** (a long block written several times in a row). A small model can instead emit the same short answer: one identical tool call, or the same text, **every turn**, feeding the identical output back into the next request until the session ran hundreds of turns without progress (a Saetta Code session on Qwen4-35B-A3B re-emitted one `sed` command 111 times in a row). Saetta Code now compares each answer to the previous one; if the model emits the same tool calls (or the same text) for `SAETTA_REPEAT_LIMIT` turns in a row (default 2), the run ends and each tool call is reported unexecuted with a note to change course, instead of the same fixed point being fed back in. `SAETTA_REPEAT_LIMIT=0` turns the guard off, and a larger value tolerates more identical turns before stopping.

### Fixed

- Qwen4-35B-A3B no longer repeats itself in long agent sessions. Its model card sets, with thinking off, temperature 0.7, top_p 0.8, top_k 20 and `presence_penalty` 1.5, there "to reduce endless repetition"; saetta used the thinking settings in every mode and applied no penalty, so a long reply looped. Now every decode path lowers the logit of a token the reply has already written n times by `presence + frequency * n` before the token rule sees it (OpenAI's `presence_penalty` and `frequency_penalty`, -2 to 2, counted over the reply's own tokens, as in vLLM and Strata), and Qwen4 takes its card's values for the sampling fields a request leaves out, by thinking mode. A greedy request (temperature 0) gets no default penalty; other models are unchanged. The 0.41.3 word-for-word loop stop stays for a runaway reply.

### Added

- A reply caught in a loop ends: when its newest 1,024 tokens or more are one block written 4 times or more, word for word, the engine stops it there (finish reason `length`) instead of running to `max_tokens`. A Saetta Code session at 778K tokens of Qwen4-35B-A3B wrote the same 740-token block 35 times, 32,768 tokens in 5.6 minutes; it now ends at 9,152 tokens. No other long reply in the saved sessions trips it. `SAETTA_LOOP_STOP=0` turns it off.

## [0.41.2] - 2026-12-07

### Fixed

- Saetta Code no longer leaks GPU memory as the context grows. Each time a conversation's KV cache grew, the old one stayed allocated: with Qwen4-35B-A3B and a 1M context, a long task reached 186 GB at 458K tokens, froze the Mac and was killed by macOS. The same task now reaches 831K tokens at 38 GB. HTTP clients on a kept-alive connection were exposed too.

### Changed

- A conversation never grows past this Mac's memory (RAM less 8 GB, the rule the context is sized by at load). Where it would, idle conversations are emptied first, and else the request reports a full context ("the prompt is too long", HTTP 400), which Saetta Code, pi and Claude Code answer by compacting and retrying.

## [0.41.1] - 2026-12-06

### Changed

- README and site: the performance section no longer compares with a published run on other hardware. No change to the program.

## [0.41.0] - 2026-12-05

### Added

- Batched decode: with Qwen4-35B-A3B, requests that arrive together decode in one pass on the GPU, up to 4 (or `SAETTA_CONVERSATIONS` when lower), each with its own sampling, stop strings, grammar and stream, and each drafting a token with the MTP head; a request decoding alone keeps the full speculative decoding. 4 requests at once over HTTP answer at 213 tokens/s together on an M5 Max, where 0.40 answered them one after another at 152, and the fourth's first token comes at 1.3 s instead of 5.6 s. Greedy output is the same as answered alone, except where two tokens are nearly tied. `SAETTA_BATCH=0` turns it off; `SAETTA_BATCH=1` turns it on for Qwen3.8-Flash-Next too, not yet checked there. In-process callers (Saetta Code sessions sharing a model, subagents) go through the same engine path.

### Changed

- `saetta serve` answers each connection on its own thread (up to 32 at once); the engine still reads one prompt at a time. `SAETTA_SERVE_SERIAL=1` keeps the previous one-connection-at-a-time loop.

### Fixed

- Loading a model a second time in the same process no longer crashes (the requantization buffer of the first load was reused).

## [0.40.0] - 2026-12-05

### Added

- Saetta Code: `/goal <condition>` keeps the agent working until the condition is met. After each run the model checks the conversation in a separate request (met, not met yet, impossible) and a "not met" starts another run with the reason; the goal's runs may use subagents, at the agent's choice. `/goal` shows it, `/goal clear` stops it.
- Saetta Code: plan mode. `/plan` (or `/plan <prompt>`) limits a run to read-only tools and a `submit_plan` tool; the plan is shown, saved in `~/.saetta/plans/`, and you approve it (the agent implements it) or keep planning.

### Changed

- `saetta start` and Saetta Code without a pack named start on the model you used last (recorded in `~/.saetta/last-pack` at each load and `/model` switch), when it is still downloaded and fits this Mac; else Qwen4-35B-A3B when downloaded, else the first that fits as before.
- Inkling 2 Mini and DeepSeek-V4.1-Flash ask for their full 1M-token context by default too, as Qwen4-35B-A3B does; the server lowers it to what this Mac's memory holds.

## [0.39.0] - 2026-12-04

### Added

- Qwen4-35B-A3B answers with a draft head. `saetta download qwen4-35b` now also fetches its MTP head (0.5 GB: only the `mtp.*` tensors of mlx-community's Qwen4-35B-A3B-oQ4e-mtp conversion, read by HTTP range and checked by SHA-256) into `mtp.safetensors` in the pack folder, and the engine drafts with it. Run `saetta download qwen4-35b` again to add it to a pack downloaded with 0.38.0. Greedy output is unchanged; `SAETTA_MTP=0` turns the head off.

### Changed

- Qwen4-35B-A3B is the default model from 48 GB of memory: `saetta download` with no name, the first-run choice and `saetta start` without `--pack` pick it (the last when it is downloaded). Qwen3.8-Flash-Next Coder was the default from 96 GB.
- With Qwen4-35B-A3B, `saetta start` and Saetta Code ask for a 1M-token context (1,048,576) unless `--ctx` or `SAETTA_CTX` sets one; the server lowers it to what this Mac's memory holds, and Claude Code, pi and opencode are told the context served. Other packs keep 204,800.

## [0.38.0] - 2026-12-04

### Added

- Qwen4-35B-A3B (Qwen, Apache-2.0): a mixture of 256 experts with 8 active per token (about 3B), the architecture of Qwen3.8-Flash-Next at a smaller size. `saetta download qwen4-35b` fetches mlx-community's 4-bit text-only pack (31 GB; Macs with 48 GB or more), then `saetta start code --pack qwen4-35b`. Context up to 1M tokens where memory allows. Its chat format: reasoning effort `xhigh`, `high` (default), `low` or `off`, tool results in their own turn. First version: prompt lookup speeds up answers; this pack has no draft head, and its 4-bit layout (groups of 64) does not use the kernels tuned for the Coder pack yet.
- Experiment switches, off by default: `SAETTA_POINTS=generic` (the server keeps only the checkpoints a server blind to the conversation's structure would), `SAETTA_ROOM_GB` (caps the GPU memory conversations may take, so evictions follow memory as on a smaller Mac) and `SAETTA_FORK_POINT_HTTP=1` (Saetta Code sends the subagent fork point to a saetta server over plain HTTP too).

### Fixed

- Claude Code requests with thinking disabled no longer carry a reasoning effort to the chat template.

## [0.37.0] - 2026-12-03

### Added

- The server keeps the start that new sessions share. After a session's first request, `saetta serve` (and `saetta start` for Claude Code, pi and opencode) saves the first message, when it is the system prompt with the tool definitions, as a state of its own in `~/.saetta/state`. A new session of the same agent on a server that has not read it yet restores it instead of reading it: Claude Code's first request on a new server reads about 2,200 of its 19,500 tokens instead of all of them: its prompt took 2.6 s instead of 8.5 s on the Coder pack (median of 3). pi's and Saetta Code's starts (about 1,250 tokens) are too short to be saved.

## [0.36.0] - 2026-12-02

### Added

- The server keeps its conversations across restarts. `saetta serve` (and `saetta start` for Claude Code, pi and opencode) saves a conversation's state to `~/.saetta/state`, as Saetta Code does: when a reply ends without a tool call, 30 s after a reply that ended in one if nothing else came (`SAETTA_STATE_IDLE`), and when the server is stopped. A server started again, or an agent resumed on a new server, continues from the saved state and reads only the new messages. Saetta Code and the server read each other's states; `SAETTA_STATE=0` turns it off.
- `saetta state` lists the conversations saved on disk by model, with their size and last use; `saetta state clear [<pack>]` removes them.

### Changed

- Stopping the server (`saetta stop`, Ctrl+C, SIGTERM) ends the request in progress, saves the conversations, then exits, within 10 s (`SAETTA_STATE_EXIT_S`); a second Ctrl+C exits at once.

### Fixed

- Pasting into the inputs of `/model`'s "Add an OpenAI-compatible model" and edit steps (provider name, base URL, API key, model ids) and into the selectors' search fields: the paste was dropped. Line breaks in a paste are removed and a tab becomes four spaces, as in pi.

## [0.35.0] - 2026-12-02

### Added

- `/context` in Saetta Code: what fills the context window, as a bar and a table. The system prompt, context files (AGENTS.md, CLAUDE.md), skills and tool definitions, then the conversation by kind: your messages, replies, thinking, files read, code written, commands and their output, other tools and summaries, each with its tokens and share of the window, then the free space and where auto-compaction starts. Once a reply has reported its usage, the total is the one the footer shows; the split, and the total before that, are estimated at about 4 characters a token.

## [0.34.0] - 2026-12-02

### Added

- Saetta Code installs pi packages: `saetta code install | remove | update | list` with npm, git and local sources, into the folders pi uses, so pi and Saetta Code share them. Packages bring skills, prompt templates and themes; pi's TypeScript extensions are listed but not run. A package's `saetta-plugin.json` can also declare MCP servers, which run from the package's folder; `/mcp` saves changes to them as overrides in `mcp.json`.
- Prompt templates as in pi: `/name args` expands a Markdown file from `prompts/`, `.pi/prompts/`, settings or a package, with `$1`, `$@` and `${N:-default}`; `--prompt-template` and `--no-prompt-templates`.
- pi theme files (JSON with hex, OKLCH or OKHSL colors) in `/theme`.

### Fixed

- The model list shows a LoRA adapter after the pack it runs on, not at the end.

## [0.33.0] - 2026-12-01

### Added

- Ternary Bonsai 2.5 27B, prism-ml's Qwen3.8-27B trained to ternary weights (Apache-2.0): `saetta download bonsai-27b` (8.6 GB, for Macs with 32 GB or more), then `saetta serve`, `saetta start` or Saetta Code as for the other packs, with its own model id (`ternary-bonsai-2.5-27b`). The pack is read in place: 2-bit weights with f16 scales, each linear's input turned by the signed block Hadamard transform the model was trained with, fused into the norms, SwiGLU and the GDN gated norm that produce it. The stock Qwen3.8 chat template (reasoning effort xhigh by default, medium, low) and tool calls; prompt lookup drafts. Checked layer by layer against a float64 reference of the pack's own function, with and without the M5's neural accelerators; greedy output with prompt-lookup drafting is the same token for token as without it. The pack's MTP draft head (a separate file) is not read yet. Scores are prism-ml's own: SWE-bench Verified 75.6 and Terminal-Bench 2.1 60.1, against 80.6 and 70.8 for Qwen3.8-27B in FP16.
- `saetta` reads a pack whose weights are one `model.safetensors` without an index file.

### Changed

- DeepSeek-V4.1-Flash reads prompts about 1.6x as fast (1.57x at 4K, 1.60x at 16K): the last 19 layers compute only the rows the answer and the next tokens need (each reads layer 20's compressed cache and its own 128-token window), and prompt attention stages each key block once for all 64 heads. The results are the same bits as before, so sessions and checkpoints are unchanged.

### Measured

- DeepSeek-V4.1-Flash Coder on an M5 Max: a prompt read at 1,226 tokens/s at 4K and 1,227 at 16K (783 and 767 before); the 15-turn agent session over HTTP in 132.7 s (173.6 s before; greedy, 3 runs after a warm-up, the same session).
- Ternary Bonsai 2.5 27B on an M5 Max (greedy, 3 runs): a 4,122-token prompt in 4.5 s (910 tokens/s), then 40.0 tokens/s; the 15-turn agent session over HTTP to `saetta serve` in 336.7 s. Details in docs/performance.md.

## [0.32.0] - 2026-12-01

### Added

- DeepSeek-V4.1-Flash as ISTA-DASLab's GSQ-RCO Coder pack (a 763B mixture of experts at about 2 bits, 192 of 384 experts kept for code; 72 GB of weights in memory, 96 GB Macs and up, plus a 111 GB Engram table read from the SSD by row): `saetta download deepseek-v41-coder` (190 GB of disk), then `saetta serve`, `saetta start` or Saetta Code as for the other packs. The GGUF is read in place; tool calls in DeepSeek's DSML format become OpenAI and Anthropic tool calls; reasoning effort defaults to 50 (the pack builder's setting). On an M5 Max: a 4K-token prompt in 5.2 s, a 16K one in 21.2 s, then about 36 tokens per second.
- DeepSeek-V4.1-Flash Coder in the setup: the setup wizard offers it on Macs with 96 GB or more, and `saetta start` serves it with its own model id and a context of up to 1M tokens.
- DeepSeek-V4.1-Flash keeps conversations as the other models do: a request that continues the previous one (its prompt, or its prompt and reply) reads only its new tokens; checkpoints at message starts let a fork, an edit or a retry restart where it leaves the history, and another conversation sharing the start (a second session with the same system prompt and tools) begins from a copy, with up to 4 conversations. When everything before the restart point was read as prompts of more than 32 new tokens each (a checkpoint a prompt read made at a message start, or the previous prompt's end) and more than 32 new tokens follow, the restart computes exactly what reading the whole prompt from the start computes (checked bit for bit, also past 16K tokens). Not in the other cases: a conversation that continues after a reply carries the reply as it was generated, token by token, and a follow-up of 32 tokens or fewer runs other expert kernels, so these differ in rounding from a fresh read of the same text. Each checkpoint holds a copy of the sliding-window rings and the compressor state (10.5 MB); the compressed caches grow with the context (6,400 bytes per token), and `saetta serve` sizes the context to the memory left beside the 72 GB of weights, without counting the Engram table, which stays on the SSD.
- LoRA adapters on Inkling 2 Mini at run time, as on Qwen3.8-27B: `saetta serve inkling --lora-modules name=path`, `saetta start code|pi --pack inkling --lora-modules ...` and `saetta code --pack inkling --lora-modules ...`; a request whose `model` is the adapter's name runs with it. Adapters on the attention projections (q, k, v, o), applied at every pass of the looped layers; the DSpark drafter stays the base model's. Checked layer by layer against the numpy reference with the adapter applied.
- `saetta download inkling-pi`: harness-hub's [pi adapter for Inkling 2 Mini](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted) (54 MB), served as `inkling-pi`. It was trained at reasoning effort high, the template's default, so `saetta start` does not turn thinking off for it as it does for the 27B pi adapter.

### Measured

- DeepSeek-V4.1-Flash Coder on an M5 Max, the 15-turn agent session over HTTP (greedy, 3 runs after a warm-up): 173.6 s, against 77.4 s for Qwen3.8-Flash-Next Coder; most of the difference is reading prompts. Details in docs/performance.md.
- Over HTTP to `saetta serve`, these fixes together on an M5 Max (greedy, 2 runs each): a 15-turn Coder session with restarts, a fork and a retry 109.6 s before, 82.8 s after (the same session token for token; the fork reads 10,411 prompt tokens instead of 59,222); the same session on the full pack 201.0 s before, 104.0 s after; Inkling 2 Mini driven by pi on an editing session 181.7 s before, 124.1 s after, with 1 request of 28 reading its prompt from 0 instead of 10 of 25. On the full pack and Inkling the answers differ between the two builds, so those sessions are not the same work.

### Changed

- The tokenizers use Unicode 16.0 character classes (were 15.1), as the Hugging Face `tokenizers` library does: text with characters assigned in Unicode 16 splits as the models were trained.

### Fixed

- Saetta Code's `/model` selector no longer tells you to use `/login`, a pi command Saetta Code does not have; its note now says what the list holds (the saetta packs on this Mac and your OpenAI-compatible providers) and where to add a provider.
- `saetta serve`: a fork or a retry of an earlier message over HTTP (pi, Saetta Code, opencode, Claude Code against the server) that goes to another conversation starts from the checkpoint where it leaves the history, copied from the conversation it leaves, which now keeps that checkpoint when it goes inactive. Before, it started from one of the three checkpoints kept by rule (the most recent, the last request's start, the oldest), often near the system prompt's end, and read the rest again.
- Inkling 2 Mini gets checkpoints at message boundaries in `saetta serve`, as the Qwen models have: a fork, an edit or a retry of an earlier message restarts at the latest checkpoint it shares with the conversation (a message start at least 1,024 tokens after the previous one, moved down to a multiple of 256, or where an earlier request started), and another conversation that shares the start (a second session with the same system prompt and tools, a fork over HTTP) begins from a copy of it, instead of reading the prompt from 0. A restart continues the conversation's own state at that point. Inkling's prompt chunks compute the same bits however a prompt is split as long as each chunk ends at a multiple of 256, so the server now ends them only there (besides a read's own start and end): a checkpoint made by a request's first read of its prompt (the system prompt and tools of a new session) holds exactly what reading those tokens from 0 computes. Each checkpoint holds a copy of the sliding-window rings and conv states (about 172 MB); with 4 conversations, the context fit sets aside up to 25 of them (4.3 GB) when memory allows, which shortens the longest context accordingly.
- `saetta serve`: when memory cannot hold the checkpoints' reserve even beside the smallest context (a 32 GB Mac with a large pack), the context is fitted without the reserve, as before checkpoints had one, instead of being held at 32,768 tokens with no reserve; checkpoints are then made while free memory allows.
- Inkling 2 Mini: a request whose history sends the previous reply back otherwise than it was generated (without its reasoning, as pi and most clients do) restarts at the end of the previous prompt instead of reading the whole prompt again. The prompt's restore point now keeps a copy of the sliding-window rings and conv states (about 170 MB per conversation). Two requests over HTTP, a 3,618-token prompt: the second read 3,617 tokens from the restore point in 102 ms, against 0 and 1,282 ms before, with the same answers.
- `saetta serve` with a pack that fills most of memory (the full Flash-Next pack on 128 GB): conversations get checkpoints again, inside the memory the context fit sets aside for them. The free-memory check they used never passed there, so a fork or a retry read its whole prompt again.

## [0.31.0] - 2026-11-29

### Added

- Saetta Code's MCP client opens a Streamable HTTP server's GET stream after initialize, as pi 1.5.2 does: the server's requests on it (`ping`, `roots/list`) are answered and its notifications (progress, log messages, `tools/list_changed`) handled. A 405 means the server has no stream; a stream that drops is reopened with `Last-Event-ID` after the server's `retry` delay or a backoff (1 s doubling to 30 s, 5 attempts in a row); an error not worth retrying (401, an expired session, another media type) leaves it closed. A POST's response stream that ends or breaks before the answer is resumed the same way when the server gave its events ids.
- Tools an MCP server adds or removes during a prompt (`tools/list_changed`) are declared to the model before its next request, with a system message in the session, as pi does, instead of from the next prompt on.

### Fixed

- Saetta Code ends an HTTP MCP server's session with a DELETE when it closes the connection; the DELETE was never sent.
- Per-turn effort: a tool call the model repeats word for word since your last message gets a turn with full reasoning, as a failed one does. A command that exits 0 but shows the same failure (a test printing mismatches) was otherwise run again and again with no reasoning in between; on the 30-task set, one task looped 202 times to the timeout. With the fix Saetta Code passes 30 of 30 in 450.9 s, against 741.7 s for pi 1.5.2 on the same engine and Coder pack (greedy, single runs).

## [0.30.0] - 2026-11-28

### Changed

- Faster prompt reading on Qwen3.8-Flash-Next, full pack and Coder: the routed experts' matrix multiplies of prompt chunks run on tensor operations held in registers (after MLX and oMLX; bit-identical results), their down outputs are kept in half precision and summed in f32, their gate and up read the token rows in place instead of from a gathered copy, and the Gated DeltaNet layers read a prompt chunk's inputs 8 tokens at a time. On an M5 Max with the full pack, the first token comes in 1.56 s on a 4K prompt instead of 1.90, 6.87 s on 16K instead of 8.43, 31.3 s on 64K instead of 39.0, 6.80 s on a first turn instead of 8.38 and 7.87 s on a 400-token edit instead of 9.76; the Coder pack gains the same 17 to 20 percent. `SAETTA_QN_OFF=1`, `SAETTA_ED_F32=1`, `SAETTA_GATHER=1` and `SAETTA_GDN_OLD=1` turn each change off.

## [0.29.0] - 2026-11-28

### Fixed

- Long prompts on the models with Gated DeltaNet layers: the layers' state decay is applied without rounding exp(g) to 32 bits, which, for the heads that keep their state over hundreds of thousands of tokens, pushed the state the same way at every token. On a 5,214-token prompt with Ornith-1.5-35B-A3B, the largest layer error against the reference fell from 1.6e-4 to 7.5e-6 while decoding and from 1.5e-4 to 1.3e-5 while reading the prompt. The kernel is the same for Qwen3.8-Flash-Next and Qwen3.8-27B, whose checks pass as before; their long prompts were not measured.
- Numbers in tool-call arguments of earlier turns are written into the prompt the way the chat template writes them (`1e3` as `1000.0`, as a server that parses the arguments does), not as the client spelled them.

### Added

- Ornith-1.5-35B-A3B (ornith-ai, MIT; a 35B mixture of experts on Qwen3.5, about 3B active), first version: `saetta download ornith-35b` (20 GB, from 32 GB of memory), served with its chat template (the Qwen3.5 one) and Qwen's XML tool calls. Ornith-1.5-122B: `saetta download ornith-122b` (70 GB, from 96 GB of memory), with its own template's spelling of tool arguments. Both checked layer by layer against a numpy reference built from the same weights, on a 24-token and a 5,214-token prompt each. Saetta Code's per-turn effort (`thinking_token_budget`) works on both. Not yet: the MTP head (these packs do not carry it), prompt attention on the M5's neural accelerators, and the message-boundary checkpoints, tool-call grammar, file feed and read-ahead of the Qwen3.8 models.

## [0.28.0] - 2026-11-28

### Changed

- Faster prompt reading on Qwen3.8-Flash-Next: the draft head's prompt pass computes only what decoding needs, attention-block selection uses a 4-pass radix select and scores its index on the M5's tensor units, the routed experts' gate, up and SwiGLU run as one kernel and the residual's down and inject projections as another, checkpoints copy the recurrent state on the GPU, each chunk's inputs are prepared on 8 threads, and the n-gram table is read into the file cache at start when the pack leaves 32 GB free. On an M5 Max with the full pack (single runs), the first token comes in 8.34 s on a 16K prompt (Strata 8.88), 38.2 s on 64K (Strata 39.8), 8.23 s on a first turn (Strata 9.07) and 9.57 s on a 400-token edit (Strata 10.25); a 4K prompt is a tie (1.97 against 1.90 s).
- Speculative decoding: a lookup draft the gate holds back now runs a draft-head round instead of a plain step, lookup windows are priced against the draft head's round by measured tokens per millisecond (after Strata's draft policy), and a verify chunk no longer saves the recurrent state after its last row. An agent edit through pi on the full pack took 90.8 s instead of 111.9 (median of 2 runs, the first change alone).
- Inkling 2 Mini reads prompts faster: experts in 128, 64, 32 and 16-row tiles on exact grids, embeddings on the GPU, the dense projections kept in f16 (1.29 GB more memory; `SAETTA_INK_F16=0` turns it off) and projections that share an input stacked into one multiply. A 4K prompt reads at 2,707 tokens/s instead of 2,362 (median of 5); Strata reads the same prompt at 2,602 with its correct 1,024-token chunks.

## [0.27.0] - 2026-11-28

### Added

- `SAETTA_EDIT_MATCH=1` (off by default) holds Saetta Code's edits to the files it knows: with the model in process (or another Saetta Code's), each request sends the files the session read, edited or wrote, as they are on disk (up to 256 KB each, 1 MB in all), and while the model writes an edit call for one of them, its `oldText` can only be text that occurs exactly once in that file, so the edit always finds its match. It runs on the tool-call grammar (`SAETTA_GRAMMAR`), which it turns on for those requests; the model's own token is kept whenever it is valid. Files the session has not touched are left free. On ten exact-edit tasks (blocks repeated word for word, trailing spaces, tab-aligned columns, CRLF, typographic quotes, a file past the first page of a read), the Coder pack made no failed edit with or without it, so there it changes nothing measurable (greedy; the seconds of those runs are not comparable, see the project's notes).
- The engine takes `thinking_token_budget` on chat requests (Qwen3.8 models): the reply may reason that many tokens, then the engine closes the reasoning and the model answers; 0 starts the answer with the reasoning closed, as a reply without reasoning reads in the history, so the next request reuses the cache.
- Per-turn effort, on by default (`SAETTA_EFFORT=off` turns it off): Saetta Code chooses the reasoning per turn, with the model in process: a turn that follows tool results which all succeeded answers without reasoning (`SAETTA_EFFORT_BUDGET` sets a budget instead), while the turn the user starts and every turn after a failed tool call reason in full. On 30 small coding tasks with the Coder pack the agent took 489.6 s instead of 818.6 greedy (the same 29 of 30 passed) and 414.9 s instead of 858.6 and 882.2 sampled, writing about half the tokens; the sampled run lost one task (29 of 30 against 30 of 30 in both baseline runs).

## [0.26.0] - 2026-11-27

### Added

- `SAETTA_GRAMMAR=1` (off by default) decodes tool calls under a grammar built from the request's tools, for Qwen3.8 models, in process and over HTTP: a call cannot open inside the reasoning, names one of the request's tools, gives every required argument, writes a typed argument as JSON of its type and holds nothing the parser would split; after the last call only another call or the end may follow. The model's own token is kept whenever the grammar allows it, so a greedy answer whose calls are already well formed comes out the same. On 30 small coding tasks with the Coder pack (Saetta Code and pi, greedy and sampled, 180 runs, measured on an earlier revision of the switch), it took the malformed calls from 17 to none and the tasks lost to them from 3 to none, at no measurable cost per token; the released revision, run again greedy, also gave no malformed call. It stays off by default because the seconds per task did not fall.

## [0.25.0] - 2026-11-27

### Added

- Subagents start where their parent's prompt leaves off. With `--subagents`, each of the agent's requests that reads 1,024 tokens or more keeps a checkpoint just before its answer, and a subagent (the parent's messages, then its task) copies the state there and reads only its task, even right after the parent read a long tool result. On a five-turn Coder session that hands out seven reads to subagents in three turns (greedy), the turns take 93.4 s instead of 107.6; in the turn whose three subagents follow a 5,000-token read, their first tokens come at 0.5, 2.1 and 3.8 s instead of 2.1, 5.4 and 8.7. Each such checkpoint costs the agent's request about 0.14 s; `SAETTA_FORK_POINT=0` stops asking for it.
- Sessions that share the model share their system prompt: when a request leaves another conversation's tokens 1,024 tokens or more past its start, the engine keeps a checkpoint there, so the third and later sessions with the same system prompt and tools (and subagents of one parent) start from it. Four Saetta Code sessions over HTTP: the third and fourth read their first request in 0.28 s instead of 0.85; the second pays 0.18 s more.

### Fixed

- A request now starts from the longest checkpoint it matches, its own conversation's or another's: a second batch of subagents, given their earlier conversations back, read again from the first batch's start.

## [0.24.0] - 2026-11-27

### Added

- Saetta Code feeds the files it reads, edits and writes to the engine's speculation (in process, Qwen3.8-Flash-Next and Qwen3.8-27B). An edit's old and new text are written inside the tool call as JSON strings, where a file's lines are joined by `\n` escapes, so drafting from the conversation alone broke at every line of a copied block; drafting from the file's escaped text follows whole runs. On a six-turn Coder session of edits (greedy), answers come at 87.6 tokens/s instead of 81.7 (2.50 tokens per step instead of 2.12; the two edit turns that replace a whole function 3.3 and 3.0 instead of 2.6 and 2.2), and the turns take 79.2 s instead of 81.4 while writing 5% more. Drafts are checked by the model as before. `SAETTA_FEED=0` turns it off. Not yet for Inkling 2 Mini or over the HTTP API.

### Fixed

- Docs: greedy output with speculation was said to equal output without it. Each token is checked by the model, but the batched check rounds slightly differently, so a near tie can resolve the other way; the performance and HTTP API pages now say so.

## [0.23.0] - 2026-11-27

### Added

- Saetta Code reads a running command's output into the conversation while the command runs (in process, Qwen3.8-Flash-Next and Qwen3.8-27B): when it ends, the next request finds most of the result already read and only reads the rest. The request still decides: what was read ahead and does not match is read again from the last point that does, and the answer is the same token for token. On a five-turn Coder session whose commands stream for 1 to 3 s, the turns take 38.6 s instead of 47.8, and the first token after the tool results comes 8.5 s sooner in all. A request from another session or agent goes first. `SAETTA_AHEAD=0` turns it off. Not yet for Inkling 2 Mini or over the HTTP API.

## [0.22.0] - 2026-11-27

### Added

- Inkling 2 Mini reads prompts on the M5's tensor ops: routed experts, dense projections, prompt attention and the loop's message gates run with half-precision activations and f32 sums, in 2048-token chunks. A 4K prompt reads at 2,396 tokens/s (473 in 0.21), 32K at 1,984 (424). Answering is unchanged. M1 to M4, `SAETTA_NO_ACCEL=1` and `SAETTA_PREFILL_F32=1` keep the f32 kernels; `make verify` checks the half path by KL against the reference.
- Checkpoints at message boundaries: the engine keeps restart points inside a conversation (at message starts at least 1024 tokens apart, and at each request's start), so a fork, an edit or a retry of an earlier message reads only from the nearest one. On the Coder session benchmark a fork at turn 13 takes 1.96 s instead of 7.77 s, and a retry's first token comes in 0.73 s instead of 1.29 s. Checkpoints stay inside the memory fit; HTTP clients each get their own conversation.

### Fixed

- Flash-Next: prompt lookup's n-gram history could be read while the next chunk was being prepared.

## [0.21.0] - 2026-11-26

### Added

- Durable runs (issue #2, stage A): Saetta Code keeps a journal beside each session while a turn runs, so a run cut off by a crash, a kill or a closed terminal is offered for resuming at the next start. Finished tool calls keep their result, read-only tools run again, and a command, an edit, an MCP tool or a subagent that was running is never run again without asking. Queued messages survive too.

## [0.20.0] - 2026-11-26

### Added

- Saetta Code saves the engine's state with the session on the SSD and restores it on resume (`saetta code -c`, `/resume`): a resumed session reads only its new message instead of the whole conversation. Checked against the uninterrupted run (exact, or recomputed when anything differs: pack, build, chip, switches); `SAETTA_STATE=0` turns it off. Not yet for Inkling 2 Mini.
- Inkling 2 Mini: context up to 1M tokens where memory allows (half-precision cache for its global layers), and Thinking Machines' DSpark drafter, opt-in with `saetta download inkling-dspark` and `SAETTA_DSPARK=1` (prompt lookup alone is faster at 4K and stays the default). Speculative answers are checked bit for bit against plain decoding.
- README, docs and site: "Model families" and an "All packs" table with each pack's options.

## [0.19.1] - 2026-11-26

### Added

- Saetta Code's footer shows the last turn's generation speed after the context size (`· 17.9 tok/s`), and `/session` shows generation and prompt reading speed for the model in process.

## [0.19.0] - 2026-11-26

### Added

- `saetta download 27b-qwopus`: Jackrong's Qwopus3.8-27B Coder-Flash, a coding fine-tune of Qwen3.8-27B distilled from Qwen3.8-Flash-Max (mlx-community's 4-bit, 16 GB, Macs with 32 GB or more). `27b-qwopus-8bit`: 29 GB, 48 GB. Same architecture and quantization as `27b-4bit` and `27b-8bit`, no MTP draft head.
- LoRA adapters in Saetta Code without a server: `saetta start code 27b-8bit --lora-modules qwen3.8-pi=27b-pi` (and `saetta code --pack P --lora-modules ...`) loads them into the engine in process, as `saetta serve` does, with `--default-chat-template-kwargs`; `--lora name=path` stays as a shorter form. The session runs on the first adapter, `--model NAME` picks another or the base model.
- `/model` lists LoRA adapters under each downloaded base model they fit ("adapter of Qwen3.8-27B 8-bit"): switching between the base model and the adapters loaded with it happens in place, another adapter starts Saetta Code again on its base, one not downloaded downloads from the list, and one without its base model on this Mac is greyed with the reason. Adapters are found in the download list and in any `org/repo` folder of the models folder that holds an `adapter_config.json`.
- `saetta start` takes `--lora-modules` (several adapters) and `--default-chat-template-kwargs` for every agent, and a download name right after the agent (`saetta start code 27b-8bit`).

### Changed

- An adapter that does not fit the base model (the base its `adapter_config.json` names, its rank or target modules) is refused before the load with the reason, by `saetta serve`, `saetta start` and Saetta Code alike.

### Fixed

- A Saetta Code session no longer waits forever for a shared model whose session has exited: a record counts only while its holder still holds the lock, and a session exiting slowly is waited for at most 30 s.
- `/model` filtering ranks matches the way pi does (best first), so the highlighted model is the one typed, not the current one.
- The README and site lead with Saetta Code and its models; a new ASCII-art banner.

## [0.18.0] - 2026-11-23

### Added

- Inkling 2 Mini (Thinking Machines, 26B mixture of experts, 3.4B active), first version: `saetta download inkling` (17 GB, from 32 GB of memory), served with its chat template and JSON tool calls. Checked layer by layer against a numpy reference built from the same weights. Not yet: speculative decoding, the M5's neural accelerators, reuse of a conversation that does not simply extend the last one.
- M1 to M4: prompt reading with half-precision kernels of their own (simdgroup matrices, from MLX's and llama.cpp's designs) and prompt attention that shares each key and value block across tokens (from sushi's). Measured on an M5 Max forced onto that path: the 27B reads prompts 68% faster, the Coder 52%; not yet measured on an M1 to M4.

### Fixed

- A kernel asking for more threads than the GPU allows now fails with its name instead of returning garbage (Metal skips such a dispatch silently; M1 and M2 allow fewer threads for kernels with many registers).

## [0.17.1] - 2026-11-23

### Fixed

- M1 to M4: replies were garbage. The prompt kernels written for the M5's neural accelerators now run only on GPUs that have them; M1 to M4 take the plain GPU kernels automatically (`SAETTA_NO_ACCEL=1` is no longer needed). `SAETTA_ACCEL=1` forces the accelerator kernels for testing.

## [0.17.0] - 2026-11-23

### Added

- Parallel agents: several Saetta Code sessions share one model. A `saetta start code` in another terminal uses the model the first one loaded, each session in its own conversation, over a private Unix socket. `--subagents` gives the model a tool that hands self-contained tasks to up to 3 child agents running at once.
- RPC mode (`saetta code --mode rpc`): pi's JSON protocol on stdin and stdout, every command of pi's rpc client, compared with pi on 12 recorded scenarios.
- OAuth sign-in for MCP servers over HTTP, as pi does it (discovery, dynamic registration, PKCE with a loopback callback).
- Documentation on saetta.dev/docs.

### Changed

- macOS 26 or later is enough (it was 27.2): nothing saetta uses needs a newer release.

### Notes

- Requests, session files and output match pi's byte for byte on 63 recorded print and JSON scenarios; the interactive screens on 75.

## [0.16.0] - 2026-11-22

### Added

- Saetta Code has pi's full terminal UI, ported to C: the editor with "/" commands and "@" file completion, markdown with code highlighting, tool views with diffs and live bash output, selectors, scrolling and mouse selection, pi's keys (kill ring, undo, character jump, Ctrl+X copy, Ctrl+V paste). Its screens match pi's on 69 recorded scenarios.
- Saetta Code's own look: a theme with macOS's system colors (chosen at the first start, `/theme` to change it; pi's themes stay available), a footer with the folder, git branch, time per turn and the model's full name and quantization, and a 3D lightning loader while the model loads.
- `/model` lists every saetta pack, downloads one from the list, switches packs in process, and adds, edits or removes OpenAI-compatible models in models.json.
- `/monitor`: the engine's live statistics inside the agent (speed, GPU, memory, prompt-cache reuse, speculation, recent requests).
- pi's session commands: `/compact` and automatic compaction, `/resume`, `/fork`, `/clone`, `/tree`, `/name`, `/session`, `/export` (pi's HTML page, or JSONL), `/import`, `/share` (a secret GitHub gist), `/copy`, `/hotkeys`, `/scoped-models`.
- Skills controls (`--skill`, `--no-skills`, settings entries, `/skill:name`, the startup list of loaded skills and context files, `/reload`), project trust shared with pi (`/trust`, the prompt for untrusted projects), `/changelog`.
- MCP: stdio and Streamable HTTP servers from pi's mcp.json, their tools offered to the model, the `/mcp` manager, `--no-mcp`.
- An update check at start (off with `SAETTA_SKIP_VERSION_CHECK=1` or `PI_OFFLINE=1`).

### Changed

- `saetta start code` and `saetta start pi` update only their own entries in settings.json and models.json and keep everything else.

### Notes

- Requests, session files and output match pi's byte for byte on 58 recorded scenarios.
- Not yet: OAuth sign-in for MCP servers, pi's TypeScript extensions and packages, RPC and SDK modes, image input.

## [0.15.0] - 2026-11-22

### Added

- Saetta Code, a minimal coding agent built into `saetta`, in C: a port of pi 1.5.2 that behaves as pi does (the same tools, system prompt, AGENTS.md / CLAUDE.md files, skills and session files, so pi and Saetta Code continue each other's sessions).
- `saetta start code` runs the model inside Saetta Code, with no server and no HTTP in between (or joins a running Saetta server). `saetta code --pack coder` does the same by hand.
- `saetta code -p "..."` and `--mode json` are pi's print and JSON modes; `-c` continues the folder's last session; piped input is read as pi reads it.
- The guided start (`saetta`) offers Saetta Code next to Claude Code, pi and opencode.
- The models table (README, saetta.dev) lists each model's published SWE-bench and Terminal-Bench scores.

### Notes

- Saetta Code's requests, session files and output match pi's byte for byte on 47 recorded scenarios.
- pi's TypeScript extensions are not supported.

## [0.14.0] - 2026-11-22

### Added

- `saetta download 27b-coder390`: nerkyor's Coder390 EfficientThink fine-tune of Qwen3.8-27B (SFT and RL on code), converted from its GGUF file with its MTP draft head, 23 GB, Macs with 48 GB or more. `27b-coder390-8bit`: 31 GB, 48 GB.
- `saetta download 27b-fable5`: khazarai's Fable-5 Coding Distilled fine-tune of Qwen3.8-27B (mradermacher's imatrix Q4_K_M), with its MTP draft head, 20 GB, Macs with 36 GB or more. `27b-fable5-8bit`: 31 GB, 48 GB.
- The guided start (`saetta`) lists the new models.

## [0.13.2] - 2026-11-21

### Fixed

- The installer (`curl -fsSL https://saetta.dev/install.sh | sh`) no longer ends with "SAETTA_MODELS: unbound variable" after a successful install.

### Changed

- The installer's closing message leads with `saetta`, the guided start.
- Install from saetta.dev; the README and the GitHub page point there.

## [0.13.1] - 2026-11-21

### Fixed

- The guided start (`saetta`, `saetta auto`) in a terminal narrower than a model row: rows are cut to the terminal's width, the list scrolls inside a short terminal, and each model's status (downloaded, recommended, or why it does not fit) has its own column.

## [0.13.0] - 2026-11-21

### Added

- `saetta` (or `saetta auto`) in a terminal is a guided start: it shows this Mac's chip, memory and free disk, lists the models best first, downloads the one you pick, finds Claude Code, pi and opencode, offers the official installer for a missing one, and starts it.

### Changed

- Qwen3.8-27B reads prompts a little faster (16K prompts about 2% faster; the long-prompt attention kernel 7 to 8% faster per layer), with the same output.
- The KV cache keeps a small tail so the attention kernel never reads past it.

## [0.12.0] - 2026-11-21

### Added

- Runs on any Apple Silicon Mac (M1 or later) with 32 GB of memory or more. Tuned and measured on an M5 Max; M1 to M4 run the same kernels on their GPU cores and are not yet tested on those chips.
- `saetta download` with no name picks the model that fits this Mac: `coder` with 96 GB or more, `27b-turbo` with 36 GB, `27b-4bit` with 32 GB.
- `SAETTA_NO_ACCEL=1` runs without the tensor-op (neural accelerator) kernels: same output, slower prompt reading.

### Changed

- A pack too large for this Mac's memory is refused (`SAETTA_IGNORE_MEMORY=1` overrides).
- The server caps the context to what memory holds and reports it (`max_model_len` in `/v1/models`); `saetta start` tells the agent the real context and picks a downloaded pack that fits.
- The binary is built for every Apple Silicon CPU (`-mcpu=apple-m1`).

## [0.11.0] - 2026-11-21

### Added

- `saetta help` lists every command.

### Changed

- `SAETTA_CTX` and `--ctx` are rounded to a multiple of 128 and checked against the model's limit (1,024 to 262,144).
- Requests with `max_tokens` below 1 or above 2^30, or `top_p` above 1, are rejected with a 400.
- Qwen3.8-27B: faster long-prompt attention (64K prompts 758 -> 787 tokens/s), same output.

### Fixed

- Deeply nested JSON, out-of-range numbers, oversized or malformed requests and slow clients get an error instead of crashing or blocking the server; errors after a stream has started end it with an SSE error event; a client that disconnects from a non-streamed request stops it; replies are always valid UTF-8; streamed output no longer leaks the start of a stop string; a `count_tokens` request whose body arrives after its headers is answered.

## [0.9.0] - 2026-11-20

### Added

- DeepSeek-V4-Flash-0731 (preview), from its official checkpoint read in place, with `saetta info`, `saetta generate` and the checks (`make verify-dsv4`).
- Streamed experts: a model whose routed experts do not fit in memory keeps the hot ones in a GPU-visible cache and reads the rest from the SSD on demand (`SAETTA_EXPERT_CACHE_GB` for Flash-Next, as an experiment).

### Changed

- Flash-Next and Qwen3.8-27B behave exactly as in 0.8.1.

## [0.8.1] - 2026-11-20

### Added

- Packs and adapters by name: `saetta serve coder`, `saetta serve 27b-8bit --lora-modules qwen3.8-pi=27b-pi`, `saetta start pi --pack 27b-8bit --lora qwen3.8-pi=27b-pi`. Names resolve under your models folder (`~/Models`, or `SAETTA_MODELS`).

### Changed

- The curl installer stops when Homebrew already has saetta and names any other copy on the PATH; `saetta update` leaves a Homebrew install to `brew upgrade saetta`.

## [0.8.0] - 2026-11-20

### Added

- Qwen3.8-27B (dense) in the same `saetta` binary: `saetta download 27b-8bit` or `27b-4bit`.
- LoRA adapters at run time, with vLLM's flags (`--lora-modules`, `--default-chat-template-kwargs`); prompt caches are kept per adapter.
- pi with the harness-hub pi adapter in one command: `saetta start pi --pack 27b-8bit --lora qwen3.8-pi=harness-hub/Qwen3.8-27B-pi-adapted`.
