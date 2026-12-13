# Environment variables

## Install

| variable | default | effect |
|---|---|---|
| `SAETTA_PREFIX` | `~/.local` | the install script puts the binary in `$SAETTA_PREFIX/bin` |
| `SAETTA_VERSION` | latest | the install script installs this release, such as `0.16.0` |

## Models and memory

| variable | default | effect |
|---|---|---|
| `SAETTA_MODELS` | `~/Models` | where packs are downloaded and looked up by name |
| `HF_TOKEN` | unset | a Hugging Face token for downloads, which raises Hugging Face's limits (else `~/.cache/huggingface/token`) |
| `SAETTA_IGNORE_MEMORY` | unset | `1` loads or downloads a pack this Mac's memory is too small for, and keeps the asked context |

## Server and engine

| variable | default | effect |
|---|---|---|
| `SAETTA_CTX` | 32768 (`saetta serve`), 204800 (`saetta start`; 1048576 with Qwen4-35B-A3B, Inkling 2 Mini and DeepSeek-V4.1-Flash) | context in tokens, 1024 to 262144 (Inkling 2 Mini, Qwen4-35B-A3B and DeepSeek-V4.1-Flash 1048576), rounded down to a multiple of 128 (Flash-Next about 35 KB per token, 27B 64 KB) |
| `SAETTA_PORT` | 8080 | the port `saetta start` uses |
| `SAETTA_CONVERSATIONS` | 4 | conversations the server keeps between turns |
| `SAETTA_BATCH` | on for Qwen4-35B-A3B and Inkling 2 Mini | requests that arrive together decode in one batch, up to 4 (or `SAETTA_CONVERSATIONS` when lower); `0` answers them one after another; `1` turns it on for Qwen3.8-Flash-Next too (untested there) |
| `SAETTA_LOOP_STOP` | on | a reply whose newest 1,024 tokens or more are one block written 4 times or more, word for word, ends there (finish reason `length`; Saetta Code shows it as an error and does not compact for it); caught in its reasoning, the engine closes the reasoning instead, as at a thinking budget, and the answer goes on; `0` lets it run to `max_tokens` |
| `SAETTA_REPEAT_LIMIT` | 2 | Saetta Code's repetition guard. A tool call that repeats, word for word and with the same output, one made since your last message gets a note on its result telling the model it already ran; if the model emits the same answer (same tool calls, or the same text) this many more turns in a row, the run ends and the tool calls are reported unexecuted with a note to change course. Catches the per-turn repetition that `SAETTA_LOOP_STOP` cannot (a short reply repeated across turns, not a long one within a single reply). `0` turns off the note and the stop (with `SAETTA_EFFORT=auto`, a repeated call still gets a turn of full reasoning) |
| `SAETTA_SERVE_SERIAL` | unset | `1`: `saetta serve` answers its connections one after another on one thread, as before 0.41 |
| `SAETTA_SPEC` / `SAETTA_MTP` | 1 / 1 | `0` turns speculative decoding / the MTP head (Inkling: the DSpark drafter) off |
| `SAETTA_DSPARK` | unset | Inkling 2 Mini: `1` loads the downloaded DSpark drafter (or a path to its `mtp.safetensors`); off by default; `--dspark` on `saetta start`, `serve` and `code` sets it to `1` |
| `SAETTA_KV_F32` | unset | f32 KV cache |
| `SAETTA_NO_ACCEL` | unset | `1` runs without the tensor-op (neural accelerator) kernels, for a Mac where they misbehave (slower prompt reading, same output) |
| `SAETTA_EXPERT_CACHE_GB` | unset | experimental: keep this many GB of experts in memory, read the rest from the SSD (Flash-Next: slower than resident, same output) |
| `SAETTA_LORA` | unset | an adapter folder for `saetta generate` |

## Saetta Code

Saetta Code reads these variables of pi's as pi does, along with its own.

| variable | default | effect |
|---|---|---|
| `PI_CODING_AGENT_DIR` | `~/.pi/agent` | the agent folder (settings, models, sessions, skills, MCP); `saetta start code` sets `~/.saetta/pi` |
| `SAETTA_SKIP_VERSION_CHECK`, `PI_SKIP_VERSION_CHECK` | unset | `1` skips the update check at start |
| `PI_OFFLINE` | unset | `1` skips the update check |
| `PI_TRUE_COLOR` | detected | `1` forces 24-bit color, `0` 256 colors |
| `PI_HYPERLINKS` | detected | `1` or `0` turns clickable links on or off |
| `PI_CLIPBOARD_OSC52` | unset | `1` copies through the terminal (OSC 52), as over SSH |
| `PI_TUI_ESC_TIMEOUT` | 10 (100 over SSH) | milliseconds to tell Escape from an escape sequence |
| `PI_CACHE_RETENTION` | unset | `long` asks providers that support it for 24-hour prompt caching |
| `SAETTA_DURABLE` | `1` | `0` keeps no journal of the run, so an interrupted run cannot be resumed ([Interrupted runs](sessions.md#interrupted-runs)) |
| `SAETTA_DURABLE_SYNC` | `barrier` | how a journal record reaches the disk before a tool that is never run again starts: `barrier` (F_BARRIERFSYNC), `full` (F_FULLFSYNC), `none` (survives a crash of the process, not a power loss) |
| `VISUAL`, `EDITOR` | nano | the editor Ctrl+G opens, when settings.json has no `externalEditor` |
| `SAETTA_STATE` | 1 | `0` turns off the conversation state on disk (`~/.saetta/state`), in Saetta Code and the server: a resumed session then reads its history again ([Sessions](sessions.md#conversations-on-disk)) |
| `SAETTA_STATE_IDLE` | 30 | the server saves a conversation whose last reply ended in a tool call after this many seconds without a request (`0`: only at turn ends and when it stops) |
| `SAETTA_STATE_EXIT_S` | 10 | seconds the server has to save when it is stopped before it exits anyway (`0`: no limit) |
| `SAETTA_AHEAD` | 1 | `0` turns off reading a running command's output into the conversation before the next request ([Sessions](sessions.md)) |
| `SAETTA_FEED` | 1 | `0` turns off drafting from the files Saetta Code read, edited or wrote ([Sessions](sessions.md)) |
| `SAETTA_FORK_POINT` | 1 | `0` stops Saetta Code with `--subagents` asking the engine for a checkpoint before each answer, where its subagents' prompts leave the parent's ([Parallel agents](parallel-agents.md)) |
| `SAETTA_GRAMMAR` | 0 | `1` decodes tool calls under a grammar built from the request's tools (Qwen chat format), so a call always names a tool of the request, gives its required arguments and parses; the model's own token is kept whenever it is valid ([HTTP API](http-api.md#chat-completions)) |
| `SAETTA_EDIT_MATCH` | 0 | Saetta Code with the model in process (or another Saetta Code's, over its socket): `1` holds an edit call's `oldText` to text that occurs exactly once in its file, for the files the session read, edited or wrote (each up to 256 KB, 1 MB in all, as it is on disk at the request); it turns on the tool-call grammar for those requests (`SAETTA_GRAMMAR`). A file the session has not touched, or a path written after the edits, is left unconstrained |
| `SAETTA_EFFORT` | auto on Qwen3.8-Flash-Next, off on other models | Saetta Code with the model in process (or another Saetta Code's, over its socket): `auto` gives a request that follows tool results which all succeeded a reasoning budget of `SAETTA_EFFORT_BUDGET` tokens (default 0: no reasoning); a turn the user starts, one after a tool error and one after a repeated call reason in full. On by default only for Qwen3.8-Flash-Next, where it was measured; other models (Qwen4-35B-A3B stopped reasoning altogether under it in long sessions and repeated itself) reason in full on every turn unless `auto` is set. `off` (or `0`) makes every turn reason in full on every model, as pi does |
| `SAETTA_EFFORT_BUDGET` | 0 | The budget the per-turn effort gives (tokens of reasoning before the engine closes it) |
