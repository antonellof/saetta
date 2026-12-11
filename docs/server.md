# monitor, status, stop, state

One Saetta server runs on a Mac at a time. These commands look at it and stop it, whichever way it was started (`saetta serve`, or `saetta start` for an agent).

```sh
saetta monitor | status | stop           # live view, state, stop
saetta state [clear [<pack>]]            # conversations saved on disk
saetta status --json; saetta state --json   # the same, as one line of JSON
```

## saetta monitor

`saetta monitor` shows the server live, full screen. The top row holds decode and prefill speed, each a large figure over its last two minutes, and the Mac (GPU load, GPU memory, RAM, swap, thermal state). Below are four tabs: recent requests (with tokens per request, the last request, the best speeds and the totals), the conversations the server keeps, hardware (GPU load over time, memory, prompt cache, context, speculation, sessions) and the server log. The last line says what the model is doing.

![saetta monitor while Claude Code works: decode and prefill speed over their history, the GPU and memory, and the recent requests with the last, best and total figures](../web/assets/monitor.png)

| key | effect |
|---|---|
| Tab | the next tab |
| `r` | recent requests |
| `c` | conversations |
| `h` | hardware |
| `l` | the server log |
| space | freeze or resume the view |
| `q`, Esc, Ctrl+C | quit |

`saetta monitor --once` prints one frame and exits, with `--conversations`, `--hardware` or `--log` for those tabs. Inside Saetta Code the same view is [/monitor](monitor.md).

## saetta status

```text
$ saetta status
saetta: server running, pid <pid>, http://127.0.0.1:8080 (auto)
  model    qwen3.8-flash-next (<pack>), context <n> tokens, up <n> min
  state    <state>, <n> requests, <n> conversation(s) kept
  GPU      <n> of <n> GB
  sessions <n>: claude (pid <pid>), pi (pid <pid>)
```

`auto` means the server was started by `saetta start` and stops with its last session; `manual`, by `saetta serve`. A server started with `saetta start --keep` stays up with no session. With no server, `saetta status` prints `saetta: no server is running`.

`saetta status --json` prints the same facts as one line of JSON, for scripts and Saetta.app: `server` (`pid`, `port`, `autostop`, or `null`), `kept`, `sessions` (`pid`, `agent`) and `inproc`, the Saetta Code that runs the model in its own process (`pid`, `state`, `model`, `dir`, `ctx`, or `null`). It exits 0 when either runs, 1 otherwise.

## saetta stop

`saetta stop` stops the running server (waiting up to 30 s for it to finish). The request in progress ends and the server saves its conversations before it exits ([Sessions](sessions.md#conversations-on-disk)).

## saetta state

`saetta state` lists the conversations saved on disk (`~/.saetta/state`) by model, with their size and when they were last used; `saetta state clear [<pack>]` removes them (every model's, or one pack's). The folder holds up to 20 GB and drops what has not been used for 7 days on its own. `saetta state --json` lists them as JSON: `root`, `max_bytes`, `max_age_s` and `packs` (`ident`, `name`, `states`, `bytes`, `newest` in Unix seconds).

## Logs

A server started by `saetta start` logs to `~/Library/Logs/saetta/serve-<port>.log`; `saetta serve` logs to the terminal. Each request prints a `request:` line with prompt tokens, reused tokens, prefill and decode times. Saetta Code's own log is `~/.saetta/code.log`.
