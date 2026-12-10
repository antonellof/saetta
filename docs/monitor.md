# /monitor

`/monitor` shows the engine's live statistics inside Saetta Code, over the whole screen and refreshed twice a second: decode and prefill speed over the last two minutes, the Mac's GPU load and memory, and tabs for recent requests, conversations, hardware and the server log. It is the same view as [`saetta monitor`](server.md), without leaving the agent.

![/monitor inside Saetta Code while it works: decode and prefill speed over their history, the GPU and memory, and the recent requests with the last, best and total figures](../web/assets/code/monitor.png)

| key | effect |
|---|---|
| Tab | the next tab |
| `r` | recent requests |
| `c` | conversations |
| `h` | hardware |
| `l` | the server log |
| space | freeze or resume the view |
| Esc, `q`, Ctrl+C | close it |

The numbers come from where the model runs:

- With a pack loaded in the agent's process, from that engine.
- With the model on the Saetta server of this Mac, from the server (the snapshot `saetta monitor` reads).
- With any other provider there are no engine statistics, and the view says so.

pi has no such command; it is Saetta Code's own.
