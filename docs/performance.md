# Performance

Saetta is tuned and measured on an M5 Max with 128 GB. M1 to M4 have half-precision kernels of their own on their GPU cores; they are not measured on real hardware yet (reports welcome).

![Qwen3.8 on an M5 Max: prompt reading and answering speed per pack](../web/assets/perf/qwen.svg)

![Time to the first token: cold 64K and 16K prompts against a follow-up turn](../web/assets/perf/resume.svg)

## Qwen4-35B-A3B on an M5 Max

![Qwen4-35B-A3B: prompt reading at 4K, 32K and 78K; answering after each, and 4 requests at once](../web/assets/perf/qwen4.svg)

Prompt reading holds its speed from 4K to 78K tokens (4,287 to 4,470 tokens/s); answering with the MTP head goes from 167 tokens/s after a 4K prompt to 145 after 78K. Four requests sent together over HTTP (256-token answers) decode at 213 tokens/s together in 0.41, which decodes them in one batch, against 152 in 0.40, which answered them one after another; the fourth request's first token comes at 1.3 s instead of 5.6 s. One request alone answers at 194 tokens/s over HTTP.

![Saetta on an M5 Max against a published run on an NVIDIA GB10](../web/assets/perf/gb10.svg)

Against a published run of the same model on one NVIDIA GB10 (NVFP4 weights, a DFlash2 draft; its numbers, not measured here): 4,371 against 4,191 tokens/s reading a 78K prompt, 167 against 136 to 139 tokens/s answering one request, and 213 against 196 tokens/s for 4 requests at once. The workloads differ: theirs is real coding, ours fixed greedy answers.

## Saetta Code as an agent

Measured as seconds for whole tasks on the Coder pack, M5 Max 128 GB, single greedy runs on the same engine (2026-11-29):

| | Saetta Code 0.31 | pi 1.5.2 on `saetta serve` |
|---|---:|---:|
| 30 small coding tasks, greedy | 450.9 s, 30 passed | 741.7 s, 30 passed |
| median per task | 11.1 s | 20.0 s |
| requests | 214 | 236 |
| generated tokens | 29,773 | 57,180 |

Saetta Code reasons in full only on the turn you start, after a failed tool call and after a tool call it repeats word for word (`SAETTA_EFFORT=off` turns it off); it writes about half the tokens.

Running the model in the agent's own process pays on restarts, forks and retries: a 15-turn Coder session takes 89.8 s in process, 166.0 s for the same agent over HTTP to a running `saetta serve` and 255.3 s to a restarted one (0.26). Since 0.36 the server keeps its conversations on the SSD, and a restarted one takes 86.8 to 90.4 s (pi: 116.0 s), against 191.0 to 200.2 s on 0.35 (single runs). Against other engines on the same session: Qwen3.8-27B 279.0 s against 289.9 s for pi on mlx-lm (same weights), Inkling 617.2 s against 789.8 s for pi on llama.cpp, Flash-Next full 118.1 s against 130.3 s for pi on Strata; Strata is faster on a single edit (68.5 against 86.4 s). Every condition and its caveats: [Integration evaluation](integration-eval.md).

## Flash-Next on an M5 Max

A six-request coding-agent workload through the HTTP API, Saetta 0.30, seconds (first token / total, mean of 2 runs):

| request | prompt tokens | full | Coder |
|---|---:|---:|---:|
| cold 4K | 3,333 | 1.52 / 3.15 | 1.45 / 3.36 |
| cold 16K | 15,873 | 6.88 / 8.40 | 6.60 / 8.95 |
| cold 64K | 69,923 | 31.68 / 33.65 | 29.91 / 32.21 |
| turn 1 | 15,867 | 6.83 / 8.50 | 6.51 / 7.30 |
| turn 2 (reuses turn 1) | 15,967 | 0.14 / 0.70 | 0.15 / 0.63 |
| edit (tool call, 400 tokens out) | 18,245 | 7.94 / 10.68 | 7.55 / 10.29 |
| sum of totals | | 65.1 | 62.7 |

Prompts at 2,200 to 2,400 tokens/s; answers at 78 to 90 (full) and 64 to 93 (Coder) tokens/s. Totals move with the length of each answer, which varies between runs.

## DeepSeek-V4.1-Flash on an M5 Max

The Coder pack (`deepseek-v41-coder`), Saetta 0.33:

- One prompt read, then decoding: a 4K-token prompt in 3.3 s (1,226 tokens/s), a 16K one in 13.4 s (1,227 tokens/s); then about 36 tokens/s at either length. Saetta 0.32 read them at 783 and 767 tokens/s (medians of 5 runs), so 1.57x and 1.60x as fast.
- The 15-turn agent session over HTTP of [Saetta Code as an agent](#saetta-code-as-an-agent) (greedy, 3 runs after a warm-up, all the same session): 132.7 s (173.6 s with Saetta 0.32), against 77.4 s for Qwen3.8-Flash-Next Coder on the same workload (which writes different answers). Most of the gap is still reading the new parts of each prompt, which the Qwen packs read at 2,200 to 2,400 tokens/s.
- The first request after the server starts reads the Engram table's rows from the SSD: the warm-up session took 251.7 s.

## Ternary Bonsai 2.5 27B on an M5 Max

The `bonsai-27b` pack (8.6 GB), Saetta 0.33 (greedy, 3 runs each):

- A 4K-token prompt (4,122 tokens) in 4.5 s (910 tokens/s), then 40.0 tokens/s; prompt lookup changes nothing on this prompt.
- The 15-turn agent session over HTTP of [Saetta Code as an agent](#saetta-code-as-an-agent) (3 runs after a warm-up, all the same session): 336.7 s, 98,292 prompt tokens read, answers at 29.0 tokens/s inside the session. The model writes its own answers, so this is not the same work as the Qwen3.8-27B session above.
- The pack's MTP draft head is not read yet.

## First token against Strata, Qwen3.8-Flash-Next

![Time to the first token, Qwen3.8-Flash-Next full pack against Strata](../web/assets/perf/ttft.svg)

The full pack, Saetta 0.30 (mean of 2 runs, 2026-11-29) against Strata v0.2.23 on UD-Q4_K_XL (1 run, 2026-11-28): 1.52 s against 1.92 on a cold 4K prompt, 6.88 against 8.86 at 16K, 31.7 against 39.7 at 64K, 6.83 against 8.99 on a first agent turn, 7.94 against 10.20 on a 400-token edit and 0.14 against 0.19 on a follow-up turn. Total seconds per request depend on how long each engine answers: Strata is ahead on the follow-up turn (0.56 against 0.70 s, with shorter answers) and the 4K prompt is within the spread of single runs.

## M1 to M4

![Prompt reading at 4K on the M1 to M4 kernels, measured on the M5 Max](../web/assets/perf/m14.svg)

`SAETTA_NO_ACCEL=1` makes the M5 Max run the kernels M1 to M4 use. On it, a 4K prompt reads at 256 tokens/s on the 27B 4-bit and 742 on the Coder (before 0.18: 152 and 487), against 961 and 1,538 with the M5's neural accelerators.
