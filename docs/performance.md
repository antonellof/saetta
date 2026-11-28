# Performance

Saetta is tuned and measured on an M5 Max with 128 GB. M1 to M4 have half-precision kernels of their own on their GPU cores; they are not measured on real hardware yet (reports welcome).

![Qwen3.8 on an M5 Max: prompt reading and answering speed per pack](../web/assets/perf/qwen.svg)

![Time to the first token: cold 64K and 16K prompts against a follow-up turn](../web/assets/perf/resume.svg)

## Saetta Code as an agent

Measured as seconds for whole tasks and sessions on the Coder pack, M5 Max 128 GB, single runs (2026-11-27 and 28):

| | Saetta Code 0.27 | Saetta Code 0.26 | pi 1.5.2 on `saetta serve` |
|---|---:|---:|---:|
| 30 small coding tasks, greedy | 489.6 s, 29 passed | 818.6 s, 29 passed | 775.2 s, 30 passed |

0.27 reasons in full only on the turn you start and after a failed tool call (`SAETTA_EFFORT=off` turns it off); the time goes down because the agent writes about half the tokens.

Running the model in the agent's own process pays on restarts, forks and retries: a 15-turn Coder session takes 89.8 s in process, 166.0 s for the same agent over HTTP to a running `saetta serve` and 255.3 s to a restarted one. Against other engines on the same session: Qwen3.8-27B 279.0 s against 289.9 s for pi on mlx-lm (same weights), Inkling 617.2 s against 789.8 s for pi on llama.cpp, Flash-Next full 118.1 s against 130.3 s for pi on Strata; Strata is faster on a single edit (68.5 against 86.4 s). Every condition and its caveats: [Integration evaluation](integration-eval.md).

## Flash-Next on an M5 Max

A six-request coding-agent workload through the HTTP API, seconds (first token / total):

| request | prompt tokens | full | Coder |
|---|---:|---:|---:|
| cold 4K | 3,335 | 2.06 / 3.66 | 2.01 / 3.90 |
| cold 16K | 15,873 | 8.78 / 10.61 | 8.24 / 10.86 |
| cold 64K | 69,923 | 40.23 / 42.16 | 37.31 / 39.87 |
| turn 1 | 15,867 | 8.68 / 9.39 | 8.07 / 8.81 |
| turn 2 (reuses turn 1) | 15,951 | 0.20 / 0.87 | 0.20 / 0.79 |
| edit (tool call, 400 tokens out) | 18,243 | 10.09 / 12.91 | 9.37 / 12.25 |
| sum of totals | | 79.6 | 76.5 |

Prompts at 1,620 to 1,930 tokens/s; answers at 78 to 85 (full) and 66 to 75 (Coder) tokens/s, 142 and 139 tokens/s on the edit with speculation.

## Qwen3.8-27B

Prompts at 940 tokens/s (4K) to 787 (64K); answers at 31 ms/token on the 4-bit pack, 19 ms/token on `27b-turbo` with its MTP head (short prompts; 25 ms/token at 16K).

## What makes follow-up turns fast

A coding agent sends the whole conversation on every turn. Saetta keeps each conversation's state and reads only what is new, so turn 2 above, on a 16K conversation, answers in 0.2 s. Up to 4 conversations are kept (`SAETTA_CONVERSATIONS`), so several agent sessions keep their fast turns.

## Speculative decoding

Packs with an MTP head (Flash-Next, and the 27B fine-tunes marked "with MTP" on [Choosing a model](choosing-a-model.md)) draft tokens with it; the server also drafts from text already in the prompt. Every drafted token is checked by the model. Greedy requests (`temperature` 0) pick the model's top token as without speculation, but the check runs the drafted tokens as one batch, whose arithmetic rounds slightly differently, so at a near tie a long answer or a later request can take the other token; and sampled ones use speculative sampling, which keeps the same output distribution. `SAETTA_SPEC=0` and `SAETTA_MTP=0` turn it off.

## Watching it

`saetta monitor` (or `/monitor` in Saetta Code) shows speed, prompt-cache reuse and speculation live. See [monitor, status, stop](server.md).

## Inkling 2 Mini against llama.cpp and Strata

![Inkling 2 Mini on an M5 Max at a 4K prompt: Saetta, llama.cpp and Strata](../web/assets/perf/inkling.svg)

Answering, the same 4,096-token prompt and 128 answer tokens, median of 3 interleaved runs (2026-11-27): Saetta 58.7 tokens/s (71.5 with its default prompt lookup), Strata 54.2 (36.7 with DSpark, on its synthetic benchmark prompt), llama.cpp 47.3.

Prompt reading since 0.28, Saetta's 4K prompt, median of 5 (2026-11-28): Saetta 2,707 tokens/s, Strata 2,602 at its correct 1,024-token chunk (its 2,048-token chunk reads 2,858 but overwrites its sliding window before reading it), llama.cpp 685 (2026-11-27). Each engine uses its own weights: Saetta the mlx-community 4-bit pack (17 GB), llama.cpp Unsloth's UD-Q4_K_XL (17.6 GB), Strata its lossless SQ-20 (19.3 GB).

## First token against Strata, Qwen3.8-Flash-Next

![Time to the first token, Qwen3.8-Flash-Next full pack against Strata](../web/assets/perf/ttft.svg)

The full pack against Strata on UD-Q4_K_XL, single runs (2026-11-28): 1.77 s against 1.90 on a cold 4K prompt, 8.50 against 8.88 at 16K, 38.4 against 39.8 at 64K, 8.29 against 9.07 on a first agent turn and 9.66 against 10.25 on a 400-token edit; a follow-up turn is a tie (0.184 against 0.186 s). Single runs move by several percent at 4K.

## M1 to M4

![Prompt reading at 4K on the M1 to M4 kernels, measured on the M5 Max](../web/assets/perf/m14.svg)

`SAETTA_NO_ACCEL=1` makes the M5 Max run the kernels M1 to M4 use. On it, a 4K prompt reads at 256 tokens/s on the 27B 4-bit and 742 on the Coder (before 0.18: 152 and 487), against 961 and 1,538 with the M5's neural accelerators.
