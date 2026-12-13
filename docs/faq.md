# FAQ

## Does Saetta work with my pi sessions and settings?

Yes. It reads and writes pi's `settings.json`, `models.json`, `trust.json` and `mcp.json`, and keeps its session files in the same folder and format as pi 1.5.2, so either one continues a session the other started. It also reads `AGENTS.md` and `CLAUDE.md` files, skills and prompt files as pi does. Run as `saetta code` it uses pi's folder (`~/.pi/agent`); `saetta start code` and `saetta start pi` use `~/.saetta/pi`. pi's TypeScript extensions are not supported. See [Saetta Code](saetta-code.md).

## Can Saetta use a model other than the local one?

Yes. By default the model runs inside the agent. It can also use a running Saetta server, or any OpenAI-compatible chat completions server listed in pi's `models.json`. `/model` switches between them and adds new ones. See [Models and providers](models-and-providers.md).

## Does Saetta support MCP servers?

Yes. It reads pi's `mcp.json` (global, or `.pi/mcp.json` in a trusted project) and connects to stdio and Streamable HTTP servers, with OAuth sign-in for HTTP servers. Their tools are offered to the model, and `/mcp` manages the servers. See [MCP](mcp.md).

## Can I use Claude Code with a local model?

Yes. `saetta start claude` runs Claude Code against Saetta's Anthropic-compatible API on your own Mac, without editing your Claude Code configuration. pi and opencode work the same way with `saetta start pi` and `saetta start opencode`. See [Claude Code](claude-code.md).

## Which Mac do I need?

Any Apple Silicon Mac (M1 or later) with 32 GB of memory or more and macOS 26 or later. 32 GB runs Qwen3.8-27B in 4-bit, its Qwopus fine-tune, Ternary Bonsai 2.5 27B, Inkling 2 Mini or Ornith-1.5-35B-A3B, 36 GB the 27B TURBO or Fable-5 coding fine-tunes, 48 GB Qwen4-35B-A3B (the default from 48 GB), the 8-bit 27B packs and the Coder390 fine-tune, 96 GB Qwen3.8-Flash-Next Coder, Ornith-1.5-122B or DeepSeek-V4.1-Flash Coder and 128 GB the full Flash-Next. Saetta picks the one that fits. See [Choosing a model](choosing-a-model.md).

## Does my code leave my machine?

No. The model runs on your Mac, inside the agent or in a server that listens only on 127.0.0.1, so prompts and code stay local. The network is used to download the model weights from Hugging Face, for the agent's update check at start (`SAETTA_SKIP_VERSION_CHECK=1` turns it off), and for what you ask for: `/share`, a remote model or an MCP server you configure.

## Is Saetta free?

Yes. Saetta is open source under the MIT license. The models keep their own licenses: Qwen3.8-27B and its TURBO, Coder390, Fable-5 and Qwopus fine-tunes and Qwen4-35B-A3B are Apache-2.0, Qwen3.8-Flash-Next uses the Qwen Community License.

## How fast is it?

On an M5 Max with 128 GB, Qwen3.8-Flash-Next reads prompts at 2,200 to 2,400 tokens per second and answers at 66 to 85. Earlier chips run the same kernels on their GPU cores and are slower; they are not yet measured. See [Performance](performance.md).

## Which models does it run?

Qwen4-35B-A3B (a 35B mixture of experts with 3B active, context up to 1M tokens, the default from 48 GB), Qwen3.8-Flash-Next (the pruned Coder variant and the full model), Qwen3.8-27B in 4-bit and 8-bit, Ternary Bonsai 2.5 27B from prism-ml (Qwen3.8-27B trained to ternary weights), Inkling 2 Mini from Thinking Machines (a 26B mixture of experts with 3.4B active), Ornith-1.5 from ornith-ai (the 35B-A3B and the 122B, mixtures of experts on Qwen3.5), and DeepSeek-V4.1-Flash as ISTA-DASLab's Coder pack, with LoRA adapters and the TURBO, Coder390, Fable-5 and Qwopus coding fine-tunes. Any Qwen3.8-27B GGUF can be converted with `saetta import`. See [GGUF import](gguf-import.md).

## Can two agents use the model at once?

Through the server, yes: several sessions of Claude Code, pi, opencode or Saetta Code share one server, and up to 4 conversations keep their state. Each prompt is read in turn; with Qwen4-35B-A3B and Inkling 2 Mini the replies of up to 4 sessions then decode together in one pass on the GPU, with other models one after another. A model loaded inside Saetta Code's own process serves only that agent; to share it, start a server first (`saetta serve coder`) and `saetta start code` joins it.

## Where are the logs?

Saetta Code: `~/.saetta/code.log`. A server started by `saetta start`: `~/Library/Logs/saetta/serve-<port>.log`. `saetta monitor` shows the server log with `l`.
