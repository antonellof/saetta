# Interactive mode

Without `-p` in a terminal, `saetta code` opens pi's terminal UI, ported to C: differential rendering, an editor with "/" commands and "@" file completion, markdown with highlighted code, tool views with word diffs for edits, bash output shown as it runs, and selectors for the model, settings, thinking level and session tree.

![/tree: a session with two branches from the first answer, the current one highlighted](../web/assets/code/tree.png)

## The editor

Enter sends. Shift+Enter (or a trailing `\`) starts a new line. While the agent works, Enter queues a steering message, delivered at the next step of the current turn, and Option+Enter queues a follow-up, delivered when the turn ends. Option+Up brings queued messages back into the editor.

- `/` opens the command list, filtered as you type.
- `@` completes file names in the project.
- `!command` runs a shell command and adds its output to the context; `!!command` runs it without adding it.
- Ctrl+G edits the message in an external editor (`externalEditor` in settings.json, else `$VISUAL` or `$EDITOR`).
- Ctrl+V pastes from the clipboard.

The footer shows the folder as `~/...`, the git branch and status, the time of the last turn, the tokens sent and received, the context use, the last turn's generation speed (`17.9 tok/s`: generated tokens over the time spent generating them, summed over the turn's requests, prompt reading excluded; the first field dropped when the terminal is too narrow), and the model's full name and quantization. With a pack the speed is the engine's own measure; with another model it is counted from the stream, from the first token to the end.

## Commands

| command | what it does |
|---|---|
| `/settings` | open the settings menu |
| `/model` | switch model, pack or LoRA adapter, download a pack or an adapter, add or edit OpenAI-compatible models |
| `/scoped-models` | choose the models Ctrl+P cycles through |
| `/thinking` | set the thinking level |
| `/theme` | choose the color theme, with a live preview |
| `/new` | start a new session |
| `/resume` | open another session |
| `/tree` | move through the session tree and switch branches |
| `/fork` | start a new session from an earlier user message |
| `/clone` | duplicate the session at the current position |
| `/compact` | compact the session context now |
| `/name` | set the session's display name |
| `/session` | show the session's info and stats; with a pack in this process, also the generation and prompt reading speed of its requests |
| `/context` | show what fills the context window: the system prompt, context files, skills and tool definitions, then the conversation by kind (your messages, replies, thinking, files read, code written, commands and output, other tools, summaries), each with its tokens and share of the window, the free space and where auto-compaction starts. Once a reply has reported its usage the total is the footer's; the split, and the total before that, are estimated at about 4 characters a token |
| `/export` | write the session as HTML (default) or JSONL |
| `/import` | load a JSONL session, keeping its id and working directory |
| `/share` | upload the session as a secret GitHub gist |
| `/copy` | copy the last answer to the clipboard |
| `/trust` | save this project's trust decision |
| `/reload` | reload keybindings, skills, themes and context files |
| `/mcp` | manage MCP servers: sign in, reconnect, enable or disable, change exposure |
| `/monitor` | show the engine's live statistics |
| `/goal` | keep the agent working toward a condition until it is met; see [Goals](#goals) |
| `/plan` | plan mode: read-only tools, and the agent ends with a plan for you to approve; see [Plan mode](#plan-mode) |
| `/changelog` | show the release notes |
| `/hotkeys` | show all keyboard shortcuts |
| `/quit` | quit Saetta Code |

Skills add one command each, `/skill:name`; see [Context and skills](context-and-skills.md).

## Goals

`/goal <condition>` sets a goal and starts working on it at once, with the condition as the instruction (up to 4,000 characters). After each run the same model reads the conversation, in a request that continues the session's own (so the engine reads only the question) and that is not kept in the session, and answers whether the goal is met, not met yet, or impossible, with a reason. Not met yet: the reason goes back to the agent and another run starts. Met or impossible: the goal is cleared, with a line saying so. Since the check reads only the conversation, name something it can see, such as `make test passes` rather than `the code is correct`; a limit can be part of the condition (`or stop after 10 runs`).

While a goal is set the footer shows `goal`, and the agent may hand independent parts of the work to subagents (the `subagent` tool is offered for the goal's runs even without `--subagents`, unless `--no-tools`; the agent decides whether to use it). Plan mode and a goal do not mix: clear one before starting the other.

The loop stops, with the goal kept, when you press Esc, when the check fails three times in a row, and after three runs in a row without a tool call; your next prompt resumes it. A run that ends in an error clears it.

| command | what it does |
|---|---|
| `/goal <condition>` | set the goal (replacing any other) and start |
| `/goal` | show the goal, how long it has run, the runs checked and the last reason |
| `/goal clear` | clear it (also `stop`, `off`, `reset`, `none`, `cancel`); `/new` clears it too |

## Plan mode

`/plan` turns plan mode on or off; `/plan <prompt>` turns it on and sends the prompt. In plan mode a run offers only the read-only tools (read, grep, find, ls, and subagent when it is on, whose children get the same set) and `submit_plan`; bash, edit, write and MCP tools are left out, so nothing can change. The footer shows `plan`. The agent studies the code and calls `submit_plan` with its plan, which is shown and saved in `~/.saetta/plans/`. You then choose:

- **Yes, implement it**: plan mode ends and the agent implements the plan with every tool.
- **No, keep planning**: plan mode stays on; type what to change.

Turning plan mode on or off while the agent is busy applies from your next prompt. A prompt template of your own named `plan` or `goal` keeps its command.

## Keys

This is the list `/hotkeys` shows, with pi's default bindings on macOS.

### Navigation

| key | action |
|---|---|
| Up, Down, Left (Ctrl+B), Right (Ctrl+F) | move the cursor, browse history |
| Option+Left, Ctrl+Left, Option+B / Option+Right, Ctrl+Right, Option+F | move by word |
| Home, Ctrl+A | start of line |
| End, Ctrl+E | end of line |
| Ctrl+] | jump forward to a character |
| Ctrl+Option+] | jump backward to a character |
| Page Up / Page Down | scroll by page |

### Editing

| key | action |
|---|---|
| Enter | send the message |
| Shift+Enter, Ctrl+J | new line |
| Ctrl+W, Option+Backspace | delete the word before the cursor |
| Option+D, Option+Delete | delete the word after the cursor |
| Ctrl+U | delete to the start of the line |
| Ctrl+K | delete to the end of the line |
| Ctrl+Y | paste the most recently deleted text |
| Option+Y | cycle through deleted text after pasting |
| Ctrl+- | undo |

### Other

| key | action |
|---|---|
| Tab | path completion, accept autocomplete |
| Escape | cancel autocomplete, stop the turn |
| Ctrl+C | clear the editor (first), exit (second) |
| Ctrl+D | exit (when the editor is empty) |
| Ctrl+Z | suspend to the background |
| Shift+Tab | cycle the thinking level |
| Ctrl+P / Shift+Ctrl+P | cycle models |
| Ctrl+L | open the model selector |
| Ctrl+O | expand or collapse tool output |
| Ctrl+T | show or hide thinking blocks |
| Ctrl+G | edit the message in an external editor |
| Ctrl+X | copy the selection or the last answer |
| Option+Enter | queue a follow-up message |
| Option+Up | restore queued messages |
| Ctrl+V | paste from the clipboard |

Escape twice with an empty editor opens `/tree` (`doubleEscapeAction` in settings.json: `tree`, `fork` or `none`).

## Fullscreen

The UI runs fullscreen, with scrolling, mouse selection and its own scrollbar. Selecting text copies it; with `fullscreenCopyOnSelect` set to false in settings.json, Ctrl+X copies the selection instead. Ctrl+X copies the last answer when nothing is selected, as `/copy` does.
