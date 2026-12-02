# Context and skills

Saetta Code builds its system prompt as pi does: pi's base prompt with the tool descriptions, then the context files, then the skills, with your own additions where you put them.

## Context files

At the start of a session the agent loads:

1. The agent folder's own `AGENTS.md` (global instructions for every project).
2. One file per directory from the filesystem root down to the working directory: the first of `AGENTS.override.md`, `AGENTS.md`, `AGENTS.MD`, `CLAUDE.md`, `CLAUDE.MD` found there.

A repository's existing `CLAUDE.md` is picked up as it is. In a git worktree nested inside its main repository, the main repository's file is skipped. Context files load whether or not the project is trusted. The startup screen lists the files it loaded; `/reload` reads them again.

## The system prompt

| file | effect |
|---|---|
| `.pi/SYSTEM.md` (trusted project), else `SYSTEM.md` in the agent folder | replaces pi's base prompt |
| `.pi/APPEND_SYSTEM.md` (trusted project), else `APPEND_SYSTEM.md` in the agent folder | is appended to the prompt |

On the command line, `--system-prompt` and `--append-system-prompt` take text or a file and take the place of those files:

```sh
saetta code --append-system-prompt "Answer in British English." -p "explain src/lexer.c"
saetta code --system-prompt prompts/reviewer.md
```

## Skills

A skill is a folder with a `SKILL.md` file (or a single Markdown file) whose frontmatter gives its name and description. The model sees the list of skills and reads a skill's file when the task calls for it.

```markdown
---
name: release
description: Cut a release of this project. Bump the version, update the changelog and tag it.
---

1. Bump `VERSION` in src/main.c.
2. ...
```

Skills are found in, in order of precedence:

| where | scope |
|---|---|
| `skills` entries in `.pi/settings.json` | project (trusted) |
| `skills` entries in the agent folder's `settings.json` | user |
| `.pi/skills/` | project (trusted) |
| `.agents/skills/` in the working directory and each parent up to the git root | project (trusted) |
| `skills/` in the agent folder | user |
| `~/.agents/skills/` | user |

`skills` entries in settings.json are paths (to a skill file or folder, or a folder of skills); as in pi, entries can also be glob patterns, a `!` before one excludes the skills it matches, and `+` or `-` forces one on or off.

```sh
saetta code --skill ~/skills/release      # load this skill too (can be repeated)
saetta code --no-skills                   # no discovery; --skill paths still load
```

Each skill also becomes a command, `/skill:name`, which puts the skill into the conversation with any text after it as the request:

```text
/skill:release 0.17.0
```

`enableSkillCommands: false` in settings.json (Skill commands in `/settings`) turns those commands off. `/reload` picks up new or changed skills.

![A skill loaded at startup and invoked with /skill:name](../web/assets/code/skill.png)

## Prompt templates

A prompt template is a Markdown file whose name becomes a command: `review.md` is `/review`. Typing `/review src/main.c "error paths"` sends the file's text with the arguments filled in, as pi does: `$1`, `$2`, ... for each argument, `$@` or `$ARGUMENTS` for all of them, `${2:-default}` for a default and `${@:2}` for the arguments from the second on. Quotes group an argument.

```markdown
---
description: Review a file
argument-hint: <file> [focus]
---
Review $1, focusing on ${2:-correctness}.
```

Templates are found in `prompts/` in the agent folder, `.pi/prompts/` (trusted projects), the `prompts` entries of settings.json and packages. `--prompt-template PATH` loads one more; `--no-prompt-templates` (`-np`) turns discovery off.

## Packages

Saetta Code installs pi packages: skills, prompt templates and themes shared on npm or git. They go where pi puts them, so a package installed by one is seen by the other.

```sh
saetta code install npm:@someone/pi-tools      # npm, a version with @1.2.3
saetta code install git:github.com/user/repo   # git, a tag or commit with @v1
saetta code install ./my-package -l            # a local folder; -l: this project's .pi/settings.json
saetta code list                               # what is installed, user and project
saetta code update                             # every package not pinned to a version
saetta code remove npm:@someone/pi-tools       # uninstall works too
```

A package declares its resources in package.json under `"pi"` (`skills`, `prompts`, `themes`, `extensions`) or keeps them in folders of those names. A `saetta-plugin.json` at the package's root takes the place of package.json's `"pi"` and can also declare MCP servers ([MCP](mcp.md#servers-from-packages)). The `packages` entry in settings.json can be a source or an object filtering what it loads, as in pi: `{"source": "npm:pkg", "prompts": ["!prompts/off.md"]}`. A configured package that is missing is installed at startup (not with `PI_OFFLINE=1`). Project packages load only in a trusted project. Extensions, pi's TypeScript plugins, are listed at startup but not run.

## Project trust

Project resources can change what the agent does, so a folder with them (in `.pi/`: `settings.json`, `mcp.json`, `skills`, `SYSTEM.md`, `APPEND_SYSTEM.md` and pi's other resource folders; or `.agents/skills`) is trusted before they load. Trust is shared with pi through `trust.json` in the agent folder.

The first time, the agent asks:

```text
Trust project folder?
/Users/me/src/my-project

> Trust
  Trust parent folder (/Users/me/src)
  Trust (this session only)
  Do not trust
  Do not trust (this session only)
```

- `/trust` saves a decision for the current folder later.
- `--approve` (`-a`) trusts the project for this session, `--no-approve` (`-na`) does not.
- `defaultProjectTrust` in settings.json, `always` or `never`, answers without asking. Without a terminal to ask in (print, JSON and rpc modes), an undecided project is not trusted.

An untrusted project still gets its context files; its settings, skills, prompt files and MCP servers are left out.
