# Ruflo Agent Swarms

[Ruflo](https://github.com/ruvnet/ruflo) (formerly Claude Flow) is an open-source
multi-agent orchestration platform: swarms, specialised agents, tasks and
shared vector memory, served as an MCP server. Ultron can start it for you and
use it in two ways:

- **By voice.** Say *"Ultron, get a team to plan a two-day trip to Yerevan"*. The
  `ruflo_team` tool hands the job to a Ruflo swarm. Each agent (by default a
  researcher, a planner and a reviewer) works on it in turn and builds on the
  previous agent's notes, and Ultron reads you the final answer.
- **As agent tools.** `ultron ask`, `ultron chat`, `ultron serve` and the agent
  framework get 17 `ruflo_*` tools: `ruflo_swarm_init`, `ruflo_agent_spawn`,
  `ruflo_agent_execute`, `ruflo_task_create`, `ruflo_memory_search` and the rest
  of the swarm / agent / task / memory core.

It is off until you turn it on.

## Set up

You need [Node.js](https://nodejs.org) 20 or newer.

```bash
ultron ruflo install     # npm-installs ruflo into ~/.openjarvis/ruflo and turns it on
ultron ruflo status      # checks Node, the provider, and starts Ruflo's MCP server
```

Then restart Ultron. To try a team from the terminal:

```bash
ultron ruflo team "compare three budget laptops for programming"
ultron ruflo team --role analyst --role writer "summarise the pros and cons of remote work"
```

`ultron ruflo tools` lists the tools agents see (`--all` lists all ~400).

## Your models, no Anthropic key

On its own, Ruflo runs its agents on Anthropic's API. Inside Ultron they run on
the same models as Ultron:

| `provider`             | Agents run on                                                     |
|------------------------|-------------------------------------------------------------------|
| `omniroute` (default)  | OmniRoute's free combo (`ultron-free`) at `127.0.0.1:20128`       |
| `ollama`               | Your local Ollama (`OLLAMA_HOST`), model `qwen3.5:2b` by default  |
| `inherit`              | Ruflo's own provider settings and API keys, unchanged             |

For `omniroute` and `ollama`, Ultron removes `ANTHROPIC_API_KEY`,
`ANTHROPIC_AUTH_TOKEN` and `OPENROUTER_API_KEY` from Ruflo's environment, so its
agents can't quietly fall back to a paid cloud provider.

## What the agents can and can't do

The voice team's agents only think and write. They get no tools, so they can't
touch your PC, the web or your email. Ultron's own tools do that, behind their
usual approval gates. What the team writes goes back to Ultron's model marked
as untrusted data, like web results.

The `core` tool set leaves out Ruflo's terminal, browser, GitHub and phone
tools. If you choose `tools = "all"` or name extra tools, an agent using
Ultron's framework can call them directly, and those calls don't go through
Ultron's voice-assistant approvals. Only add the tools you need.

Ruflo keeps its state (`.swarm/`, `.claude-flow/`) in `~/.openjarvis/ruflo`,
never in the folder you run Ultron from.

## Configuration

```toml
[tools.mcp.ruflo]
enabled = true
provider = "omniroute"    # omniroute | ollama | inherit
model = ""                # "" = ultron-free (omniroute) or qwen3.5:2b (ollama)
base_url = ""             # any OpenAI-compatible server; "" = the provider's default
tools = "core"            # core | all | ["swarm_init", "agent_spawn", ...]
version = "3.88.0"        # npm version for `ultron ruflo install` and npx
command = ""              # your own ruflo launcher (path to ruflo or ruflo.js)
workdir = ""              # Ruflo's state dir; "" = ~/.openjarvis/ruflo
timeout_seconds = 300
```

Ultron finds Ruflo in this order: `command`, then the copy installed by
`ultron ruflo install`, then `ruflo` on your PATH, then `npx -y ruflo@<version>`.
The first `npx` run downloads Ruflo, so install it first.

`ULTRON_RUFLO=1` turns the voice `ruflo_team` tool on without editing the config,
and `ULTRON_RUFLO=0` turns it off. The `ruflo_*` agent tools follow
`enabled` only.

If you limit tools with `[tools] enabled = "..."`, add the `ruflo_*` names you
want there too, as you would for any MCP server.
