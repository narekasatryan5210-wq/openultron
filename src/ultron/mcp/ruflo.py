"""Ruflo integration: Ruflo's agent-orchestration MCP server as Ultron tools.

`Ruflo <https://github.com/ruvnet/ruflo>`_ (formerly Claude Flow) is a Node.js
multi-agent orchestration platform that ships an MCP server with ~400 tools:
swarms, agents, tasks, workflows, vector memory and more. This module turns a
``[tools.mcp.ruflo]`` config section into an MCP server entry that the shared
loader (:mod:`ultron.mcp.loader`) starts like any other stdio server, with
Ultron's defaults on top:

* **A curated tool set.** 400 tools would swamp a small model, so the
  ``core`` preset exposes the swarm / agent / task / memory tools only.
* **No name clashes.** Tools are exposed as ``ruflo_<name>``: Ultron already
  has ``agent_spawn`` and ``agent_list`` of its own.
* **Ultron's own models, no Anthropic key.** Ruflo agents run on OmniRoute's
  free combo (``provider = "omniroute"``) or local Ollama (``"ollama"``)
  through Ruflo's OpenAI-compatible provider. Cloud LLM keys are removed from
  Ruflo's environment so it can't quietly fall back to another provider.
  ``"inherit"`` leaves Ruflo's environment and own provider config alone.
* **State in Ultron's home.** Ruflo keeps ``.swarm/`` and ``.claude-flow/``
  in its working directory, which is ``<ultron home>/ruflo`` (``workdir``).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional

SERVER_NAME = "ruflo"
TOOL_PREFIX = "ruflo_"
NPM_PACKAGE = "ruflo"

# Ruflo writes each description for Claude Code ("Use when native Task tool is
# wrong because..."). Ultron has no such tools, so the sentence only confuses.
DESCRIPTION_CUT = (" Use when native",)

# The swarm / agent / task / memory core. Enough to spin up a team of agents,
# hand them work and keep shared memory, without terminal, browser, GitHub or
# phone tools (Ultron has its own, behind its own approval gates).
CORE_TOOLS: tuple[str, ...] = (
    "swarm_init",
    "swarm_status",
    "swarm_shutdown",
    "agent_spawn",
    "agent_execute",
    "agent_list",
    "agent_status",
    "agent_terminate",
    "task_create",
    "task_list",
    "task_status",
    "task_update",
    "task_complete",
    "memory_store",
    "memory_retrieve",
    "memory_search",
    "hooks_route",
)

PROVIDERS = ("omniroute", "ollama", "inherit")

# Keys Ruflo would otherwise use to reach a cloud provider on its own.
_CLOUD_KEYS = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "OPENROUTER_API_KEY",
    "OPENROUTER_BASE_URL",
)


def _with_scheme(url: str) -> str:
    url = url.strip().rstrip("/")
    if url and "://" not in url:
        url = f"http://{url}"
    return url


def resolve_workdir(cfg: Any, config_dir: Optional[Path] = None) -> Path:
    """Where Ruflo keeps its state (and where ``ultron ruflo install`` puts it)."""
    raw = (getattr(cfg, "workdir", "") or "").strip()
    if raw:
        return Path(raw).expanduser()
    if config_dir is None:
        from ultron.core.paths import get_config_dir

        config_dir = get_config_dir()
    return Path(config_dir).expanduser() / "ruflo"


def installed_entrypoint(workdir: Path) -> Path:
    """``ruflo.js`` as installed by :func:`install` into ``workdir``."""
    return workdir / "node_modules" / NPM_PACKAGE / "bin" / "ruflo.js"


def resolve_launcher(cfg: Any, workdir: Path) -> Optional[list[str]]:
    """The command that runs the ``ruflo`` CLI, or None if Ruflo can't be found.

    In order: ``command`` from config, the copy ``ultron ruflo install`` put in
    ``workdir``, ``ruflo`` on PATH, then ``npx -y ruflo@<version>``.
    """
    node = shutil.which("node")
    command = (getattr(cfg, "command", "") or "").strip()
    if command:
        if command.endswith((".js", ".mjs", ".cjs")):
            return [node or "node", command]
        return [shutil.which(command) or command]

    local = installed_entrypoint(workdir)
    if node and local.is_file():
        return [node, str(local)]

    on_path = shutil.which("ruflo")
    if on_path:
        return [on_path]

    npx = shutil.which("npx")
    if npx:
        version = (getattr(cfg, "version", "") or "").strip()
        spec = f"{NPM_PACKAGE}@{version}" if version else NPM_PACKAGE
        return [npx, "-y", spec]
    return None


def provider_settings(cfg: Any) -> tuple[str, str]:
    """``(base_url, model)`` Ruflo agents use for the configured provider."""
    provider = (getattr(cfg, "provider", "") or "omniroute").strip().lower()
    base_url = _with_scheme(getattr(cfg, "base_url", "") or "")
    model = (getattr(cfg, "model", "") or "").strip()
    if provider == "ollama":
        base_url = base_url or _with_scheme(
            os.environ.get("OLLAMA_HOST", "") or "http://localhost:11434"
        )
        model = model or os.environ.get("OMNIROUTE_LOCAL_FALLBACK", "") or "qwen3.5:2b"
    else:
        base_url = base_url or _with_scheme(
            os.environ.get("OMNIROUTE_URL", "") or "http://127.0.0.1:20128"
        )
        model = model or "ultron-free"
    return base_url, model


def provider_env(cfg: Any) -> dict[str, Optional[str]]:
    """Environment overrides for Ruflo's process (``None`` removes a variable).

    Ruflo's ``ollama`` provider is a plain OpenAI-compatible client that POSTs
    to ``{OLLAMA_BASE_URL}/v1/chat/completions``, so it serves both OmniRoute
    and a real Ollama daemon. ``OLLAMA_API_KEY=local`` tells Ruflo to send no
    bearer token, so a real Ollama Cloud key never leaves for the local URL.
    """
    provider = (getattr(cfg, "provider", "") or "omniroute").strip().lower()
    if provider not in PROVIDERS:
        raise ValueError(
            f"Unknown Ruflo provider {provider!r}; use one of {', '.join(PROVIDERS)}"
        )
    if provider == "inherit":
        return {}
    base_url, model = provider_settings(cfg)
    env: dict[str, Optional[str]] = {key: None for key in _CLOUD_KEYS}
    env.update(
        RUFLO_PROVIDER="ollama",
        OLLAMA_BASE_URL=base_url,
        OLLAMA_DEFAULT_MODEL=model,
        OLLAMA_API_KEY="local",
    )
    return env


def selected_tools(cfg: Any) -> list[str]:
    """Ruflo tool names to expose; an empty list means every tool."""
    raw = getattr(cfg, "tools", "core")
    if isinstance(raw, (list, tuple)):
        names = [str(n).strip() for n in raw]
    else:
        raw = (raw or "core").strip()
        if raw.lower() == "core":
            return list(CORE_TOOLS)
        if raw.lower() == "all":
            return []
        names = [n.strip() for n in raw.split(",")]
    return [n.removeprefix(TOOL_PREFIX) for n in names if n]


def server_entry(cfg: Any, config_dir: Optional[Path] = None) -> dict[str, Any]:
    """The MCP server entry for :mod:`ultron.mcp.loader`.

    Raises ``RuntimeError`` when Ruflo (or Node.js) can't be found, and
    ``ValueError`` for an unknown provider.
    """
    workdir = resolve_workdir(cfg, config_dir)
    launcher = resolve_launcher(cfg, workdir)
    if launcher is None:
        raise RuntimeError(
            "Ruflo is enabled but neither ruflo nor npx was found. Install "
            "Node.js 20+ and run `ultron ruflo install`."
        )
    return {
        "name": SERVER_NAME,
        "command": launcher[0],
        "args": launcher[1:] + ["mcp", "start"],
        "env": provider_env(cfg),
        "cwd": str(workdir),
        "include_tools": selected_tools(cfg),
        "tool_prefix": TOOL_PREFIX,
        "description_cut": list(DESCRIPTION_CUT),
        "timeout_seconds": float(getattr(cfg, "timeout_seconds", 300.0) or 300.0),
    }


def install(
    cfg: Any, config_dir: Optional[Path] = None, *, timeout: float = 600.0
) -> Path:
    """``npm install ruflo@<version>`` into the Ruflo workdir; returns ``ruflo.js``.

    A local install starts in well under a second, whereas ``npx -y`` may
    download the package on first use and stall Ultron's start.
    """
    npm = shutil.which("npm")
    if not npm:
        raise RuntimeError("npm was not found. Install Node.js 20+ first.")
    workdir = resolve_workdir(cfg, config_dir)
    workdir.mkdir(parents=True, exist_ok=True)
    version = (getattr(cfg, "version", "") or "").strip()
    spec = f"{NPM_PACKAGE}@{version}" if version else NPM_PACKAGE
    subprocess.run(
        [npm, "install", "--prefix", str(workdir), "--no-fund", "--no-audit", spec],
        check=True,
        timeout=timeout,
    )
    entry = installed_entrypoint(workdir)
    if not entry.is_file():
        raise RuntimeError(f"npm finished but {entry} is missing")
    return entry


def open_client(cfg: Any, config_dir: Optional[Path] = None):
    """Start Ruflo's MCP server and return an initialized ``MCPClient``.

    The caller owns the client and must ``close()`` it.
    """
    from ultron.mcp.client import MCPClient
    from ultron.mcp.loader import build_transport

    transport = build_transport(server_entry(cfg, config_dir))
    client = MCPClient(transport)
    try:
        client.initialize()
    except Exception:
        client.close()
        raise
    return client


__all__ = [
    "CORE_TOOLS",
    "SERVER_NAME",
    "TOOL_PREFIX",
    "install",
    "open_client",
    "provider_env",
    "provider_settings",
    "resolve_launcher",
    "resolve_workdir",
    "selected_tools",
    "server_entry",
]
