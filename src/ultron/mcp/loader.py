"""Shared helper for loading MCP server tools from a TOML config blob.

Used by ``cli/ask.py``, ``cli/serve.py``, ``system/builder.py`` and
``server/agent_manager_routes.py`` so each call site doesn't reimplement
the server-config → transport → client → discovered-tools pipeline.

The returned tuple of ``(tools, clients)`` is load-bearing: the caller
MUST hold a reference to ``clients`` for as long as the tools are used,
otherwise the MCP transport sessions get garbage-collected and the
underlying HTTP connections close mid-execution (see #461 adversarial
review). The recommended pattern is to stash the client list on the
agent so they share its lifetime:

    tools, mcp_clients = load_mcp_tools_from_config(config.tools.mcp)
    agent = AgentCls(tools=tools, ...)
    agent._mcp_clients = mcp_clients   # keep transports alive
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from ultron.core.types import ToolSpec  # noqa: F401
    from ultron.mcp.client import MCPClient
    from ultron.tools._stubs import BaseTool

logger = logging.getLogger(__name__)


def configured_servers(
    mcp_cfg: Any, config_dir: Optional[Path] = None
) -> list[dict[str, Any]]:
    """Every MCP server entry to start: ``servers`` plus Ruflo, if enabled.

    Returns ``[]`` when MCP is disabled. A malformed ``servers`` blob, or an
    enabled Ruflo that can't be found, is logged and left out; the rest still
    load.
    """
    if getattr(mcp_cfg, "enabled", False) is not True:
        return []

    servers: list[dict[str, Any]] = []
    servers_blob = getattr(mcp_cfg, "servers", None)
    if servers_blob:
        try:
            if isinstance(servers_blob, str):
                from ultron.core.config import resolve_mcp_servers
                from ultron.core.paths import get_config_dir

                parsed = resolve_mcp_servers(
                    servers_blob, config_dir or get_config_dir()
                )
            else:
                parsed = servers_blob
        except (OSError, UnicodeError, ValueError, TypeError) as exc:
            logger.warning("Failed to parse MCP servers config: %s", exc)
            parsed = []
        if isinstance(parsed, list):
            servers.extend(parsed)
        else:
            logger.warning(
                "MCP servers config is not a list (got %r) — skipping MCP discovery",
                type(parsed).__name__,
            )

    ruflo_cfg = getattr(mcp_cfg, "ruflo", None)
    if getattr(ruflo_cfg, "enabled", False) is True:
        from ultron.mcp import ruflo

        try:
            entry = ruflo.server_entry(ruflo_cfg, config_dir)
        except (RuntimeError, ValueError) as exc:
            logger.warning("Ruflo MCP server not started: %s", exc)
        else:
            Path(entry["cwd"]).mkdir(parents=True, exist_ok=True)
            servers.append(entry)
    return servers


def build_transport(cfg: dict[str, Any]):
    """The transport for one server entry, or None if it names neither a
    ``url`` nor a ``command``.

    Stdio entries may also carry ``env`` (overrides on top of this process's
    environment; a ``null`` value removes the variable), ``cwd`` and
    ``timeout_seconds``.
    """
    from ultron.mcp.transport import StdioTransport, StreamableHTTPTransport

    url = cfg.get("url")
    if url:
        return StreamableHTTPTransport(url=url, token=cfg.get("token"))
    command = cfg.get("command", "")
    if not command:
        return None

    kwargs: dict[str, Any] = {}
    env_overrides = cfg.get("env")
    if env_overrides:
        import os

        env = dict(os.environ)
        for key, value in env_overrides.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = str(value)
        kwargs["env"] = env
    if cfg.get("cwd"):
        kwargs["cwd"] = str(Path(cfg["cwd"]).expanduser())
    if cfg.get("timeout_seconds"):
        kwargs["response_timeout"] = float(cfg["timeout_seconds"])
    return StdioTransport(command=[command] + list(cfg.get("args", [])), **kwargs)


def _remote_name(tool: "BaseTool") -> str:
    name = getattr(tool, "remote_name", None)
    return name if isinstance(name, str) else tool.spec.name


def discover_server_tools(client: "MCPClient", cfg: dict[str, Any]) -> list["BaseTool"]:
    """Tools of one connected server, after its ``include_tools`` /
    ``exclude_tools`` (server names) and ``tool_prefix`` / ``description_cut``.
    """
    from ultron.tools.mcp_adapter import MCPToolProvider

    provider = MCPToolProvider(client)
    prefix = cfg.get("tool_prefix", "")
    cut = cfg.get("description_cut", [])
    if prefix or cut:
        discovered = provider.discover(prefix=prefix, description_cut=cut)
    else:
        discovered = provider.discover()

    include_tools = set(cfg.get("include_tools", []))
    exclude_tools = set(cfg.get("exclude_tools", []))
    if include_tools:
        discovered = [t for t in discovered if _remote_name(t) in include_tools]
    if exclude_tools:
        discovered = [t for t in discovered if _remote_name(t) not in exclude_tools]
    return discovered


def load_mcp_tools_from_config(
    mcp_cfg: Any,
    *,
    allowed_names: Optional[set[str]] = None,
    config_dir: Optional[Path] = None,
) -> tuple[list["BaseTool"], list["MCPClient"]]:
    """Load tools from every server in ``mcp_cfg.servers`` (and Ruflo).

    Returns ``(tools, clients)``. ``clients`` is the list of live
    ``MCPClient`` instances — keep a reference or the transports get
    GC'd. Failures in any single server are logged and that server is
    skipped; the rest are returned as a best-effort batch.

    ``servers`` is either inline JSON or a path to a JSON file, resolved
    exactly like ``SystemBuilder`` does via
    :func:`ultron.core.config.resolve_mcp_servers`. Relative paths are
    resolved against ``config_dir`` — pass ``config._config_dir`` — which
    defaults to the Ultron home directory. ``[tools.mcp.ruflo]`` adds
    Ruflo's server (see :mod:`ultron.mcp.ruflo`).

    ``allowed_names`` is an outer filter applied after each server's
    own include/exclude filter. Pass the caller's `--tools`/`enabled`
    list to honour CLI scoping; pass ``None`` to take every tool.

    Returns ``([], [])`` when mcp is disabled or no servers are
    configured — no exception, no warning.
    """
    server_list = configured_servers(mcp_cfg, config_dir)
    if not server_list:
        return [], []

    # Imported lazily so that `ultron.mcp.loader` can be imported
    # cheaply from CLI startup paths without dragging in the heavy MCP
    # client stack until something actually wants to discover tools.
    from ultron.mcp.client import MCPClient

    tools: list["BaseTool"] = []
    clients: list["MCPClient"] = []

    for server_cfg in server_list:
        try:
            cfg = json.loads(server_cfg) if isinstance(server_cfg, str) else server_cfg
            name = cfg.get("name", "<unnamed>")
            transport = build_transport(cfg)
            if transport is None:
                logger.warning(
                    "MCP server '%s' has neither 'url' nor 'command' — skipping",
                    name,
                )
                continue

            client = MCPClient(transport)
            try:
                client.initialize()
            except Exception:
                # Not yet in `clients`, so nothing else will ever close it
                # (and the underlying subprocess/connection pool) if we
                # don't do it here (#753).
                try:
                    client.close()
                except Exception as cleanup_exc:
                    # Cleanup is best-effort here.  Preserve the initialize()
                    # exception as the discovery failure while still making a
                    # failed cleanup visible to operators.
                    logger.warning(
                        "Failed to close MCP client for '%s' after "
                        "initialization failed: %s",
                        name,
                        cleanup_exc,
                        exc_info=True,
                    )
                raise
            clients.append(client)

            discovered = discover_server_tools(client, cfg)
            if allowed_names:
                discovered = [t for t in discovered if t.spec.name in allowed_names]

            tools.extend(discovered)
            logger.info(
                "Discovered %d MCP tools from server '%s'", len(discovered), name
            )
        except Exception as exc:  # per-server isolation
            logger.warning(
                "Failed to discover MCP tools from '%s': %s",
                cfg.get("name", "<unnamed>") if "cfg" in locals() else "<unparsed>",
                exc,
            )
            continue

    return tools, clients
