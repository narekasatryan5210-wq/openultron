"""MCP tool adapter — wraps external MCP server tools as native BaseTool instances."""

from __future__ import annotations

import dataclasses
from typing import Any, Iterable, List, Optional

from ultron.core.types import ToolResult
from ultron.mcp.client import MCPClient
from ultron.tools._stubs import BaseTool, ToolSpec


class MCPToolAdapter(BaseTool):
    """Wraps a single MCP-hosted tool as a native BaseTool.

    This adapter enables tools discovered from external MCP servers to
    be used seamlessly within Ultron agents via the ``ToolExecutor``.

    Parameters
    ----------
    client:
        The ``MCPClient`` connected to the external MCP server.
    tool_spec:
        The ``ToolSpec`` describing this tool (from ``MCPClient.list_tools()``).
        Its ``name`` is what agents see.
    remote_name:
        The tool's name on the MCP server, when it differs from
        ``tool_spec.name`` (e.g. a prefix was added to avoid clashing with a
        built-in tool). Defaults to ``tool_spec.name``.
    """

    tool_id = "mcp_adapter"

    def __init__(
        self,
        client: MCPClient,
        tool_spec: ToolSpec,
        *,
        remote_name: Optional[str] = None,
    ) -> None:
        self._client = client
        self._spec = tool_spec
        self._remote_name = remote_name or tool_spec.name

    @property
    def remote_name(self) -> str:
        return self._remote_name

    @property
    def spec(self) -> ToolSpec:
        return self._spec

    def execute(self, **params: Any) -> ToolResult:
        """Execute the remote MCP tool and return a ToolResult."""
        try:
            result = self._client.call_tool(self._remote_name, params)
            content_parts = result.get("content", [])
            text = "\n".join(
                p.get("text", "") for p in content_parts if isinstance(p, dict)
            )
            return ToolResult(
                tool_name=self._spec.name,
                content=text,
                success=not result.get("isError", False),
            )
        except Exception as exc:
            return ToolResult(
                tool_name=self._spec.name,
                content=f"MCP tool error: {exc}",
                success=False,
            )


class MCPToolProvider:
    """Discovers tools from an MCP server and returns BaseTool adapters.

    Parameters
    ----------
    client:
        The ``MCPClient`` connected to the MCP server.
    """

    def __init__(self, client: MCPClient) -> None:
        self._client = client

    def discover(
        self,
        *,
        prefix: str = "",
        description_cut: Iterable[str] = (),
    ) -> List[BaseTool]:
        """Discover available tools and return them as BaseTool adapters.

        ``prefix`` is prepended to each name agents see (calls still use the
        server's name). Each ``description_cut`` marker ends the description
        where it first appears, to drop boilerplate a server writes for
        other clients.
        """
        cuts = [c for c in description_cut if c]
        tools: List[BaseTool] = []
        for spec in self._client.list_tools():
            remote = spec.name
            if prefix or cuts:
                desc = spec.description or ""
                for cut in cuts:
                    idx = desc.find(cut)
                    if idx > 0:
                        desc = desc[:idx].rstrip()
                spec = dataclasses.replace(
                    spec, name=f"{prefix}{remote}", description=desc
                )
            tools.append(MCPToolAdapter(self._client, spec, remote_name=remote))
        return tools


__all__ = ["MCPToolAdapter", "MCPToolProvider"]
