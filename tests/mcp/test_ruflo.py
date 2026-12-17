"""Tests for the Ruflo MCP integration (ultron.mcp.ruflo + loader wiring).

No Node.js needed: launchers are resolved against a patched ``shutil.which``
and the MCP stack is mocked.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from ultron.core.config import MCPConfig, RufloConfig, UltronConfig
from ultron.mcp import ruflo
from ultron.mcp.loader import (
    build_transport,
    configured_servers,
    discover_server_tools,
)
from ultron.tools._stubs import ToolSpec
from ultron.tools.mcp_adapter import MCPToolAdapter, MCPToolProvider


def _which(**found):
    return lambda name: found.get(name)


# -- config -------------------------------------------------------------------


def test_ruflo_is_off_by_default():
    assert UltronConfig().tools.mcp.ruflo.enabled is False


def test_ruflo_section_loads_from_toml(tmp_path):
    from ultron.core.config import load_config

    path = tmp_path / "config.toml"
    path.write_text(
        '[tools.mcp.ruflo]\nenabled = true\nprovider = "ollama"\n'
        'tools = ["swarm_init", "agent_spawn"]\n'
    )
    cfg = load_config(path).tools.mcp.ruflo
    assert cfg.enabled is True
    assert cfg.provider == "ollama"
    assert ruflo.selected_tools(cfg) == ["swarm_init", "agent_spawn"]


# -- tool selection -----------------------------------------------------------


@pytest.mark.parametrize(
    ("tools", "expected"),
    [
        ("core", list(ruflo.CORE_TOOLS)),
        ("CORE", list(ruflo.CORE_TOOLS)),
        ("", list(ruflo.CORE_TOOLS)),
        ("all", []),
        ("swarm_init, ruflo_agent_spawn,", ["swarm_init", "agent_spawn"]),
    ],
)
def test_selected_tools(tools, expected):
    assert ruflo.selected_tools(RufloConfig(tools=tools)) == expected


def test_core_tools_leave_out_shell_browser_and_github():
    risky = ("terminal_", "browser_", "github_", "phone_")
    assert not [n for n in ruflo.CORE_TOOLS if n.startswith(risky)]


# -- provider -----------------------------------------------------------------


def test_omniroute_provider_env(monkeypatch):
    monkeypatch.delenv("OMNIROUTE_URL", raising=False)
    env = ruflo.provider_env(RufloConfig())
    assert env["RUFLO_PROVIDER"] == "ollama"  # Ruflo's OpenAI-compatible client
    assert env["OLLAMA_BASE_URL"] == "http://127.0.0.1:20128"
    assert env["OLLAMA_DEFAULT_MODEL"] == "ultron-free"
    assert env["OLLAMA_API_KEY"] == "local"  # no bearer token sent
    # Cloud keys are removed so Ruflo can't fall back to them.
    assert env["ANTHROPIC_API_KEY"] is None
    assert env["OPENROUTER_API_KEY"] is None


def test_ollama_provider_follows_ollama_host(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0:11434")
    monkeypatch.setenv("OMNIROUTE_LOCAL_FALLBACK", "llama3.2:3b")
    env = ruflo.provider_env(RufloConfig(provider="ollama"))
    assert env["OLLAMA_BASE_URL"] == "http://0.0.0.0:11434"
    assert env["OLLAMA_DEFAULT_MODEL"] == "llama3.2:3b"


def test_explicit_base_url_and_model_win():
    env = ruflo.provider_env(
        RufloConfig(base_url="http://box:9000/", model="qwen3-coder:30b")
    )
    assert env["OLLAMA_BASE_URL"] == "http://box:9000"
    assert env["OLLAMA_DEFAULT_MODEL"] == "qwen3-coder:30b"


def test_inherit_provider_changes_nothing():
    assert ruflo.provider_env(RufloConfig(provider="inherit")) == {}


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError, match="Unknown Ruflo provider"):
        ruflo.provider_env(RufloConfig(provider="mystery"))


# -- launcher -----------------------------------------------------------------


def test_launcher_prefers_config_command(tmp_path):
    with patch("shutil.which", _which(node="/bin/node")):
        cfg = RufloConfig(command="/opt/ruflo/bin/ruflo.js")
        assert ruflo.resolve_launcher(cfg, tmp_path) == [
            "/bin/node",
            "/opt/ruflo/bin/ruflo.js",
        ]


def test_launcher_uses_local_install_before_path(tmp_path):
    entry = ruflo.installed_entrypoint(tmp_path)
    entry.parent.mkdir(parents=True)
    entry.write_text("")
    with patch("shutil.which", _which(node="/bin/node", ruflo="/usr/bin/ruflo")):
        assert ruflo.resolve_launcher(RufloConfig(), tmp_path) == [
            "/bin/node",
            str(entry),
        ]


def test_launcher_falls_back_to_path_then_pinned_npx(tmp_path):
    with patch("shutil.which", _which(ruflo="/usr/bin/ruflo", npx="/usr/bin/npx")):
        assert ruflo.resolve_launcher(RufloConfig(), tmp_path) == ["/usr/bin/ruflo"]
    with patch("shutil.which", _which(npx="/usr/bin/npx")):
        assert ruflo.resolve_launcher(RufloConfig(version="3.88.0"), tmp_path) == [
            "/usr/bin/npx",
            "-y",
            "ruflo@3.88.0",
        ]
    with patch("shutil.which", _which()):
        assert ruflo.resolve_launcher(RufloConfig(), tmp_path) is None


def test_server_entry(tmp_path):
    with patch("shutil.which", _which(ruflo="/usr/bin/ruflo")):
        entry = ruflo.server_entry(RufloConfig(workdir=str(tmp_path)))
    assert entry["name"] == "ruflo"
    assert entry["command"] == "/usr/bin/ruflo"
    assert entry["args"] == ["mcp", "start"]
    assert entry["cwd"] == str(tmp_path)  # Ruflo's .swarm/ lands here
    assert entry["tool_prefix"] == "ruflo_"
    assert entry["include_tools"] == list(ruflo.CORE_TOOLS)
    assert entry["env"]["RUFLO_PROVIDER"] == "ollama"


def test_workdir_defaults_to_ultron_home(tmp_path):
    assert ruflo.resolve_workdir(RufloConfig(), tmp_path) == tmp_path / "ruflo"


def test_server_entry_without_ruflo_or_npx_explains(tmp_path):
    with patch("shutil.which", _which()):
        with pytest.raises(RuntimeError, match="ultron ruflo install"):
            ruflo.server_entry(RufloConfig(workdir=str(tmp_path)))


# -- loader wiring ------------------------------------------------------------


def test_configured_servers_adds_ruflo_when_enabled(tmp_path):
    mcp = MCPConfig(
        servers='[{"name": "other", "url": "http://x"}]',
        ruflo=RufloConfig(enabled=True, workdir=str(tmp_path / "state")),
    )
    with patch("shutil.which", _which(ruflo="/usr/bin/ruflo")):
        servers = configured_servers(mcp, tmp_path)
    assert [s["name"] for s in servers] == ["other", "ruflo"]
    assert (tmp_path / "state").is_dir()


def test_configured_servers_skips_missing_ruflo_with_warning(tmp_path, caplog):
    mcp = MCPConfig(ruflo=RufloConfig(enabled=True, workdir=str(tmp_path)))
    with patch("shutil.which", _which()), caplog.at_level("WARNING"):
        assert configured_servers(mcp, tmp_path) == []
    assert "Ruflo MCP server not started" in caplog.text


def test_configured_servers_respects_mcp_off(tmp_path):
    mcp = MCPConfig(enabled=False, ruflo=RufloConfig(enabled=True))
    assert configured_servers(mcp, tmp_path) == []


def test_duck_typed_config_without_real_ruflo_flag_is_ignored():
    mcp = MagicMock()
    mcp.enabled = True
    mcp.servers = ""
    # A MagicMock's .ruflo.enabled is truthy but not True: no Ruflo.
    assert configured_servers(mcp) == []


def test_build_transport_merges_env_and_cwd(monkeypatch, tmp_path):
    monkeypatch.setenv("KEEP_ME", "1")
    monkeypatch.setenv("DROP_ME", "secret")
    with patch("ultron.mcp.transport.StdioTransport") as stdio:
        build_transport(
            {
                "command": "ruflo",
                "args": ["mcp", "start"],
                "env": {"DROP_ME": None, "NEW": 5},
                "cwd": str(tmp_path),
                "timeout_seconds": 42,
            }
        )
    kwargs = stdio.call_args.kwargs
    assert kwargs["command"] == ["ruflo", "mcp", "start"]
    assert kwargs["env"]["KEEP_ME"] == "1"
    assert kwargs["env"]["NEW"] == "5"
    assert "DROP_ME" not in kwargs["env"]
    assert kwargs["cwd"] == str(tmp_path)
    assert kwargs["response_timeout"] == 42.0


def test_build_transport_plain_entry_is_unchanged():
    with patch("ultron.mcp.transport.StdioTransport") as stdio:
        build_transport({"command": "srv", "args": ["-v"]})
    stdio.assert_called_once_with(command=["srv", "-v"])


# -- prefixed tools -----------------------------------------------------------


def _client_with(*specs):
    client = MagicMock()
    client.list_tools.return_value = list(specs)
    client.call_tool.return_value = {"content": [{"type": "text", "text": "ok"}]}
    return client


def test_prefix_and_description_cut():
    client = _client_with(
        ToolSpec(
            name="agent_spawn",
            description="Spawn an agent. Use when native Task tool is wrong because...",
        )
    )
    (tool,) = MCPToolProvider(client).discover(
        prefix="ruflo_", description_cut=[" Use when native"]
    )
    assert tool.spec.name == "ruflo_agent_spawn"
    assert tool.spec.description == "Spawn an agent."
    assert isinstance(tool, MCPToolAdapter)
    assert tool.remote_name == "agent_spawn"

    result = tool.execute(agentType="researcher")
    client.call_tool.assert_called_once_with("agent_spawn", {"agentType": "researcher"})
    assert result.tool_name == "ruflo_agent_spawn"
    assert result.content == "ok"


def test_discover_server_tools_filters_on_server_names():
    client = _client_with(
        ToolSpec(name="swarm_init", description="a"),
        ToolSpec(name="terminal_execute", description="b"),
    )
    tools = discover_server_tools(
        client,
        {"include_tools": ["swarm_init"], "tool_prefix": "ruflo_"},
    )
    assert [t.spec.name for t in tools] == ["ruflo_swarm_init"]


def test_open_client_closes_on_failed_handshake(tmp_path):
    bad = MagicMock()
    bad.initialize.side_effect = RuntimeError("boom")
    with (
        patch("shutil.which", _which(ruflo="/usr/bin/ruflo")),
        patch("ultron.mcp.transport.StdioTransport"),
        patch("ultron.mcp.client.MCPClient", return_value=bad),
        pytest.raises(RuntimeError, match="boom"),
    ):
        ruflo.open_client(SimpleNamespace(**_cfg_fields(tmp_path)))
    bad.close.assert_called_once()


def _cfg_fields(tmp_path):
    cfg = RufloConfig(workdir=str(tmp_path))
    return {f: getattr(cfg, f) for f in RufloConfig.__dataclass_fields__}
