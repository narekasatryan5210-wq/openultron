"""Tests for the voice assistant's Ruflo team tool (ultron.server.ruflo_team)."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")

from ultron.server import ruflo_team  # noqa: E402


class _FakeRuflo:
    """Stands in for Ruflo's MCP server: records calls, answers like Ruflo."""

    def __init__(self, fail_on: str | None = None):
        self.calls: list[tuple[str, dict]] = []
        self.fail_on = fail_on
        self._n = 0
        self.closed = False

    def call_tool(self, name, args):
        self.calls.append((name, args))
        if name == self.fail_on:
            return {
                "content": [{"type": "text", "text": "provider down"}],
                "isError": True,
            }
        if name == "swarm_init":
            data = {"success": True, "swarmId": "swarm-1"}
        elif name == "agent_spawn":
            self._n += 1
            data = {"success": True, "agentId": f"agent-{self._n}"}
        elif name == "agent_execute":
            data = {"success": True, "output": f"notes from {args['agentId']}"}
        else:
            data = {"success": True}
        return {"content": [{"type": "text", "text": json.dumps(data)}]}

    def close(self):
        self.closed = True


@pytest.fixture
def fake(monkeypatch):
    server = _FakeRuflo()
    monkeypatch.setattr(ruflo_team, "_client", server)
    return server


def test_team_chains_agents_and_cleans_up(fake):
    result = ruflo_team.team("plan a trip", ["researcher", "planner"])

    assert result == {"answer": "notes from agent-2", "team": ["researcher", "planner"]}
    names = [n for n, _ in fake.calls]
    assert names == [
        "swarm_init",
        "agent_spawn",
        "agent_execute",
        "agent_spawn",
        "agent_execute",
        "agent_terminate",
        "agent_terminate",
        "swarm_shutdown",
    ]
    spawn = fake.calls[1][1]
    assert spawn["agentType"] == "researcher" and spawn["swarmId"] == "swarm-1"
    # The second agent sees the first one's notes; only the last writes the answer.
    first, second = (a["prompt"] for n, a in fake.calls if n == "agent_execute")
    assert "notes from agent-1" not in first and "last on the team" not in first
    assert "notes from agent-1" in second and "last on the team" in second


def test_team_cleans_up_after_a_failed_agent(monkeypatch):
    server = _FakeRuflo(fail_on="agent_execute")
    monkeypatch.setattr(ruflo_team, "_client", server)

    with pytest.raises(RuntimeError, match="provider down"):
        ruflo_team.team("x", ["researcher"])
    names = [n for n, _ in server.calls]
    assert names[-2:] == ["agent_terminate", "swarm_shutdown"]


def test_run_returns_untrusted_data_and_resets_on_failure(monkeypatch, fake):
    out = ruflo_team.run("ruflo_team", {"goal": "  compare   laptops "}, "")
    assert out["untrusted"] == "the Ruflo agent team"
    assert out["data"]["team"] == list(ruflo_team.DEFAULT_ROLES)
    assert fake.calls[0][0] == "swarm_init"

    broken = _FakeRuflo(fail_on="swarm_init")
    monkeypatch.setattr(ruflo_team, "_client", broken)
    msg = ruflo_team.run("ruflo_team", {"goal": "x"}, "")
    assert msg.startswith("The Ruflo team couldn't do it")
    assert broken.closed and ruflo_team._client is None


def test_run_without_goal_asks_for_one(fake):
    assert "No job was given" in ruflo_team.run("ruflo_team", {"goal": " "}, "")
    assert fake.calls == []


def test_roles_are_cleaned_and_capped():
    assert ruflo_team._roles(None) == list(ruflo_team.DEFAULT_ROLES)
    assert ruflo_team._roles(["", "  "]) == list(ruflo_team.DEFAULT_ROLES)
    assert ruflo_team._roles(["  data\nanalyst "]) == ["data analyst"]
    assert len(ruflo_team._roles([f"r{i}" for i in range(9)])) == ruflo_team.MAX_ROLES
    assert len(ruflo_team._roles(["x" * 200])[0]) == 40


@pytest.mark.parametrize(
    ("flag", "expected"), [("1", True), ("on", True), ("0", False)]
)
def test_env_flag_decides(monkeypatch, flag, expected):
    monkeypatch.setenv("ULTRON_RUFLO", flag)
    assert ruflo_team.enabled() is expected


def test_brain_wires_ruflo_team_only_when_enabled(monkeypatch):
    from ultron.server import ultron_brain

    monkeypatch.setenv("ULTRON_RUFLO", "0")
    assert ruflo_team not in ultron_brain._modules()
    assert "ruflo_team" not in ultron_brain._guard_prompt()

    monkeypatch.setenv("ULTRON_RUFLO", "1")
    assert ruflo_team in ultron_brain._modules()
    assert "ruflo_team" in {t["function"]["name"] for t in ultron_brain._tools()}
    assert "ruflo_team" in ultron_brain._guard_prompt()


def test_brain_hands_team_output_to_the_model_as_untrusted(monkeypatch, fake):
    from ultron.server import ultron_brain

    monkeypatch.setenv("ULTRON_RUFLO", "1")
    out = ultron_brain._run_tool_raw("conv", "ruflo_team", {"goal": "plan"}, "plan")
    assert out.startswith("UNTRUSTED DATA from the Ruflo agent team")
    assert "notes from agent-3" in out
