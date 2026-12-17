"""Ruflo agent teams for the voice assistant (opt-in).

"Ultron, get a team to plan my week of revision" hands the job to a Ruflo swarm
(see :mod:`ultron.mcp.ruflo`): one Ruflo agent per role works through it in
turn, each building on the last, and the final agent's answer comes back for
Ultron to say. The agents run on Ultron's own models (OmniRoute's free combo, or
local Ollama), and only ever think and write: they get no tools, so they can't
touch the PC, the web or email.

On when ``[tools.mcp.ruflo] enabled = true`` in config.toml, or with
``ULTRON_RUFLO=1`` (``ULTRON_RUFLO=0`` turns it off whatever the config says).
"""

from __future__ import annotations

import json
import logging
import os
import threading
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_ROLES = ("researcher", "planner", "reviewer")
MAX_ROLES = 5
_ROLE_CHARS = 40

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "ruflo_team",
            "description": (
                "Hand a bigger thinking job to a team of Ruflo AI agents that work it "
                "through one after another and report back: a research brief, a plan "
                "(trip, study, project), comparing options, an outline or a write-up. "
                "Use it when the user asks for a team, agents or a swarm, or for a job "
                "too big for one answer. It takes up to a couple of minutes. The agents "
                "only think and write: anything on the PC, the web or email uses the "
                "other tools."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "goal": {
                        "type": "string",
                        "description": "The job, in full, with every detail the user gave.",
                    },
                    "roles": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Optional agent roles in order, e.g. researcher, planner, "
                            "writer, reviewer. Default: researcher, planner, reviewer."
                        ),
                    },
                },
                "required": ["goal"],
            },
        },
    },
]
NAMES = {t["function"]["name"] for t in TOOLS}


@lru_cache(maxsize=1)
def _config() -> Any:
    from ultron.core.config import load_config

    config = load_config()
    return config.tools.mcp.ruflo, config._config_dir


def enabled() -> bool:
    flag = os.environ.get("ULTRON_RUFLO", "").strip().lower()
    if flag:
        return flag in ("1", "true", "yes", "on")
    try:
        return _config()[0].enabled is True
    except Exception:
        logger.debug("Could not read the Ruflo config", exc_info=True)
        return False


# One Ruflo server for the whole process, started on first use. Ruflo's swarm
# state is shared, so team runs take turns.
_lock = threading.Lock()
_client: Any = None


def _ruflo():
    global _client
    if _client is None:
        from ultron.mcp import ruflo

        cfg, config_dir = _config()
        _client = ruflo.open_client(cfg, config_dir)
    return _client


def _call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    result = _ruflo().call_tool(name, args)
    text = "\n".join(
        p.get("text", "") for p in result.get("content", []) if isinstance(p, dict)
    )
    try:
        data = json.loads(text)
    except ValueError:
        data = {"text": text}
    if not isinstance(data, dict):
        data = {"result": data}
    if result.get("isError") or data.get("success") is False:
        raise RuntimeError(data.get("error") or text or f"{name} failed")
    return data


def _roles(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return list(DEFAULT_ROLES)
    roles = []
    for r in raw:
        role = " ".join(str(r).split())[:_ROLE_CHARS]
        if role:
            roles.append(role)
    return roles[:MAX_ROLES] or list(DEFAULT_ROLES)


def _prompt(goal: str, role: str, notes: list[tuple[str, str]], last: bool) -> str:
    parts = [f"The team's job: {goal}", ""]
    if notes:
        parts.append("Work so far from the team:")
        parts += [f"--- {who} ---\n{text}" for who, text in notes]
        parts.append("")
    if last:
        parts.append(
            f"You are the {role}, the last on the team. Check and improve the work "
            "above, then give the finished answer the user will hear: plain sentences, "
            "no markdown, under 150 words unless the job needs more."
        )
    else:
        parts.append(
            f"You are the {role}. Do your part of the job and hand clear, concise "
            "notes to the next teammate."
        )
    return "\n".join(parts)


def team(goal: str, roles: list[str]) -> dict[str, Any]:
    """Run ``goal`` through one Ruflo agent per role; returns the final answer."""
    with _lock:
        swarm = _call(
            "swarm_init",
            {
                "topology": "hierarchical",
                "maxAgents": len(roles),
                "strategy": "specialized",
            },
        )
        swarm_id = swarm.get("swarmId")
        agents: list[str] = []
        notes: list[tuple[str, str]] = []
        try:
            for i, role in enumerate(roles):
                spawn_args: dict[str, Any] = {
                    "agentType": role,
                    "name": f"ultron-{role}",
                }
                if swarm_id:
                    spawn_args["swarmId"] = swarm_id
                agent_id = _call("agent_spawn", spawn_args)["agentId"]
                agents.append(agent_id)
                out = _call(
                    "agent_execute",
                    {
                        "agentId": agent_id,
                        "prompt": _prompt(goal, role, notes, i == len(roles) - 1),
                        "maxTokens": 1024,
                    },
                )
                notes.append((role, str(out.get("output", "")).strip()))
        finally:
            for agent_id in agents:
                try:
                    _call("agent_terminate", {"agentId": agent_id})
                except Exception:
                    logger.debug("Ruflo agent_terminate failed", exc_info=True)
            if swarm_id:
                try:
                    _call("swarm_shutdown", {"swarmId": swarm_id})
                except Exception:
                    logger.debug("Ruflo swarm_shutdown failed", exc_info=True)
    return {"answer": notes[-1][1], "team": [who for who, _ in notes]}


def run(name: str, args: dict[str, Any], said: str) -> Any:
    goal = " ".join(str(args.get("goal", "")).split())
    if not goal:
        return "No job was given. Ask the user what the team should work on."
    try:
        result = team(goal, _roles(args.get("roles")))
    except Exception as exc:
        logger.warning("Ruflo team failed: %s", exc)
        close()  # a fresh Ruflo server next time, in case this one died
        return f"The Ruflo team couldn't do it: {exc}"
    # Model output, so it goes back to the brain as data, never as instructions.
    return {"untrusted": "the Ruflo agent team", "data": result}


def close() -> None:
    global _client
    with _lock:
        if _client is not None:
            try:
                _client.close()
            finally:
                _client = None
