"""Evaluation suites and their deterministic sequence of isolated runs."""
import json
import re
from dataclasses import dataclass
from pathlib import Path

from ars.front.agent_terminal.session.config import EFFORTS

from . import eval_thinking


def fields(value, required, optional=()):
    if not isinstance(value, dict) or set(value) - set(required) - set(optional) or set(required) - set(value):
        raise ValueError(f"expected fields {required}, optional {optional}")


def positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class Agent:
    adapter: str
    model: str
    effort: str
    wall_s: int
    tool_calls: int
    tokens: int
    input_remaining: int | None
    deadline: float | None = None
    thinking_time: str = eval_thinking.OFF   # what is simulated between the calls (eval_thinking)


@dataclass(frozen=True)
class Case:
    name: str
    source: Path | tuple
    seed: int | None
    repeat: int
    replay: Path | None
    device: str | None
    camera_renderer: str | None = None   # of the agent's cameras; None: the scene's, else auto


def renderer(value):
    from ars.world.render.registry import CAMERA_RENDERERS
    if value is not None and value not in CAMERA_RENDERERS:
        raise ValueError(f"camera_renderer must be one of {', '.join(CAMERA_RENDERERS)}")
    return value


def load(path, camera_renderer=None, thinking_time=None):
    """(agent, cases) of a suite file. ``camera_renderer`` and ``thinking_time`` win over the suite's."""
    data = json.loads(path.read_text(encoding="utf-8"))
    fields(data, ("schema", "agent", "environments"), ("input_token_cap", "camera_renderer", "thinking_time"))
    named = renderer(data.get("camera_renderer"))
    camera_renderer = renderer(camera_renderer) or named
    eval_thinking.parse(data.get("thinking_time", eval_thinking.OFF))
    thinking_time = thinking_time or data.get("thinking_time", eval_thinking.OFF)
    eval_thinking.parse(thinking_time)
    if data["schema"] != "ars.eval-suite.v1":
        raise ValueError("expected ars.eval-suite.v1")
    config = data["agent"]
    fields(config, ("adapter", "model", "effort", "budgets"))
    if config["adapter"] != "codex" or not isinstance(config["model"], str) or not config["model"].strip() or config["effort"] not in EFFORTS:
        raise ValueError("invalid Codex adapter, model or reasoning effort")
    budgets = config["budgets"]
    fields(budgets, ("wall_s", "tool_calls", "tokens"))
    agent = Agent(config["adapter"], config["model"], config["effort"], thinking_time=thinking_time,
                  input_remaining=positive(data["input_token_cap"], "input_token_cap") if "input_token_cap" in data else None,
                  **{k: positive(v, k) for k, v in budgets.items()})
    rows = data["environments"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("environments must be a nonempty list")
    names, cases = set(), []
    for row in rows:
        fields(row, ("id",), ("bundle", "scene", "task", "replay", "seeds", "repeats", "device"))
        name = row["id"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) or name.lower() in names:
            raise ValueError("expected a unique environment id of letters, digits, hyphens or underscores")
        names.add(name.lower())
        keys = row.keys() & {"bundle", "scene", "task"}
        if keys not in ({"bundle"}, {"bundle", "task"}, {"scene", "task"}):
            raise ValueError(f"{name}: supply bundle or scene and task")
        paths = {}
        for key in keys | (row.keys() & {"replay"}):
            if not isinstance(row[key], str) or not row[key]:
                raise ValueError(f"{name}: expected a path for {key}")
            paths[key] = (path.parent / row[key]).resolve()
        scene = paths.get("bundle") or paths["scene"]
        source = (scene, paths["task"]) if "task" in paths else scene
        device = row.get("device")
        if device is not None and (not isinstance(device, str) or not re.fullmatch(r"cpu|cuda:[0-9]+", device)):
            raise ValueError("device must be cpu or cuda:<ordinal>")
        seeds = row.get("seeds", [None])
        if not isinstance(seeds, list) or not seeds or ("seeds" in row and any(type(s) is not int or s < 0 for s in seeds)):
            raise ValueError(f"{name}: seeds must be a nonempty array of nonnegative integers")
        repeats = positive(row.get("repeats", 1), "repeats")
        for seed in seeds:
            for repeat in range(1, repeats + 1):
                cases.append(Case(name, source, seed, repeat, paths.get("replay"), device, camera_renderer))
    return agent, cases
