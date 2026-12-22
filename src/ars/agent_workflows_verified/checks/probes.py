"""RBS: the task Goal is robust to doing nothing and reads signals the scene provides (rubric/RBS.json).

checks/task.py runs these at the seal (phase all), synchronously, on the trial the driver bound (driver_trial) or the
replay's task (rubric v2 decision 4). Nothing here blocks: a fail is a warning card the agent reads.

RBS-01 (idle rollout): `ars eval` of the bound task on the current committed scene with an idle provider (the robots
hold their home targets; the scene's rules, behaviour and rigs run as usual) for min(task max_steps, budget_factor x
the trial's steps) steps on CPU. The Goal must be false at every step; a fail names the first step and the metrics
the Goal reported there.
RBS-02 (non-robot actuators): the scene's actuators that are not the configured robots (object MJCF <actuator>
elements, behaviour drives and scripts, scene rules) are listed; with any present, RBS-02 takes RBS-01's verdict (the
Goal never became true while only they ran); without any it passes. The task objects' displacement (bodies of the
Goal leaves' subjects) from the bound trial's first sample to the idle rollout's final state is reported.
RBS-05a (Goal signals): every Goal leaf is evaluated (GoalEvaluator) on every bound-trial sample; a leaf that raises,
or that reports its value absent (`<leaf>.present` false) or non-finite in every sample, reads no signal the scene
provides: fail.
RBS-05b (report): each Goal kind the task uses, and whether a test module that tests/test_map.toml maps to the Goal
sources (src/ars/base/tasks/) names it (`kind` set to it): a certified kind. Without the ARS checkout's tests the row
is unknown.
RBS-03 (incomplete executions) and RBS-04 (rough executions) replay derived streams of the bound trial's applied control
stream (checks/control.py).
"""
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from ars.agent_workflows_verified.checks.common import Missing, V, guarded
from ars.agent_workflows_verified.scene_tools.lib import sha256_file
from ars.agent_workflows_verified.scene_tools.workspace import load_json, run_ars

LEVEL = "ars"
REPO = Path(__file__).resolve().parents[4]
GOAL_SOURCES = "src/ars/base/tasks/"
IDLE = {"kind": "idle"}


def not_judged(item, batch):
    return V(item, "scene", "unknown", LEVEL, reason=f"not judged: checker ships in batch {batch}")


def trial_device(ctx, data):
    """The device the bound trial ran on, or None when neither its binding nor its outcome names one."""
    from ars.agent_workflows_verified.checks.video import file_ref
    binding = data.get("driver_trial") or {}
    outcome = load_json(file_ref(ctx, binding["outcome"])) if binding.get("outcome") else {}
    return outcome.get("device") or binding.get("device")


def bound_task(ctx, data):
    """(task.json dict, trial steps) of the bound trial (driver_trial) or the replay's task."""
    from ars.agent_workflows_verified.checks.video import file_ref
    from ars.agent_workflows_verified.checks.video import required
    if data.get("driver_trial"):
        binding = data["driver_trial"]
        task = load_json(file_ref(ctx, required(binding, "task")))
        outcome = load_json(file_ref(ctx, required(binding, "outcome")))
        return task, int(outcome["coord"]["step"])
    if data.get("replay"):
        task = load_json(file_ref(ctx, data["replay"]["task"]))
        return task, int(task.get("max_steps") or 0)
    if "driver_trial" in data and data["driver_trial"] is None:
        raise Missing("driver has no physical trial")
    raise Missing("the driver publishes the bound trial at the seal")


def idle_rollout(ctx, data):
    """Run the idle rollout once per check run; returns {steps, first_success, metrics, error}."""
    if hasattr(ctx, "_rbs_idle"):
        return ctx._rbs_idle
    task, trial_steps = bound_task(ctx, data)
    factor = float(ctx.th("RBS-01", "budget_factor"))
    steps = int(min(int(task.get("max_steps") or trial_steps), max(1, math.ceil(factor * max(trial_steps, 1)))))
    work = ctx.run_dir / "probes" / "rbs-idle"
    work.mkdir(parents=True, exist_ok=True)
    scene = Path(ctx.ws.scene_json).resolve()
    idle_task = dict(task, scene=str(scene), scene_sha256=sha256_file(scene), max_steps=steps,
                     terminate_on_success=True, name=task.get("name") or "rbs-idle")
    (work / "task.json").write_text(json.dumps(idle_task, indent=1), encoding="utf-8")
    (work / "idle.json").write_text(json.dumps(IDLE), encoding="utf-8")
    ok, parsed, _, err = run_ars(ctx.ws, ["eval", str(work / "task.json"), "--actions", str(work / "idle.json"),
                                          "--device", str(trial_device(ctx, data) or "cpu"), "--candidate", ctx.ws.config["ars"]["candidate"]], work)
    out = dict(steps=steps, trial_steps=trial_steps, first_success=None, metrics=None, error=None)
    episode = ((parsed or {}).get("episodes") or [{}])[0]
    if not ok or episode.get("status") != "COMPLETE":
        out["error"] = (episode.get("error") or (parsed or {}).get("error") or err.strip()[-300:] or "eval failed")
    else:
        trajectory = Path(episode["manifest"]).parent / "trajectory.json"
        for row in load_json(trajectory) if trajectory.is_file() else ():
            if row.get("success"):
                out.update(first_success=row.get("step"), metrics=row.get("metrics"))
                break
        out["ran_steps"] = episode.get("steps")
        state = Path(episode["manifest"]).parent / "state.json"
        out["final_state"] = str(state) if state.is_file() else None
    ctx._rbs_idle = out
    return out


def idle_goal(ctx, data):
    """RBS-01."""
    idle = idle_rollout(ctx, data)
    threshold = {"goal_true_samples_max": 0, "steps": idle["steps"]}
    if idle["error"]:
        raise Missing(f"checker error: idle rollout failed: {idle['error']}")
    if idle["first_success"] is None:
        return [V("RBS-01", "scene", "pass", LEVEL, measure=idle, threshold=threshold)]
    true = sorted(k for k, v in (idle["metrics"] or {}).items() if v is True)[:8]
    return [V("RBS-01", "scene", "fail", LEVEL, measure=idle, threshold=threshold,
              reason=f"the Goal holds with the robots idle at step {idle['first_success']} (true: {', '.join(true) or '?'})")]


def scene_actuators(ctx):
    """The scene's actuators that are not the configured robots: object MJCF <actuator> children, behaviour drives
    and scripts, scene rules."""
    found = []
    for obj in ctx.objects:
        path = Path(obj.entry) if getattr(obj, "entry", None) else None
        if path is None or not path.is_file() or path.suffix.lower() != ".xml":
            continue
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError:
            continue
        for block in root.findall("actuator"):
            found += [dict(kind="object_actuator", object=obj.name, name=a.attrib.get("name") or a.tag,
                           joint=a.attrib.get("joint")) for a in block]
    behavior = ctx.scene.get("behavior")
    if isinstance(behavior, str):
        path = ctx.ws.root / behavior
        behavior = load_json(path) if path.is_file() else None
    if isinstance(behavior, dict):
        found += [dict(kind="behavior_drive", joint=d.get("joint")) for d in behavior.get("drives") or () if isinstance(d, dict)]
        if behavior.get("script"):
            found.append(dict(kind="behavior_script", script=str(behavior["script"])[:80]))
    found += [dict(kind="rule", id=r.get("id")) for r in ctx.scene.get("rules") or () if isinstance(r, dict)]
    return found


def rig_only(ctx, data):
    """RBS-02."""
    actuators = scene_actuators(ctx)
    measure = {"actuators": actuators[:20], "count": len(actuators)}
    if not actuators:
        return [V("RBS-02", "scene", "pass", LEVEL, measure=measure)]
    idle = idle_rollout(ctx, data)
    if idle["error"]:
        raise Missing(f"checker error: idle rollout failed: {idle['error']}")
    try:  # a report: never decides the row
        measure["task_object_displacement"] = idle_displacement(ctx, data, idle)
    except Exception as exc:
        measure["task_object_displacement"] = f"unavailable: {type(exc).__name__}: {exc}"[:300]
    measure["idle_first_success"] = idle["first_success"]
    if idle["first_success"] is None:
        return [V("RBS-02", "scene", "pass", LEVEL, measure=measure)]
    names = ", ".join(sorted({str(a.get("name") or a.get("joint") or a.get("id") or a["kind"]) for a in actuators})[:6])
    return [V("RBS-02", "scene", "fail", LEVEL, measure=measure,
              reason=f"the Goal holds at step {idle['first_success']} with only non-robot actuators running ({names})")]


def goal_subjects(goal):
    """Object names the Goal's leaves read (subject, surface, container)."""
    from ars.agent_workflows_verified.checks.scope import named
    return named(goal, ("subject", "surface", "container"))


def displacement(start, end, subjects):
    """{body: metres} of the bodies of `subjects` (label `<subject>` or `<subject>/...`) between two states."""
    a = {n: q for n, q in zip(start.get("body_names") or (), start.get("body_q") or ())}
    out = {}
    for name, q in zip(end.get("body_names") or (), end.get("body_q") or ()):
        if name in a and (name in subjects or name.split("/")[0] in subjects):
            d = math.dist(a[name][:3], q[:3])
            out[name] = round(d, 6) if math.isfinite(d) else None
    return out


def idle_displacement(ctx, data, idle):
    from ars.agent_workflows_verified.checks.final import trial_states
    task, _ = bound_task(ctx, data)
    states = trial_states(ctx)
    if not idle.get("final_state") or not states:
        return "unavailable: " + ("no idle final state" if not idle.get("final_state") else "no trial samples")
    moved = displacement(states[0], load_json(Path(idle["final_state"])), goal_subjects(task.get("goal") or {}))
    return dict(sorted(moved.items(), key=lambda kv: -(kv[1] if kv[1] is not None else math.inf))[:20])


def certified_kinds(kinds, repo=REPO):
    """{kind: [test modules naming it]} over the tests test_map.toml maps to the Goal sources; None without them."""
    import re
    import tomllib
    path = repo / "tests" / "test_map.toml"
    if not path.is_file():
        return None
    tests = sorted({t for row in tomllib.loads(path.read_text(encoding="utf-8")).get("map", ())
                    if any(str(p).startswith(GOAL_SOURCES) for p in row.get("paths", ())) for t in row.get("tests", ())})
    texts = {t: (repo / "tests" / f"{t}.py").read_text(encoding="utf-8", errors="replace") for t in tests
             if (repo / "tests" / f"{t}.py").is_file()}
    return {k: [t for t, text in texts.items() if re.search(rf"""kind['"]?\s*[:=]\s*['"]{re.escape(k)}['"]""", text)]
            for k in kinds}


def goal_kinds(goal):
    kinds = {goal["kind"]} if isinstance(goal.get("kind"), str) else set()
    for child in goal.get("of") if isinstance(goal.get("of"), list) else ():
        kinds |= goal_kinds(child)
    return kinds


def kind_tests(ctx, data):
    """RBS-05b (a report)."""
    task, _ = bound_task(ctx, data)
    kinds = sorted(goal_kinds(task.get("goal") or {}))
    found = certified_kinds(kinds)
    if found is None:
        return [V("RBS-05b", "scene", "unknown", LEVEL, measure={"kinds": kinds},
                  reason="the ARS checkout has no tests/test_map.toml")]
    missing = [k for k in kinds if not found[k]]
    return [V("RBS-05b", "scene", "fail" if missing else "pass", LEVEL, measure={"kinds": found},
              reason=f"Goal kinds without a certification test: {', '.join(missing)}" if missing else None)]


def goal_signals(ctx, data):
    """RBS-05a."""
    from ars.agent_workflows_verified.checks.final import trial_states
    from ars.agent_workflows_verified.checks.task import probe
    from ars.agent_workflows_verified.checks.video import file_ref
    task, _ = bound_task(ctx, data)
    if data.get("driver_trial"):
        ref = data["driver_trial"]["samples"]
        source = {"samples": dict(path=str(file_ref(ctx, ref).resolve()), sha256=ref["sha256"])}
    else:
        states = trial_states(ctx)
        if not states:
            raise Missing("no trial samples")
        path = ctx.run_dir / "probes" / "rbs-goal-samples.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(states), encoding="utf-8")
        source = {"states": str(path)}
    leaves = probe(ctx, "goal_leaves", goal=task["goal"], **source)["leaves"]
    bad = [row for row in leaves if row["error"] or row["with_signal"] == 0]
    measure = {"leaves": leaves[:20]}
    if not bad:
        return [V("RBS-05a", "scene", "pass", LEVEL, measure=measure, threshold={"leaves_without_signal_max": 0})]
    why = "; ".join(f"{r['leaf']} ({r['kind']}): {r['error'] or 'no finite value in any sample'}" for r in bad[:4])
    return [V("RBS-05a", "scene", "fail", LEVEL, measure=measure, threshold={"leaves_without_signal_max": 0},
              reason=f"Goal leaves without a scene signal: {why}")]


def run(ctx, items, evidence):
    """The RBS rows for `items` (applicable rubric ids); `evidence()` reads <run>/inputs/task.json."""
    rows = []
    from ars.agent_workflows_verified.checks import control
    checks = {"RBS-01": idle_goal, "RBS-02": rig_only, "RBS-03": control.incomplete, "RBS-04": control.rough,
              "RBS-05a": goal_signals, "RBS-05b": kind_tests}
    for item in sorted(i for i in items if i in checks):
        rows += guarded(item, "scene", LEVEL, lambda item=item: checks[item](ctx, evidence()))
    return rows
