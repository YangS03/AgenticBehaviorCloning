"""Task-relevant objects: per-object items whose rubric record sets `task_relevant_only` cover only these; other
objects are n/a.

Relevant: (1) objects whose body, link or joint a Goal reads: subjects, frames, groups, targets, surfaces, containers (the
run's replay task, plan steps, or the driver's task.json named by env `task`); (3) supports of (1) at the closed state: another object's collision
geom within PHY-02.displacement_max_m that moves away by at least UP times that distance when (1) is raised by it,
or an object named by the sidecar `support`. (2) objects touched by the robot or by (1) during a trial needs contact
pairs per trial sample, which trials do not record yet. Profiles without a trial, and runs without a readable Goal,
keep every object in scope.
"""
from functools import lru_cache
import os
from pathlib import Path

from ars.base.contracts.agent.goal_references import leaf_references
from ars.agent_workflows_verified.checks import reuse
from ars.agent_workflows_verified.checks.common import V
from ars.agent_workflows_verified.scene_tools.workspace import load_json

UP = 0.7  # separation per raise distance: a contact normal within ~45 degrees of vertical


@lru_cache(maxsize=1)
def scoped_items():
    """The items whose rubric record sets task_relevant_only (the records are the single source, rubric v2)."""
    from ars.agent_workflows_verified.rubric.loader import Rubric
    return frozenset(i["id"] for i in Rubric().items if i["task_relevant_only"])


def scoped(item):
    return item in scoped_items()


def labels(goal):
    """Every name a Goal reads from the scene (subjects, frames, groups, targets, surfaces, containers), nested ones too."""
    if "of" in goal:
        return [label for child in goal["of"] for label in labels(child)]
    return [name for _, _, name in leaf_references(goal)]


def named(goal, fields):
    """Names in these Goal fields, single or listed, of a Goal dict that need not be valid; nested Goals too."""
    found = set()
    for key in fields:
        value = goal.get(key)
        found.update(v for v in (value if isinstance(value, list) else [value]) if isinstance(v, str))
    for child in goal.get("of") if isinstance(goal.get("of"), list) else ():
        found |= named(child, fields)
    return found


def goals(ctx):
    """(Goals, errors) of the run's Goal sources; a module's reuse record holds them, not the inputs file (reuse.py)."""
    with reuse.untracked():
        found = _goals(ctx)
    reuse.note("scope.goals", found)
    return found


def _goals(ctx):
    from ars.agent_workflows_verified.checks import task
    from ars.agent_workflows_verified.checks.video import file_ref
    path = ctx.run_dir / "inputs" / "task.json"
    data = load_json(path) if path.is_file() else {}
    sources = []
    if data.get("replay"):
        sources.append(lambda: [load_json(file_ref(ctx, data["replay"]["task"]))["goal"]])
    if data.get("plan"):
        sources.append(lambda: [step["done_when"] for step in task.plan(ctx, data)["steps"]])
    if ctx.ws.env().get("task") and Path(ctx.ws.env()["task"]).is_file():
        sources.append(lambda: [load_json(ctx.ws.env()["task"])["goal"]])
    found, errors = [], []
    for source in sources:
        try:
            loaded = source()
            for goal in loaded:
                labels(goal)
            found += loaded
        except Exception as exc:  # an unreadable Goal source keeps every object in scope
            errors.append(f"{type(exc).__name__}: {exc}")
    return found, errors


def supports(ctx, names):
    """{support: {supported objects}} at the closed state."""
    import mujoco
    from ars.agent_workflows_verified.checks.mj import Scene
    from ars.agent_workflows_verified.checks.model import is_collision
    gap = ctx.th("PHY-02", "displacement_max_m")
    sc = Scene(ctx)
    d = sc.set_state("closed")
    geoms = {name: [g for g in idx.geom_ids if is_collision(sc.m, g)] for name, idx in sc.idx.items()}
    found = {}
    for obj in ctx.objects:
        if obj.name not in names:
            continue
        tag = (obj.record or {}).get("support")  # noted by of() (support_tags)
        for other in tag if isinstance(tag, list) else [tag]:
            if other in geoms and other != obj.name:
                found.setdefault(other, set()).add(obj.name)
        for other, theirs in geoms.items():
            if other == obj.name or obj.name in found.get(other, ()):
                continue
            for a in geoms[obj.name]:
                hit = False
                for b in theirs:
                    dist = mujoco.mj_geomDistance(sc.m, d, a, b, 2 * gap, None)
                    if dist > gap:
                        continue
                    d.geom_xpos[a, 2] += gap
                    raised = mujoco.mj_geomDistance(sc.m, d, a, b, 3 * gap, None)
                    d.geom_xpos[a, 2] -= gap
                    if raised - dist >= UP * gap:
                        found.setdefault(other, set()).add(obj.name)
                        hit = True
                        break
                if hit:
                    break
    return found


def support_tags(ctx):
    """{object: its sidecar `support`}: with the Goals, what the scope reads outside the module key (reuse.py)."""
    return {o.name: (o.record or {}).get("support") for o in ctx.objects}


def _subjects(ctx):
    """Only the scene objects named by Goals affect scope. None means no readable Goal."""
    with reuse.untracked():
        found, errors = _goals(ctx)
    if errors or not found:
        return None, [e.replace(str(ctx.run_dir) + os.sep, reuse.RUN) for e in errors]
    named = {label.split("/", 1)[0] for goal in found for label in labels(goal)}
    return [o.name for o in ctx.objects if o.name in named], []


def of(ctx):
    """{"relevant": {object: why}, "out": {object: n/a reason}}, cached on ctx."""
    if hasattr(ctx, "_scope"):
        if getattr(ctx, "_scope_subjects", None) is not None:
            reuse.note("scope.subjects", ctx._scope_subjects)
            reuse.note("scope.supports", support_tags(ctx))
        return ctx._scope
    ctx._scope = None
    from ars.agent_workflows_verified import profiles
    names = [o.name for o in ctx.objects]
    if profiles.load(ctx.ws.profile)["trial"] == "none":
        ctx._scope = {"relevant": {n: "profile without a trial" for n in names}, "out": {}}
        return ctx._scope
    subjects, errors = ctx._scope_subjects = _subjects(ctx)
    reuse.note("scope.subjects", ctx._scope_subjects)
    reuse.note("scope.supports", support_tags(ctx))
    if subjects is None:
        why = "Goal unreadable: " + "; ".join(errors) if errors else "no Goal yet"
        ctx._scope = {"relevant": {n: why for n in names}, "out": {}}
        return ctx._scope
    under = supports(ctx, subjects)
    relevant = {n: "named in Goals" for n in subjects}
    relevant.update({n: "supports " + ", ".join(sorted(under[n])) for n in under if n not in relevant})
    reason = "not task-relevant: not in Goals; not a support of " + (", ".join(subjects) or "any Goal object")
    ctx._scope = {"relevant": relevant, "out": {n: reason for n in names if n not in relevant}}
    return ctx._scope


def apply(ctx, verdicts):
    """Scoped items on out-of-scope objects become n/a with the reason; returns the scope record or None."""
    if not any(scoped(v["id"]) for v in verdicts):
        return None
    scope = of(ctx)
    if scope and scope["out"]:
        for i, v in enumerate(verdicts):
            name = str(v["target"]).split("/", 1)[0]
            if scoped(v["id"]) and name in scope["out"]:
                verdicts[i] = V(v["id"], v["target"], "n/a", v["level"], reason=scope["out"][name])
    return scope


reuse.NOTES["scope.goals"] = _goals
reuse.NOTES["scope.subjects"] = _subjects
reuse.NOTES["scope.supports"] = support_tags
