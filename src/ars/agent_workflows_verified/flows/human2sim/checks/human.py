"""HUM-01..05: human demonstration video evidence (HUM-01 also reads evidence/inventory.json), profile video-human (n/a elsewhere).

evidence/video.json `embodiment` (docs/HUMAN.md): human {excluded, cue}; mapping [{hand, robot, steps, frames, level,
cue}]; idle [{robot, reason}]; bases [{robot, position, quaternion, support, frames, level, cue}]; outcome [{object,
joint?, value?, unit?, frames, level, cue}]; cameras [{id, from_frame} | {id, placed, cue}]; infeasible (optional).
Frame numbers are video.json frames[].frame values.
"""
import math
from pathlib import Path

from ars.agent_workflows_verified.checks.common import Missing, SceneInputError, V, guarded
from ars.agent_workflows_verified.scene_tools.workspace import load_json

ITEMS = ("HUM-01", "HUM-02", "HUM-03", "HUM-04", "HUM-05")
LEVEL = "model"
HANDS = {"left", "right", "both"}


def section(data, key):
    embodiment = data.get("embodiment", {})
    if not isinstance(embodiment, dict):
        raise SceneInputError("embodiment must be an object")
    value = embodiment.get(key, [] if key == "idle" else None)
    if value is None:
        raise Missing(f"missing embodiment.{key} in evidence/video.json")
    if key == "human":
        if not isinstance(value, dict):
            raise SceneInputError("embodiment.human must be an object with excluded and cue")
    else:
        if not isinstance(value, list):
            raise SceneInputError(f"embodiment.{key} must be a list of objects")
        for i, row in enumerate(value):
            if not isinstance(row, dict):
                raise SceneInputError(f"embodiment.{key}[{i}] must be an object")
    return value


def inventory_ids(ctx):
    """The object ids of evidence/inventory.json (ars.h2s-inventory.v1), keyed to their rows."""
    from ars.agent_workflows_verified.flows.human2sim.checks.inventory import NAME
    path = ctx.ws.root / NAME
    if not path.is_file():
        raise Missing(f"missing {NAME}")
    objects = (load_json(path) or {}).get("objects")
    if not isinstance(objects, list):
        raise ValueError(f"{NAME} objects is not a list")
    return {row["id"]: row for row in objects if isinstance(row, dict) and isinstance(row.get("id"), str)}


def cited(row):
    return bool(row.get("cue")) and bool(row.get("level"))


def frame_ids(data):
    return {row["frame"] for row in data.get("frames") or []}


def robots(ctx):
    return {r["name"]: r for r in ctx.scene.get("robots") or []}


def check_person(ctx, data):
    """HUM-01: every scene object is an inventory object (the inventory schema has no person role, so the person
    never becomes a scene object through it) and the person is recorded as excluded with a cue."""
    human = section(data, "human")
    inventory = inventory_ids(ctx)
    extra = sorted(o.name for o in ctx.objects if o.name not in inventory)
    ok = human.get("excluded") is True and bool(human.get("cue")) and not extra
    return [V("HUM-01", "scene", "pass" if ok else "fail", LEVEL, measure={"not_in_inventory": extra[:10],
              "excluded": human.get("excluded"), "cue": bool(human.get("cue"))},
              reason=None if ok else "; ".join(filter(None, [
                  extra and "scene objects not in evidence/inventory.json: " + ", ".join(extra[:6]),
                  human.get("excluded") is not True and "embodiment.human.excluded is not true",
                  not human.get("cue") and "embodiment.human has no cue"])))]


def check_mapping(ctx, data):
    mapping, idle = section(data, "mapping"), section(data, "idle")
    frames, names = frame_ids(data), set(robots(ctx))
    problems = []
    for i, row in enumerate(mapping):
        if row.get("hand") not in HANDS:
            problems.append(f"mapping[{i}].hand {row.get('hand')!r}")
        if row.get("robot") not in names:
            problems.append(f"mapping[{i}].robot {row.get('robot')!r} is not a scene robot")
        if not row.get("frames") or set(row["frames"]) - frames:
            problems.append(f"mapping[{i}].frames not in video.json frames")
        if not cited(row):
            problems.append(f"mapping[{i}] lacks level/cue")
    for i, row in enumerate(idle):
        if row.get("robot") not in names or not row.get("reason"):
            problems.append(f"idle[{i}] needs a scene robot and a reason")
    covered = {r.get("robot") for r in mapping} | {r.get("robot") for r in idle}
    missing = sorted(names - covered)
    if missing:
        problems.append(f"robots neither mapped nor idle: {missing}")
    if not names:
        problems.append("scene has no robots")
    return [V("HUM-02", "scene", "fail" if problems else "pass", LEVEL, measure={"problems": problems[:10],
              "mapped": sorted({r.get('robot') for r in mapping} & names)})]


def angle_deg(a, b):
    dot = abs(sum(x * y for x, y in zip(a, b))) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))
    return math.degrees(2 * math.acos(min(1.0, dot)))


def check_bases(ctx, data):
    bases = section(data, "bases")
    scene_robots, frames = robots(ctx), frame_ids(data)
    supports = {o.name for o in ctx.objects} | {"floor"}
    pmax, rmax = ctx.th("HUM-03", "position_max_m"), ctx.th("HUM-03", "rotation_max_deg")
    rows, problems = {}, []
    for i, row in enumerate(bases):
        rows.setdefault(row.get("robot"), row)
        if row.get("support") not in supports:
            problems.append(f"bases[{i}].support {row.get('support')!r} is not a scene object or floor")
        if not cited(row):
            problems.append(f"bases[{i}] lacks level/cue")
        if set(row.get("frames") or []) - frames:
            problems.append(f"bases[{i}].frames not in video.json frames")
    errors = {}
    for name, robot in scene_robots.items():
        row = rows.get(name)
        if row is None:
            problems.append(f"no base row for {name}")
            continue
        try:
            dp = math.dist(row["position"], robot["position"])
            dr = angle_deg(row["quaternion"], robot.get("quaternion", [0, 0, 0, 1]))
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            problems.append(f"bases row for {name} needs position[3] and quaternion[4]")
            continue
        errors[name] = {"position_m": round(dp, 6), "rotation_deg": round(dr, 4)}
        if dp > pmax or dr > rmax:
            problems.append(f"{name} base row differs from scene.json")
    if not scene_robots:
        problems.append("scene has no robots")
    return [V("HUM-03", "scene", "fail" if problems else "pass", LEVEL, measure={"problems": problems[:10], "errors": errors},
              threshold={"position_max_m": pmax, "rotation_max_deg": rmax})]


def goal_leaves(goal):
    """The measured predicates of a Goal dict: every combinator holds its children in `of` (driver/segment.py)."""
    if not isinstance(goal, dict):
        return []
    if isinstance(goal.get("of"), list):
        return [leaf for child in goal["of"] for leaf in goal_leaves(child)]
    return [goal]


def end_time(ctx, rows):
    times = [row["t_s"] for row in rows.values()]
    root = Path(ctx.ws.config["inputs"]["root"])
    for path in sorted(root.glob("timestamps/*.json")):
        value = load_json(path).get("t_s")
        if isinstance(value, list) and value:
            times.append(float(value[-1]))
    cameras = root / "cameras.json"
    if cameras.is_file():
        times += [float(f["t_s"]) for f in load_json(cameras).get("frames", []) if isinstance(f.get("t_s"), (int, float))]
    if not times:
        raise Missing("no frame times to find the end of the video")
    return max(times)


def check_outcome(ctx, data):
    from ars.agent_workflows_verified.checks import scope
    from ars.agent_workflows_verified.checks.model import ObjectModel, HINGE
    from ars.agent_workflows_verified.checks.video import frame_index
    outcome = section(data, "outcome")
    found, errors = scope.goals(ctx)
    if errors or not found:
        raise Missing("no readable task Goal: " + "; ".join(errors or ["none"]))
    rows = frame_index(ctx, data)
    by_frame = {}
    for (frame, _), row in rows.items():
        by_frame[frame] = max(by_frame.get(frame, -1.0), row["t_s"])
    window = ctx.th("HUM-04", "last_window_s")
    t_end = end_time(ctx, rows)
    objects = {o.name: o for o in ctx.objects}
    leaves = [leaf for goal in found for leaf in goal_leaves(goal)]
    # Rows are needed for the objects a Goal moves (its subject), not for reference frames such as a static table.
    goal_objects = sorted({name.split("/")[0] for goal in found for name in scope.named(goal, ("subject",))} & set(objects))
    problems = []
    late = {}
    for name in goal_objects:
        mine = [r for r in outcome if r.get("object") == name]
        times = [by_frame[f] for r in mine for f in r.get("frames") or [] if f in by_frame]
        late[name] = max(times) if times else None
        if not mine:
            problems.append(f"no outcome row for Goal object {name}")
        elif not all(cited(r) for r in mine):
            problems.append(f"outcome rows for {name} lack level/cue")
        elif not times or max(times) < t_end - window:
            problems.append(f"{name}: no outcome frame in the last {window} s (t_end {t_end:.3f} s)")
    widths = []
    for leaf in leaves:
        if leaf.get("kind") not in ("object_joint", "object_joint_velocity"):
            continue
        name, _, joint = str(leaf.get("subject", "")).partition("/")
        if name not in objects:
            continue
        info = next((j for j in ObjectModel(objects[name]).joints if j["name"] == joint), None)
        if info is None:
            problems.append(f"Goal joint {leaf['subject']} not in the object model")
            continue
        if not all(leaf.get(key) is not None and math.isfinite(float(leaf[key])) for key in ("lower", "upper")):
            continue
        half = (float(leaf["upper"]) - float(leaf["lower"])) / 2
        width = {"subject": leaf["subject"]}
        if info["type"] == HINGE:
            width["half_deg_s" if leaf["kind"] == "object_joint_velocity" else "half_deg"] = math.degrees(half)
        else:
            width["half_m_s" if leaf["kind"] == "object_joint_velocity" else "half_m"] = half
        widths.append(width)
    return [V("HUM-04", "scene", "fail" if problems else "pass", LEVEL,
              measure={"problems": problems[:10], "goal_objects": goal_objects, "latest_outcome_t_s": late,
                       "t_end": t_end, "joint_widths": widths},
              threshold={"last_window_s": window})]


def check_cameras(ctx, data):
    rows, frames = section(data, "cameras"), frame_ids(data)
    rig = (ctx.scene.get("camera_rig") or {}).get("cameras") or []
    world = [c["id"] for c in rig if (c.get("mount") or {}).get("kind") == "world"]
    problems = [] if world else ["camera_rig has no world-mounted camera"]
    by_id = {r.get("id"): r for r in rows}
    for cam in world:
        row = by_id.get(cam)
        if row is None:
            problems.append(f"no embodiment.cameras row for {cam}")
        elif "from_frame" in row:
            if row["from_frame"] not in frames:
                problems.append(f"{cam}.from_frame is not a video.json frame")
        elif not (row.get("placed") and row.get("cue")):
            problems.append(f"{cam} needs from_frame or placed with a cue")
    return [V("HUM-05", "scene", "fail" if problems else "pass", LEVEL, measure={"problems": problems[:10], "world_cameras": world})]


CHECKS = {"HUM-01": check_person, "HUM-02": check_mapping, "HUM-03": check_bases, "HUM-04": check_outcome,
          "HUM-05": check_cameras}


def check(ctx, data_of):
    """Verdicts for HUM-01..05; data_of() returns evidence/video.json (raises Missing when absent)."""
    if (getattr(ctx.ws, "profile", None) or "video-task") != "video-human":
        return [V(item, "scene", "n/a", LEVEL, reason="no human demonstration video") for item in ITEMS]
    return [v for item, fn in CHECKS.items() for v in guarded(item, "scene", LEVEL, lambda fn=fn: fn(ctx, data_of()))]
