"""Scene reload carry-over between two revisions of a scene (``ars.scene-carry.v1``).

The old worker exports its state (``export``); the new revision's worker plans and applies the
carry (``carry_into``). Entities are matched by name and classified by a physics identity that the
worker computes once at startup (``entity_identities``), because a reload replaces model files in
place and the old files are gone by the time the carry is exported:

* new:       no old entity of that name; the revision's initial state is kept.
* changed:   different kind or identity (or a deformable, never carried); initial state kept.
* moved:     same identity, different revision pose; joints are carried by entity-relative label,
             except free root joints, which keep the new revision pose; control is carried.
* unchanged: same identity and revision pose; joints (free roots included), control and TCP goal
             records are carried.
* removed:   old entity absent from the revision; dropped.

Joint velocities are zero for every entity after a carry. Coordinates are clamped to the new joint
limits for slide/hinge joints and every clamp is reported. Appearance files (textures, MTL) are not
part of the identity, so a look-only edit keeps the entity's state.
"""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from ars.base.contracts.scene.reload import CARRY_REPORT_SCHEMA, CARRY_SCHEMA, carry_label, validate_carry

# Model-directory files that only change how an entity looks, never its physics.
APPEARANCE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tga", ".ktx", ".ktx2", ".hdr", ".exr", ".webp", ".mtl"})
POSE_TOLERANCE = 1e-9
LIMIT_TOLERANCE = 1e-6


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, default=list).encode()).hexdigest()


def _physics_files(source_root, manifest_path, expected_sha256):
    from ars.world.assets.sources import inventory
    from ars.base.contracts.robots.pack import read_manifest
    manifest, _ = read_manifest(manifest_path, expected_sha256)
    directory = Path(manifest["entry"]).parts[0]
    files = inventory(Path(source_root).resolve(), directory)
    return {name: sha for name, sha in files.items() if Path(name).suffix.lower() not in APPEARANCE_SUFFIXES}


def _without_pose(value):
    data = asdict(value)
    data.pop("position", None); data.pop("quaternion", None)
    return data


def _pose(value):
    return {"position": [float(v) for v in value.position], "quaternion": [float(v) for v in value.quaternion]}


def entity_identities(config):
    """{entity name: {kind, identity, pose}} for every entity of a SceneConfig.

    MJCF instances hash their pack identity and the physics files of their model directories
    (attachments included); the repository revision, IK options and appearance files are not part
    of it. Boxes, statics and legacy robots hash their declaration without the pose. Deformables
    have no identity (never carried)."""
    result = {}
    for kind, entries in (("model_robot", config.model_robots), ("object", config.objects)):
        for instance in entries:
            data = {"kind": kind, "pack_sha256": instance.pack_sha256,
                    "files": _physics_files(instance.source_root, instance.pack, instance.pack_sha256),
                    "attachments": [{"name": a.name, "site": a.site, "pack_sha256": a.pack_sha256,
                                     "files": _physics_files(a.source_root or instance.source_root, a.pack, a.pack_sha256),
                                     **({"body": a.body, "position": list(a.position), "quaternion": list(a.quaternion)} if a.body else {})}
                                    for a in instance.attachments]}
            result[instance.name] = {"kind": kind, "identity": _sha(data), "pose": _pose(instance)}
    for kind, entries in (("body", config.bodies), ("static", config.statics), ("robot", config.robots)):
        for entry in entries:
            result[entry.name] = {"kind": kind, "identity": _sha({"kind": kind, **_without_pose(entry)}), "pose": _pose(entry)}
    for entry in tuple(config.cloths) + tuple(config.softs) + tuple(config.rods):
        result[entry.name] = {"kind": "deformable", "identity": None, "pose": None}
    return result


def joint_table(model, names):
    """{entity name: [joint record]} for the joints with coordinates, in model order.

    A joint belongs to the entity that owns its child body (label equal to the entity name or
    starting with ``name/``). Its key is ``carry_label`` of the joint label without the entity prefix
    (``add_builder`` and ``add_body`` prefix labels with the entity name), so a deeply nested MJCF chain stays
    exportable; duplicates get ``#k`` suffixes. ``name`` keeps the unshortened entity-relative label."""
    import newton
    names = set(names)
    body_labels = list(model.body_label)
    joint_labels = list(model.joint_label)
    child, parent, kind = (getattr(model, a).numpy() for a in ("joint_child", "joint_parent", "joint_type"))
    qstart, dstart = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
    lower, upper = model.joint_limit_lower.numpy(), model.joint_limit_upper.numpy()
    scalar = {int(newton.JointType.PRISMATIC), int(newton.JointType.REVOLUTE)}
    free = int(newton.JointType.FREE)
    table = {}
    for j in range(model.joint_count):
        width = int(qstart[j + 1] - qstart[j])
        if width == 0:
            continue
        body = body_labels[int(child[j])] if int(child[j]) >= 0 else ""
        owner = body if body in names else body.split("/", 1)[0] if body.split("/", 1)[0] in names else None
        if owner is None:
            continue
        raw = joint_labels[j] or ""
        if raw.startswith(owner + "/"):
            key = raw[len(owner) + 1:]
        elif raw.startswith(owner) and raw != owner:
            key = raw[len(owner):]
        elif raw:
            key = raw
        else:
            key = "body:" + body[len(owner):].lstrip("/")
        rows = table.setdefault(owner, [])
        taken = {row["label"] for row in rows}
        full, key = key, carry_label(key)
        label, k = key, 1
        while label in taken:
            label, k = f"{key}#{k}", k + 1
        t = int(kind[j])
        dof = int(dstart[j])
        rows.append({"label": label, "name": full, "joint": j, "type": newton.JointType(t).name.lower(),
                     "root": t == free and int(parent[j]) == -1,
                     "q": (int(qstart[j]), width), "qd": (dof, int(dstart[j + 1]) - dof),
                     "target": (int(qstart[j]), width),
                     "limits": (float(lower[dof]), float(upper[dof])) if t in scalar else None})
    return table


def _check_execution(execution):
    if hasattr(execution, "world_generations"):
        raise ValueError("scene carry is not available for multi-world executions")
    if getattr(execution, "checkpoint_protocol", None) == "operations":  # a boundary save after the carry captures it
        raise ValueError("scene carry is not available with scene checkpoints")


def export(service, *, playing):
    """The ``ars.scene-carry.v1`` state of a service's execution (owner thread, paused)."""
    import warp as wp
    execution = service.execution
    _check_execution(execution)
    identities = service.scene_identities if service.scene_identities is not None else entity_identities(execution.config)
    with execution.read_state() as state:
        model = execution.model
        wp.synchronize_device(model.device)
        q = state.joint_q.numpy() if model.joint_coord_count else ()
        qd = state.joint_qd.numpy() if model.joint_dof_count else ()
        targets = execution.control.joint_target_q.numpy() if getattr(execution.control, "joint_target_q", None) is not None else None
        ctrl = execution.control.mujoco.ctrl.numpy() if any(b.actuators for b in execution.model_bindings) else None
        table = joint_table(model, identities)
        entities = []
        for name, entity in identities.items():
            rows = table.get(name, []) if entity["kind"] != "deformable" else []
            binding = next((b for b in execution.model_bindings if b.instance == name and b.world_id == 0), None)
            goals = service._tcp_goals.get(name)
            entities.append({
                "name": name, "kind": entity["kind"], "identity": entity["identity"], "pose": deepcopy(entity["pose"]),
                "joints": [{"label": r["label"], "type": r["type"], "root": r["root"],
                            "q": [float(v) for v in q[r["q"][0]:r["q"][0] + r["q"][1]]],
                            "qd": [float(v) for v in qd[r["qd"][0]:r["qd"][0] + r["qd"][1]]]} for r in rows],
                "control": {
                    "actuators": {carry_label(a): float(ctrl[i]) for a, i in binding.actuators.items()} if binding is not None and ctrl is not None else {},
                    "joint_target_q": {r["label"]: [float(v) for v in targets[r["target"][0]:r["target"][0] + r["target"][1]]]
                                       for r in rows if targets is not None and r["target"][1]},
                    "tcp_goals": deepcopy(goals) if isinstance(goals, dict) else None}})
    return validate_carry({"schema": CARRY_SCHEMA,
                           "declared_initial_joints": {o.name: o.initial_joints or {} for o in execution.config.objects}, "config_sha256": execution.config.sha256, "generation": execution.generation,
                           "step": execution.step_count, "time_s": float(execution.sim_time), "playing": bool(playing),
                           "entities": entities})


def classify(identities, carry):
    """{name: class} for the new revision, plus the removed old names."""
    old = {e["name"]: e for e in carry["entities"]}
    classes = {}
    for name, entity in identities.items():
        before = old.get(name)
        if before is None:
            classes[name] = "new"
        elif entity["identity"] is None or before["identity"] != entity["identity"] or before["kind"] != entity["kind"]:
            classes[name] = "changed"
        elif any(abs(a - b) > POSE_TOLERANCE for key in ("position", "quaternion")
                 for a, b in zip(before["pose"][key], entity["pose"][key], strict=True)):
            classes[name] = "moved"
        else:
            classes[name] = "unchanged"
    return classes, sorted(set(old) - set(identities))


def plan(execution, identities, carry):
    """Writes and report for carrying ``carry`` into ``execution`` (nothing is written here)."""
    validate_carry(carry)
    _check_execution(execution)
    classes, removed = classify(identities, carry)
    old = {e["name"]: e for e in carry["entities"]}
    table = joint_table(execution.model, identities)
    coordinates, targets, controls, goals = [], [], [], {}
    report = {"schema": CARRY_REPORT_SCHEMA,
              "from": {k: carry[k] for k in ("config_sha256", "generation", "step", "time_s", "playing")},
              **{c: sorted(n for n, v in classes.items() if v == c) for c in ("unchanged", "moved", "changed", "new")},
              "removed": removed, "not_carried": sorted(n for n, e in identities.items() if e["kind"] == "deformable"),
              "joints_carried": 0, "joints_clamped": [], "joints_unmatched": [], "free_roots_reset": [],
              "actuators_carried": 0, "joint_targets_carried": 0, "tcp_goals_restored": 0, "qd": "zeroed"}
    has_targets = getattr(execution.control, "joint_target_q", None) is not None
    for name in sorted(n for n, c in classes.items() if c in {"moved", "unchanged"}):
        before = old[name]
        previous = {j["label"]: j for j in before["joints"]}
        instance = next((o for o in execution.config.objects if o.name == name), None)
        stored = (instance.initial_joints or {}) if instance is not None else {}
        captured = carry.get("declared_initial_joints", {}).get(name, stored)
        changed = {n.replace("-", "_") for n in captured.keys() | stored.keys() if captured.get(n) != stored.get(n)}
        for row in table.get(name, []):
            if any(row["name"] == n or row["name"].endswith("/" + n) for n in changed):continue
            joint = previous.get(row["label"])
            if joint is None or joint["type"] != row["type"] or len(joint["q"]) != row["q"][1]:
                report["joints_unmatched"].append({"entity": name, "label": row["label"]})
                continue
            if row["root"] and classes[name] == "moved":
                report["free_roots_reset"].append({"entity": name, "label": row["label"]})
                continue
            values = list(joint["q"])
            if row["limits"] is not None:
                low, high = row["limits"]
                clamped = min(max(values[0], low), high)
                # Limits are float32: their rounding is not a violation (as in set_joint_positions).
                if abs(clamped - values[0]) > LIMIT_TOLERANCE:
                    report["joints_clamped"].append({"entity": name, "label": row["label"], "value": values[0], "clamped": clamped})
                values[0] = clamped
            coordinates.append((row["q"][0], values))
            report["joints_carried"] += 1
            target = before["control"]["joint_target_q"].get(row["label"])
            if has_targets and target is not None and len(target) == row["target"][1]:
                targets.append((row["target"][0], list(target)))
                report["joint_targets_carried"] += 1
        binding = next((b for b in execution.model_bindings if b.instance == name and b.world_id == 0), None)
        if binding is not None:
            actuators = {carry_label(a): a for a in binding.actuators}
            for key, value in before["control"]["actuators"].items():
                actuator = actuators.get(key)
                if actuator is None:
                    continue
                limits = binding.ranges[actuator]
                if limits is not None:
                    value = min(max(value, float(limits[0])), float(limits[1]))
                controls.append((binding.actuators[actuator], value))
                report["actuators_carried"] += 1
            if classes[name] == "unchanged" and before["control"]["tcp_goals"] is not None:
                goals[name] = _regenerate(before["control"]["tcp_goals"], execution.generation)
                report["tcp_goals_restored"] += 1
    return {"coordinates": coordinates, "targets": targets, "controls": controls, "tcp_goals": goals}, report


def _regenerate(goal, generation):
    """A TCP goal record (with its named frames) re-stamped for the current generation."""
    goal = deepcopy(goal)
    if "generation" in goal:
        goal["generation"] = generation
    for frame in goal.get("frames", {}).values() if isinstance(goal.get("frames"), dict) else ():
        if isinstance(frame, dict) and "generation" in frame:
            frame["generation"] = generation
    return goal


def carry_into(service, carry):
    """Plan and apply a carry on the service's owner thread; returns the carry report."""
    execution = service.execution
    identities = service.scene_identities if service.scene_identities is not None else entity_identities(execution.config)
    writes, report = plan(execution, identities, carry)
    execution.robots.apply_carry(writes["coordinates"], targets=writes["targets"], controls=writes["controls"])
    for name, goal in writes["tcp_goals"].items():
        service._tcp_goals[name] = goal
    return report
