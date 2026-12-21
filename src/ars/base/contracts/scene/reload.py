"""Scene reload carry-over: the state one worker exports for the next revision's worker.

``ars.scene-carry.v1`` is produced by the worker read ``carry_export`` and consumed by the command
``scene_carry`` (app/runtime/session/scene_carry.py). It holds plain data only: per-entity identity, revision
pose, joint coordinates by entity-relative label, and control inputs. Velocities are exported for
diagnostics; the import always writes zero velocity.
"""
import hashlib
import re

from ars.base.contracts.validate import json_params, number, object_fields, reject_graph, vector

CARRY_SCHEMA = "ars.scene-carry.v1"
CARRY_REPORT_SCHEMA = "ars.scene-carry-report.v1"
ENTITY_KINDS = frozenset({"body", "static", "robot", "model_robot", "object", "deformable"})
MAX_ENTITIES = 4096
MAX_JOINTS = 4096
MAX_WIDTH = 7  # free joint: position + xyzw quaternion
MAX_LABEL = 512
TCP_GOALS_MAX_BYTES = 65536
_HEX64 = re.compile(r"[0-9a-f]{64}")


def carry_label(label):
    """The carry key of an entity-relative joint or actuator label: the label itself when ``_label`` accepts it, else a
    bounded printable stand-in that is equal across revisions exactly when the label is.

    Newton labels an imported MJCF joint with the XPath of its body (``lead/strand01/strand02/.../joint``), so a nested
    chain (a cable of 60 links) has labels whose length grows with its depth, without bound. The stand-in keeps the
    label's tail (non-printable characters as ``?``) and the first 16 hex digits of the label's SHA-256."""
    if isinstance(label, str) and label and len(label) <= MAX_LABEL and label.isprintable():
        return label
    text = label if isinstance(label, str) else str(label)
    digest = "#sha256:" + hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:16]
    tail = "".join(c if c.isprintable() else "?" for c in text)[-(MAX_LABEL - len(digest) - 1):]
    return "~" + tail + digest


def _label(value, where):
    if not isinstance(value, str) or not value or len(value) > MAX_LABEL or not value.isprintable():
        raise ValueError(f"{where}: invalid label")
    return value


def _numbers(value, where, *, width=None):
    if not isinstance(value, list) or not value or len(value) > MAX_WIDTH or (width is not None and len(value) != width):
        raise ValueError(f"{where}: invalid coordinate list")
    return [number(item, where) for item in value]


def validate_carry(value):
    """Validate an ``ars.scene-carry.v1`` document and return it unchanged."""
    reject_graph(value)
    object_fields(value, {"schema", "config_sha256", "generation", "step", "time_s", "playing", "entities", "declared_initial_joints"}, "scene carry")
    if value.get("schema") != CARRY_SCHEMA:
        raise ValueError("unsupported scene carry schema")
    if not isinstance(value.get("config_sha256"), str) or not _HEX64.fullmatch(value["config_sha256"]):
        raise ValueError("scene carry: invalid config_sha256")
    for key in ("generation", "step"):
        if type(value.get(key)) is not int or value[key] < 0:
            raise ValueError(f"scene carry: invalid {key}")
    number(value.get("time_s"), "scene carry time_s", nonnegative=True)
    if type(value.get("playing")) is not bool:
        raise ValueError("scene carry: playing must be boolean")
    entities = value.get("entities")
    if not isinstance(entities, list) or len(entities) > MAX_ENTITIES:
        raise ValueError("scene carry: invalid entity list")
    names = set()
    for entity in entities:
        object_fields(entity, {"name", "kind", "identity", "pose", "joints", "control"}, "carry entity")
        if set(entity) != {"name", "kind", "identity", "pose", "joints", "control"}:
            raise ValueError("carry entity: missing fields")
        name = _label(entity["name"], "carry entity name")
        if name in names:
            raise ValueError("carry entity: duplicate name")
        names.add(name)
        if entity["kind"] not in ENTITY_KINDS:
            raise ValueError("carry entity: unsupported kind")
        if entity["identity"] is not None and (not isinstance(entity["identity"], str) or not _HEX64.fullmatch(entity["identity"])):
            raise ValueError("carry entity: invalid identity")
        pose = entity["pose"]
        if pose is not None:
            object_fields(pose, {"position", "quaternion"}, "carry entity pose")
            vector(pose.get("position"), 3, "carry pose position")
            vector(pose.get("quaternion"), 4, "carry pose quaternion")
        joints = entity["joints"]
        if not isinstance(joints, list) or len(joints) > MAX_JOINTS:
            raise ValueError("carry entity: invalid joint list")
        labels = set()
        for joint in joints:
            object_fields(joint, {"label", "type", "root", "q", "qd"}, "carry joint")
            if set(joint) != {"label", "type", "root", "q", "qd"}:
                raise ValueError("carry joint: missing fields")
            label = _label(joint["label"], "carry joint")
            if label in labels:
                raise ValueError("carry joint: duplicate label")
            labels.add(label)
            if not isinstance(joint["type"], str) or not re.fullmatch(r"[a-z0-9_]{1,32}", joint["type"]):
                raise ValueError("carry joint: invalid type")
            if type(joint["root"]) is not bool:
                raise ValueError("carry joint: root must be boolean")
            _numbers(joint["q"], "carry joint q")
            if not isinstance(joint["qd"], list) or len(joint["qd"]) > 6:
                raise ValueError("carry joint qd: invalid list")
            for item in joint["qd"]:
                number(item, "carry joint qd")
        control = entity["control"]
        object_fields(control, {"actuators", "joint_target_q", "tcp_goals"}, "carry control")
        if set(control) != {"actuators", "joint_target_q", "tcp_goals"}:
            raise ValueError("carry control: missing fields")
        if not isinstance(control["actuators"], dict) or len(control["actuators"]) > MAX_JOINTS:
            raise ValueError("carry control: invalid actuators")
        for key, item in control["actuators"].items():
            _label(key, "carry actuator")
            number(item, "carry actuator input")
        if not isinstance(control["joint_target_q"], dict) or len(control["joint_target_q"]) > MAX_JOINTS:
            raise ValueError("carry control: invalid joint targets")
        for key, item in control["joint_target_q"].items():
            _label(key, "carry joint target")
            _numbers(item, "carry joint target")
        if control["tcp_goals"] is not None:
            if not isinstance(control["tcp_goals"], dict):
                raise ValueError("carry control: tcp_goals must be an object or null")
            json_params(control["tcp_goals"], "carry tcp_goals", limit=TCP_GOALS_MAX_BYTES)
    for name, positions in value.get("declared_initial_joints", {}).items():
        _label(name, "initial joint entity")
        for joint, position in positions.items():
            _label(joint, "initial joint name")
            number(position, "initial joint position")
    return value
