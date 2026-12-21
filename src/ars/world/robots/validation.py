"""Validate semantic references and refuse unsupported physical behavior."""
import math
from ars.base.contracts.physics.seam import UnsupportedPhysics
from ars.base.contracts.validate import object_fields, vector


BASE_KINDS = ('fixed', 'planar3', 'floating6', 'physics', 'dynamic_planar')
CHANNEL_KINDS = {'arm', 'gripper', 'suction', 'hand', 'torso', 'legs', 'head', 'base'}


def channel_kind(name, channel):
    if 'kind' in channel:return channel['kind']
    for words, kind in ((('gripper',), 'gripper'), (('hand',), 'hand'), (('leg',), 'legs'),
                        (('waist', 'torso'), 'torso'), (('head', 'neck'), 'head'), (('base',), 'base')):
        if any(word in name.lower() for word in words):return kind
    return 'arm'


def _positive_limit(parameter, label):
    object_fields(parameter, {"value", "source", "level"}, label)
    value = parameter.get("value")
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(label + " must be a positive number")
    if not isinstance(parameter.get("source"), str) or not parameter["source"].strip():
        raise ValueError(label + " needs a source")


def validate_base(base):
    object_fields(base, {"kind", "modes", "servo", "actuator_limits"}, "robot base")
    if base.get("kind") not in BASE_KINDS:raise ValueError("invalid robot base kind")
    modes = base.get("modes", [base["kind"]])
    if not isinstance(modes, list) or base["kind"] not in modes or any(kind not in BASE_KINDS for kind in modes):
        raise ValueError("invalid allowed robot base modes")
    if "dynamic_planar" in modes:
        limits = base.get("actuator_limits")
        object_fields(limits, {"force_N", "torque_Nm"}, "planar actuator limits")
        for name in ("force_N", "torque_Nm"):
            _positive_limit(limits.get(name), "planar actuator " + name)
    if base["kind"] in ("fixed", "physics", "dynamic_planar") and "servo" not in base:
        return
    if base["kind"] == "fixed" and not {"floating6", "planar3"}.intersection(modes):
        raise ValueError("a fixed base has no servo")
    object_fields(base.get("servo"), {"bandwidth_hz"}, "robot base servo")
    band = base["servo"].get("bandwidth_hz")
    _positive_limit(band, "robot base servo bandwidth")


def validate_semantics(ir, *, passive=False):
    value = ir.semantics
    if passive:
        # Scene objects are passive: an optional initial keyframe, no command or TCP meaning.
        object_fields(value, {"home"}, "object semantics")
        if "home" in value and value["home"] not in {k["name"] for k in ir.keyframes}:
            raise ValueError("unknown object initial keyframe")
        if ir.actuators:
            raise ValueError("objects are passive; import actuated models as robots")
        if ir.equalities or ir.tendons:
            raise ValueError("object equality/tendon constraints are not converted; refusing silent loss")
        return
    object_fields(value, {"joint_groups", "tcp", "tcp_frames", "gripper_tips", "hand_tips", "home", "channels", "base", "embedded_sensors", "collision_exempt"}, "robot semantics")
    exemptions = value.get("collision_exempt", {})
    if not isinstance(exemptions, dict) or any(not isinstance(reason, str) or not reason.strip()
                                               for reason in exemptions.values()):
        raise ValueError("collision_exempt requires a reason for each body")
    if exemptions and exemptions.keys() - {body["name"] for body in ir.bodies}:
        raise ValueError("unknown collision_exempt body")
    if "base" in value:validate_base(value["base"])
    for sensor in value.get("embedded_sensors", {}).values():
        from ars.base.contracts.robots.sensor import SENSOR_SCHEMA, validate_streams
        if sensor.get("schema") != SENSOR_SCHEMA:raise ValueError("unknown embedded sensor schema")
        validate_streams(sensor["streams"], embedded=True)
    joints = {j["name"] for j in ir.joints}
    actuators = {a["name"] for a in ir.actuators}
    for names in value.get("joint_groups", {}).values():
        if not isinstance(names, list) or len(set(names)) != len(names) or not set(names) <= joints:
            raise ValueError("invalid joint group")
    if value.get("home") not in {k["name"] for k in ir.keyframes}:
        raise ValueError("missing initial keyframe")
    for name, channel in value.get("channels", {}).items():
        if not isinstance(name, str) or not name or not isinstance(channel, dict):
            raise ValueError("invalid command channel")
        object_fields(channel, {"actuators", "meaning", "kind", "contact_radius_m"}, "channel")
        if channel_kind(name, channel) not in CHANNEL_KINDS:
            raise ValueError("invalid channel kind")
        if channel_kind(name, channel) == "suction":
            radius = channel.get("contact_radius_m", 0.)
            if not isinstance(radius, (int, float)) or not 0 < radius < float("inf"):
                raise ValueError("suction requires positive contact_radius_m")
        names = channel.get("actuators", [])
        if not names or len(names) != len(set(names)) or not set(names) <= actuators:
            raise ValueError("invalid channel actuator reference")
        if not isinstance(channel.get("meaning"), str) or not channel["meaning"]:
            raise ValueError("channel meaning required")
    frames = value.get("tcp_frames", {})
    if not isinstance(frames, dict): raise ValueError("tcp_frames must be an object")
    for name, frame in frames.items():
        if not isinstance(name, str) or not name: raise ValueError("invalid TCP frame name")
        object_fields(frame, {"site", "joints", "actuators", "gripper"}, "TCP frame")
        if "gripper" in frame and (not isinstance(frame["gripper"], list) or not set(frame["gripper"]) <= actuators): raise ValueError("unknown TCP gripper channels")
        if frame.get("site") not in {s["name"] for s in ir.sites}: raise ValueError("unknown TCP frame site")
        # A frame's joints and actuators need not pair up: a tendon or passive joint (a fingertip) has fewer actuators.
        if not frame.get("joints") or not frame.get("actuators"): raise ValueError("invalid TCP channels")
        if not set(frame["joints"]) <= joints or not set(frame["actuators"]) <= actuators: raise ValueError("unknown TCP channels")
        if len(set(frame["joints"])) != len(frame["joints"]) or len(set(frame["actuators"])) != len(frame["actuators"]): raise ValueError("duplicate TCP channel")
    # A parallel gripper channel's two pad frames: sites at the pad contact-surface centres, +z towards the other pad.
    tips = value.get("gripper_tips", {})
    if not isinstance(tips, dict): raise ValueError("gripper_tips must be an object")
    for name, pair in tips.items():
        channel = value.get("channels", {}).get(name)
        if channel is None or channel_kind(name, channel) != "gripper": raise ValueError("gripper_tips must name a gripper channel")
        if not isinstance(pair, dict) or set(pair) != {"left_tip", "right_tip"}: raise ValueError("gripper tips are left_tip and right_tip")
        for tip in pair.values():
            object_fields(tip, {"site"}, "gripper tip")
            if tip.get("site") not in {s["name"] for s in ir.sites}: raise ValueError("unknown gripper tip site")
    hand_tips = value.get("hand_tips", {})
    if not isinstance(hand_tips, dict): raise ValueError("hand_tips must be an object")
    for name, fingers in hand_tips.items():
        channel = value.get("channels", {}).get(name)
        if channel is None or channel_kind(name, channel) != "hand": raise ValueError("hand_tips must name a hand channel")
        if not isinstance(fingers, dict) or not fingers: raise ValueError("hand_tips requires at least one finger site")
        for fname, tip in fingers.items():
            if not isinstance(fname, str) or not fname: raise ValueError("invalid hand tip finger name")
            object_fields(tip, {"site"}, "hand tip")
            if tip.get("site") not in {s["name"] for s in ir.sites}: raise ValueError("unknown hand tip site")
    tcp = value.get("tcp")
    if tcp:
        if "site" in tcp:
            object_fields(tcp, {"site"}, "TCP")
            if tcp["site"] not in {s["name"] for s in ir.sites}:
                raise ValueError("unknown TCP site")
        else:
            object_fields(tcp, {"body", "position", "quaternion"}, "TCP")
            vector(tcp.get("position"), 3, "TCP position")
            q = vector(tcp.get("quaternion", [0, 0, 0, 1]), 4, "TCP quaternion")
            if abs(sum(x*x for x in q)-1) > 1e-6:
                raise ValueError("TCP quaternion must be normalized")


def require_dynamics(ir, solver):
    if solver != "mujoco":
        raise ValueError("imported MJCF dynamics require explicit Newton SolverMuJoCo")
    blocked = [x["feature"] for x in ir.capabilities if x["newton"] == "UNSUPPORTED"]
    if blocked:
        raise UnsupportedPhysics(blocked)
