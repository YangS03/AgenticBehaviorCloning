"""Privileged, append-only reconstruction plans in the project store."""
import hashlib
import json
from pathlib import Path
import re
import tempfile

from ars.base.contracts.scene.goal import Goal
from ars.base.contracts.validate import number, object_fields, vector

SCHEMA = "ars.recon-plan.v1"


def _text(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name}: expected nonempty text")


def _fields(raw, required, optional=()):
    object_fields(raw, set(required) | set(optional), "plan")
    if set(required) - raw.keys():
        raise ValueError("missing plan fields")


def _digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("expected sha256")


def validate_plan(raw, *, scene=None):
    _fields(raw, {"schema", "task", "video", "steps"}, {"review", "trial_binding"})
    if raw["schema"] != SCHEMA:
        raise ValueError("unsupported plan schema")
    _text(raw["task"], "task")
    _fields(raw["video"], {"sha256", "fps"})
    _digest(raw["video"]["sha256"])
    number(raw["video"]["fps"], "fps", positive=True)
    if not isinstance(raw["steps"], list) or not raw["steps"]:
        raise ValueError("plan steps required")
    ids = set()
    for step in raw["steps"]:
        _fields(step, {"id", "text", "keyframes", "sim_shots", "done_when", "key_poses", "evidence"}, {"student_hint"})
        for key in ("id", "text"):
            _text(step[key], key)
        if step["id"] in ids:
            raise ValueError("duplicate step id")
        ids.add(step["id"])
        for key in ("keyframes", "sim_shots", "key_poses"):
            if not isinstance(step[key], list):
                raise ValueError(f"{key}: expected array")
        for frame in step["keyframes"]:
            _fields(frame, {"t_s", "frame", "sha256", "camera"})
            number(frame["t_s"], "t_s", nonnegative=True)
            if type(frame["frame"]) is not int or frame["frame"] < 0:
                raise ValueError("frame must be a nonnegative integer")
            _digest(frame["sha256"])
            _text(frame["camera"], "camera")
        for shot in step["sim_shots"]:
            _fields(shot, {"sha256", "camera", "state"})
            _digest(shot["sha256"])
            _text(shot["camera"], "camera")
            _text(shot["state"], "state")
        try:
            Goal.parse(step["done_when"])
        except ValueError as exc:
            raise ValueError(f"step {step['id']}.done_when: {exc}") from exc
        for pose in step["key_poses"]:
            _fields(pose, {"tcp_obj", "gripper", "frame", "from_trial"}, {"robot"})
            if scene is not None and "robot" not in pose:
                robots = scene.get("robots", [])
                if len(robots) != 1:
                    raise ValueError("key pose robot required unless scene has exactly one robot")
                pose["robot"] = robots[0]["name"]
            if "robot" in pose:
                _text(pose["robot"], "robot")
                if scene is not None and pose["robot"] not in {r["name"] for r in scene.get("robots", [])}:
                    raise ValueError("key pose robot is not a scene robot: " + pose["robot"])
            vector(pose["tcp_obj"], 7, "tcp_obj")
            number(pose["gripper"], "gripper")
            _text(pose["frame"], "frame")
            _text(pose["from_trial"], "from_trial")
        if not isinstance(step["evidence"], dict):
            raise ValueError("evidence must be an object")
        if step.get("student_hint") is not None:
            _text(step["student_hint"], "student_hint")
    if "trial_binding" in raw:
        binding = raw["trial_binding"]
        _fields(binding, {"plan_id", "task_sha256", "outcome_sha256"})
        for value in binding.values():
            _digest(value)
    if "review" in raw:
        _fields(raw["review"], {"flags"})
        if not isinstance(raw["review"]["flags"], list):
            raise ValueError("review flags must be an array")
        for flag in raw["review"]["flags"]:
            _text(flag, "review flag")
    return raw


def canonical_plan(raw):
    return json.dumps(validate_plan(raw), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def plan_id(raw):
    return hashlib.sha256(canonical_plan(raw)).hexdigest()


def object_ids(raw):
    return {raw["video"]["sha256"], *(item["sha256"] for step in raw["steps"]
            for key in ("keyframes", "sim_shots") for item in step[key])}


def read_plan(store, identity):
    _digest(identity)
    raw = json.loads(read_plan_object(store, identity))
    if plan_id(raw) != identity:
        raise ValueError("plan hash mismatch")
    return raw


def validate_trial_plan(store, identity, task, outcome, *, task_sha256, outcome_sha256, scene_sha256):
    """Validate a final plan against immutable F1 records (privileged / plan)."""
    final = read_plan(store, identity)
    if task["plan_id"] == identity:
        return final
    binding = final.get("trial_binding")
    expected = dict(plan_id=task["plan_id"], task_sha256=task_sha256, outcome_sha256=outcome_sha256)
    if binding != expected:
        raise ValueError("trial plan binding does not match immutable F1 records")
    source = read_plan(store, binding["plan_id"])
    if task.get("scene_sha256") != scene_sha256:
        raise ValueError("trial task belongs to another scene")
    if outcome.get("schema") != "ars.episode-outcome.v1" or outcome.get("state") != "succeeded":
        raise ValueError("derived plan requires a successful F1 trial")
    if any(final[key] != source[key] for key in ("task", "video")):
        raise ValueError("trial finalization changed task or video")
    goals = lambda plan: [(step["id"], step["done_when"]) for step in plan["steps"]]
    if goals(final) != goals(source):
        raise ValueError("trial finalization changed ordered step Goals")
    if any(pose["from_trial"] != outcome["episode_id"] for step in final["steps"] for pose in step["key_poses"]):
        raise ValueError("final key pose belongs to another trial")
    return final


def read_plan_object(store, digest):
    """Read staged bytes or a saved file, including multi-chunk media."""
    _digest(digest)
    if store.head():
        for entry in store.manifest(store.head())["entries"].values():
            if entry["sha256"] == digest:
                return b"".join(store.read_object(chunk) for chunk in entry["chunks"])
    return store.read_object(digest)


VIDEO_INFO = "video.json"  # ars.plan-video.v1 (base.project.media): the source video and the copy a plan version carries


def _entry_bytes(store, entry):
    return b"".join(store.read_object(chunk) for chunk in entry["chunks"])


def plan_video(store, digest):
    """(bytes, info) of the copy of source video `digest` that plans carry (same resolution and fps,
    a more efficient codec; base.project.media). An earlier plan version's copy is reused, so the source is encoded once
    per store; without one the source bytes must be in the store (put_bytes)."""
    from ars.base.project.media import video_copy
    if store.head():
        entries = store.manifest(store.head())["entries"]
        for name, entry in entries.items():
            if name.startswith("plans/") and name.endswith("/" + VIDEO_INFO):
                info = json.loads(_entry_bytes(store, entry))
                copy = entries.get(name[:-len(VIDEO_INFO)] + "objects/" + info["copy"]["sha256"])
                if info["source"]["sha256"] == digest and copy is not None:
                    return _entry_bytes(store, copy), info
    try:
        data = read_plan_object(store, digest)
    except (KeyError, FileNotFoundError):
        raise ValueError(f"plan video {digest} is not in the store and no plan version holds a copy of it; stage the "
                         "source video with put_bytes (the original stays in the data store)") from None
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("plan object hash mismatch")
    return video_copy(data)


def plan_files(store, identity):
    """plan.json, the media it names as objects/<sha256>, and video.json. The source video is carried as its copy
    (plan_video; objects/<copy sha256>); plan.json keeps the source's sha256, which TRC-01 and the trial binding
    check, and video.json records both."""
    raw = read_plan(store, identity)
    files = {"plan.json": canonical_plan(raw)}
    import time
    from ars.base.process.watched import emit_progress
    started = time.monotonic()
    objects = sorted(object_ids(raw))
    for index, digest in enumerate(objects):
        emit_progress('plan/media', index, len(objects), started)
        if digest == raw["video"]["sha256"]:
            data, info = plan_video(store, digest)
            files[VIDEO_INFO] = json.dumps(info, sort_keys=True, indent=1).encode("utf-8")
            files["objects/" + info["copy"]["sha256"]] = data
            continue
        data = read_plan_object(store, digest)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("plan object hash mismatch")
        files["objects/" + digest] = data
    emit_progress('plan/media', len(objects), len(objects), started)
    return files


def save_plan(store, raw):
    """Append a version; referenced media must already be in store.objects (or, for the source video, a copy in an
    earlier version). Refuses a plan naming paths seal cannot pack (the package check seal runs on the plan payload)."""
    from ars.base.contracts.scene.repo import package_errors
    identity = store.put_bytes(canonical_plan(raw))
    files = plan_files(store, identity)
    with tempfile.TemporaryDirectory(prefix="ars-plan-") as directory:
        target = Path(directory) / identity
        for name, data in files.items():
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            (target / name).write_bytes(data)
        errors = package_errors(target, {}, files)
        if errors:
            raise ValueError(f"seal would refuse this plan: {'; '.join(errors)}. A plan names media by sha256 "
                             "(store objects, put_bytes) and no path outside itself.")
        store.put_record("ars.recon-plan-version.v1", {"plan_id": identity})
        store.save({"plans/" + identity: target}, label="plan", carry=True)
        return identity
