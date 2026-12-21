"""The render sidecar ``evidence/render.json`` (schema ``scene-recon.render.v1``): Blender-style cameras and shot
settings for the offline renders of one scene. Unknown fields are errors, so a typo never renders silently.
"""
import json
from pathlib import Path

from ars.agent_workflows_verified.scene_tools.rendering import camera as cam_mod

SCHEMA = "scene-recon.render.v1"
RENDER_FILE = Path("evidence") / "render.json"
ENGINES = ("WORKBENCH", "NYX")
_FREE = {"name", "note", "evidence"}  # provenance fields every camera may carry
_CAMERA_KEYS = set(cam_mod.DEFAULTS) | {"location", "rotation_euler_deg", "look_at", "frame"} | _FREE
_TOP = {"schema", "render", "cameras", "notes"}
REMOVED = ("lights", "world", "view", "materials")
RENDER_DEFAULTS = {"engine": "WORKBENCH", "samples": 64, "denoise": True, "resolution_percentage": 50}


class SpecError(ValueError):
    pass


def _keys(value, allowed, where):
    if not isinstance(value, dict):
        raise SpecError(f"{where}: expected an object")
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise SpecError(f"{where}: unknown fields {unknown}")


def _vec(value, n, where):
    if not isinstance(value, (list, tuple)) or len(value) != n or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        raise SpecError(f"{where}: expected {n} numbers")
    return [float(v) for v in value]


def _num(value, where, lo=None, hi=None, positive=False):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise SpecError(f"{where}: expected a number")
    if positive and value <= 0 or lo is not None and value < lo or hi is not None and value > hi:
        raise SpecError(f"{where}: out of range")
    return float(value)


def _pose(value, where):
    if "location" not in value:
        raise SpecError(f"{where}: location is required")
    value["location"] = _vec(value["location"], 3, where + ".location")
    if "rotation_euler_deg" in value and "look_at" in value:
        raise SpecError(f"{where}: give rotation_euler_deg or look_at, not both")
    if "rotation_euler_deg" in value:
        value["rotation_euler_deg"] = _vec(value["rotation_euler_deg"], 3, where + ".rotation_euler_deg")
    if "look_at" in value and not isinstance(value["look_at"], str):
        value["look_at"] = _vec(value["look_at"], 3, where + ".look_at")


def normalize_camera(raw, frames=None, where="camera"):
    """Defaults filled; ``frame`` expands to the input frame's exact camera (explicit fields override it)."""
    _keys(raw, _CAMERA_KEYS, where)
    value = dict(cam_mod.DEFAULTS)
    if "frame" in raw:
        fid = raw["frame"]
        if not isinstance(fid, int) or not frames or fid not in frames:
            raise SpecError(f"{where}: unknown frame {fid!r}")
        f = frames[fid]
        value.update(cam_mod.from_frame(f.K, f.c2w, f.width, f.height))
        value["frame"] = fid
    value.update({k: v for k, v in raw.items() if k != "frame"})
    if "look_at" in raw and "rotation_euler_deg" not in raw:
        value.pop("rotation_euler_deg", None)
    _pose(value, where)
    if value["type"] not in cam_mod.TYPES:
        raise SpecError(f"{where}: type must be one of {cam_mod.TYPES}")
    if value["sensor_fit"] not in cam_mod.SENSOR_FITS:
        raise SpecError(f"{where}: sensor_fit must be one of {cam_mod.SENSOR_FITS}")
    for key in ("lens", "sensor_width", "sensor_height", "clip_start", "clip_end", "ortho_scale", "pixel_aspect_x", "pixel_aspect_y"):
        value[key] = _num(value[key], f"{where}.{key}", positive=True)
    for key in ("shift_x", "shift_y"):
        value[key] = _num(value[key], f"{where}.{key}", lo=-10, hi=10)
    for key in ("resolution_x", "resolution_y"):
        if not isinstance(value[key], int) or not 1 <= value[key] <= 8192:
            raise SpecError(f"{where}.{key}: expected an integer in [1, 8192]")
    value.setdefault("name", f"frame_{value['frame']}" if "frame" in value else "camera")
    return value


def normalize(raw, frames=None):
    """Whole sidecar -> normalized dict."""
    removed = sorted(set(REMOVED) & set(raw)) if isinstance(raw, dict) else []
    if removed:
        raise SpecError(f"render.json: {', '.join(removed)} no longer exist: set the scene's lighting with "
                        "ars_scene_set_lighting and materials in look files (evidence/look/<object>.json)")
    _keys(raw, _TOP, "render.json")
    if raw.get("schema") != SCHEMA:
        raise SpecError(f"render.json: schema must be {SCHEMA!r}")
    out = {"schema": SCHEMA}
    render = {**RENDER_DEFAULTS, **raw.get("render", {})}
    _keys(render, set(RENDER_DEFAULTS), "render")
    if render["engine"] not in ENGINES:
        raise SpecError(f"render.engine must be one of {ENGINES}")
    if not isinstance(render["samples"], int) or not 1 <= render["samples"] <= 4096:
        raise SpecError("render.samples: expected an integer in [1, 4096]")
    if not isinstance(render["denoise"], bool):
        raise SpecError("render.denoise: expected true or false")
    render["resolution_percentage"] = _num(render["resolution_percentage"], "render.resolution_percentage", lo=1, hi=100)
    out["render"] = render
    names = set()
    out["cameras"] = []
    for i, c in enumerate(raw.get("cameras", [])):
        cam = normalize_camera(c, frames, f"cameras[{i}]")
        if cam["name"] in names:
            raise SpecError(f"cameras[{i}]: duplicate name {cam['name']!r}")
        names.add(cam["name"])
        out["cameras"].append(cam)
    return out


def load(scene_root, frames=None):
    """The scene's render sidecar, normalized; an empty default when the file does not exist."""
    path = Path(scene_root) / RENDER_FILE
    raw = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"schema": SCHEMA}
    return normalize(raw, frames)
