"""Blender camera model <-> pinhole intrinsics and OpenCV camera_to_world.

Field names follow bpy (``Camera`` data + ``Object`` transform + ``Scene.render`` resolution) except that
every angle is in degrees and carries a ``_deg`` suffix. World is Z-up, metres. A Blender camera looks
along its local -Z with +Y up; OpenCV looks along +Z with +Y down.

Pixel convention for K: OpenCV, the centre of the top-left pixel is (0, 0). Blender's unshifted principal
point (the image centre) is therefore ((W-1)/2, (H-1)/2).
"""
import math

import numpy as np

TYPES = ("PERSP", "ORTHO")
SENSOR_FITS = ("AUTO", "HORIZONTAL", "VERTICAL")
DEFAULTS = {"type": "PERSP", "lens": 50.0, "sensor_width": 36.0, "sensor_height": 24.0, "sensor_fit": "AUTO",
            "shift_x": 0.0, "shift_y": 0.0, "clip_start": 0.01, "clip_end": 100.0, "ortho_scale": 6.0,
            "resolution_x": 960, "resolution_y": 540, "pixel_aspect_x": 1.0, "pixel_aspect_y": 1.0}
BL_TO_CV = np.diag([1.0, -1.0, -1.0])  # camera-frame axis flip between Blender/OpenGL and OpenCV


def euler_xyz_matrix(deg):
    """Blender 'XYZ' Euler (degrees) -> rotation matrix R = Rz @ Ry @ Rx."""
    x, y, z = (math.radians(float(a)) for a in deg)
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def matrix_to_euler_xyz(R):
    """Inverse of euler_xyz_matrix (degrees)."""
    R = np.asarray(R, dtype=float)
    sy = -R[2, 0]
    if abs(sy) < 1 - 1e-9:
        y = math.asin(max(-1.0, min(1.0, sy)))
        x = math.atan2(R[2, 1], R[2, 2])
        z = math.atan2(R[1, 0], R[0, 0])
    else:  # gimbal lock: put everything into x
        y = math.copysign(math.pi / 2, sy)
        x = math.atan2(-R[1, 2], R[1, 1])
        z = 0.0
    return [math.degrees(a) for a in (x, y, z)]


def look_at_rotation(location, target, up=(0.0, 0.0, 1.0)):
    """Rotation of an object whose local -Z points at target and local +Y leans to world up (Blender Track To)."""
    forward = np.asarray(target, dtype=float) - np.asarray(location, dtype=float)
    n = np.linalg.norm(forward)
    if n < 1e-9:
        raise ValueError("look_at target coincides with location")
    forward /= n
    up = np.asarray(up, dtype=float)
    if abs(float(forward @ up)) > 0.999:  # looking straight up/down: use world +Y as the up hint
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)
    return np.stack([right, true_up, -forward], axis=1)


def object_rotation(spec, targets=None):
    """Rotation matrix from ``rotation_euler_deg`` or ``look_at`` (a point, or a name resolved via targets)."""
    if "look_at" in spec:
        target = spec["look_at"]
        if isinstance(target, str):
            if not targets or target not in targets:
                raise ValueError(f"look_at names unknown object {target!r}")
            target = targets[target]
        return look_at_rotation(spec["location"], target)
    return euler_xyz_matrix(spec.get("rotation_euler_deg", (0.0, 0.0, 0.0)))


def resolution(cam, percentage=100.0):
    """Output size in pixels: resolution_x/y times the render's resolution_percentage (as in Blender)."""
    pct = float(percentage) / 100.0
    return max(1, int(round(cam["resolution_x"] * pct))), max(1, int(round(cam["resolution_y"] * pct)))


def _fit(cam, width, height):
    """(sensor size in mm, fitted physical extent in pixel units, physical width, physical height)."""
    ax, ay = float(cam["pixel_aspect_x"]), float(cam["pixel_aspect_y"])
    pw, ph = width * ax, height * ay
    fit = cam["sensor_fit"]
    if fit == "AUTO":
        return float(cam["sensor_width"]), max(pw, ph), pw, ph
    if fit == "HORIZONTAL":
        return float(cam["sensor_width"]), pw, pw, ph
    return float(cam["sensor_height"]), ph, pw, ph


def intrinsics(cam, width, height):
    """PERSP camera -> K (3x3, OpenCV pixels) for an image of width x height."""
    ax, ay = float(cam["pixel_aspect_x"]), float(cam["pixel_aspect_y"])
    sensor, extent, pw, ph = _fit(cam, width, height)
    focal = float(cam["lens"]) / sensor * extent  # physical pixel units
    shift_unit = max(pw, ph)  # Blender shifts are fractions of the larger physical dimension
    cx = (width - 1) / 2.0 - float(cam["shift_x"]) * shift_unit / ax
    cy = (height - 1) / 2.0 + float(cam["shift_y"]) * shift_unit / ay
    return np.array([[focal / ax, 0.0, cx], [0.0, focal / ay, cy], [0.0, 0.0, 1.0]])


def ortho_params(cam, width, height):
    """ORTHO camera -> metres per pixel (x, y) and principal point (pixels)."""
    ax, ay = float(cam["pixel_aspect_x"]), float(cam["pixel_aspect_y"])
    _, extent, pw, ph = _fit(cam, width, height)
    metres = float(cam["ortho_scale"]) / extent  # per physical pixel unit
    shift_unit = max(pw, ph)
    cx = (width - 1) / 2.0 - float(cam["shift_x"]) * shift_unit / ax
    cy = (height - 1) / 2.0 + float(cam["shift_y"]) * shift_unit / ay
    return {"sx": metres * ax, "sy": metres * ay, "cx": cx, "cy": cy}


def camera_to_world_cv(cam, targets=None):
    """4x4 OpenCV camera_to_world from the Blender object transform."""
    R = object_rotation(cam, targets) @ BL_TO_CV
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, np.asarray(cam["location"], dtype=float)
    return M


def from_frame(K, c2w_cv, width, height, sensor_width=36.0):
    """Blender camera fields that reproduce an input frame exactly (AUTO fit, square or rectangular pixels)."""
    K = np.asarray(K, dtype=float)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if abs(fx - fy) <= 1e-9 * fy:
        ax = ay = 1.0
    elif fx > fy:  # fx / fy = ay / ax, and Blender wants both aspects >= 1
        ax, ay = 1.0, fx / fy
    else:
        ax, ay = fy / fx, 1.0
    pw, ph = width * ax, height * ay
    extent = max(pw, ph)
    focal = fx * ax
    R_bl = np.asarray(c2w_cv, dtype=float)[:3, :3] @ BL_TO_CV
    return {"type": "PERSP", "location": [float(v) for v in np.asarray(c2w_cv)[:3, 3]],
            "rotation_euler_deg": matrix_to_euler_xyz(R_bl), "lens": focal * sensor_width / extent,
            "sensor_width": sensor_width, "sensor_fit": "AUTO",
            "shift_x": ((width - 1) / 2.0 - cx) * ax / extent, "shift_y": (cy - (height - 1) / 2.0) * ay / extent,
            "resolution_x": int(width), "resolution_y": int(height), "pixel_aspect_x": ax, "pixel_aspect_y": ay}


def scale_K(K, width, height, new_width, new_height):
    """K for the same view resampled to another resolution (pixel-centre convention kept)."""
    sx, sy = new_width / width, new_height / height
    K = np.array(K, dtype=float)
    K[0, 0] *= sx
    K[1, 1] *= sy
    K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return K


def view(cam, percentage=100.0, targets=None):
    """Everything an engine needs for one normalized camera: size, K or ortho mapping, OpenCV c2w, clipping."""
    W, H = resolution(cam, percentage)
    out = {"name": cam["name"], "width": W, "height": H, "c2w": camera_to_world_cv(cam, targets),
           "clip_start": float(cam["clip_start"]), "clip_end": float(cam["clip_end"])}
    if cam["type"] == "ORTHO":
        out["ortho"] = ortho_params(cam, W, H)
    else:
        out["K"] = intrinsics(cam, W, H)
    return out
