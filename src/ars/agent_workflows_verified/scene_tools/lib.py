"""Error-prone conventions only: cameras, projection, quaternions, colours, scan loading, pack hashes.

Cameras: per-frame K (3x3) and camera_to_world_opencv (4x4, row-major, meters).
OpenCV camera axes: +X right, +Y down, +Z forward. scene.json quaternions are xyzw;
MJCF quaternions are wxyz. MJCF box sizes are half extents. Photo pixels and MJCF rgba are sRGB; a look
base_color is linear (srgb_to_linear).
"""
from ars.base.contracts.scene.repo import resolve_reference
import hashlib
import json
import os
import shutil
import stat
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

@dataclass(frozen=True)
class Frame:
    frame_id: int
    file: str
    width: int
    height: int
    K: np.ndarray
    c2w: np.ndarray
    extra: dict = field(default_factory=dict, compare=False)


def _remove_tree(path):
    """Remove a temporary tree including read-only Git objects."""
    def retry(function, target, _):
        os.chmod(target, stat.S_IWRITE)
        function(target)
    shutil.rmtree(path, onexc=retry) if sys.version_info >= (3, 12) else shutil.rmtree(path, onerror=retry)


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def cameras_uncalibrated(data):
    """Whether input cameras need recovery before rendering."""
    return data.get("calibration") == "unknown" or any(
        frame["intrinsic_matrix"] is None or frame["camera_to_world_opencv"] is None
        for frame in data["frames"])


def load_cameras(path, frames=()):
    """{frame_id: Frame} of a cameras file: the input calibration or the recovered video estimates, read by the one
    reader CAM-01 and compare_frames [N, "estimated"] use (ars.base.contracts.render.camera_estimates). Rows are named
    by frame_id; Frame.file is the input calibration's file (relative to the inputs root) and "" for recovered video
    cameras, whose image Workspace.source_frames resolves by frame_id. Rows without an estimate are left out;
    unshared fields are kept in Frame.extra; `frames` are evidence/video.json frames rows (identity by frame_id)."""
    return load_estimates(path, frames)


def load_estimates(path, frames=()):
    """The per-frame camera estimates file as {frame_id: Frame}, read by the reader compare_frames [N, "estimated"]
    uses too (ars.base.contracts.render.camera_estimates); `frames` are evidence/video.json frames rows."""
    from ars.base.contracts.render.camera_estimates import read_estimates
    return {fid: Frame(fid, row["file"], row["width"], row["height"], np.asarray(row["K"]), np.asarray(row["c2w"]),
                       row["extra"]) for fid, row in read_estimates(path, frames).items()}


def pose_xyz_euler(pose):
    """xyz metres + extrinsic xyz Euler radians -> child-to-parent 4x4."""
    from scipy.spatial.transform import Rotation
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler("xyz", pose[3:]).as_matrix()
    result[:3, 3] = pose[:3]
    return result


def project(K, c2w, pts):
    """World points (N,3) -> pixels (N,2) and camera depth (N,). Depth <= 0 is behind the camera."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    R, t = c2w[:3, :3], c2w[:3, 3]
    pc = (pts - t) @ R  # world -> camera: R^T (p - t)
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = pc[:, :2] / z[:, None]
    uv = uv @ np.asarray(K)[:2, :2].T + np.asarray(K)[:2, 2]
    return uv, z


def pixel_ray(K, c2w, uv):
    """Pixels (N,2) -> world ray origins (N,3) and unit directions (N,3)."""
    uv = np.atleast_2d(np.asarray(uv, dtype=float))
    xy = (uv - np.asarray(K)[:2, 2]) @ np.linalg.inv(np.asarray(K)[:2, :2]).T
    d = np.concatenate([xy, np.ones((len(xy), 1))], axis=1) @ c2w[:3, :3].T
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return np.repeat(c2w[None, :3, 3], len(d), axis=0), d


def opencv_to_gl(c2w):
    """OpenCV camera-to-world -> OpenGL/Blender camera-to-world (camera looks down -Z, +Y up)."""
    out = np.array(c2w, dtype=float, copy=True)
    out[:3, 1:3] *= -1.0
    return out


def quat_xyzw(yaw):
    """Rotation about world +Z by yaw radians, as scene.json xyzw."""
    return [0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2))]


def xyzw_to_wxyz(q):
    return [q[3], q[0], q[1], q[2]]


def srgb_to_linear(rgb):
    """Photo colour (sRGB in [0,1]; divide 8-bit pixels by 255) -> linear colour for a look base_color."""
    c = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def wxyz_to_xyzw(q):
    return [q[1], q[2], q[3], q[0]]


def quat_matrix_xyzw(q):
    x, y, z, w = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load_scan(path):
    """Scan mesh vertices (N,3) and faces (M,3), unprocessed."""
    import trimesh
    mesh = trimesh.load(str(path), process=False)
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    path.write_bytes(data)
    return sha256_bytes(data)


def write_pack(scene_root, pack_id, entry, semantics=None, source="scene-recon"):
    """Write packs/<pack_id>/{manifest,semantics}.json (ARS pack v2); return the manifest sha256.

    entry is relative to the scene root and needs at least two parts (model directory + file).
    """
    if len(Path(entry).parts) < 2:
        raise ValueError("entry needs a model directory, e.g. k01/k01.xml")
    pack = Path(scene_root) / "packs" / pack_id
    sem_sha = _write_json(pack / "semantics.json", {"home": "default"} if semantics is None else semantics)
    return _write_json(pack / "manifest.json", {"schema_version": 2, "id": pack_id, "source": source,
                                                "entry": Path(entry).as_posix(), "semantics": "semantics.json",
                                                "semantics_sha256": sem_sha})


def refresh_scene_hashes(scene_json):
    """Recompute semantics_sha256 in each referenced manifest, then pack_sha256 in scene.json."""
    scene_json = Path(scene_json)
    scene = json.loads(scene_json.read_text(encoding="utf-8"))
    for item in scene.get("objects", []):
        manifest_path = resolve_reference(scene_json.parent, item["pack"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        sem = sha256_file(manifest_path.parent / manifest["semantics"])
        if manifest.get("semantics_sha256") != sem:
            manifest["semantics_sha256"] = sem
            _write_json(manifest_path, manifest)
        item["pack_sha256"] = sha256_file(manifest_path)
    # Bytes, not text mode: Windows newline translation would change the scene hash.
    scene_json.write_bytes((json.dumps(scene, indent=2) + "\n").encode())
    return scene
