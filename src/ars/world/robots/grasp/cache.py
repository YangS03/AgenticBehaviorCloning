"""Deterministic hash cache for grasp synthesis results.

Caches synthesized candidates in object-local coordinates keyed by
(hand_fingerprint, object_geometry_hash, constraints_hash), then transforms
cached candidates into the object's current live world pose on hit.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import mujoco
import numpy as np


_MEM_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_MEM_MAX = 64


def cache_dir() -> Path | None:
    root = os.environ.get("ARS_CACHE_ROOT")
    if root:
        return Path(root) / "grasp_synth"
    art = os.environ.get("ARS_ARTIFACT_ROOT")
    if art:
        return Path(art) / "cache" / "grasp_synth"
    return None


def compute_cache_key(
    hand_fingerprint: str,
    object_geometry_hash: str,
    constraints_dict: dict[str, Any],
    *,
    version: str = "v2",
) -> str:
    payload = {
        "version": version,
        "hand": hand_fingerprint,
        "object": object_geometry_hash,
        "constraints": constraints_dict,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def cache_get(key: str) -> dict[str, Any] | None:
    if key in _MEM_CACHE:
        _MEM_CACHE.move_to_end(key)
        return _MEM_CACHE[key]
    cdir = cache_dir()
    if cdir is not None:
        path = cdir / f"{key}.json"
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                _mem_put(key, data)
                return data
            except Exception:
                return None
    return None


def _mem_put(key: str, value: dict[str, Any]) -> None:
    _MEM_CACHE[key] = value
    _MEM_CACHE.move_to_end(key)
    while len(_MEM_CACHE) > _MEM_MAX:
        _MEM_CACHE.popitem(last=False)


def cache_put(key: str, value: dict[str, Any]) -> None:
    _mem_put(key, value)
    cdir = cache_dir()
    if cdir is not None:
        try:
            cdir.mkdir(parents=True, exist_ok=True)
            tmp = cdir / f".{key}.{os.getpid()}.tmp"
            tmp.write_text(json.dumps(value, separators=(",", ":")), encoding="utf-8")
            tmp.replace(cdir / f"{key}.json")
        except Exception:
            pass


def clear_memory_cache() -> None:
    _MEM_CACHE.clear()


def _transform_pose_local_to_world(
    pose_local_xyzw: list[float],
    obj_pos_world: np.ndarray,
    obj_mat_world: np.ndarray,
) -> list[float]:
    p_l = np.asarray(pose_local_xyzw[:3], dtype=float)
    q_l_wxyz = np.array([pose_local_xyzw[6], *pose_local_xyzw[3:6]], dtype=float)
    R_l = np.empty(9, dtype=float)
    mujoco.mju_quat2Mat(R_l, q_l_wxyz)
    p_w = obj_pos_world + obj_mat_world @ p_l
    R_w = obj_mat_world @ R_l.reshape(3, 3)
    q_w_wxyz = np.empty(4, dtype=float)
    mujoco.mju_mat2Quat(q_w_wxyz, R_w.reshape(9))
    return [
        float(p_w[0]),
        float(p_w[1]),
        float(p_w[2]),
        float(q_w_wxyz[1]),
        float(q_w_wxyz[2]),
        float(q_w_wxyz[3]),
        float(q_w_wxyz[0]),
    ]


def _transform_point(pt_local: list[float], obj_pos_world: np.ndarray, obj_mat_world: np.ndarray) -> list[float]:
    p = obj_pos_world + obj_mat_world @ np.asarray(pt_local, dtype=float)
    return [float(p[0]), float(p[1]), float(p[2])]


def _transform_vec(vec_local: list[float], obj_mat_world: np.ndarray) -> list[float]:
    v = obj_mat_world @ np.asarray(vec_local, dtype=float)
    return [float(v[0]), float(v[1]), float(v[2])]


def materialize_cached_candidates(
    cached: dict[str, Any],
    obj_pos_world: np.ndarray,
    obj_mat_world: np.ndarray,
) -> list[dict[str, Any]]:
    """Transform object-local cached candidates to the object's current live world pose."""
    out: list[dict[str, Any]] = []
    for cand in cached.get("candidates", []):
        c = json.loads(json.dumps(cand))
        c["wrist_pose"] = _transform_pose_local_to_world(c["wrist_pose_in_object"], obj_pos_world, obj_mat_world)
        c["pregrasp_wrist_pose"] = _transform_pose_local_to_world(
            c["pregrasp_wrist_pose_in_object"], obj_pos_world, obj_mat_world
        )
        for fdata in c.get("contacts", {}).values():
            fdata["point"] = _transform_point(fdata["local_point"], obj_pos_world, obj_mat_world)
            fdata["normal"] = _transform_vec(fdata["local_normal"], obj_mat_world)
        for tdata in c.get("fingertip_targets", {}).values():
            tdata["point"] = _transform_point(tdata["local_point"], obj_pos_world, obj_mat_world)
            tdata["normal"] = _transform_vec(tdata["local_normal"], obj_mat_world)
            tdata["pregrasp_point"] = _transform_point(tdata["local_pregrasp_point"], obj_pos_world, obj_mat_world)
        out.append(c)
    return out
