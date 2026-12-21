"""Generic object collision geometry extraction from a MuJoCo scene or model.

Extracts all collidable geoms belonging to a target rigid body (and any rigidly
welded child bodies), builds an outward-normal surface point cloud, exact SDF /
closest-point evaluator, oriented bounding box (OBB), sub-part clusters (for
handles, necks, rims), and a deterministic SHA-256 geometry fingerprint.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Any

import mujoco
import numpy as np
from scipy.spatial import cKDTree
import trimesh


def _unit(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n > 1e-9:
        return v / n
    return fallback.copy() if fallback is not None else np.array([0.0, 0.0, 1.0], dtype=float)


def _quat_from_mat_wxyz(R: np.ndarray) -> np.ndarray:
    q = np.empty(4, dtype=float)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).reshape(9))
    return q


def _mat_from_quat_wxyz(q: np.ndarray) -> np.ndarray:
    m = np.empty(9, dtype=float)
    mujoco.mju_quat2Mat(m, np.asarray(q, dtype=float).reshape(4))
    return m.reshape(3, 3)


@dataclass
class GeomPart:
    """One MuJoCo collision geom in object-body local coordinates."""

    name: str
    geom_type: int
    local_pos: np.ndarray      # (3,) in object root body frame
    local_mat: np.ndarray      # (3, 3) in object root body frame
    size: np.ndarray           # (3,)
    friction: np.ndarray       # (3,)
    rgba: np.ndarray           # (4,)
    mesh_verts: np.ndarray | None = None  # (V, 3) in geom local frame
    mesh_faces: np.ndarray | None = None  # (F, 3) int32
    _trimesh: trimesh.Trimesh | None = field(default=None, repr=False)
    _hull_query: trimesh.proximity.ProximityQuery | None = field(default=None, repr=False)

    def to_trimesh_local(self) -> trimesh.Trimesh | None:
        if self._trimesh is not None:
            return self._trimesh
        T = np.eye(4, dtype=float)
        T[:3, :3] = self.local_mat
        T[:3, 3] = self.local_pos
        mesh: trimesh.Trimesh | None = None
        gt = self.geom_type
        if gt == int(mujoco.mjtGeom.mjGEOM_BOX):
            mesh = trimesh.creation.box(extents=2.0 * self.size)
        elif gt == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            mesh = trimesh.creation.icosphere(subdivisions=3, radius=float(self.size[0]))
        elif gt == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            mesh = trimesh.creation.cylinder(radius=float(self.size[0]), height=2.0 * float(self.size[1]), sections=32)
        elif gt == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            mesh = trimesh.creation.capsule(height=2.0 * float(self.size[1]), radius=float(self.size[0]), count=[16, 16])
        elif gt == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            mesh = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
            mesh.apply_scale(self.size)
        elif gt == int(mujoco.mjtGeom.mjGEOM_MESH) and self.mesh_verts is not None and self.mesh_faces is not None:
            mesh = trimesh.Trimesh(vertices=self.mesh_verts, faces=self.mesh_faces, process=False)
        if mesh is not None:
            mesh.apply_transform(T)
            self._trimesh = mesh
        return mesh

    def signed_distance_local(self, pts_local: np.ndarray) -> np.ndarray:
        """Signed distance of points (N, 3) in object root local frame to this geom."""
        p = (pts_local - self.local_pos) @ self.local_mat  # transform to geom local frame
        gt = self.geom_type
        if gt == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            return np.linalg.norm(p, axis=1) - float(self.size[0])
        if gt == int(mujoco.mjtGeom.mjGEOM_BOX):
            q = np.abs(p) - self.size
            outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
            inside = np.minimum(np.max(q, axis=1), 0.0)
            return outside + inside
        if gt == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            r = float(self.size[0])
            h = float(self.size[1])
            d_r = np.linalg.norm(p[:, :2], axis=1) - r
            d_z = np.abs(p[:, 2]) - h
            outside = np.linalg.norm(np.column_stack([np.maximum(d_r, 0.0), np.maximum(d_z, 0.0)]), axis=1)
            inside = np.minimum(np.maximum(d_r, d_z), 0.0)
            return outside + inside
        if gt == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            r = float(self.size[0])
            h = float(self.size[1])
            pz = np.clip(p[:, 2], -h, h)
            d = np.linalg.norm(np.column_stack([p[:, 0], p[:, 1], p[:, 2] - pz]), axis=1)
            return d - r
        if gt == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            s = np.maximum(self.size, 1e-6)
            k0 = np.linalg.norm(p / s, axis=1)
            k1 = np.linalg.norm(p / (s * s), axis=1)
            return np.where(k1 > 1e-9, k0 * (k0 - 1.0) / k1, -float(np.min(s)))
        mesh = self.to_trimesh_local()
        if mesh is not None and len(mesh.faces) > 0:
            # MuJoCo collides a mesh geom as its convex hull, so this is the hull's exact signed distance
            # (trimesh's sign is positive inside).
            if self._hull_query is None:
                self._hull_query = trimesh.proximity.ProximityQuery(mesh.convex_hull)
            return -np.asarray(self._hull_query.signed_distance(pts_local), dtype=float)
        return np.linalg.norm(p, axis=1)


@dataclass
class ObjectGeometry:
    """Collision geometry, surface samples, OBB, and inertial properties of a target object."""

    name: str
    body_id: int
    world_pos: np.ndarray          # (3,) root body xpos in world
    world_mat: np.ndarray          # (3, 3) root body xmat in world
    mass_kg: float
    com_local: np.ndarray          # (3,) COM in root body local frame
    inertia_local: np.ndarray      # (3,) principal inertia diag in inertial frame
    inertia_quat_wxyz: np.ndarray  # (4,) inertial frame quat in root body local frame
    friction: float
    parts: tuple[GeomPart, ...]
    points_local: np.ndarray       # (N, 3) outward surface points in root body local frame
    normals_local: np.ndarray      # (N, 3) outward unit normals in root body local frame
    obb_center_local: np.ndarray   # (3,)
    obb_axes_local: np.ndarray     # (3, 3) columns sorted by extent descending (L0 >= L1 >= L2)
    obb_extents: np.ndarray        # (3,) full lengths L0 >= L1 >= L2
    part_clusters_local: tuple[dict[str, Any], ...]  # sub-part centers/extents (for handles, necks)
    support_z_world: float | None  # resting table/floor Z directly beneath object
    geometry_hash: str
    _kdtree_world: cKDTree | None = field(default=None, repr=False)
    _points_world: np.ndarray | None = field(default=None, repr=False)
    _normals_world: np.ndarray | None = field(default=None, repr=False)

    @property
    def com_world(self) -> np.ndarray:
        return self.world_pos + self.world_mat @ self.com_local

    @property
    def points_world(self) -> np.ndarray:
        if self._points_world is None:
            self._points_world = self.points_local @ self.world_mat.T + self.world_pos
        return self._points_world

    @property
    def normals_world(self) -> np.ndarray:
        if self._normals_world is None:
            self._normals_world = self.normals_local @ self.world_mat.T
        return self._normals_world

    @property
    def kdtree_world(self) -> cKDTree:
        if self._kdtree_world is None:
            self._kdtree_world = cKDTree(self.points_world)
        return self._kdtree_world

    @property
    def obb_center_world(self) -> np.ndarray:
        return self.world_pos + self.world_mat @ self.obb_center_local

    @property
    def obb_axes_world(self) -> np.ndarray:
        return self.world_mat @ self.obb_axes_local

    @property
    def characteristic_radius_m(self) -> float:
        return max(0.01, 0.5 * float(np.linalg.norm(self.obb_extents)))

    def world_to_local(self, pts_world: np.ndarray) -> np.ndarray:
        return (pts_world - self.world_pos) @ self.world_mat

    def local_to_world(self, pts_local: np.ndarray) -> np.ndarray:
        return pts_local @ self.world_mat.T + self.world_pos

    def signed_distance_world(self, pts_world: np.ndarray) -> np.ndarray:
        pts_l = self.world_to_local(np.atleast_2d(pts_world))
        sdfs = [part.signed_distance_local(pts_l) for part in self.parts]
        return np.min(np.stack(sdfs, axis=0), axis=0)

    def add_geoms_to_spec(self, spec: mujoco.MjSpec, body: Any, prefix: str) -> None:
        """Add this object's collision geoms (exact primitives / meshes, object-local poses) to `body` of `spec`;
        friction floored and condim 4 for fingertip grasping."""
        for idx, part in enumerate(self.parts):
            fric = [
                max(float(part.friction[0]), 0.4),
                max(float(part.friction[1]) if len(part.friction) > 1 else 0.005, 0.005),
                max(float(part.friction[2]) if len(part.friction) > 2 else 0.001, 0.001),
            ]
            kw = dict(name=f"{prefix}_g{idx}", pos=part.local_pos.tolist(), quat=_quat_from_mat_wxyz(part.local_mat).tolist(),
                      friction=fric, condim=4, rgba=part.rgba.tolist())
            if part.geom_type == int(mujoco.mjtGeom.mjGEOM_MESH) and part.mesh_verts is not None and part.mesh_faces is not None:
                spec.add_mesh(name=f"{prefix}_mesh{idx}", uservert=part.mesh_verts.astype(np.float32).ravel().tolist(),
                              userface=part.mesh_faces.astype(np.int32).ravel().tolist())
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{prefix}_mesh{idx}", **kw)
            else:
                body.add_geom(type=mujoco.mjtGeom(part.geom_type), size=part.size.tolist(), **kw)



def _sample_part_surface(part: GeomPart, n_samples: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sample outward surface points & unit normals in object-root local coordinates."""
    mesh = part.to_trimesh_local()
    if mesh is not None and len(mesh.faces) > 0:
        # Ensure outward-pointing normals when mesh is watertight or convex.
        if mesh.is_volume and mesh.volume < 0:
            mesh.invert()
        pts, face_idx = trimesh.sample.sample_surface(mesh, max(n_samples, 16), seed=int(rng.integers(0, 2**31 - 1)))
        normals = np.asarray(mesh.face_normals[face_idx], dtype=float)
        # Verify outward orientation using centroid heuristic for non-watertight scans.
        if not mesh.is_volume:
            centroid = mesh.centroid
            dots = np.sum((pts - centroid) * normals, axis=1)
            if float(np.mean(dots)) < 0.0:
                normals = -normals
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.where(norms > 1e-9, normals / np.maximum(norms, 1e-9), np.array([[0.0, 0.0, 1.0]]))
        return np.asarray(pts, dtype=float), np.asarray(normals, dtype=float)
    # Fallback sphere around local_pos
    u = rng.normal(size=(max(n_samples, 16), 3))
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    r = float(np.max(part.size)) if len(part.size) else 0.03
    return part.local_pos + u * r, u


def _compute_obb(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute oriented bounding box: (center, axes_3x3_cols_desc, extents_desc)."""
    try:
        to_origin, extents = trimesh.bounds.oriented_bounds(points)
        T_inv = np.linalg.inv(to_origin)
        center = T_inv[:3, 3].copy()
        axes = T_inv[:3, :3].copy()
        ext = np.asarray(extents, dtype=float)
    except Exception:
        center = np.mean(points, axis=0)
        centered = points - center
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        axes = vt.T
        proj = centered @ axes
        lo, hi = proj.min(axis=0), proj.max(axis=0)
        ext = hi - lo
        center = center + axes @ (0.5 * (lo + hi))
    order = np.argsort(-ext)
    ext = ext[order]
    axes = axes[:, order]
    if float(np.linalg.det(axes)) < 0:
        axes[:, 2] *= -1.0
    return center, axes, np.maximum(ext, 1e-4)


def _compute_part_clusters(parts: tuple[GeomPart, ...]) -> tuple[dict[str, Any], ...]:
    """Identify distinct sub-parts (e.g., handle vs body on a multi-geom mug) in local frame."""
    if len(parts) <= 1:
        return ()
    clusters: list[dict[str, Any]] = []
    for idx, part in enumerate(parts):
        mesh = part.to_trimesh_local()
        if mesh is None or len(mesh.vertices) < 4:
            continue
        c, axes, ext = _compute_obb(np.asarray(mesh.vertices, dtype=float))
        clusters.append(
            dict(
                part_index=idx,
                name=part.name,
                center_local=c,
                axes_local=axes,
                extents=ext,
                area=float(mesh.area),
            )
        )
    return tuple(clusters)


def _geometry_fingerprint(parts: tuple[GeomPart, ...], mass_kg: float, friction: float) -> str:
    h = hashlib.sha256()
    h.update(f"mass={mass_kg:.5f};mu={friction:.4f};n={len(parts)};".encode())
    for p in parts:
        h.update(f"t={p.geom_type};".encode())
        h.update(np.round(p.local_pos, 5).tobytes())
        h.update(np.round(p.local_mat, 5).tobytes())
        h.update(np.round(p.size, 5).tobytes())
        if p.mesh_verts is not None:
            h.update(np.round(p.mesh_verts, 4).tobytes())
        if p.mesh_faces is not None:
            h.update(p.mesh_faces.astype(np.int32).tobytes())
    return h.hexdigest()[:24]


def resolve_body_id(mjm: mujoco.MjModel, object_name: str, body_labels: list[str] | None = None) -> int:
    """Resolve a scene body name (exact, suffix, or label prefix) to a MuJoCo body ID."""
    target = str(object_name).strip()
    if not target:
        raise ValueError("object name must be non-empty")
    bid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, target)
    if bid > 0:
        return int(bid)
    # Match against Newton/ARS body labels or MuJoCo body names (prefix/suffix).
    names = [mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, i) or "" for i in range(mjm.nbody)]
    if body_labels:
        for i, lbl in enumerate(body_labels):
            if i == 0:
                continue
            if lbl == target or lbl.startswith(target + "/") or lbl.endswith("/" + target):
                return i
    for i, nm in enumerate(names):
        if i == 0:
            continue
        if nm == target or nm.startswith(target + "/") or nm.endswith("/" + target):
            return i
    # Substring fallback if unique
    matches = [i for i, nm in enumerate(names) if i > 0 and target.lower() in nm.lower()]
    if len(matches) == 1:
        return matches[0]
    avail = [nm for nm in names[1:] if nm][:20]
    raise ValueError(f"object body {object_name!r} not found in scene; sample bodies: {avail}")


def extract_object_geometry(
    mjm: mujoco.MjModel,
    data: mujoco.MjData,
    object_name: str,
    *,
    body_id: int | None = None,
    body_labels: list[str] | None = None,
    n_points: int = 900,
    seed: int = 42,
) -> ObjectGeometry:
    """Extract collision geometry, surface cloud, OBB, and inertial properties for one object body."""
    mujoco.mj_kinematics(mjm, data)
    bid = int(body_id) if body_id is not None else resolve_body_id(mjm, object_name, body_labels=body_labels)
    # Include rigidly welded descendant bodies of bid (same weld root if bid is a weld root).
    weld_root = int(mjm.body_weldid[bid])
    member_bodies = {bid}
    for b in range(1, mjm.nbody):
        cur = b
        while cur > 0:
            if cur == bid:
                # Only include rigidly welded descendants (no moving joint between b and bid).
                if int(mjm.body_weldid[b]) == weld_root:
                    member_bodies.add(b)
                break
            cur = int(mjm.body_parentid[cur])

    root_pos = data.xpos[bid].copy()
    root_mat = data.xmat[bid].reshape(3, 3).copy()

    parts: list[GeomPart] = []
    frictions: list[float] = []
    for gid in range(mjm.ngeom):
        gb = int(mjm.geom_bodyid[gid])
        if gb not in member_bodies:
            continue
        # Only collidable geoms (skip purely visual geoms contype==0 and conaffinity==0).
        if int(mjm.geom_contype[gid]) == 0 and int(mjm.geom_conaffinity[gid]) == 0:
            continue
        gtype = int(mjm.geom_type[gid])
        if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        gpos_w = data.geom_xpos[gid]
        gmat_w = data.geom_xmat[gid].reshape(3, 3)
        lpos = root_mat.T @ (gpos_w - root_pos)
        lmat = root_mat.T @ gmat_w
        mesh_verts = None
        mesh_faces = None
        if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(mjm.geom_dataid[gid])
            if 0 <= mid < mjm.nmesh:
                vadr, vnum = int(mjm.mesh_vertadr[mid]), int(mjm.mesh_vertnum[mid])
                fadr, fnum = int(mjm.mesh_faceadr[mid]), int(mjm.mesh_facenum[mid])
                mesh_verts = mjm.mesh_vert[vadr : vadr + vnum].copy()
                mesh_faces = mjm.mesh_face[fadr : fadr + fnum].copy()
        gname = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
        fric = mjm.geom_friction[gid].copy()
        frictions.append(float(fric[0]))
        parts.append(
            GeomPart(
                name=gname,
                geom_type=gtype,
                local_pos=lpos,
                local_mat=lmat,
                size=mjm.geom_size[gid].copy(),
                friction=fric,
                rgba=mjm.geom_rgba[gid].copy(),
                mesh_verts=mesh_verts,
                mesh_faces=mesh_faces,
            )
        )

    if not parts:
        # Fallback: include non-colliding geoms if object only had visual geoms.
        for gid in range(mjm.ngeom):
            if int(mjm.geom_bodyid[gid]) not in member_bodies:
                continue
            gtype = int(mjm.geom_type[gid])
            if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
                continue
            gpos_w = data.geom_xpos[gid]
            gmat_w = data.geom_xmat[gid].reshape(3, 3)
            lpos = root_mat.T @ (gpos_w - root_pos)
            lmat = root_mat.T @ gmat_w
            mesh_verts, mesh_faces = None, None
            if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
                mid = int(mjm.geom_dataid[gid])
                if 0 <= mid < mjm.nmesh:
                    vadr, vnum = int(mjm.mesh_vertadr[mid]), int(mjm.mesh_vertnum[mid])
                    fadr, fnum = int(mjm.mesh_faceadr[mid]), int(mjm.mesh_facenum[mid])
                    mesh_verts = mjm.mesh_vert[vadr : vadr + vnum].copy()
                    mesh_faces = mjm.mesh_face[fadr : fadr + fnum].copy()
            parts.append(
                GeomPart(
                    name=mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}",
                    geom_type=gtype,
                    local_pos=lpos,
                    local_mat=lmat,
                    size=mjm.geom_size[gid].copy(),
                    friction=mjm.geom_friction[gid].copy(),
                    rgba=mjm.geom_rgba[gid].copy(),
                    mesh_verts=mesh_verts,
                    mesh_faces=mesh_faces,
                )
            )
    if not parts:
        raise ValueError(f"object body {object_name!r} has no geoms")

    # Inertial aggregation across rigidly welded member bodies.
    total_mass = sum(float(mjm.body_mass[b]) for b in member_bodies)
    if total_mass <= 1e-6:
        total_mass = 0.15
        com_local = np.mean([p.local_pos for p in parts], axis=0)
        inertia_local = np.array([1e-4, 1e-4, 1e-4], dtype=float)
        inertia_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    else:
        com_w = sum(float(mjm.body_mass[b]) * data.xipos[b] for b in member_bodies) / total_mass
        com_local = root_mat.T @ (com_w - root_pos)
        inertia_local = np.maximum(mjm.body_inertia[bid].copy(), 1e-6)
        inertia_quat = mjm.body_iquat[bid].copy()

    # Sample surface points proportionally to geom surface area and prune internal union points.
    rng = np.random.default_rng(seed)
    areas = []
    for p in parts:
        m = p.to_trimesh_local()
        areas.append(max(float(m.area) if m is not None else 1e-4, 1e-6))
    area_sum = sum(areas)
    all_pts, all_nrm = [], []
    oversample = 1.4 if len(parts) > 1 else 1.0
    for part, area in zip(parts, areas):
        k = max(24, int(round(n_points * oversample * area / area_sum)))
        pts, nrm = _sample_part_surface(part, k, rng)
        if len(parts) > 1:
            # Remove points buried strictly inside another part of the union.
            keep = np.ones(len(pts), dtype=bool)
            for other in parts:
                if other is part:
                    continue
                keep &= other.signed_distance_local(pts) >= -0.0015
            if int(np.sum(keep)) >= 8:
                pts, nrm = pts[keep], nrm[keep]
        all_pts.append(pts)
        all_nrm.append(nrm)
    points_local = np.concatenate(all_pts, axis=0)
    normals_local = np.concatenate(all_nrm, axis=0)
    if len(points_local) > n_points:
        sel = rng.choice(len(points_local), size=n_points, replace=False)
        points_local = points_local[sel]
        normals_local = normals_local[sel]

    obb_c, obb_axes, obb_ext = _compute_obb(points_local)
    # For flat/thin objects (L2 < 0.035 m), enrich lateral rim samples so edge/rim pinches
    # have dense outward-normal coverage rather than being dominated by flat top/bottom faces.
    if float(obb_ext[2]) < 0.038 and float(obb_ext[0]) > 0.055:
        thin_axis = obb_axes[:, 2]
        rim_pts_list, rim_nrm_list = [], []
        for part in parts:
            e_pts, e_nrm = _sample_part_surface(part, 800, rng)
            side_mask = np.abs(e_nrm @ thin_axis) < 0.55
            if np.any(side_mask):
                rim_pts_list.append(e_pts[side_mask])
                rim_nrm_list.append(e_nrm[side_mask])
        if rim_pts_list:
            r_pts = np.concatenate(rim_pts_list, axis=0)
            r_nrm = np.concatenate(rim_nrm_list, axis=0)
            if len(r_pts) > 300:
                sel_r = rng.choice(len(r_pts), size=300, replace=False)
                r_pts, r_nrm = r_pts[sel_r], r_nrm[sel_r]
            points_local = np.concatenate([points_local, r_pts], axis=0)
            normals_local = np.concatenate([normals_local, r_nrm], axis=0)

    clusters = _compute_part_clusters(tuple(parts))

    # Estimate resting support plane Z from object's lowest world point (if near a static geom below).
    pts_world = points_local @ root_mat.T + root_pos
    min_z = float(np.min(pts_world[:, 2]))
    support_z: float | None = min_z
    # Check if any static plane/box lies right below min_z in the scene; if object is floating high with no floor,
    # still use min_z as temporary support during isolated close test so it doesn't free-fall before fingers touch.
    friction = float(np.median(frictions)) if frictions else 0.7
    friction = float(np.clip(friction, 0.15, 1.5))
    g_hash = _geometry_fingerprint(tuple(parts), total_mass, friction)

    return ObjectGeometry(
        name=object_name,
        body_id=bid,
        world_pos=root_pos,
        world_mat=root_mat,
        mass_kg=float(total_mass),
        com_local=com_local,
        inertia_local=inertia_local,
        inertia_quat_wxyz=inertia_quat,
        friction=friction,
        parts=tuple(parts),
        points_local=points_local,
        normals_local=normals_local,
        obb_center_local=obb_c,
        obb_axes_local=obb_axes,
        obb_extents=obb_ext,
        part_clusters_local=clusters,
        support_z_world=support_z,
        geometry_hash=g_hash,
    )
