"""Volumetric Warp SDF, ambient-occlusion enclosure, and 3D cavity/opening surface discovery.

Evaluates generalized winding-number signed distance and Fibonacci-sphere ambient occlusion on
CPU or CUDA without up-axis or symmetry assumptions, and segments 3D cavity regions and opening
surfaces for arbitrary concave meshes (including non-watertight and single-walled sheets).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    distance_transform_edt,
    gaussian_filter,
    generate_binary_structure,
    label,
    maximum_filter,
    zoom,
)
import warp as wp


# ---------------------------------------------------------------------------
# Warp kernels (CPU and CUDA)
# ---------------------------------------------------------------------------

@wp.kernel
def _eval_sdf_kernel(
    mesh_id: wp.uint64,
    origin: wp.vec3,
    pitch: float,
    max_dist: float,
    out_signed: wp.array3d(dtype=float),
    out_unsigned: wp.array3d(dtype=float),
):
    i, j, k = wp.tid()
    p = origin + pitch * wp.vec3(float(i) + 0.5, float(j) + 0.5, float(k) + 0.5)
    q = wp.mesh_query_point_sign_winding_number(mesh_id, p, max_dist, 2.0, 0.5)
    if q.result:
        pt = wp.mesh_eval_position(mesh_id, q.face, q.u, q.v)
        d = wp.length(p - pt)
        out_signed[i, j, k] = q.sign * d
        out_unsigned[i, j, k] = d
    else:
        out_signed[i, j, k] = max_dist
        out_unsigned[i, j, k] = max_dist


@wp.kernel
def _eval_enclosure_kernel(
    mesh_id: wp.uint64,
    origin: wp.vec3,
    pitch: float,
    air_mask: wp.array3d(dtype=wp.uint8),
    dirs: wp.array(dtype=wp.vec3),
    max_dist: float,
    out_enclosure: wp.array3d(dtype=float),
):
    i, j, k = wp.tid()
    if air_mask[i, j, k] == wp.uint8(0):
        out_enclosure[i, j, k] = 0.0
        return
    p = origin + pitch * wp.vec3(float(i) + 0.5, float(j) + 0.5, float(k) + 0.5)
    n_dirs = dirs.shape[0]
    hits = int(0)
    for d_idx in range(n_dirs):
        q = wp.mesh_query_ray(mesh_id, p, dirs[d_idx], max_dist)
        if q.result:
            hits += 1
    out_enclosure[i, j, k] = float(hits) / float(n_dirs)


@wp.kernel
def eval_unsigned_points_kernel(
    mesh_id: wp.uint64,
    pts: wp.array(dtype=wp.vec3),
    max_dist: float,
    out_dist: wp.array(dtype=float),
):
    tid = wp.tid()
    p = pts[tid]
    q = wp.mesh_query_point_no_sign(mesh_id, p, max_dist)
    if q.result:
        pt = wp.mesh_eval_position(mesh_id, q.face, q.u, q.v)
        out_dist[tid] = wp.length(p - pt)
    else:
        out_dist[tid] = max_dist


def _fibonacci_sphere(n: int) -> np.ndarray:
    i = np.arange(n, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * i / float(n)
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = math.pi * (1.0 + math.sqrt(5.0)) * i
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1).astype(np.float32)


def resolve_warp_device(device: str | None) -> str:
    wp.init()
    if device is not None:
        return str(device)
    if wp.is_cuda_available():
        return "cuda:0"
    return "cpu"


def load_mesh(mesh_or_path):
    import trimesh

    if isinstance(mesh_or_path, (str, Path)):
        mesh = trimesh.load(str(mesh_or_path), force="mesh", process=False)
    else:
        mesh = mesh_or_path.copy()
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.to_geometry()
    return mesh


def prepare_mesh_arrays(mesh) -> tuple[np.ndarray, np.ndarray]:
    """Weld near-coincident vertices and drop degenerate faces while keeping all parts."""
    m = mesh.copy()
    m.merge_vertices(merge_tex=True, merge_norm=True)
    verts = np.asarray(m.vertices, dtype=np.float64)
    faces = np.asarray(m.faces, dtype=np.int64).reshape(-1, 3)
    if len(faces):
        a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        faces = faces[area2 > 1e-16]
    if len(faces) == 0:
        raise ValueError("input mesh has no valid non-degenerate triangles")
    return verts, faces


def grid_spec(
    lo: np.ndarray,
    hi: np.ndarray,
    pitch: float,
    pad_m: float,
    max_voxels: int = 2_500_000,
) -> tuple[np.ndarray, tuple[int, int, int], float]:
    ext = np.maximum(hi - lo, 1e-4)
    h = float(pitch)
    dims = np.ceil((ext + 2.0 * pad_m) / h).astype(int) + 2
    n_vox = int(dims[0]) * int(dims[1]) * int(dims[2])
    if n_vox > max_voxels:
        scale = (float(n_vox) / float(max_voxels)) ** (1.0 / 3.0)
        h *= scale
        dims = np.ceil((ext + 2.0 * pad_m) / h).astype(int) + 2
    center = 0.5 * (lo + hi)
    origin = center - 0.5 * dims.astype(np.float64) * h
    return origin, (int(dims[0]), int(dims[1]), int(dims[2])), h


def eval_mesh_sdf_and_enclosure(
    verts: np.ndarray,
    faces: np.ndarray,
    origin: np.ndarray,
    dims: tuple[int, int, int],
    pitch: float,
    *,
    ray_directions: int = 64,
    enclosure_stride: int = 2,
    device: str | None = None,
    thin_sheet: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact Warp winding-number SDF, unsigned distance, and 3D ambient occlusion."""
    dev = resolve_warp_device(device)
    diag = float(np.linalg.norm(np.asarray(dims, dtype=np.float64) * pitch))
    max_dist = max(diag * 1.5, 0.5)

    with wp.ScopedDevice(dev):
        wp_mesh = wp.Mesh(
            points=wp.array(verts.astype(np.float32), dtype=wp.vec3),
            indices=wp.array(faces.astype(np.int32).reshape(-1), dtype=wp.int32),
            support_winding_number=True,
        )
        s_arr = wp.empty(dims, dtype=float)
        u_arr = wp.empty(dims, dtype=float)
        wp.launch(
            _eval_sdf_kernel,
            dim=dims,
            inputs=[wp_mesh.id, wp.vec3(*origin.tolist()), float(pitch), float(max_dist), s_arr, u_arr],
        )
        signed = s_arr.numpy()
        unsigned = u_arr.numpy()

        stride = max(1, int(enclosure_stride))
        # Subsample at exact fine-grid voxel centers (i*stride, j*stride, k*stride)
        # so every coarse sample is strictly in air (never inside solid material).
        air_fine = (unsigned > 0.55 * pitch) if thin_sheet else ((signed > 0.0) & (unsigned > 0.55 * pitch))
        c_air = air_fine[::stride, ::stride, ::stride].astype(np.uint8)
        c_dims = c_air.shape
        c_pitch = float(pitch) * float(stride)
        # Fine center of index (i*stride) is origin + (i*stride + 0.5)*pitch = (origin + 0.5*(1-stride)*pitch) + (i + 0.5)*c_pitch.
        c_origin = origin + 0.5 * (1.0 - float(stride)) * float(pitch)

        dirs_np = _fibonacci_sphere(ray_directions)
        enc_coarse = wp.zeros(c_dims, dtype=float)
        wp.launch(
            _eval_enclosure_kernel,
            dim=c_dims,
            inputs=[
                wp_mesh.id,
                wp.vec3(*c_origin.tolist()),
                c_pitch,
                wp.array(c_air, dtype=wp.uint8),
                wp.array(dirs_np, dtype=wp.vec3),
                float(max_dist),
                enc_coarse,
            ],
        )
        enc_c = enc_coarse.numpy()

    if stride == 1:
        # Smooth 1/K Fibonacci-ray quantization jitter over air voxels without bleeding solid values.
        valid_f = air_fine.astype(np.float32)
        num = gaussian_filter(enc_c.astype(np.float32) * valid_f, sigma=0.85)
        den = gaussian_filter(valid_f, sigma=0.85)
        enclosure = np.divide(num, np.maximum(den, 1e-6), where=den > 1e-4, out=np.zeros_like(num))
    else:
        # Normalized trilinear upsampling over valid air samples so solid voxels never bleed into exterior air.
        valid_c = c_air.astype(np.float32)
        num = zoom(enc_c * valid_c, tuple(float(d) / float(cd) for d, cd in zip(dims, c_dims)), order=1)
        den = zoom(valid_c, tuple(float(d) / float(cd) for d, cd in zip(dims, c_dims)), order=1)
        num = num[: dims[0], : dims[1], : dims[2]]
        den = den[: dims[0], : dims[1], : dims[2]]
        enclosure = np.divide(num, np.maximum(den, 1e-6), where=den > 1e-4, out=np.zeros_like(num))
    return signed, unsigned, enclosure.astype(np.float32, copy=False)


def segment_cavity_and_openings(
    solid: np.ndarray,
    enclosure: np.ndarray,
    origin: np.ndarray,
    pitch: float,
    *,
    core_enclosure: float = 0.72,
    opening_enclosure: float = 0.53,
    min_cavity_ml: float = 0.5,
    min_opening_area_mm2: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list["OpeningInfo"]]:
    """Segment 3D cavity vs exterior air via hysteresis on ambient occlusion and label all openings."""
    air = ~solid
    struct6 = generate_binary_structure(3, 1)
    struct26 = generate_binary_structure(3, 3)

    vox_ml = (float(pitch) ** 3) * 1.0e6
    min_vox = max(8, int(round(float(min_cavity_ml) / max(vox_ml, 1e-12))))
    # Require cavity core to be deeply enclosed (rejects exterior handle loops and fillets);
    # fall back to 0.60 only if nothing reaches core_enclosure (e.g. a very shallow tray).
    core_keep = np.zeros_like(solid, dtype=bool)
    for thr in (float(core_enclosure), min(float(core_enclosure), 0.60)):
        # Erode away 1-voxel skin touching solid so narrow exterior crevices cannot seed a cavity.
        deep_air = air & (~binary_dilation(solid, structure=struct6))
        core_raw = deep_air & (enclosure >= thr)
        core_lbl, n_core = label(core_raw, structure=struct6)
        if n_core > 0:
            counts = np.bincount(core_lbl.ravel())
            counts[0] = 0
            valid_ids = np.flatnonzero(counts >= min_vox)
            if len(valid_ids):
                core_keep = np.isin(core_lbl, valid_ids)
                break
    if not core_keep.any():
        core_raw = air & (enclosure >= 0.60)
        core_lbl, n_core = label(core_raw, structure=struct6)
        if n_core > 0:
            counts = np.bincount(core_lbl.ravel())
            counts[0] = 0
            if counts.max() >= 8:
                core_keep = core_lbl == int(np.argmax(counts))

    cand = air & (enclosure >= float(opening_enclosure))
    cand_lbl, n_cand = label(cand, structure=struct6)
    cavity = np.zeros_like(solid, dtype=bool)
    if n_cand > 0 and core_keep.any():
        keep_ids = np.unique(cand_lbl[core_keep])
        keep_ids = keep_ids[keep_ids > 0]
        if len(keep_ids):
            cavity = np.isin(cand_lbl, keep_ids)

    exterior_raw = air & ~cavity
    ext_lbl, n_ext = label(exterior_raw, structure=struct6)
    if n_ext > 0:
        b_lbls = set()
        for sl in (
            ext_lbl[0, :, :], ext_lbl[-1, :, :],
            ext_lbl[:, 0, :], ext_lbl[:, -1, :],
            ext_lbl[:, :, 0], ext_lbl[:, :, -1],
        ):
            b_lbls.update(int(x) for x in np.unique(sl) if x > 0)
        if b_lbls:
            is_ext = np.isin(ext_lbl, list(b_lbls))
            trapped = exterior_raw & ~is_ext
            if trapped.any():
                cavity |= trapped
            exterior = is_ext
        else:
            exterior = exterior_raw
    else:
        exterior = exterior_raw

    opening_voxels = cavity & binary_dilation(exterior, structure=struct6)
    # Bridge 1-voxel enclosure oscillations along the same opening cap (e.g. annular lid gaps)
    # strictly inside the cavity (never stepping out into exterior air over a solid divider).
    op_air_bridge = binary_dilation(opening_voxels, structure=struct26) & cavity
    bridge_lbl, _ = label(op_air_bridge, structure=struct26)
    op_lbl = np.where(opening_voxels, bridge_lbl, 0)
    n_op = int(op_lbl.max())
    openings_raw: list[tuple[float, np.ndarray, OpeningInfo]] = []
    face_area_mm2 = (float(pitch) * 1000.0) ** 2

    ext_f = exterior.astype(np.float32)
    nx_pos = np.zeros_like(ext_f); nx_pos[:-1, :, :] = ext_f[1:, :, :]
    nx_neg = np.zeros_like(ext_f); nx_neg[1:, :, :] = ext_f[:-1, :, :]
    ny_pos = np.zeros_like(ext_f); ny_pos[:, :-1, :] = ext_f[:, 1:, :]
    ny_neg = np.zeros_like(ext_f); ny_neg[:, 1:, :] = ext_f[:, :-1, :]
    nz_pos = np.zeros_like(ext_f); nz_pos[:, :, :-1] = ext_f[:, :, 1:]
    nz_neg = np.zeros_like(ext_f); nz_neg[:, :, 1:] = ext_f[:, :, :-1]
    ext_faces = nx_pos + nx_neg + ny_pos + ny_neg + nz_pos + nz_neg

    for oid in range(1, n_op + 1):
        mask = op_lbl == oid
        idx = np.argwhere(mask)
        if len(idx) == 0:
            continue
        gx = float((nx_pos[mask] - nx_neg[mask]).sum())
        gy = float((ny_pos[mask] - ny_neg[mask]).sum())
        gz = float((nz_pos[mask] - nz_neg[mask]).sum())
        gnorm = math.sqrt(gx * gx + gy * gy + gz * gz)
        if gnorm > 1e-6:
            normal = (gx / gnorm, gy / gnorm, gz / gnorm)
            proj_area_mm2 = gnorm * face_area_mm2
        else:
            normal = (0.0, 0.0, 1.0)
            proj_area_mm2 = float(ext_faces[mask].sum()) * face_area_mm2 / 1.5
        if proj_area_mm2 < float(min_opening_area_mm2) and n_op > 1:
            continue
        pts = origin[None, :] + (idx.astype(np.float64) + 0.5) * float(pitch)
        centroid = pts.mean(axis=0)
        bmin = pts.min(axis=0)
        bmax = pts.max(axis=0)
        info = OpeningInfo(
            id="",
            centroid_m=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
            normal=(float(normal[0]), float(normal[1]), float(normal[2])),
            area_mm2=round(float(proj_area_mm2), 2),
            bbox_min_m=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
            bbox_max_m=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
            voxel_count=int(len(idx)),
        )
        openings_raw.append((proj_area_mm2, mask, info))

    openings_raw.sort(key=lambda item: (-item[0], item[2].centroid_m[0], item[2].centroid_m[1], item[2].centroid_m[2]))
    opening_id_grid = np.zeros(solid.shape, dtype=np.int16)
    openings: list[OpeningInfo] = []
    for k, (_, mask, info) in enumerate(openings_raw):
        openings.append(
            OpeningInfo(
                id=f"opening_{k}",
                centroid_m=info.centroid_m,
                normal=info.normal,
                area_mm2=info.area_mm2,
                bbox_min_m=info.bbox_min_m,
                bbox_max_m=info.bbox_max_m,
                voxel_count=info.voxel_count,
            )
        )
        opening_id_grid[mask] = np.int16(k + 1)

    return cavity, exterior, opening_id_grid, openings


# ---------------------------------------------------------------------------
# Public dataclasses & general cavity opening discovery
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OpeningInfo:
    """One connected opening surface where a container cavity meets exterior air."""
    id: str
    centroid_m: tuple[float, float, float]
    normal: tuple[float, float, float]
    area_mm2: float
    bbox_min_m: tuple[float, float, float]
    bbox_max_m: tuple[float, float, float]
    voxel_count: int


@dataclass(frozen=True)
class CavityOpenings:
    """Orientation-free 3D cavity, exterior wall distance, and opening surfaces of a container."""
    origin: np.ndarray
    pitch: float
    dims: tuple[int, int, int]
    solid_mask: np.ndarray
    cavity_mask: np.ndarray
    exterior_mask: np.ndarray
    opening_id_grid: np.ndarray
    opening_surface_mask: np.ndarray
    ext_wall_dist: np.ndarray
    opening_dist: np.ndarray
    openings: tuple[OpeningInfo, ...]
    cavity_volume_ml: float
    mesh_bounds: tuple[tuple[float, float, float], tuple[float, float, float]]


def detect_cavity_openings(
    mesh_or_path,
    *,
    voxel_size_m: float | None = None,
    min_opening_area_mm2: float = 12.0,
    min_cavity_ml: float = 0.5,
    core_enclosure: float = 0.72,
    opening_enclosure: float = 0.53,
    ray_directions: int = 64,
    is_solid_collider: bool = False,
    opening_names: dict[str, tuple[float, float, float]] | None = None,
    device: str | None = None,
) -> CavityOpenings:
    """Discover all cavity interior regions and opening surfaces of ANY 3D mesh without up-axis or symmetry.

    If ``opening_names`` is provided as ``{label: (x, y, z)}`` (reference points in mesh-local metres),
    each discovered opening is named after its closest unmatched reference point.
    """
    mesh = load_mesh(mesh_or_path)
    verts, faces = prepare_mesh_arrays(mesh)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    ext = np.maximum(hi - lo, 1e-4)
    if voxel_size_m is None:
        bbox_vol = float(ext[0] * ext[1] * ext[2])
        pitch = float(np.clip((bbox_vol / 650_000.0) ** (1.0 / 3.0), 0.0012, 0.0022))
    else:
        pitch = float(voxel_size_m)
    origin, dims, pitch = grid_spec(lo, hi, pitch, pad_m=max(4.0 * pitch, 0.008), max_voxels=2_000_000)

    signed, unsigned, enclosure = eval_mesh_sdf_and_enclosure(
        verts, faces, origin, dims, pitch,
        ray_directions=ray_directions,
        enclosure_stride=1,
        device=device,
    )
    solid = (signed <= 0.0) if is_solid_collider else ((signed <= 0.0) | (unsigned <= 0.55 * pitch))
    cavity, exterior, op_surface_grid, openings = segment_cavity_and_openings(
        solid, enclosure, origin, pitch,
        core_enclosure=core_enclosure,
        opening_enclosure=opening_enclosure,
        min_cavity_ml=min_cavity_ml,
        min_opening_area_mm2=min_opening_area_mm2,
    )
    if (not is_solid_collider) and (not cavity.any()):
        # Open single-walled visual sheets have negative winding number throughout their interior;
        # fall back to thin-sheet shell voxels (unsigned <= 0.55*pitch) and re-evaluate enclosure.
        signed, unsigned, enclosure = eval_mesh_sdf_and_enclosure(
            verts, faces, origin, dims, pitch,
            ray_directions=ray_directions,
            enclosure_stride=1,
            device=device,
            thin_sheet=True,
        )
        solid = unsigned <= 0.55 * pitch
        cavity, exterior, op_surface_grid, openings = segment_cavity_and_openings(
            solid, enclosure, origin, pitch,
            core_enclosure=core_enclosure,
            opening_enclosure=opening_enclosure,
            min_cavity_ml=min_cavity_ml,
            min_opening_area_mm2=min_opening_area_mm2,
        )

    if opening_names and openings:
        used: set[str] = set()
        pairs = []
        for idx_o, op in enumerate(openings):
            c = np.asarray(op.centroid_m, dtype=np.float64)
            for label_name, ref_pt in opening_names.items():
                d = float(np.linalg.norm(c - np.asarray(ref_pt, dtype=np.float64)))
                pairs.append((d, idx_o, label_name))
        pairs.sort(key=lambda x: x[0])
        assigned: dict[int, str] = {}
        for _, idx_o, label_name in pairs:
            if idx_o not in assigned and label_name not in used:
                assigned[idx_o] = label_name
                used.add(label_name)
        openings = [
            OpeningInfo(
                id=assigned.get(idx_o, op.id),
                centroid_m=op.centroid_m,
                normal=op.normal,
                area_mm2=op.area_mm2,
                bbox_min_m=op.bbox_min_m,
                bbox_max_m=op.bbox_max_m,
                voxel_count=op.voxel_count,
            )
            for idx_o, op in enumerate(openings)
        ]

    op_surface_mask = op_surface_grid > 0
    if op_surface_mask.any():
        op_dist_f, nearest_idx = distance_transform_edt(~op_surface_mask, sampling=pitch, return_indices=True)
        band_m = max(2.5 * pitch, 0.005)
        nearest_id = op_surface_grid[nearest_idx[0], nearest_idx[1], nearest_idx[2]]
        opening_id_band = np.where(op_dist_f <= band_m, nearest_id, np.int16(0)).astype(np.int16)
        opening_dist = op_dist_f.astype(np.float32)
    else:
        opening_id_band = np.zeros(dims, dtype=np.int16)
        opening_dist = np.full(dims, 1.0e6, dtype=np.float32)

    struct6 = generate_binary_structure(3, 1)
    outer_wall = solid & binary_dilation(exterior, structure=struct6)
    if outer_wall.any():
        ext_wall_dist = distance_transform_edt(~outer_wall, sampling=pitch).astype(np.float32)
    else:
        ext_wall_dist = np.full(dims, 1.0e6, dtype=np.float32)

    cav_ml = float(cavity.sum()) * (pitch ** 3) * 1.0e6
    return CavityOpenings(
        origin=origin.astype(np.float64),
        pitch=float(pitch),
        dims=dims,
        solid_mask=solid,
        cavity_mask=cavity,
        exterior_mask=exterior,
        opening_id_grid=opening_id_band,
        opening_surface_mask=op_surface_mask,
        ext_wall_dist=ext_wall_dist,
        opening_dist=opening_dist,
        openings=tuple(openings),
        cavity_volume_ml=round(cav_ml, 2),
        mesh_bounds=(tuple(float(v) for v in lo), tuple(float(v) for v in hi)),
    )




def eval_unsigned_points(
    mesh_verts: np.ndarray,
    mesh_faces: np.ndarray,
    query_pts: np.ndarray,
    *,
    device: str | None = None,
) -> np.ndarray:
    """Exact unsigned point-to-mesh distance (metres) for a batch of 3D query points."""
    dev = resolve_warp_device(device)
    cv = np.asarray(mesh_verts, dtype=np.float32)
    cf = np.asarray(mesh_faces, dtype=np.int32)
    pts = np.asarray(query_pts, dtype=np.float32).reshape(-1, 3)
    diag = float(np.linalg.norm(cv.max(axis=0) - cv.min(axis=0)))
    max_d = max(diag, 0.5)
    with wp.ScopedDevice(dev):
        wp_col = wp.Mesh(
            points=wp.array(cv, dtype=wp.vec3),
            indices=wp.array(cf.reshape(-1), dtype=wp.int32),
        )
        d_arr = wp.empty(len(pts), dtype=float)
        wp.launch(
            eval_unsigned_points_kernel,
            dim=len(pts),
            inputs=[wp_col.id, wp.array(pts, dtype=wp.vec3), float(max_d), d_arr],
        )
        return d_arr.numpy()
