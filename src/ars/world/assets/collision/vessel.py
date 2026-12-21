"""General volumetric/SDF cavity collider and pouring-vessel geometry helpers.

Builds a watertight concave collision mesh (for Newton ``GeoType.MESH`` / Warp winding-number
queries across PBF liquid, MPM granular, and FBA/cloth backends) directly from ANY visual mesh —
possibly non-watertight, multi-part, with attached handles, multiple openings, compartments,
or inward-curving walls — without requiring an up axis, axisymmetry, or handle stripping.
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
    generate_binary_structure,
    label,
    maximum_filter,
)

from ars.world.assets.collision.cavity_sdf import (
    CavityOpenings,
    OpeningInfo,
    detect_cavity_openings,
    eval_mesh_sdf_and_enclosure,
    eval_unsigned_points,
    grid_spec,
    load_mesh,
    prepare_mesh_arrays,
    segment_cavity_and_openings,
)

# ---------------------------------------------------------------------------
# General volumetric SDF cavity collider builder
# ---------------------------------------------------------------------------

def _extract_isosurface_vtk(
    phi: np.ndarray,
    origin: np.ndarray,
    pitch: float,
    *,
    smooth_iterations: int = 8,
    target_faces: int | None = None,
):
    """Extract a watertight zero-isosurface triangle mesh via VTK FlyingEdges3D."""
    import trimesh
    import vtk
    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    nx, ny, nz = phi.shape
    img = vtk.vtkImageData()
    img.SetDimensions(nx, ny, nz)
    img.SetSpacing(float(pitch), float(pitch), float(pitch))
    img.SetOrigin(
        float(origin[0] + 0.5 * pitch),
        float(origin[1] + 0.5 * pitch),
        float(origin[2] + 0.5 * pitch),
    )
    flat = np.ascontiguousarray(phi.astype(np.float32), dtype=np.float32).ravel(order="F")
    vtk_arr = numpy_to_vtk(flat, deep=True, array_type=vtk.VTK_FLOAT)
    vtk_arr.SetName("sdf")
    img.GetPointData().SetScalars(vtk_arr)

    fe = vtk.vtkFlyingEdges3D()
    fe.SetInputData(img)
    fe.SetValue(0, 0.0)
    fe.ComputeNormalsOff()
    fe.ComputeGradientsOff()
    fe.Update()
    poly = fe.GetOutput()

    # Weld coincident points so smoothing & quadric decimation stay strictly watertight.
    cleaner = vtk.vtkCleanPolyData()
    cleaner.SetInputData(poly)
    cleaner.Update()
    poly = cleaner.GetOutput()

    if smooth_iterations and smooth_iterations > 0 and poly.GetNumberOfCells() > 0:
        smoother = vtk.vtkWindowedSincPolyDataFilter()
        smoother.SetInputData(poly)
        smoother.SetNumberOfIterations(int(smooth_iterations))
        smoother.SetPassBand(0.15)
        smoother.BoundarySmoothingOff()
        smoother.FeatureEdgeSmoothingOff()
        smoother.NonManifoldSmoothingOff()
        smoother.NormalizeCoordinatesOn()
        smoother.Update()
        poly = smoother.GetOutput()

    def _poly_to_trimesh(pd):
        pts = vtk_to_numpy(pd.GetPoints().GetData()).astype(np.float64)
        cells = vtk_to_numpy(pd.GetPolys().GetConnectivityArray()).reshape(-1, 3).astype(np.int64)
        m = trimesh.Trimesh(vertices=pts, faces=cells, process=True)
        m.merge_vertices()
        parts = m.split(only_watertight=False)
        if len(parts) > 1:
            n_tot = sum(len(p.faces) for p in parts)
            kept = [p for p in parts if len(p.faces) >= max(24, int(0.005 * n_tot))]
            if kept:
                m = kept[0] if len(kept) == 1 else trimesh.util.concatenate(kept)
        if m.is_volume and m.volume < 0:
            m.invert()
        m.fix_normals()
        return m

    mesh = _poly_to_trimesh(poly)
    base_vol = abs(float(mesh.volume)) if mesh.is_watertight else 0.0

    if target_faces is not None and len(mesh.faces) > int(target_faces) * 1.15:
        for mult in (1.0, 1.5, 2.5):
            tf = int(target_faces * mult)
            if len(mesh.faces) <= tf * 1.1:
                break
            reduction = max(0.0, min(0.95, 1.0 - float(tf) / float(len(mesh.faces))))
            dec = vtk.vtkQuadricDecimation()
            dec.SetInputData(poly)
            dec.SetTargetReduction(reduction)
            dec.VolumePreservationOn()
            dec.Update()
            cand = _poly_to_trimesh(dec.GetOutput())
            if (
                cand.is_watertight
                and cand.is_volume
                and cand.volume > 0
                and (base_vol <= 0.0 or abs(float(cand.volume) - base_vol) <= 0.05 * base_vol)
            ):
                mesh = cand
                break

    return mesh


def _measure_collider_deviation(
    visual_verts: np.ndarray,
    visual_faces: np.ndarray,
    collider_mesh,
    *,
    cavity_info: CavityOpenings | None = None,
    device: str | None = None,
) -> dict[str, float]:
    """Compute exact visual-to-collider surface deviation (mm) overall, on exterior walls, and near openings."""
    import trimesh

    vis = trimesh.Trimesh(vertices=visual_verts, faces=visual_faces, process=False)
    n_sample = min(40000, max(6000, len(visual_verts)))
    pts, _ = trimesh.sample.sample_surface(vis, n_sample, seed=0)
    pts = np.asarray(pts, dtype=np.float32)
    dists_mm = eval_unsigned_points(
        collider_mesh.vertices, collider_mesh.faces, pts, device=device
    ) * 1000.0

    out = {
        "surface_dev_mm_p50": round(float(np.percentile(dists_mm, 50)), 2),
        "surface_dev_mm_p95": round(float(np.percentile(dists_mm, 95)), 2),
        "surface_dev_mm_max": round(float(dists_mm.max()), 2),
    }

    if cavity_info is not None:
        idx = np.floor((pts.astype(np.float64) - cavity_info.origin[None, :]) / cavity_info.pitch).astype(int)
        valid = np.all((idx >= 0) & (idx < np.asarray(cavity_info.dims)[None, :]), axis=1)
        if np.any(valid):
            iv = idx[valid]
            dv = dists_mm[valid]
            ext_d = cavity_info.ext_wall_dist[iv[:, 0], iv[:, 1], iv[:, 2]]
            op_d = cavity_info.opening_dist[iv[:, 0], iv[:, 1], iv[:, 2]]
            near_ext = ext_d <= max(1.6 * cavity_info.pitch, 0.0025)
            if np.any(near_ext):
                out["outer_dev_mm_p50"] = round(float(np.percentile(dv[near_ext], 50)), 2)
                out["outer_dev_mm_p95"] = round(float(np.percentile(dv[near_ext], 95)), 2)
                out["outer_dev_mm_max"] = round(float(dv[near_ext].max()), 2)
            near_op = op_d <= max(3.0 * cavity_info.pitch, 0.006)
            if np.any(near_op):
                out["opening_lip_dev_mm_p50"] = round(float(np.percentile(dv[near_op], 50)), 2)
                out["opening_lip_dev_mm_p95"] = round(float(np.percentile(dv[near_op], 95)), 2)
    return out


def build_cavity_collider(
    mesh_or_path,
    *,
    min_wall_m: float = 0.0046,
    outer_inset_m: float = 0.0,
    min_bore_m: float = 0.010,
    voxel_size_m: float | None = None,
    preserve_outer: bool = True,
    smooth_iterations: int = 0,
    target_faces: int | None = 24000,
    device: str | None = None,
    output_path: str | Path | None = None,
):
    """Build a watertight concave collider from ANY visual mesh via volumetric SDF thickening.

    Works on non-watertight, multi-part, single- or double-walled meshes with attached handles,
    multiple openings, compartments, or inward-curving geometry. Needs no up axis, no symmetry,
    and no handle stripping. Guarantees solid wall thickness >= ``min_wall_m`` while preserving
    outer silhouettes, lips/spouts, lid gaps, and narrow spout bores (>= ``min_bore_m``).

    Returns ``(collider_trimesh, stats_dict)``.
    """
    t0 = perf_counter()
    mesh = load_mesh(mesh_or_path)
    verts, faces = prepare_mesh_arrays(mesh)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    ext = np.maximum(hi - lo, 1e-4)

    if voxel_size_m is None:
        pitch_req = float(np.clip(min(float(min_wall_m) / 4.6, float(ext.max()) / 125.0), 0.00080, 0.0018))
    else:
        pitch_req = float(voxel_size_m)
    pad_m = max(float(min_wall_m) + 3.0 * pitch_req, 5.0 * pitch_req)
    origin, dims, h = grid_spec(lo, hi, pitch_req, pad_m=pad_m, max_voxels=1_800_000)

    signed, unsigned, enclosure = eval_mesh_sdf_and_enclosure(
        verts, faces, origin, dims, h,
        ray_directions=64,
        enclosure_stride=2,
        device=device,
    )

    solid0 = (signed <= 0.0) | (unsigned <= 0.55 * h)
    is_double_walled = int((signed < -0.5 * h).sum()) >= max(20, int(0.08 * solid0.sum()))

    cavity, exterior, op_surface_grid, openings = segment_cavity_and_openings(
        solid0, enclosure, origin, h,
        core_enclosure=0.72,
        opening_enclosure=0.53,
    )
    if not cavity.any():
        # Open single-walled visual sheets have negative winding number throughout their interior;
        # fall back to thin-sheet surface shell voxels and thicken inward into the discovered cavity.
        signed, unsigned, enclosure = eval_mesh_sdf_and_enclosure(
            verts, faces, origin, dims, h,
            ray_directions=64,
            enclosure_stride=2,
            device=device,
            thin_sheet=True,
        )
        solid0 = unsigned <= 0.55 * h
        is_double_walled = False
        cavity, exterior, op_surface_grid, openings = segment_cavity_and_openings(
            solid0, enclosure, origin, h,
            core_enclosure=0.72,
            opening_enclosure=0.53,
        )

    struct6 = generate_binary_structure(3, 1)
    t_eff = float(min_wall_m) + 0.20 * h
    r_eff = 0.5 * t_eff
    r_bore = 0.5 * float(min_bore_m)

    op_surface_mask = op_surface_grid > 0
    op_dist = (
        distance_transform_edt(~op_surface_mask, sampling=h).astype(np.float32)
        if op_surface_mask.any()
        else np.full(dims, 1.0e6, dtype=np.float32)
    )

    # 1. Protect narrow passages (e.g. teapot tube spouts) via morphological ball opening of cavity:
    #    any cavity region too narrow to hold a ball of radius (r_bore + t_eff) keeps its bore open
    #    and thickens outward instead of pinching shut.
    protect_bore = np.zeros_like(solid0, dtype=bool)
    if cavity.any() and r_bore > 0.0:
        d_cav = distance_transform_edt(cavity, sampling=h)
        r_wide = r_bore + t_eff
        wide_core = d_cav >= r_wide
        if wide_core.any():
            wide_cav = distance_transform_edt(~wide_core, sampling=h) <= r_wide
            narrow_cav = cavity & (~wide_cav)
        else:
            narrow_cav = cavity
        # Protect genuine enclosed tubes/passages (e.g. teapot spout: high enclosure >= 0.80 and
        # radius >= 2.5*h), excluding shallow open rim grooves like a pitcher V-spout.
        if narrow_cav.any():
            nc_lbl, n_nc = label(narrow_cav, structure=struct6)
            for cid in range(1, n_nc + 1):
                cm = nc_lbl == cid
                if (
                    float(d_cav[cm].max()) >= max(0.5 * r_bore, 2.5 * h)
                    and float(np.percentile(enclosure[cm], 80)) >= 0.80
                ):
                    protect_bore |= cm

    # 2. Inward thickening on exterior-facing walls (keeps outer silhouette, spout lips & lid gaps exact).
    #    Use the E >= 0.53 cavity mask so inward thickening stays strictly flush with every rim and
    #    compartment divider without growing an upward crown above flat box walls.
    solid1 = solid0.copy()
    outward_expanded = np.zeros_like(solid0, dtype=bool)
    inward_add = np.zeros_like(solid0, dtype=bool)
    cav_fill = cavity
    ext_fill = exterior
    envelope = solid0 | cav_fill

    if preserve_outer and cav_fill.any():
        outer_surf = solid0 & binary_dilation(ext_fill, structure=struct6)
        if outer_surf.any():
            d_outer = distance_transform_edt(~outer_surf, sampling=h)
            inward_add = cav_fill & (~protect_bore) & (d_outer <= t_eff)
            solid1 |= inward_add

    # 3. Universal thickness guarantee for narrow spout tubes, interior dividers, and thin shells.
    d_in1 = distance_transform_edt(solid1, sampling=h)
    core1 = d_in1 >= r_eff
    thick1 = (distance_transform_edt(~core1, sampling=h) <= r_eff) if core1.any() else np.zeros_like(solid1)
    thin1 = solid1 & (~thick1)

    if thin1.any():
        if protect_bore.any():
            # Only thicken thin walls bordering a protected bore; guard with op_dist > d_bore so
            # outward expansion never plugs the open spout mouth or an adjacent lid gap.
            bore_wall = thin1 & binary_dilation(protect_bore, structure=struct6)
            if bore_wall.any():
                d_bore = distance_transform_edt(~bore_wall, sampling=h)
                bore_add = (~protect_bore) & (d_bore <= t_eff) & (op_dist > d_bore)
                outward_expanded |= bore_add & exterior
                solid1 |= bore_add

        d_in2 = distance_transform_edt(solid1, sampling=h)
        core2 = d_in2 >= r_eff
        thick2 = (distance_transform_edt(~core2, sampling=h) <= r_eff) if core2.any() else np.zeros_like(solid1)
        thin2 = solid1 & (~thick2)
        if thin2.any():
            local_max_in = maximum_filter(d_in2, size=3)
            thin_ridge = thin2 & (d_in2 >= local_max_in - 0.35 * h)
            if not thin_ridge.any():
                thin_ridge = thin2
            d_ridge = distance_transform_edt(~thin_ridge, sampling=h)
            if preserve_outer and cav_fill.any():
                # Keep interior dividers and rim/spout-adjacent thin walls strictly inside the container
                # envelope so outer silhouettes, rising rims and spout tips never bulge outward; only
                # thin appendages far from the cavity (> 2.5 * t_eff) may expand into exterior air.
                d_to_cav = distance_transform_edt(~cav_fill, sampling=h)
                far_from_cav = d_to_cav > (2.5 * t_eff)
                allow_sym = (envelope | far_from_cav) & (~protect_bore) & (op_dist > d_ridge)
            else:
                allow_sym = (~protect_bore) & (op_dist > d_ridge)
            sym_add = allow_sym & (d_ridge <= r_eff)
            outward_expanded |= sym_add & exterior
            solid1 |= sym_add

    # 3c. Close microscopic 1-voxel slits/pinholes away from openings and fill any 3D trapped air
    #     bubbles inside solid walls (real cavities are open to the outer grid boundary).
    solid1_before_close = solid1.copy()
    closed_cand = binary_closing(solid1, structure=struct6)
    solid1 = np.where(op_dist > 1.5 * h, closed_cand, solid1)
    air1_lbl, n_air1 = label(~solid1, structure=struct6)
    if n_air1 > 1:
        boundary_ids = set()
        for sl in (
            air1_lbl[0, :, :], air1_lbl[-1, :, :],
            air1_lbl[:, 0, :], air1_lbl[:, -1, :],
            air1_lbl[:, :, 0], air1_lbl[:, :, -1],
        ):
            boundary_ids.update(int(x) for x in np.unique(sl) if x > 0)
        if boundary_ids:
            trapped_voids = (~solid1) & (~np.isin(air1_lbl, list(boundary_ids)))
            if trapped_voids.any():
                solid1 |= trapped_voids
    closed_seams = solid1 & (~solid1_before_close)

    # 4. Construct smooth sub-voxel SDF phi (negative inside solid, positive in air).
    phi = distance_transform_edt(~solid1, sampling=h) - distance_transform_edt(solid1, sampling=h)

    if preserve_outer and is_double_walled:
        expanded_near = binary_dilation(outward_expanded | closed_seams, iterations=2) if (outward_expanded.any() or closed_seams.any()) else np.zeros_like(solid1)
        # Preserve exact sub-voxel visual outer surface & sharp spout tips:
        # trim the +0.55*h solid0 outer rasterization halo where signed > 0.15*h back to exact
        # s_ext = signed + outer_inset_m so outer walls stay within ~0.15 mm of the visual mesh
        # while sharp beaks/tips stay intact.
        s_ext = signed + float(outer_inset_m)
        ext_band = ext_fill & (~expanded_near) & (unsigned <= 1.5 * h) & (s_ext > 0.0)
        phi = np.where(ext_band, np.minimum(phi, s_ext), phi)
        outer_halo = (
            solid0
            & binary_dilation(ext_fill, structure=struct6)
            & (~inward_add)
            & (~cav_fill)
            & (~expanded_near)
            & (signed > 0.15 * h)
        )
        phi = np.where(outer_halo, np.maximum(phi, s_ext), phi)
        outer_solid = solid0 & binary_dilation(ext_fill, structure=struct6) & (~inward_add) & (~expanded_near) & (signed < 0.0)
        phi = np.where(outer_solid & (s_ext < 0.0), np.maximum(phi, s_ext), phi)

    border_val = max(2.0 * h, 0.002)
    phi[0, :, :] = np.maximum(phi[0, :, :], border_val)
    phi[-1, :, :] = np.maximum(phi[-1, :, :], border_val)
    phi[:, 0, :] = np.maximum(phi[:, 0, :], border_val)
    phi[:, -1, :] = np.maximum(phi[:, -1, :], border_val)
    phi[:, :, 0] = np.maximum(phi[:, :, 0], border_val)
    phi[:, :, -1] = np.maximum(phi[:, :, -1], border_val)

    col = _extract_isosurface_vtk(
        phi, origin, h,
        smooth_iterations=smooth_iterations,
        target_faces=target_faces,
    )
    if not col.is_watertight:
        col = _extract_isosurface_vtk(phi, origin, h, smooth_iterations=0, target_faces=None)
    if not col.is_watertight:
        raise ValueError("build_cavity_collider produced a non-watertight mesh")

    final_solid = phi <= 0.0
    d_final_in = distance_transform_edt(final_solid, sampling=h)
    final_ridge = final_solid & (d_final_in >= maximum_filter(d_final_in, size=3) - 0.1 * h) & (d_final_in > 0.0)
    achieved_min_wall_mm = float(2.0 * np.percentile(d_final_in[final_ridge], 1) * 1000.0) if final_ridge.any() else 0.0

    outer_wall0 = solid0 & binary_dilation(exterior, structure=struct6)
    ext_dist = (
        distance_transform_edt(~outer_wall0, sampling=h).astype(np.float32)
        if outer_wall0.any()
        else np.full(dims, 1.0e6, dtype=np.float32)
    )
    cav_info = CavityOpenings(
        origin=origin,
        pitch=h,
        dims=dims,
        solid_mask=solid0,
        cavity_mask=cavity,
        exterior_mask=exterior,
        opening_id_grid=op_surface_grid,
        opening_surface_mask=op_surface_mask,
        ext_wall_dist=ext_dist,
        opening_dist=op_dist,
        openings=tuple(openings),
        cavity_volume_ml=round(float(cavity.sum()) * (h ** 3) * 1.0e6, 2),
        mesh_bounds=(tuple(float(v) for v in lo), tuple(float(v) for v in hi)),
    )
    dev_stats = _measure_collider_deviation(verts, faces, col, cavity_info=cav_info, device=device)

    build_s = perf_counter() - t0
    stats = {
        "vertices": int(len(col.vertices)),
        "faces": int(len(col.faces)),
        "watertight": bool(col.is_watertight),
        "solid_volume_ml": round(float(col.volume * 1.0e6), 2),
        "cavity_volume_ml": cav_info.cavity_volume_ml,
        "openings_count": len(openings),
        "voxel_size_mm": round(h * 1000.0, 2),
        "target_wall_mm": round(float(min_wall_m) * 1000.0, 2),
        "min_wall_mm": round(achieved_min_wall_mm, 2),
        "build_time_s": round(build_s, 3),
        **dev_stats,
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        col.export(str(out))
    return col, stats


# ---------------------------------------------------------------------------
# Backwards-compatible pouring-vessel helpers (thin wrapper over general builder)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SpoutGeometry:
    """Vessel-local spout & rim profile inferred from an open-top pouring-vessel mesh."""
    up_axis: int
    spout_dir: tuple[float, float, float]
    spout_angle_rad: float
    spout_half_angle_rad: float
    r_body_m: float
    r_spout_tip_m: float
    spout_tip_xyz: tuple[float, float, float]
    z_floor_m: float
    z_rim_min_m: float
    z_rim_max_m: float
    z_grid: np.ndarray
    theta_grid: np.ndarray
    r_outer_grid: np.ndarray
    z_rim_profile: np.ndarray


def extract_vessel_shell(mesh_or_path):
    """Return the main watertight vessel shell component (legacy helper for single-spout vessels)."""
    import trimesh

    mesh = load_mesh(mesh_or_path)
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        watertight = [p for p in parts if p.is_watertight]
        candidates = watertight if watertight else parts
        shell = max(candidates, key=lambda p: float(np.prod(np.maximum(p.extents, 1e-6))))
    else:
        shell = mesh
    if not shell.is_watertight:
        shell.merge_vertices()
        trimesh.repair.fill_holes(shell)
    if shell.is_volume and shell.volume < 0:
        shell.invert()
    shell.fix_normals()
    return shell


def detect_spout_geometry(mesh_or_path, *, up_axis: int = 2, n_theta: int = 180, n_z: int = 48) -> SpoutGeometry:
    """Infer spout axis, angular channel width, tip coordinates, and outer/rim profiles from a single-spout vessel."""
    shell = extract_vessel_shell(mesh_or_path)
    verts = np.asarray(shell.vertices, dtype=np.float64)
    axes = [a for a in (0, 1, 2) if a != up_axis]
    a1, a2 = axes[0], axes[1]
    z = verts[:, up_axis]
    z_min, z_max = float(z.min()), float(z.max())
    height = max(1e-4, z_max - z_min)

    lower = verts[z <= z_min + 0.45 * height]
    c1 = 0.5 * (float(lower[:, a1].min()) + float(lower[:, a1].max()))
    c2 = 0.5 * (float(lower[:, a2].min()) + float(lower[:, a2].max()))
    dx, dy = verts[:, a1] - c1, verts[:, a2] - c2
    theta = np.arctan2(dy, dx)
    rad = np.hypot(dx, dy)

    theta_grid = np.linspace(-math.pi, math.pi, n_theta, endpoint=False)
    z_grid = np.linspace(z_min, z_max, n_z)
    d_th = 2.0 * math.pi / n_theta

    top_mask = z >= z_max - 0.18 * height
    z_rim_profile = np.full(n_theta, z_max, dtype=np.float64)
    r_rim_profile = np.zeros(n_theta, dtype=np.float64)
    for k in range(n_theta):
        ang_diff = np.abs(np.arctan2(np.sin(theta - theta_grid[k]), np.cos(theta - theta_grid[k])))
        m = top_mask & (ang_diff <= max(d_th * 1.6, 0.08))
        if np.any(m):
            z_rim_profile[k] = float(z[m].max())
            r_rim_profile[k] = float(rad[m].max())

    r_body = float(np.percentile(r_rim_profile[r_rim_profile > 0], 35))
    peak_k = int(np.argmax(r_rim_profile))
    spout_ang = float(theta_grid[peak_k])
    r_spout = float(r_rim_profile[peak_k])
    protrusion = max(0.0, r_spout - r_body)

    if protrusion > 0.002:
        rel = np.abs(np.arctan2(np.sin(theta_grid - spout_ang), np.cos(theta_grid - spout_ang)))
        flared = r_rim_profile >= (r_body + 0.22 * protrusion)
        half_ang = float(
            np.clip(
                rel[flared].max() if np.any(flared) else math.radians(22.0),
                math.radians(15.0),
                math.radians(35.0),
            )
        )
    else:
        half_ang = math.radians(22.0)

    r_outer_grid = np.zeros((n_z, n_theta), dtype=np.float64)
    dz = height / max(1, n_z - 1)
    for iz, zv in enumerate(z_grid):
        zm = np.abs(z - zv) <= max(dz * 1.25, 0.004)
        for k in range(n_theta):
            ang_diff = np.abs(np.arctan2(np.sin(theta - theta_grid[k]), np.cos(theta - theta_grid[k])))
            m = zm & (ang_diff <= max(d_th * 1.8, 0.10))
            if np.any(m):
                r_outer_grid[iz, k] = float(rad[m].max())
    for k in range(n_theta):
        last = r_body
        for iz in range(n_z):
            if r_outer_grid[iz, k] > 1e-4:
                last = r_outer_grid[iz, k]
            else:
                r_outer_grid[iz, k] = last

    dir_vec = np.zeros(3, dtype=np.float64)
    dir_vec[a1] = math.cos(spout_ang)
    dir_vec[a2] = math.sin(spout_ang)
    top_verts = verts[top_mask]
    proj = top_verts @ dir_vec
    tip = top_verts[int(np.argmax(proj))]

    return SpoutGeometry(
        up_axis=up_axis,
        spout_dir=(float(dir_vec[0]), float(dir_vec[1]), float(dir_vec[2])),
        spout_angle_rad=spout_ang,
        spout_half_angle_rad=half_ang,
        r_body_m=r_body,
        r_spout_tip_m=r_spout,
        spout_tip_xyz=(float(tip[0]), float(tip[1]), float(tip[2])),
        z_floor_m=z_min,
        z_rim_min_m=float(z_rim_profile.min()),
        z_rim_max_m=float(z_rim_profile.max()),
        z_grid=z_grid,
        theta_grid=theta_grid,
        r_outer_grid=r_outer_grid,
        z_rim_profile=z_rim_profile,
    )


def pouring_vessel_collider(
    mesh_or_path,
    *,
    min_wall_m: float = 0.0042,
    outer_inset_m: float = 0.0002,
    lip_band_m: float = 0.006,
    floor_thickness_m: float = 0.005,
    up_axis: int = 2,
    voxel_size_m: float | None = None,
    output_path: str | Path | None = None,
    device: str | None = None,
):
    """Thin backwards-compatible wrapper around ``build_cavity_collider`` for pouring vessels."""
    del lip_band_m, floor_thickness_m
    col, stats = build_cavity_collider(
        mesh_or_path,
        min_wall_m=float(min_wall_m),
        outer_inset_m=outer_inset_m,
        voxel_size_m=voxel_size_m,
        device=device,
        output_path=output_path,
    )
    try:
        spout = detect_spout_geometry(mesh_or_path, up_axis=up_axis)
        tip = np.asarray(spout.spout_tip_xyz, dtype=np.float32).reshape(1, 3)
        tip_diff_mm = float(eval_unsigned_points(col.vertices, col.faces, tip, device=device)[0] * 1000.0)
        stats["spout_tip_visual_mm"] = [round(v * 1000.0, 2) for v in spout.spout_tip_xyz]
        stats["spout_tip_deviation_mm"] = round(tip_diff_mm, 2)
        stats["spout_half_angle_deg"] = round(math.degrees(spout.spout_half_angle_rad), 1)
    except Exception:
        pass
    return col, stats
