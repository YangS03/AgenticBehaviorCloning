"""Reusable 6-DOF free-blade peeling test harness, and sweep metrics."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.world_frame import rotation_matrix
from ars.world.assets.sources import digest
from ars.world.render.deformables.peeling import Peel


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def ellipsoid_point_and_normal(radii: np.ndarray, phi: float, lat: float) -> tuple[np.ndarray, np.ndarray]:
    """Point and outward unit normal on ellipsoid at azimuth phi, parametric latitude lat."""
    cb, sb = math.cos(lat), math.sin(lat)
    ca, sa = math.cos(phi), math.sin(phi)
    u = np.array([cb * ca, cb * sa, sb], dtype=float)
    p = u * radii
    n = unit(p / (radii * radii))
    return p, n


def ellipsoid_tangent(p_prev: np.ndarray, p_curr: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Unit surface tangent along motion from p_prev to p_curr."""
    d = p_curr - p_prev
    d = d - normal * float(np.dot(d, normal))
    if np.linalg.norm(d) < 1e-12:
        ref = np.array([0.0, 0.0, 1.0]) if abs(normal[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        d = np.cross(normal, ref)
    return unit(d)


def blade_pose_on_ellipsoid(
    centre: np.ndarray,
    radii: np.ndarray,
    p_local: np.ndarray,
    tangent: np.ndarray,
    intrusion: float,
    alpha_rad: float,
    skew_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (pos_world, euler_zyx, R_world_blade) for local edge=(0,0,+-hw), feed=(0,1,0).

    Local +Z is along (blade edge), local +Y is feed, local +X = feed x along.
    """
    n = unit(p_local / (radii * radii))
    t = unit(tangent - n * float(np.dot(tangent, n)))
    b = unit(np.cross(n, t))
    along = unit(math.cos(skew_rad) * b + math.sin(skew_rad) * t)
    perp = unit(np.cross(n, along))
    if np.dot(perp, t) < 0:
        perp = -perp
    feed = unit(math.cos(alpha_rad) * perp - math.sin(alpha_rad) * n)
    x_axis = unit(np.cross(feed, along))
    feed = unit(np.cross(along, x_axis))
    R = np.column_stack([x_axis, feed, along])
    pos = centre + p_local - intrusion * n
    euler_zyx = Rotation.from_matrix(R).as_euler("ZYX", degrees=False)
    return pos, euler_zyx, R


def make_stroke_waypoints(
    centre: np.ndarray,
    radii: np.ndarray,
    phi_lat_fn,
    n_steps: int,
    intrusion: float = 0.0012,
    alpha_deg: float = 20.0,
    skew_deg: float = 0.0,
    lead_in_steps: int = 12,
    lift_out_steps: int = 12,
    clearance: float = 0.014,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build smooth approach -> engage -> cut -> lift-off waypoints along parametric (phi(s), lat(s))."""
    s_vals = np.linspace(0.0, 1.0, n_steps)
    pts = []
    norms = []
    for s in s_vals:
        phi, lat = phi_lat_fn(float(s))
        p, n = ellipsoid_point_and_normal(radii, phi, lat)
        pts.append(p)
        norms.append(n)

    tangs = []
    for k in range(n_steps):
        if k == 0:
            tangs.append(ellipsoid_tangent(pts[0], pts[1], norms[0]))
        elif k == n_steps - 1:
            tangs.append(ellipsoid_tangent(pts[-2], pts[-1], norms[-1]))
        else:
            tangs.append(ellipsoid_tangent(pts[k - 1], pts[k + 1], norms[k]))

    alpha_rad = math.radians(alpha_deg)
    skew_rad = math.radians(skew_deg)
    wps = []

    if lead_in_steps > 0:
        for k in range(lead_in_steps):
            u = k / max(lead_in_steps - 1, 1)
            intr = -clearance * (1.0 - u) + intrusion * u
            pos, eul, _ = blade_pose_on_ellipsoid(centre, radii, pts[0], tangs[0], intr, alpha_rad, skew_rad)
            wps.append((pos, eul))

    for k in range(n_steps):
        pos, eul, _ = blade_pose_on_ellipsoid(centre, radii, pts[k], tangs[k], intrusion, alpha_rad, skew_rad)
        wps.append((pos, eul))

    if lift_out_steps > 0:
        for k in range(1, lift_out_steps + 1):
            u = k / lift_out_steps
            intr = intrusion * (1.0 - u) - clearance * u
            pos, eul, _ = blade_pose_on_ellipsoid(centre, radii, pts[-1], tangs[-1], intr, alpha_rad, skew_rad)
            wps.append((pos, eul))

    return wps


def make_air_transfer(
    wp_start: tuple[np.ndarray, np.ndarray],
    wp_end: tuple[np.ndarray, np.ndarray],
    centre: np.ndarray,
    radii: np.ndarray,
    steps: int = 25,
    clearance: float = 0.020,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Transfer blade safely in air outside the ellipsoid from wp_start to wp_end."""
    p0, e0 = wp_start
    p1, e1 = wp_end
    r0 = Rotation.from_euler("ZYX", e0)
    r1 = Rotation.from_euler("ZYX", e1)
    safe_r = radii + clearance
    wps = []
    for k in range(1, steps + 1):
        u = k / steps
        p = (1.0 - u) * p0 + u * p1
        rel = p - centre
        s = float(np.linalg.norm(rel / safe_r))
        if s < 1.0:
            rel = rel / max(s, 1e-9)
        p_safe = centre + rel
        # SLERP via Rotation
        r_rel = r0.inv() * r1
        rv = r_rel.as_rotvec() * u
        r_u = r0 * Rotation.from_rotvec(rv)
        wps.append((p_safe, r_u.as_euler("ZYX", degrees=False)))
    return wps


def make_free_blade_robot(root: Path, half_width: float = 0.010, fruit_centre=(0.0, 0.0, 0.16)) -> dict:
    """Create a 6-DOF Cartesian+ZYX blade rig and a stationary fruit pedestal."""
    folder = root / "machine"
    folder.mkdir(parents=True, exist_ok=True)
    fx, fy, fz = fruit_centre
    hw = float(half_width)
    xml = f"""<mujoco model="free_peeler">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base">
      <body name="fruit" pos="{fx:.6f} {fy:.6f} {fz:.6f}">
        <geom name="pedestal" type="cylinder" size="0.008 0.065" pos="0 0 -0.095" rgba="0.22 0.25 0.30 1" contype="0" conaffinity="0" mass="0.35"/>
      </body>
      <body name="bx" pos="{fx:.6f} {fy:.6f} {fz:.6f}">
        <joint name="x" type="slide" axis="1 0 0"/>
        <inertial pos="0 0 0" mass="0.02" diaginertia="1e-4 1e-4 1e-4"/>
        <body name="by">
          <joint name="y" type="slide" axis="0 1 0"/>
          <inertial pos="0 0 0" mass="0.02" diaginertia="1e-4 1e-4 1e-4"/>
          <body name="bz">
            <joint name="z" type="slide" axis="0 0 1"/>
            <inertial pos="0 0 0" mass="0.02" diaginertia="1e-4 1e-4 1e-4"/>
            <body name="brz">
              <joint name="rz" type="hinge" axis="0 0 1"/>
              <inertial pos="0 0 0" mass="0.02" diaginertia="1e-4 1e-4 1e-4"/>
              <body name="bry">
                <joint name="ry" type="hinge" axis="0 1 0"/>
                <inertial pos="0 0 0" mass="0.02" diaginertia="1e-4 1e-4 1e-4"/>
                <body name="blade">
                  <joint name="rx" type="hinge" axis="1 0 0"/>
                  <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
                  <geom name="cutting_edge" type="box" size="0.0008 0.0022 {hw:.6f}" pos="0.0008 -0.0012 0" rgba="0.78 0.82 0.88 1" contype="0" conaffinity="0"/>
                  <geom name="guard_back" type="box" size="0.0022 0.0036 {hw+0.0025:.6f}" pos="0.0055 -0.0055 0" rgba="0.22 0.45 0.62 1" contype="0" conaffinity="0"/>
                  <geom name="handle" type="box" size="0.016 0.0045 0.0045" pos="0.022 -0.0055 0" rgba="0.18 0.22 0.28 1" contype="0" conaffinity="0"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="x" joint="x" kp="80000" kv="300" ctrlrange="-1 1"/>
    <position name="y" joint="y" kp="80000" kv="300" ctrlrange="-1 1"/>
    <position name="z" joint="z" kp="80000" kv="300" ctrlrange="-1 1"/>
    <position name="rz" joint="rz" kp="600" kv="12" ctrlrange="-20 20"/>
    <position name="ry" joint="ry" kp="600" kv="12" ctrlrange="-20 20"/>
    <position name="rx" joint="rx" kp="600" kv="12" ctrlrange="-20 20"/>
  </actuator>
  <keyframe><key name="home"/></keyframe>
</mujoco>
"""
    (folder / "model.xml").write_text(xml)
    (root / "provenance.json").write_text(
        json.dumps(dict(schema="ars.robot-provenance.v1", files={"machine/model.xml": digest(folder / "model.xml")}))
    )
    semantics = root / "semantics.json"
    semantics.write_text(json.dumps(dict(home="home")))
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(
            dict(
                schema_version=2,
                id="free-peeler",
                source="local_robot",
                entry="machine/model.xml",
                semantics="semantics.json",
                semantics_sha256=digest(semantics),
            )
        )
    )
    return dict(name="rig", pack=str(manifest), pack_sha256=digest(manifest), source_root=str(root))


def make_peeling_scene(
    root: Path,
    radii=(0.042, 0.042, 0.040),
    half_width: float = 0.010,
    tool: str = "peeler",
    thickness: float = 0.001,
    max_depth: float = 0.002,
    tensile_strength: float = 65000.0,
    toughness_across: float = 130.0,
    seed: int = 14,
    color=(0.72, 0.045, 0.015),
    control_hz: int = 100,
    fruit_centre=(0.0, 0.0, 0.16),
) -> SceneConfig:
    rig = make_free_blade_robot(root, half_width=half_width, fruit_centre=fruit_centre)
    raw = dict(
        schema_version=1,
        solver="mujoco",
        bodies=[],
        model_robots=[rig],
        control_hz=control_hz,
        substeps=4,
        peeling=dict(
            name="fruit",
            body="rig/fruit",
            radii=[float(v) for v in radii],
            tool=tool,
            thickness=float(thickness),
            max_depth=float(max_depth),
            tensile_strength=float(tensile_strength),
            toughness_across=float(toughness_across),
            seed=int(seed),
            color=[float(v) for v in color],
            blade=dict(
                body="rig/blade",
                edge=[[0.0, 0.0, -float(half_width)], [0.0, 0.0, float(half_width)]],
                feed=[0.0, 1.0, 0.0],
                half_thickness=0.0003,
            ),
        ),
    )
    (root / "scene.json").write_text(json.dumps(raw, indent=2))
    return SceneConfig.from_dict(raw)


def unwrap_euler_sequence(eulers: np.ndarray) -> np.ndarray:
    out = eulers.copy()
    for col in range(3):
        out[:, col] = np.unwrap(out[:, col])
    return out


def strip_areas(ribbons) -> list[float]:
    areas = []
    for i, n in enumerate(ribbons.used):
        n = int(n)
        if n < 2:
            areas.append(0.0)
            continue
        ds = float(ribbons.length[i]) / (n - 1)
        w = 2.0 * np.linalg.norm(ribbons.half[i, :n], axis=1)
        areas.append(float(np.sum(0.5 * (w[:-1] + w[1:]) * ds)))
    return areas


def strip_mean_widths(ribbons) -> list[float]:
    widths = []
    for i, n in enumerate(ribbons.used):
        n = int(n)
        if n < 2:
            widths.append(0.0)
            continue
        w = 2.0 * np.linalg.norm(ribbons.half[i, :n], axis=1)
        widths.append(float(np.mean(w)))
    return widths


def strip_curl_radii(ribbons) -> list[float]:
    out = []
    for i, n in enumerate(ribbons.used):
        n = int(n)
        if n < 10:
            out.append(float("nan"))
            continue
        x = ribbons.x[i, :n]
        ds = np.linalg.norm(np.diff(x, axis=0), axis=1)
        tangents = np.diff(x[:-3], axis=0) / np.maximum(ds[:-3, None], 1e-12)
        turn = np.linalg.norm(np.diff(tangents, axis=0), axis=1)
        valid = turn > 1e-5
        if not valid.any():
            out.append(float("inf"))
        else:
            out.append(float(np.median(ds[:-4][valid] / turn[valid])))
    return out


def independent_sweep_mask(points: np.ndarray, radii: np.ndarray, contact_segments: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    mask = np.zeros(len(points), dtype=bool)
    if not contact_segments:
        return mask
    u = unit(points / radii)
    for e0, e1 in contact_segments:
        c = np.vstack([e0[0], e0[1], e1[1], e1[0]])
        cu = unit(c / radii)
        center = unit(cu.mean(0))
        planes = np.cross(cu, np.roll(cu, -1, axis=0))
        norms = np.linalg.norm(planes, axis=1, keepdims=True)
        if (norms < 1e-10).any():
            continue
        planes = planes / norms
        signs = np.sign(planes @ center)
        planes = planes * signs[:, None]
        cos_min = float((cu @ center).min()) - 0.02
        cand = np.flatnonzero((u @ center) >= cos_min)
        if len(cand) == 0:
            continue
        inside = (u[cand] @ planes.T >= -1e-9).all(axis=1)
        mask[cand[inside]] = True
    return mask


def compute_mask_iou(stage, contact_segments: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    a = stage.atlas
    r = stage.ribbons
    spec = stage.spec
    radii = a.radii

    gt_atlas = independent_sweep_mask(a.centres, radii, contact_segments)
    sim_atlas = a.depth > 0
    inter_a = float(a.area[gt_atlas & sim_atlas].sum())
    union_a = float(a.area[gt_atlas | sim_atlas].sum())
    atlas_iou = inter_a / union_a if union_a > 0 else (1.0 if inter_a == 0 else 0.0)

    peel = Peel(spec, r.x.shape[:2])
    peel.paint(a.sweeps[: a.count[0]])
    v, u = np.mgrid[0:1:193j, 0:1:385j]
    lat = np.pi * (v - 0.5)
    lon = 2.0 * np.pi * u
    d_lon = np.stack([-radii[0] * np.sin(lon) * np.cos(lat), radii[1] * np.cos(lon) * np.cos(lat), np.zeros_like(lon)], -1)
    d_lat = np.stack([-radii[0] * np.cos(lon) * np.sin(lat), -radii[1] * np.sin(lon) * np.sin(lat), radii[2] * np.cos(lat)], -1)
    w_render = np.linalg.norm(np.cross(d_lon, d_lat), axis=-1).ravel()
    gt_render = independent_sweep_mask(peel.xyz, radii, contact_segments)
    sim_render = peel.mask
    inter_r = float(w_render[gt_render & sim_render].sum())
    union_r = float(w_render[gt_render | sim_render].sum())
    render_iou = inter_r / union_r if union_r > 0 else (1.0 if inter_r == 0 else 0.0)

    gt_area_m2 = float(a.area[gt_atlas].sum())
    sim_area_m2 = float(a.area[sim_atlas].sum())
    return dict(
        atlas_iou=atlas_iou,
        render_iou=render_iou,
        gt_area_cm2=gt_area_m2 * 1e4,
        sim_area_cm2=sim_area_m2 * 1e4,
        render_masked_frac=float(w_render[sim_render].sum() / w_render.sum()),
    )


def record_contact_edge(stage, state) -> tuple[np.ndarray, float, float, bool]:
    q = state.body_q.numpy()
    blade = stage.spec.blade
    centre = q[stage.fruit, :3]
    fruit_R = np.asarray(rotation_matrix(q[stage.fruit, 3:]))
    tool_R = np.asarray(rotation_matrix(q[stage.tool, 3:]))
    edge_w = q[stage.tool, :3] + np.asarray(blade.edge) @ tool_R.T
    local = (edge_w - centre) @ fruit_R
    feed = fruit_R.T @ tool_R @ blade.feed
    mid = local.mean(0)
    radii = stage.atlas.radii
    normal = unit(mid / (radii * radii))
    along = unit(local[1] - local[0])
    advance = unit(np.cross(normal, along))
    if float(advance @ feed) < 0:
        advance = -advance
    intrusion = float((mid / max(float(np.linalg.norm(mid / radii)), 1e-9) - mid) @ normal)
    alpha = float(-normal @ feed)
    depth = intrusion * (0.6 + 2.5 * alpha)
    if stage.spec.tool == "peeler" and alpha < 0.67:
        depth = min(depth, 1.35 * stage.spec.thickness)
    gouge = (depth > stage.spec.max_depth) or (alpha >= 0.67) or (intrusion > stage.spec.max_depth)
    in_cut = (
        (intrusion > 0)
        and (alpha > 0.08)
        and (float(advance @ feed) > 0.4)
        and (abs(float(along @ normal)) < 0.3)
        and (not gouge)
        and (depth >= stage.spec.thickness)
    )
    clipped = stage.atlas.contact_edge(local)
    return clipped, intrusion, alpha, in_cut


def drive_waypoint_trajectory(
    sim,
    stage,
    waypoints: list[tuple[np.ndarray, np.ndarray]],
    fruit_centre: np.ndarray,
    settle_steps: int = 25,
    already_settled: bool = False,
) -> dict:
    eulers = unwrap_euler_sequence(np.array([w[1] for w in waypoints], dtype=float))
    positions = np.array([w[0] for w in waypoints], dtype=float)
    pos_rel = positions - fruit_centre[None, :]

    if not already_settled and settle_steps > 0:
        start_cmd = dict(
            x=float(pos_rel[0, 0]),
            y=float(pos_rel[0, 1]),
            z=float(pos_rel[0, 2]),
            rz=float(eulers[0, 0]),
            ry=float(eulers[0, 1]),
            rx=float(eulers[0, 2]),
        )
        for _ in range(settle_steps):
            sim.robots.set_actuator_controls("rig", start_cmd)
            sim.step()

    prev_clipped = None
    prev_in_cut = False
    contact_segments = []
    trace = []
    max_track_err = 0.0

    for k in range(len(waypoints)):
        cmd = dict(
            x=float(pos_rel[k, 0]),
            y=float(pos_rel[k, 1]),
            z=float(pos_rel[k, 2]),
            rz=float(eulers[k, 0]),
            ry=float(eulers[k, 1]),
            rx=float(eulers[k, 2]),
        )
        sim.robots.set_actuator_controls("rig", cmd)
        sim.step()
        with sim.read_state() as state:
            q = state.body_q.numpy()
            actual_pos = q[stage.tool, :3]
            err = float(np.linalg.norm(actual_pos - positions[k]))
            if err > max_track_err:
                max_track_err = err
            clipped, intrusion, alpha, in_cut = record_contact_edge(stage, state)
        if in_cut and prev_in_cut and prev_clipped is not None:
            if np.linalg.norm(clipped.mean(0) - prev_clipped.mean(0)) > 1e-4:
                contact_segments.append((prev_clipped.copy(), clipped.copy()))
        prev_clipped = clipped.copy() if in_cut else None
        prev_in_cut = in_cut

        st = stage.states()
        trace.append(
            dict(
                step=k,
                intrusion=intrusion,
                alpha=alpha,
                in_cut=in_cut,
                stroke_open=bool(stage.ribbons.stroke[0]),
                strips=int(st["fruit_strips"]),
                removed=float(st["fruit_removed"]),
                longest_m=float(st["fruit_longest_m"]),
                total_len_m=float(stage.ribbons.length.sum()),
                gouges=int(st["fruit_gouges"]),
                breaks=int(st["fruit_breaks"]),
                sweeps=int(stage.atlas.count[0]),
                used=[int(u) for u in stage.ribbons.used if u > 0],
            )
        )

    return dict(trace=trace, contact_segments=contact_segments, max_track_err_m=max_track_err)
