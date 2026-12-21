"""Constraints, wrist pose seeding, and surface contact assignment for grasp synthesis."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any

import mujoco
import numpy as np

from ars.world.robots.grasp.geometry import ObjectGeometry
from ars.world.robots.grasp.hand import FingerSpec, HandSpec

def _unit(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n > 1e-9:
        return v / n
    return fallback.copy() if fallback is not None else np.array([0.0, 0.0, 1.0], dtype=float)


def _quat_from_mat_xyzw(R: np.ndarray) -> list[float]:
    q = np.empty(4, dtype=float)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).reshape(9))
    return [float(q[1]), float(q[2]), float(q[3]), float(q[0])]


def _pose_world_to_object_local(
    pose_world_xyzw: list[float],
    obj_pos: np.ndarray,
    obj_mat: np.ndarray,
) -> list[float]:
    p_w = np.asarray(pose_world_xyzw[:3], dtype=float)
    q_w = np.array([pose_world_xyzw[6], *pose_world_xyzw[3:6]], dtype=float)
    R_w = np.empty(9, dtype=float)
    mujoco.mju_quat2Mat(R_w, q_w)
    p_l = obj_mat.T @ (p_w - obj_pos)
    R_l = obj_mat.T @ R_w.reshape(3, 3)
    return [float(p_l[0]), float(p_l[1]), float(p_l[2]), *_quat_from_mat_xyzw(R_l)]


@dataclass(frozen=True)
class GraspConstraints:
    fingers: tuple[str, ...] | None = None
    approach_direction: tuple[float, float, float] | None = None  # world unit vector wrist -> object
    keep_out: tuple[dict[str, Any], ...] = ()
    max_force: float | None = None  # N per finger cap
    num_candidates: int = 5
    sim_verify: bool = True
    use_cache: bool = True

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> GraspConstraints:
        if not raw:
            return cls()
        fingers = raw.get("fingers")
        if fingers is not None:
            if not isinstance(fingers, (list, tuple)) or not all(isinstance(x, str) for x in fingers):
                raise ValueError("fingers must be a list of finger names")
            if len(fingers) < 2:
                raise ValueError("fingers must specify at least 2 fingers")
            fingers = tuple(fingers)
        approach = raw.get("approach_direction")
        if approach is not None:
            if not isinstance(approach, (list, tuple)) or len(approach) != 3:
                raise ValueError("approach_direction must be a 3D vector [x, y, z]")
            v = np.asarray(approach, dtype=float)
            n = float(np.linalg.norm(v))
            if n < 1e-6:
                raise ValueError("approach_direction must be non-zero")
            v /= n
            approach = (float(v[0]), float(v[1]), float(v[2]))
        keep_out_raw = raw.get("keep_out")
        keep_out: list[dict[str, Any]] = []
        if keep_out_raw is not None:
            items = keep_out_raw if isinstance(keep_out_raw, (list, tuple)) else [keep_out_raw]
            for it in items:
                if not isinstance(it, dict):
                    raise ValueError("keep_out entries must be objects")
                keep_out.append(it)
        max_force = raw.get("max_force")
        if max_force is not None:
            max_force = float(max_force)
            if not math.isfinite(max_force) or max_force <= 0.0:
                raise ValueError("max_force must be positive")
        num_cand = int(raw.get("num_candidates", 5))
        if num_cand < 1 or num_cand > 20:
            raise ValueError("num_candidates must be between 1 and 20")
        return cls(
            fingers=fingers,
            approach_direction=approach,
            keep_out=tuple(keep_out),
            max_force=max_force,
            num_candidates=num_cand,
            sim_verify=bool(raw.get("sim_verify", True)),
            use_cache=bool(raw.get("use_cache", True)),
        )

    def to_cache_dict(self, obj: ObjectGeometry) -> dict[str, Any]:
        """Express constraints in object-local coordinates so cache hits survive object moves."""
        app_local = None
        if self.approach_direction is not None:
            v = obj.world_mat.T @ np.asarray(self.approach_direction, dtype=float)
            app_local = [round(float(x), 4) for x in v]
        ko_local = []
        for r in self.keep_out:
            c, kind, param = _parse_keep_out_region(r)
            c_l = obj.world_mat.T @ (c - obj.world_pos)
            ko_local.append({"kind": kind, "center_local": [round(float(x), 4) for x in c_l], "param": param})
        # Include gravity direction in object-local frame since gravity margin & sim depend on orientation!
        g_local = obj.world_mat.T @ np.array([0.0, 0.0, -1.0], dtype=float)
        return {
            "fingers": list(self.fingers) if self.fingers else None,
            "approach_local": app_local,
            "keep_out_local": ko_local,
            "max_force": round(self.max_force, 3) if self.max_force is not None else None,
            "num_candidates": self.num_candidates,
            "sim_verify": self.sim_verify,
            "gravity_local": [round(float(x), 3) for x in g_local],
        }


def _parse_keep_out_region(region: dict[str, Any]) -> tuple[np.ndarray, str, Any]:
    if "sphere" in region and isinstance(region["sphere"], dict):
        sp = region["sphere"]
        return np.asarray(sp["center"], dtype=float), "sphere", float(sp["radius"])
    if "box" in region and isinstance(region["box"], dict):
        bx = region["box"]
        he = bx.get("half_extents") or bx.get("size")
        return np.asarray(bx["center"], dtype=float), "box", [float(x) for x in he]
    if "center" in region and "radius" in region:
        return np.asarray(region["center"], dtype=float), "sphere", float(region["radius"])
    if "center" in region and ("half_extents" in region or "size" in region):
        he = region.get("half_extents") or region.get("size")
        return np.asarray(region["center"], dtype=float), "box", [float(x) for x in he]
    raise ValueError(f"invalid keep_out region {region!r}; expected {{center, radius}} or {{center, half_extents}}")


def _points_in_keep_out(pts_world: np.ndarray, keep_out: tuple[dict[str, Any], ...]) -> np.ndarray:
    """Return boolean mask (N,) True for points inside any keep-out region."""
    pts = np.atleast_2d(np.asarray(pts_world, dtype=float))
    mask = np.zeros(len(pts), dtype=bool)
    for region in keep_out:
        center, kind, param = _parse_keep_out_region(region)
        if kind == "sphere":
            mask |= np.linalg.norm(pts - center, axis=1) <= float(param)
        elif kind == "box":
            he = np.asarray(param, dtype=float)
            mask |= np.all(np.abs(pts - center) <= he, axis=1)
    return mask


def _hand_fingerprint(hand: HandSpec, model: mujoco.MjModel) -> str:
    h = hashlib.sha256()
    for field in (model.geom_condim, model.geom_solref, model.geom_solimp, model.geom_friction,
                  model.geom_priority, model.geom_margin):
        h.update(field.tobytes())
    h.update(f"ch={hand.channel_name};palm={hand.palm_body_name};n={len(hand.fingers)};".encode())
    for f in hand.fingers:
        h.update(f"{f.name}:{f.joint_names}:{f.actuator_names}:".encode())
        h.update(np.round(f.open_tip_palm, 4).tobytes())
        h.update(np.round(f.closed_tip_palm, 4).tobytes())
    h.update(np.round(hand.grasp_center_palm, 4).tobytes())
    h.update(np.round(hand.palm_normal_palm, 4).tobytes())
    return h.hexdigest()[:24]


def _palm_rotation_from_approach(
    hand: HandSpec,
    approach_world: np.ndarray,
    roll_ref_world: np.ndarray,
) -> np.ndarray:
    """Build world rotation matrix R_palm such that:
      R_palm @ hand.palm_normal_palm == approach_world
      R_palm @ hand.palm_forward_palm aligns with roll_ref_world (orthogonalized).
    """
    n_w = _unit(approach_world)
    f_cand = roll_ref_world - float(np.dot(roll_ref_world, n_w)) * n_w
    if float(np.linalg.norm(f_cand)) < 1e-4:
        alt = np.array([1.0, 0.0, 0.0]) if abs(n_w[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        f_cand = alt - float(np.dot(alt, n_w)) * n_w
    f_w = _unit(f_cand)
    l_w = _unit(np.cross(f_w, n_w))
    f_w = _unit(np.cross(n_w, l_w))

    # World frame columns [f_w, l_w, n_w] = R_palm @ [f_p, l_p, n_p]
    B_world = np.column_stack([f_w, l_w, n_w])
    B_palm = np.column_stack([hand.palm_forward_palm, hand.palm_lateral_palm, hand.palm_normal_palm])
    return B_world @ B_palm.T


def _generate_wrist_seeds(
    hand: HandSpec,
    obj: ObjectGeometry,
    constraints: GraspConstraints,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, str]]:
    """Generate diverse candidate (palm_pos_w, palm_mat_w, target_center_w, strategy_tag) seeds."""
    obb_c = obj.obb_center_world
    obb_axes = obj.obb_axes_world  # columns e0, e1, e2 (L0 >= L1 >= L2)
    L0, L1, L2 = [float(x) for x in obj.obb_extents]
    sup_z = obj.support_z_world if obj.support_z_world is not None else float(np.min(obj.points_world[:, 2]))

    # Pair of (approach_vec_wrist_to_obj, roll_ref_vec, target_center_w, standoff_extra, tag)
    raw_specs: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, str]] = []

    if constraints.approach_direction is not None:
        app = _unit(np.asarray(constraints.approach_direction, dtype=float))
        # Generate multiple roll angles around the requested approach direction + slight tilts.
        arb = np.array([0.0, 0.0, 1.0]) if abs(app[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
        u0 = _unit(arb - float(np.dot(arb, app)) * app)
        v0 = _unit(np.cross(app, u0))
        for deg in (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0):
            rad = math.radians(deg)
            rref = math.cos(rad) * u0 + math.sin(rad) * v0
            raw_specs.append((app, rref, obb_c, 0.0, f"constrained_{int(deg)}"))
            # Also try slightly shifted toward COM
            if float(np.linalg.norm(obj.com_world - obb_c)) > 0.008:
                raw_specs.append((app, rref, obj.com_world, 0.0, f"constrained_com_{int(deg)}"))
    else:
        world_z = np.array([0.0, 0.0, 1.0], dtype=float)
        # 1. Side wraps around the object (horizontal + 20-deg downward angled) at 8 azimuths.
        # Compute vertical center of object for side grasp (slightly above bottom to stay clear of table).
        z_min = float(np.min(obj.points_world[:, 2]))
        z_max = float(np.max(obj.points_world[:, 2]))
        z_mid = max(z_min + 0.025, 0.5 * (z_min + z_max))
        side_center = np.array([obb_c[0], obb_c[1], min(z_max - 0.01, z_mid)], dtype=float)

        # Align azimuths with horizontal OBB axes first, then 45-deg diagonals.
        horiz_axes: list[np.ndarray] = []
        for col in range(3):
            a = obb_axes[:, col].copy()
            a[2] = 0.0
            if float(np.linalg.norm(a)) > 0.25:
                horiz_axes.append(_unit(a))
        if not horiz_axes:
            horiz_axes = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])]
        a0 = horiz_axes[0]
        a1 = _unit(np.cross(world_z, a0))
        for az_deg in (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0):
            rad = math.radians(az_deg)
            horiz = math.cos(rad) * a0 + math.sin(rad) * a1
            # Pure horizontal approach (palm vertical, fingers wrap horizontally).
            # Roll options: fingers wrap horizontally (roll_ref = perp) or curl from top (roll_ref = world_z).
            perp = _unit(np.cross(world_z, horiz))
            raw_specs.append((horiz, perp, side_center, 0.0, f"side_h_{int(az_deg)}"))
            raw_specs.append((horiz, -perp, side_center, 0.0, f"side_hn_{int(az_deg)}"))
            # Slightly downward-angled approach (keeps wrist well above table!).
            angled = _unit(horiz - 0.35 * world_z)
            raw_specs.append((angled, perp, side_center, 0.0, f"side_ang_{int(az_deg)}"))

        # 2. Top-down grasps (approach = -Z) with 6 roll orientations aligned to OBB.
        top_app = np.array([0.0, 0.0, -1.0], dtype=float)
        for roll_deg in (0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 270.0):
            rad = math.radians(roll_deg)
            rref = math.cos(rad) * a0 + math.sin(rad) * a1
            raw_specs.append((top_app, rref, obb_c, 0.0, f"top_{int(roll_deg)}"))

        # 3. Thin-object / flat-plate / lid rim-pinch seeds (purely geometric: flat object L2 < 0.038 m).
        if L2 < 0.038 and L0 > 0.060:
            # Top-down opposing-rim pinches centered over the plate at several heights so fingertips
            # spread wide over opposite outer rim edges and pinch horizontally inward!
            for roll_deg in (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0):
                rad = math.radians(roll_deg)
                rref = math.cos(rad) * a0 + math.sin(rad) * a1
                # Lower palm closer to plate rim so fingertips descend fully to rim Z height.
                raw_specs.append((top_app, rref, obb_c, -0.025, f"rim_low_{int(roll_deg)}"))
                raw_specs.append((top_app, rref, obb_c, -0.012, f"rim_center_{int(roll_deg)}"))
            # Also edge-straddle seeds near the outer rim for plates wider than a compact hand.
            for ax_idx in (0, 1):
                ax = obb_axes[:, ax_idx]
                half_l = 0.5 * float(obj.obb_extents[ax_idx])
                for sign in (-1.0, 1.0):
                    rim_pt = obb_c + sign * max(0.0, half_l - 0.020) * ax
                    inward = -sign * ax
                    rim_app = _unit(0.45 * inward - 0.89 * world_z)
                    raw_specs.append((rim_app, inward, rim_pt, -0.010, f"rim_pinch_{ax_idx}_{int(sign)}"))

        # 4. Multi-part / non-convex sub-part seeds (e.g., mug handle, bottle neck, protruding lobe).
        for cl in obj.part_clusters_local:
            c_ext = cl["extents"]
            # Graspable sub-part whose middle width fits comfortably inside hand span.
            if float(c_ext[1]) <= 0.9 * hand.hand_span_m and float(c_ext[0]) >= 0.035:
                cl_c_w = obj.local_to_world(cl["center_local"])
                cl_axes_w = obj.world_mat @ cl["axes_local"]
                # Approach along minor & middle axes of sub-part (not from straight underneath).
                for ax_i in (1, 2):
                    for sgn in (-1.0, 1.0):
                        app_sub = _unit(sgn * cl_axes_w[:, ax_i])
                        if app_sub[2] > 0.55:  # skip approaching straight up from inside table
                            continue
                        rref_sub = cl_axes_w[:, 0]
                        raw_specs.append((app_sub, rref_sub, cl_c_w, 0.0, f"subpart_{cl['part_index']}_{ax_i}"))

    # Convert each (approach, roll_ref, target_center) into a world palm pose (palm_pos_w, palm_mat_w)
    # by placing the hand's grasp_center_palm at target_center_w, then shifting back slightly along -approach
    # if the palm itself would penetrate the object or drop below the support plane!
    seeds: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]] = []
    pts_w = obj.points_world

    for app_w, roll_ref_w, tgt_c, extra_off, tag in raw_specs:
        R_palm = _palm_rotation_from_approach(hand, app_w, roll_ref_w)
        # Nominal palm body position puts hand.grasp_center_palm right on tgt_c.
        p_palm = tgt_c - R_palm @ hand.grasp_center_palm - extra_off * app_w

        # Compute object surface extent toward the palm (-app_w direction) near tgt_c to ensure palm clearance.
        rel_pts = pts_w - tgt_c
        proj_app = rel_pts @ app_w
        # Points roughly within hand lateral footprint around tgt_c
        perp_dist = np.linalg.norm(rel_pts - np.outer(proj_app, app_w), axis=1)
        near_mask = perp_dist <= max(0.06, 0.55 * hand.hand_span_m)
        if np.any(near_mask):
            # Most negative proj_app is the object surface closest to the incoming palm!
            front_surface_proj = float(np.min(proj_app[near_mask]))
            # Palm TCP site projection along app_w relative to tgt_c
            palm_site_w = p_palm + R_palm @ np.asarray(hand.palm_site_local_pos, dtype=float)
            palm_proj = float((palm_site_w - tgt_c) @ app_w)
            min_clearance = 0.018  # keep palm face at least 18 mm clear of object surface
            needed_shift = palm_proj - (front_surface_proj - min_clearance)
            if needed_shift > 0.0:
                p_palm = p_palm - needed_shift * app_w

        # Ensure palm site does not sit below support plane.
        palm_site_w = p_palm + R_palm @ np.asarray(hand.palm_site_local_pos, dtype=float)
        if palm_site_w[2] < sup_z + 0.015:
            p_palm = p_palm + np.array([0.0, 0.0, (sup_z + 0.015) - palm_site_w[2]], dtype=float)

        # Reject wrist poses inside keep-out regions.
        if constraints.keep_out:
            palm_site_w = p_palm + R_palm @ np.asarray(hand.palm_site_local_pos, dtype=float)
            if bool(_points_in_keep_out(palm_site_w[None, :], constraints.keep_out)[0]):
                continue

        seeds.append((p_palm, R_palm, tgt_c, tag))

    return seeds


def _pinch_seeds(
    hand: HandSpec,
    selected_fingers: tuple[FingerSpec, ...],
    obj: ObjectGeometry,
    constraints: GraspConstraints,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, str, dict[str, tuple[np.ndarray, np.ndarray]]]]:
    """Precision pinch of a small object: the opposable finger's pad on one face, the other fingers' pads on the
    opposite face, the pinch axis horizontal through the centre of mass at mid height, the hand above the object
    (palm turned down, tilted 0-60 deg about the pinch axis). Each seed carries its contacts (point, outward normal).

    Only for objects the selected fingers can span (pinch width <= the open thumb-finger distance) and that are low
    enough that a wrap would put the palm or the other fingers on the support surface."""
    thumb = next((f for f in selected_fingers if f.is_opposable), None)
    others = [f for f in selected_fingers if f is not thumb]
    if thumb is None or not others or constraints.approach_direction is not None:
        return []
    L0, L1, L2 = [float(x) for x in obj.obb_extents]
    if L2 > 0.04 or L1 > 0.08:
        return []
    T_c = np.asarray(thumb.cage_tip_palm, dtype=float)
    F_c = np.mean([np.asarray(f.cage_tip_palm, dtype=float) for f in others], axis=0)
    span_open = float(np.linalg.norm(np.asarray(thumb.open_tip_palm, dtype=float)
                                     - np.mean([np.asarray(f.open_tip_palm, dtype=float) for f in others], axis=0)))
    ax_p = _unit(T_c - F_c)
    v_p = _unit(hand.palm_normal_palm - float(np.dot(hand.palm_normal_palm, ax_p)) * ax_p)
    B_palm = np.column_stack([ax_p, v_p, np.cross(ax_p, v_p)])
    mid_p = 0.5 * (T_c + F_c)
    # Place of each finger along the pinch's side axis, as the hand has them: index to little on a right hand, the
    # reverse on its mirror image. Contacts spread in the other order would cross the fingers.
    place = {f.name: k for k, f in enumerate(sorted(others, key=lambda f: float(np.asarray(f.cage_tip_palm) @ B_palm[:, 2])))}

    pts, nrms = obj.points_world, obj.normals_world
    keep = np.ones(len(pts), dtype=bool)
    if constraints.keep_out:
        keep &= ~_points_in_keep_out(pts, constraints.keep_out)
    sup_z = obj.support_z_world
    if sup_z is not None:
        keep &= ~((pts[:, 2] < sup_z + 0.002) & (nrms[:, 2] < -0.75))
    com = obj.com_world
    world_z = np.array([0.0, 0.0, 1.0])
    axes = []
    for col in range(3):
        a = obj.obb_axes_world[:, col].copy(); a[2] = 0.0
        if float(np.linalg.norm(a)) > 0.25:
            axes.append(_unit(a))
    if len(axes) == 1:
        axes.append(_unit(np.cross(world_z, axes[0])))
    seeds = []
    for a0 in axes[:2]:
        for sign in (1.0, -1.0):
            a = sign * a0
            side = _unit(np.cross(world_z, a))
            # Pad contacts: faces whose normal points along +a (opposable finger) / -a (the others), nearest the
            # pinch line through the centre of mass.
            rel = pts - com
            perp = np.linalg.norm(rel - np.outer(rel @ a, a), axis=1)
            contacts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for fs, want in ((thumb, 1.0), *((f, -1.0) for f in others)):
                mask = keep & (want * (nrms @ a) > 0.6)
                if not np.any(mask):
                    break
                idx = np.flatnonzero(mask)
                spread = 0.0
                if want < 0 and len(others) > 1:  # several fingers side by side along `side`
                    spread = (place[fs.name] - 0.5 * (len(others) - 1)) * min(0.016, 0.45 * max(L0, 1e-3))
                score = np.linalg.norm(rel[idx] - np.outer(rel[idx] @ a, a) - spread * side, axis=1)
                i = int(idx[int(np.argmin(score))])
                contacts[fs.name] = (pts[i].copy(), nrms[i].copy())
            if len(contacts) != len(selected_fingers):
                continue
            width = float((contacts[thumb.name][0] - np.mean([contacts[f.name][0] for f in others], axis=0)) @ a)
            if width <= 0.0 or width > 0.85 * span_open:
                continue
            centre = np.mean([c[0] for c in contacts.values()], axis=0)
            for tilt_deg, hs in ((0.0, 1.0), (35.0, 1.0), (35.0, -1.0), (60.0, 1.0), (60.0, -1.0)):
                t = np.radians(tilt_deg)
                d = math.cos(t) * -world_z + math.sin(t) * hs * side
                R = np.column_stack([a, d, np.cross(a, d)]) @ B_palm.T
                seeds.append((centre - R @ mid_p, R, centre, f"pinch_{int(tilt_deg)}_{int(hs)}", contacts))
    return seeds


def _assign_finger_contacts(
    hand: HandSpec,
    selected_fingers: tuple[FingerSpec, ...],
    obj: ObjectGeometry,
    palm_pos_w: np.ndarray,
    palm_mat_w: np.ndarray,
    constraints: GraspConstraints,
) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    """Assign an outward-normal surface contact point (pt_w, nrm_w) to each selected finger.

    Purely geometric: matches each finger's workspace sphere and closing direction to
    object surface points outside keep-out regions, encouraging antipodal opposition and
    contact separation between fingers.
    """
    pts_w = obj.points_world
    nrms_w = obj.normals_world
    valid_mask = np.ones(len(pts_w), dtype=bool)
    if constraints.keep_out:
        valid_mask &= ~_points_in_keep_out(pts_w, constraints.keep_out)
    # Avoid picking points glued straight to the underside table contact (normal pointing straight -Z at min Z).
    if obj.support_z_world is not None:
        on_table = (pts_w[:, 2] < obj.support_z_world + 0.004) & (nrms_w[:, 2] < -0.75)
        if int(np.sum(valid_mask & ~on_table)) >= 20:
            valid_mask &= ~on_table

    valid_idx = np.flatnonzero(valid_mask)
    if len(valid_idx) < len(selected_fingers):
        return None
    v_pts = pts_w[valid_idx]
    v_nrms = nrms_w[valid_idx]

    # Order opposable finger FIRST so non-opposable fingers can be biased to oppose its contact normal!
    ordered = sorted(selected_fingers, key=lambda f: (0 if f.is_opposable else 1, f.name))
    assigned: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    chosen_pts: list[np.ndarray] = []
    opp_normal: np.ndarray | None = None

    for finger in ordered:
        ws_c_w = palm_pos_w + palm_mat_w @ np.asarray(finger.workspace_center_palm, dtype=float)
        cage_w = palm_pos_w + palm_mat_w @ np.asarray(finger.cage_tip_palm, dtype=float)
        close_w = _unit(palm_mat_w @ np.asarray(finger.close_dir_palm, dtype=float))

        dists_ws = np.linalg.norm(v_pts - ws_c_w, axis=1)
        dists_cage = np.linalg.norm(v_pts - cage_w, axis=1)
        # Finger can reach within workspace radius (with small margin for IK refinement).
        reach_r = finger.workspace_radius_m + 0.025
        in_reach = dists_ws <= reach_r
        if not np.any(in_reach):
            # Take 24 closest points to workspace center as fallback.
            cand_local = np.argsort(dists_ws)[:24]
        else:
            cand_local = np.flatnonzero(in_reach)

        c_pts = v_pts[cand_local]
        c_nrms = v_nrms[cand_local]
        c_dcage = dists_cage[cand_local]

        # Score surface points for this finger:
        # 1. Normal alignment: finger pushing along close_w should push INTO surface (-nrm_w).
        align_close = -(c_nrms @ close_w)  # +1 ideal (head-on compression), -1 pushing from inside out
        # 2. Proximity to natural cage tip position.
        prox_score = -c_dcage / max(reach_r, 0.03)
        # 3. Opposition to opposable finger's surface normal (for non-opposable fingers).
        opp_score = np.zeros(len(cand_local), dtype=float)
        if opp_normal is not None and not finger.is_opposable:
            # Ideal non-opposable normal opposes opp_normal (dot ~ -1 -> -dot ~ +1).
            opp_score = -(c_nrms @ opp_normal)
        # 4. Separation from already chosen contacts so fingers don't pile on one spot.
        sep_penalty = np.zeros(len(cand_local), dtype=float)
        for prev_p in chosen_pts:
            d_prev = np.linalg.norm(c_pts - prev_p, axis=1)
            sep_penalty += np.where(d_prev < 0.016, -1.5 * (1.0 - d_prev / 0.016), 0.0)

        # Avoid pressing straight down onto a flat top face when the object rests on a support plane
        # (especially thin plates/lids where only side/rim contacts provide horizontal pinch force!).
        top_face_pen = np.zeros(len(cand_local), dtype=float)
        if obj.support_z_world is not None:
            is_flat_obj = float(obj.obb_extents[2]) < 0.038
            w_top = 3.5 if is_flat_obj else 0.75
            top_face_pen = np.where(c_nrms[:, 2] > 0.65, -w_top * (c_nrms[:, 2] - 0.55), 0.0)

        # Penalize strongly misaligned (back-face) contacts.
        backface_pen = np.where(align_close < -0.15, -2.0, 0.0)
        total = 1.4 * align_close + 1.8 * prox_score + 1.0 * opp_score + sep_penalty + top_face_pen + backface_pen
        best_i = int(np.argmax(total))
        pt = c_pts[best_i].copy()
        nrm = c_nrms[best_i].copy()
        assigned[finger.name] = (pt, nrm)
        chosen_pts.append(pt)
        if finger.is_opposable:
            opp_normal = nrm

    return assigned

