"""Isolated parallel MuJoCo simulation verification for dexterous grasp candidates.

Builds a self-contained MuJoCo model combining the hand MJCF (welded to a 6-DoF
mocap wrist), the target object's exact collision geoms and inertial properties,
and a resting support plane. For each candidate, runs:
  1. Pregrasp settle
  2. Smooth ramped finger closing with actuator force caps
  3. Vertical lift and hold
  4. Small lateral + vertical sinusoidal disturbance (shake)
Never mutates the live scene or solver state.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from typing import Any

import mujoco
import numpy as np

from ars.world.robots.grasp.geometry import ObjectGeometry
from ars.world.robots.grasp.hand import HandSpec


@dataclass(frozen=True)
class SimCheckConfig:
    dt: float = 0.002
    settle_s: float = 0.04
    close_s: float = 0.35
    lift_s: float = 0.35
    hold_s: float = 0.25
    shake_s: float = 0.35
    lift_height_m: float = 0.10
    shake_amp_m: float = 0.015
    shake_hz: float = 2.5
    max_force_n: float | None = None
    min_lift_ratio: float = 0.55
    max_slip_m: float = 0.045
    max_tilt_deg: float = 40.0


def _quat_from_mat_wxyz(R: np.ndarray) -> np.ndarray:
    q = np.empty(4, dtype=float)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).reshape(9))
    return q


def _mat_from_quat_wxyz(q: np.ndarray) -> np.ndarray:
    m = np.empty(9, dtype=float)
    mujoco.mju_quat2Mat(m, np.asarray(q, dtype=float).reshape(4))
    return m.reshape(3, 3)


def _rot_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    dR = R1.T @ R2
    tr = float(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(tr))


def _set_free_root_for_palm(
    mjm: mujoco.MjModel,
    data: mujoco.MjData,
    free_qadr: int,
    palm_bid: int,
    target_palm_pos: np.ndarray,
    target_palm_mat: np.ndarray,
) -> None:
    """Position the hand's root free joint so palm_bid lands exactly at (target_palm_pos, target_palm_mat)."""
    # Place root at identity first to read palm pose relative to root.
    data.qpos[free_qadr : free_qadr + 3] = 0.0
    data.qpos[free_qadr + 3 : free_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_kinematics(mjm, data)
    p_rel = data.xpos[palm_bid].copy()
    R_rel = data.xmat[palm_bid].reshape(3, 3).copy()
    # We want R_root @ R_rel = target_palm_mat and p_root + R_root @ p_rel = target_palm_pos.
    R_root = target_palm_mat @ R_rel.T
    p_root = target_palm_pos - R_root @ p_rel
    q_root = _quat_from_mat_wxyz(R_root)
    data.qpos[free_qadr : free_qadr + 3] = p_root
    data.qpos[free_qadr + 3 : free_qadr + 7] = q_root
    mujoco.mj_kinematics(mjm, data)


class VerificationWorld:
    """Reusable compiled MuJoCo verification model for one (hand, object) pair."""

    def __init__(
        self,
        hand: HandSpec,
        obj: ObjectGeometry,
        *,
        config: SimCheckConfig | None = None,
    ) -> None:
        self.hand = hand
        self.obj = obj
        self.config = config or SimCheckConfig()
        self.mj_model = self._build_model()
        self.mocap_id = int(self.mj_model.body_mocapid[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "_grasp_mocap")])
        self.palm_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, hand.palm_body_name)
        self.obj_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "_grasp_obj")
        self.hand_free_qadr = int(
            self.mj_model.jnt_qposadr[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "_grasp_hand_free")]
        )
        self.obj_free_qadr = int(
            self.mj_model.jnt_qposadr[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "_grasp_obj_free")]
        )
        # Map hand actuator IDs (original model) -> verification model actuator IDs by name.
        self.act_id_map: dict[int, int] = {}
        for a in hand.actuators:
            vid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, a.name)
            if vid >= 0:
                self.act_id_map[a.id] = vid
        # Map verification model joint names -> qposadr.
        self.jnt_name_to_qadr: dict[str, int] = {}
        for j in range(self.mj_model.njnt):
            jname = mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, j)
            if jname:
                self.jnt_name_to_qadr[jname] = int(self.mj_model.jnt_qposadr[j])
        # Map verification body IDs -> finger names for contact attribution.
        self.body_to_finger: dict[int, str] = {}
        self.hand_body_ids: set[int] = set()
        if self.palm_bid >= 0:
            self.hand_body_ids.add(self.palm_bid)
        orig_model = mujoco.MjModel.from_xml_path(hand.model_xml)
        for f in hand.fingers:
            for orig_b in f.body_ids:
                bname = mujoco.mj_id2name(orig_model, mujoco.mjtObj.mjOBJ_BODY, orig_b)
                if bname:
                    vbid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, bname)
                    if vbid >= 0:
                        self.body_to_finger[vbid] = f.name
                        self.hand_body_ids.add(vbid)
        self.obj_geom_ids: set[int] = {
            g for g in range(self.mj_model.ngeom) if int(self.mj_model.geom_bodyid[g]) == self.obj_bid
        }
        self.support_gid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, "_grasp_support")

    def _build_model(self) -> mujoco.MjModel:
        spec = mujoco.MjSpec.from_file(self.hand.model_xml)
        spec.memory = max(int(getattr(spec, "memory", 0) or 0), 64 * 1024 * 1024)
        spec.option.timestep = float(self.config.dt)
        spec.option.impratio = max(float(spec.option.impratio), 5.0)
        spec.option.noslip_iterations = max(int(spec.option.noslip_iterations), 3)
        spec.option.gravity = [0.0, 0.0, -9.81]

        wb = spec.worldbody
        wb.add_body(name="_grasp_mocap", mocap=True, pos=[0.0, 0.0, 0.0])

        palm = spec.body(self.hand.palm_body_name)
        top = palm
        while top.parent is not None and top.parent.name != "world":
            top = top.parent
        # Reuse existing freejoint if present (rename to _grasp_hand_free) or add one.
        existing_free = next((j for j in top.joints if j.type == mujoco.mjtJoint.mjJNT_FREE), None)
        if existing_free is not None:
            existing_free.name = "_grasp_hand_free"
        else:
            top.add_freejoint(name="_grasp_hand_free")

        eq = spec.add_equality(
            name="_grasp_wrist_weld",
            type=mujoco.mjtEq.mjEQ_WELD,
            objtype=mujoco.mjtObj.mjOBJ_BODY,
            name1="_grasp_mocap",
            name2=self.hand.palm_body_name,
        )
        eq.solref = [0.004, 1.0]
        eq.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

        # Add target object body with exact mass, COM, inertia, and collision geoms.
        ob = wb.add_body(
            name="_grasp_obj",
            pos=self.obj.world_pos.tolist(),
            quat=_quat_from_mat_wxyz(self.obj.world_mat).tolist(),
        )
        ob.mass = max(float(self.obj.mass_kg), 0.01)
        ob.ipos = self.obj.com_local.tolist()
        ob.iquat = self.obj.inertia_quat_wxyz.tolist()
        ob.inertia = np.maximum(self.obj.inertia_local, 1e-6).tolist()
        ob.add_freejoint(name="_grasp_obj_free")

        self.obj.add_geoms_to_spec(spec, ob, "_grasp_obj")

        # Add resting support plane right beneath the object's lowest point.
        sup_z = float(self.obj.support_z_world) if self.obj.support_z_world is not None else 0.0
        self._add_support(spec, sup_z)

        m = spec.compile()

        # Force exact identity relpose on the mocap-to-palm weld so mocap_pos/quat == palm world pose
        # regardless of where palm sat in the robot's XML rest pose (standalone, forearm, or humanoid).
        weld_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "_grasp_wrist_weld")
        if weld_id >= 0:
            m.eq_data[weld_id, 0:3] = 0.0
            m.eq_data[weld_id, 3:6] = 0.0
            m.eq_data[weld_id, 6:10] = [1.0, 0.0, 0.0, 0.0]
            m.eq_data[weld_id, 10] = 1.0

        # Isolate hand physics: make non-hand robot bodies massless/collision-free so the mocap weld
        # positions the palm cleanly even for full humanoids or composed arm+hand packs.
        orig_m = mujoco.MjModel.from_xml_path(self.hand.model_xml)
        hand_bnames = {
            mujoco.mj_id2name(orig_m, mujoco.mjtObj.mjOBJ_BODY, b) for b in self.hand.all_body_ids
        }
        keep_bnames = hand_bnames | {"world", "_grasp_mocap", "_grasp_obj"}
        for b in range(1, m.nbody):
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
            if bname not in keep_bnames:
                m.body_gravcomp[b] = 1.0
                m.body_mass[b] = min(float(m.body_mass[b]), 1e-3)
                m.body_inertia[b] = np.minimum(m.body_inertia[b], 1e-5)
                for g in range(m.ngeom):
                    if int(m.geom_bodyid[g]) == b:
                        m.geom_contype[g] = 0
                        m.geom_conaffinity[g] = 0
            elif bname in hand_bnames:
                # Compensate gravity on the floating hand links (the mocap wrist holds the palm).
                m.body_gravcomp[b] = 1.0

        # Apply actuator effort caps for force-limited closing ("close with force caps").
        # Convert max_force (N at fingertip, ~0.06 m typical lever arm) into joint torque cap (N*m);
        # when max_force is not provided, enforce a safe default cap (20 N / 1.2 N*m) so uncapped
        # or high-gain stock servos do not eject objects during verification.
        eff_max_force_n = float(self.config.max_force_n) if (self.config.max_force_n is not None and self.config.max_force_n > 0) else 20.0
        torque_cap = float(np.clip(eff_max_force_n * 0.06, 0.20, 6.0))

        hand_act_names = {a.name for a in self.hand.actuators}
        for aid in range(m.nu):
            aname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
            if aname not in hand_act_names:
                continue
            is_tendon = int(m.actuator_trntype[aid]) == int(mujoco.mjtTrn.mjTRN_TENDON)
            cap = eff_max_force_n if is_tendon else torque_cap
            if m.actuator_forcelimited[aid]:
                lo = max(float(m.actuator_forcerange[aid, 0]), -cap)
                hi = min(float(m.actuator_forcerange[aid, 1]), cap)
                if lo < hi:
                    m.actuator_forcerange[aid] = [lo, hi]
            else:
                m.actuator_forcelimited[aid] = 1
                m.actuator_forcerange[aid] = [-cap, cap]

        # Guard against numerically unstable solref << dt (e.g., solref=0.0001 with dt=0.002)
        # only when solref[0] < 2 * dt (MuJoCo's documented stability floor is >= 2 * timestep).
        min_solref = 2.5 * float(self.config.dt)
        for g in range(m.ngeom):
            gb = int(m.geom_bodyid[g])
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, gb)
            if bname in hand_bnames:
                if m.geom_solref[g, 0] > 0 and m.geom_solref[g, 0] < min_solref:
                    m.geom_solref[g, 0] = min_solref
                if int(m.geom_condim[g]) < 4 and (int(m.geom_contype[g]) | int(m.geom_conaffinity[g])):
                    m.geom_condim[g] = 4
        return m

    def _add_support(self, spec, sup_z):
        spec.worldbody.add_geom(
            name="_grasp_support",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[2.0, 2.0, 0.01],
            pos=[0.0, 0.0, sup_z],
            friction=[0.6, 0.005, 0.001],
            rgba=[0.8, 0.8, 0.8, 1.0],
        )

    def evaluate_candidate(
        self,
        palm_pos_world: np.ndarray,
        palm_mat_world: np.ndarray,
        pregrasp_ctrl: dict[int, float],
        grasp_ctrl: dict[int, float],
        pregrasp_joints: dict[str, float],
        *,
        record_frames: list[np.ndarray] | None = None,
        renderer: mujoco.Renderer | None = None,
        camera: mujoco.MjvCamera | None = None,
        frame_stride: int = 10,
    ) -> dict[str, Any]:
        """Run isolated sim verification (settle -> close -> lift -> hold -> shake) for one candidate."""
        m = self.mj_model
        d = mujoco.MjData(m)
        cfg = self.config
        dt = float(m.opt.timestep)

        # Initialize hand joints at pregrasp pose.
        for jname, qval in pregrasp_joints.items():
            if jname in self.jnt_name_to_qadr:
                d.qpos[self.jnt_name_to_qadr[jname]] = float(qval)

        # Position hand root & mocap wrist so palm starts at (palm_pos_world, palm_mat_world).
        palm_quat_wxyz = _quat_from_mat_wxyz(palm_mat_world)
        _set_free_root_for_palm(m, d, self.hand_free_qadr, self.palm_bid, palm_pos_world, palm_mat_world)
        d.mocap_pos[self.mocap_id] = palm_pos_world
        d.mocap_quat[self.mocap_id] = palm_quat_wxyz

        # Position object at its exact live world pose.
        d.qpos[self.obj_free_qadr : self.obj_free_qadr + 3] = self.obj.world_pos
        d.qpos[self.obj_free_qadr + 3 : self.obj_free_qadr + 7] = _quat_from_mat_wxyz(self.obj.world_mat)
        d.qvel[:] = 0.0

        # Set initial actuator controls to pregrasp (and non-hand actuators to qpos0).
        d.ctrl[:] = 0.0
        for orig_aid, v_aid in self.act_id_map.items():
            if orig_aid in pregrasp_ctrl:
                d.ctrl[v_aid] = float(pregrasp_ctrl[orig_aid])
        mujoco.mj_forward(m, d)

        obj_z0 = float(d.xpos[self.obj_bid, 2])
        peak_force_n = 0.0
        hold_force_samples: list[float] = []
        hold_contact_fingers: set[str] = set()
        step_counter = 0

        def _read_hand_obj_contacts() -> tuple[float, set[str]]:
            total_fn = 0.0
            fingers_touching: set[str] = set()
            wrench = np.zeros(6, dtype=float)
            for ci in range(d.ncon):
                c = d.contact[ci]
                g1, g2 = int(c.geom1), int(c.geom2)
                b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
                is_1_obj = g1 in self.obj_geom_ids
                is_2_obj = g2 in self.obj_geom_ids
                if is_1_obj == is_2_obj:
                    continue
                other_b = b2 if is_1_obj else b1
                if other_b not in self.hand_body_ids:
                    continue
                mujoco.mj_contactForce(m, d, ci, wrench)
                fn = abs(float(wrench[0]))
                total_fn += fn
                fname = self.body_to_finger.get(other_b)
                if fname is not None and fn > 0.05:
                    fingers_touching.add(fname)
            return total_fn, fingers_touching

        def _maybe_render() -> None:
            nonlocal step_counter
            if record_frames is not None and renderer is not None and (step_counter % frame_stride == 0):
                renderer.update_scene(d, camera=camera)
                record_frames.append(renderer.render().copy())
            step_counter += 1

        def _step_and_check(collect_hold: bool = False) -> bool:
            nonlocal peak_force_n
            mujoco.mj_step(m, d)
            if not np.all(np.isfinite(d.qpos)) or not np.all(np.isfinite(d.qvel)):
                return False
            fn, ftouch = _read_hand_obj_contacts()
            if fn > peak_force_n:
                peak_force_n = fn
            if collect_hold:
                hold_force_samples.append(fn)
                hold_contact_fingers.update(ftouch)
            _maybe_render()
            return True

        # Phase 1: Short settle at pregrasp.
        n_settle = max(1, int(round(cfg.settle_s / dt)))
        for _ in range(n_settle):
            if not _step_and_check():
                return self._fail_result("numerical_instability", peak_force_n)

        # Phase 2: Smooth ramped closing (pregrasp_ctrl -> grasp_ctrl).
        n_close = max(1, int(round(cfg.close_s / dt)))
        for s in range(n_close):
            alpha = float(s + 1) / float(n_close)
            # Smoothstep for gentle contact onset.
            smooth = alpha * alpha * (3.0 - 2.0 * alpha)
            for orig_aid, v_aid in self.act_id_map.items():
                u0 = float(pregrasp_ctrl.get(orig_aid, d.ctrl[v_aid]))
                u1 = float(grasp_ctrl.get(orig_aid, u0))
                d.ctrl[v_aid] = u0 + smooth * (u1 - u0)
            if not _step_and_check():
                return self._fail_result("numerical_instability", peak_force_n)

        # Record object pose relative to palm at end of close (baseline for slip & tilt).
        p_palm_close = d.xpos[self.palm_bid].copy()
        R_palm_close = d.xmat[self.palm_bid].reshape(3, 3).copy()
        p_obj_close = d.xpos[self.obj_bid].copy()
        R_obj_close = d.xmat[self.obj_bid].reshape(3, 3).copy()
        rel_pos_close = R_palm_close.T @ (p_obj_close - p_palm_close)
        rel_rot_close = R_palm_close.T @ R_obj_close

        # Phase 3: Smooth vertical lift.
        n_lift = max(1, int(round(cfg.lift_s / dt)))
        lift_target = palm_pos_world + np.array([0.0, 0.0, cfg.lift_height_m], dtype=float)
        for s in range(n_lift):
            alpha = float(s + 1) / float(n_lift)
            smooth = alpha * alpha * (3.0 - 2.0 * alpha)
            d.mocap_pos[self.mocap_id] = palm_pos_world + smooth * (lift_target - palm_pos_world)
            if not _step_and_check():
                return self._fail_result("numerical_instability", peak_force_n)

        # Phase 4: Hold at lifted pose. Record settled lifted pose midway through hold
        # so initial liftoff settling does not confound post-lift hold/shake slip & tilt.
        n_hold = max(1, int(round(cfg.hold_s / dt)))
        d.mocap_pos[self.mocap_id] = lift_target
        rel_pos_hold = None
        rel_rot_hold = None
        for s in range(n_hold):
            if not _step_and_check(collect_hold=True):
                return self._fail_result("numerical_instability", peak_force_n)
            if s == n_hold // 2:
                p_p = d.xpos[self.palm_bid].copy()
                R_p = d.xmat[self.palm_bid].reshape(3, 3).copy()
                p_o = d.xpos[self.obj_bid].copy()
                R_o = d.xmat[self.obj_bid].reshape(3, 3).copy()
                rel_pos_hold = R_p.T @ (p_o - p_p)
                rel_rot_hold = R_p.T @ R_o

        lift_after_hold = float(d.xpos[self.obj_bid, 2]) - obj_z0

        # Phase 5: Small sinusoidal shake disturbance (lateral + vertical).
        n_shake = max(1, int(round(cfg.shake_s / dt)))
        for s in range(n_shake):
            t = float(s + 1) * dt
            env = math.sin(math.pi * float(s + 1) / float(n_shake))  # smooth window 0 -> 1 -> 0
            dx = env * cfg.shake_amp_m * math.sin(2.0 * math.pi * cfg.shake_hz * t)
            dy = env * 0.7 * cfg.shake_amp_m * math.cos(2.0 * math.pi * cfg.shake_hz * t)
            dz = env * 0.5 * cfg.shake_amp_m * math.sin(4.0 * math.pi * cfg.shake_hz * t)
            d.mocap_pos[self.mocap_id] = lift_target + np.array([dx, dy, dz], dtype=float)
            if not _step_and_check(collect_hold=True):
                return self._fail_result("numerical_instability", peak_force_n)

        # Final measurements after shake.
        d.mocap_pos[self.mocap_id] = lift_target
        final_lift_m = float(d.xpos[self.obj_bid, 2]) - obj_z0
        p_palm_end = d.xpos[self.palm_bid].copy()
        R_palm_end = d.xmat[self.palm_bid].reshape(3, 3).copy()
        p_obj_end = d.xpos[self.obj_bid].copy()
        R_obj_end = d.xmat[self.obj_bid].reshape(3, 3).copy()
        rel_pos_end = R_palm_end.T @ (p_obj_end - p_palm_end)
        rel_rot_end = R_palm_end.T @ R_obj_end

        ref_pos = rel_pos_hold if rel_pos_hold is not None else rel_pos_close
        ref_rot = rel_rot_hold if rel_rot_hold is not None else rel_rot_close
        slip_m = float(np.linalg.norm(rel_pos_end - ref_pos))
        tilt_deg = float(_rot_angle_deg(ref_rot, rel_rot_end))
        end_fn, end_fingers = _read_hand_obj_contacts()
        mean_hold_fn = float(np.mean(hold_force_samples)) if hold_force_samples else 0.0
        contact_fingers = sorted(end_fingers if end_fingers else hold_contact_fingers)

        # Determine pass/fail cleanly.
        min_lift_req = cfg.min_lift_ratio * cfg.lift_height_m
        reason: str | None = None
        if final_lift_m < min_lift_req:
            reason = "dropped_on_lift" if lift_after_hold < min_lift_req else "dropped_on_shake"
        elif len(end_fingers) < 2 and end_fn < 0.2:
            reason = "lost_contact"
        elif slip_m > cfg.max_slip_m:
            reason = "excessive_slip"
        elif tilt_deg > cfg.max_tilt_deg:
            reason = "excessive_tilt"
        elif mean_hold_fn > 180.0 or final_lift_m > 2.5 * cfg.lift_height_m:
            reason = "ejection_force_spike"

        return {
            "checked": True,
            "passed": reason is None,
            "lift_m": round(final_lift_m, 4),
            "slip_m": round(slip_m, 4),
            "tilt_deg": round(tilt_deg, 2),
            "contact_fingers": contact_fingers,
            "contacts_count": len(contact_fingers),
            "peak_contact_force_n": round(float(peak_force_n), 3),
            "mean_hold_force_n": round(float(mean_hold_fn), 3),
            "failure_reason": reason,
        }

    @staticmethod
    def _fail_result(reason: str, peak_force_n: float) -> dict[str, Any]:
        return {
            "checked": True,
            "passed": False,
            "lift_m": 0.0,
            "slip_m": 1.0,
            "tilt_deg": 180.0,
            "contact_fingers": [],
            "contacts_count": 0,
            "peak_contact_force_n": round(float(peak_force_n), 3),
            "mean_hold_force_n": 0.0,
            "failure_reason": reason,
        }


def verify_candidates_parallel(
    world: VerificationWorld,
    tasks: list[tuple[np.ndarray, np.ndarray, dict[int, float], dict[int, float], dict[str, float]]],
    *,
    max_workers: int = 4,
) -> list[dict[str, Any]]:
    """Run MuJoCo verification across candidates in parallel threads (MuJoCo releases the GIL)."""
    if not tasks:
        return []
    n_workers = max(1, min(int(max_workers), len(tasks)))
    if n_workers == 1:
        return [world.evaluate_candidate(*t) for t in tasks]
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = [ex.submit(world.evaluate_candidate, *t) for t in tasks]
        return [f.result() for f in futures]
