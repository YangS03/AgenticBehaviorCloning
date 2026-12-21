"""Grasp kinematics: multi-fingertip IK (ik.multi_tip on mink), exact hand-object penetration, and arm reachability.

Fingertip targets are solved in the hand's kinematic MjModel with the palm held at a world pose, through the hand's
CouplingMap, so direct-joint, fixed-tendon, spatial-tendon and equality-coupled hands share one path. Penetration is
MuJoCo's own signed geom distance (mj_geomDistance) between the hand's collision geoms and the object's.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import mujoco
import numpy as np

from ars.world.robots.grasp.geometry import ObjectGeometry
from ars.world.robots.grasp.hand import FingerSpec, HandSpec
from ars.world.robots.ik.multi_tip import MultiTipSolver

_TIP_SITE = "_grasp_tip_{}"
_SOLVERS: dict[int, tuple[Any, ...]] = {}


@dataclass(frozen=True)
class FingerIkResult:
    ctrl: dict[int, float]
    qpos: np.ndarray
    tip_positions_world: dict[str, np.ndarray]
    residuals_m: dict[str, float]
    mean_residual_m: float


def _base_qpos(model: mujoco.MjModel, semantics: dict[str, Any] | None = None) -> np.ndarray:
    q = model.qpos0.copy()
    if semantics and isinstance(semantics.get("home"), str):
        kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, semantics["home"])
        if kid >= 0:
            q = model.key_qpos[kid].copy()
    return q


def _tip_solver(model: mujoco.MjModel, hand: HandSpec) -> tuple[MultiTipSolver, dict[str, str]]:
    """MultiTipSolver for `hand` and each finger's tip site name. Fingers without a tip site get one at their tip
    point, on a copy of the hand model (sites only: joint, actuator and body ids stay those of `model`)."""
    hit = _SOLVERS.get(id(hand))
    if hit is not None and hit[0] is hand and hit[1] is model:
        return hit[2], hit[3]
    ik_model = model
    missing = [f for f in hand.fingers if f.tip_site_id < 0]
    if missing:
        spec = mujoco.MjSpec.from_file(hand.model_xml)
        for f in missing:
            spec.body(model.body(f.tip_body_id).name).add_site(name=_TIP_SITE.format(f.name), pos=list(f.tip_local_pos))
        ik_model = spec.compile()
        if (ik_model.nq, ik_model.nu, ik_model.nbody) != (model.nq, model.nu, model.nbody):
            raise ValueError("hand.model_xml does not match the model given to grasp IK")
    sites = {f.name: model.site(f.tip_site_id).name if f.tip_site_id >= 0 else _TIP_SITE.format(f.name)
             for f in hand.fingers}
    solver = MultiTipSolver(ik_model)
    if len(_SOLVERS) > 16:
        _SOLVERS.clear()
    _SOLVERS[id(hand)] = (hand, model, solver, sites)
    return solver, sites


def solve_multi_fingertip_ik(
    model: mujoco.MjModel,
    hand: HandSpec,
    palm_pos_world: np.ndarray,
    palm_mat_world: np.ndarray,
    tip_targets_world: dict[str, np.ndarray],
    *,
    seed_ctrl: dict[int, float] | None = None,
    semantics: dict[str, Any] | None = None,
    max_iters: int = 24,
    tol_m: float = 0.0015,
    data: mujoco.MjData | None = None,
) -> FingerIkResult:
    """Fingertip IK for any subset of fingers with the palm held at (palm_pos_world, palm_mat_world): one mink solve
    (ik.multi_tip) over the selected fingers' actuators; the other actuators keep the cage/seed targets."""
    d = data if data is not None else mujoco.MjData(model)
    q_base = _base_qpos(model, semantics)
    ctrl = dict(hand.cage_ctrl)
    if seed_ctrl:
        ctrl.update(seed_ctrl)
    q_ref = hand.ctrl_to_qpos(model, q_base, ctrl)
    d.qpos[:] = q_ref
    mujoco.mj_kinematics(model, d)
    p0_ref, R0_ref = hand.palm_pose_world(d)
    R_wm = R0_ref @ np.asarray(palm_mat_world, dtype=float).T  # palm-placed world -> model frame

    targets_w = {f.name: np.asarray(tip_targets_world[f.name], dtype=float).reshape(3)
                 for f in hand.fingers if f.name in tip_targets_world}
    driven = [f for f in hand.fingers if f.name in targets_w and f.actuator_ids]
    if driven:
        solver, sites = _tip_solver(model, hand)
        by_name = {model.actuator(a).name: a for f in driven for a in f.actuator_ids}
        res = solver.solve(
            {sites[f.name]: (p0_ref + R_wm @ (targets_w[f.name] - palm_pos_world)).tolist() for f in driven},
            base_qpos=q_ref,
            seed={n: float(ctrl[a]) for n, a in by_name.items() if a in ctrl},
            allowed_actuators=set(by_name),
            restarts=0,
            max_iterations=max_iters,
            position_tolerance=tol_m,
            self_collision_limit=False,
        )
        for n, v in res["actuators"].items():
            if n in by_name:
                ctrl[by_name[n]] = float(v)

    q_final = hand.ctrl_to_qpos(model, q_base, ctrl)
    d.qpos[:] = q_final
    mujoco.mj_kinematics(model, d)
    tips = {f.name: palm_pos_world + R_wm.T @ (hand.tip_world_pos(d, f) - p0_ref) for f in hand.fingers}
    residuals = {n: float(np.linalg.norm(tips[n] - t)) for n, t in targets_w.items()}
    return FingerIkResult(
        ctrl=ctrl,
        qpos=q_final,
        tip_positions_world=tips,
        residuals_m=residuals,
        mean_residual_m=float(np.mean(list(residuals.values()))) if residuals else 0.0,
    )


class HandObjectProbe:
    """The hand's kinematic model with the object added as a mocap body, for exact hand-object signed distances
    (mj_geomDistance: MuJoCo's collision geometry, meshes as their convex hulls exactly as in simulation)."""

    def __init__(self, hand: HandSpec, obj: ObjectGeometry, *, distmax: float = 0.02):
        spec = mujoco.MjSpec.from_file(hand.model_xml)
        obj.add_geoms_to_spec(spec, spec.worldbody.add_body(name="_grasp_obj", mocap=True), "_grasp_obj")
        if obj.support_z_world is not None:  # the support surface under the object, as a slab whose top is the surface
            spec.worldbody.add_body(name="_grasp_support", mocap=True).add_geom(
                name="_grasp_support", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.5, 0.5, 0.02], contype=0, conaffinity=0)
        m = spec.compile()
        self.mj_model, self.mj_data, self.hand, self.obj, self.distmax = m, mujoco.MjData(m), hand, obj, float(distmax)
        obj_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "_grasp_obj")
        self.mocap_id = int(m.body_mocapid[obj_bid])
        self.obj_geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == obj_bid]
        self.hand_geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in hand.all_body_ids
                           and (int(m.geom_contype[g]) or int(m.geom_conaffinity[g]))]
        self.palm_geoms = [g for g in self.hand_geoms if int(m.geom_bodyid[g]) == hand.palm_body_id]
        self._R, self._p0, self._palm = np.eye(3), np.zeros(3), np.zeros(3)
        sup = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "_grasp_support")
        self.support_mocap = int(m.body_mocapid[sup]) if sup >= 0 else -1
        self.support_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "_grasp_support")

    def penetration_m(
        self,
        qpos: np.ndarray,
        palm_pos_world: np.ndarray,
        palm_mat_world: np.ndarray,
        *,
        palm_only: bool = False,
    ) -> float:
        """Deepest hand-object penetration (m, >= 0) with the hand at `qpos` and its palm at the given world pose."""
        m, d = self.mj_model, self.mj_data
        d.qpos[: len(qpos)] = qpos
        mujoco.mj_kinematics(m, d)
        p0, R0 = self.hand.palm_pose_world(d)
        R = R0 @ np.asarray(palm_mat_world, dtype=float).T
        self._R, self._p0, self._palm = R, p0, palm_pos_world  # palm-placed world -> model frame, for finger_distances_m
        d.mocap_pos[self.mocap_id] = p0 + R @ (self.obj.world_pos - palm_pos_world)
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, (R @ self.obj.world_mat).ravel())
        d.mocap_quat[self.mocap_id] = quat
        if self.support_mocap >= 0:
            centre = np.array([self.obj.world_pos[0], self.obj.world_pos[1], self.obj.support_z_world - 0.02])
            d.mocap_pos[self.support_mocap] = p0 + R @ (centre - palm_pos_world)
            mujoco.mju_mat2Quat(quat, R.ravel())
            d.mocap_quat[self.support_mocap] = quat
        mujoco.mj_kinematics(m, d)
        worst = 0.0
        for g in self.palm_geoms if palm_only else self.hand_geoms:
            for o in self.obj_geoms:
                reach = float(m.geom_rbound[g] + m.geom_rbound[o])
                if m.geom_rbound[g] > 0 and m.geom_rbound[o] > 0 and \
                        float(np.linalg.norm(d.geom_xpos[g] - d.geom_xpos[o])) > reach + self.distmax:
                    continue
                worst = max(worst, -float(mujoco.mj_geomDistance(m, d, g, o, self.distmax, None)))
        return worst

    def support_penetration_m(self, *, exclude_bodies: frozenset[int] = frozenset()) -> float:
        """Deepest penetration (m, >= 0) into the support surface under the object of the hand geoms not on
        `exclude_bodies` (0 without a support). Reads the pose the last penetration_m call placed."""
        if self.support_geom < 0:
            return 0.0
        m, d = self.mj_model, self.mj_data
        return max([0.0] + [-float(mujoco.mj_geomDistance(m, d, g, self.support_geom, self.distmax, None))
                            for g in self.hand_geoms if int(m.geom_bodyid[g]) not in exclude_bodies])

    def finger_distances_m(self, finger: FingerSpec, *, support_margin: bool = False
                           ) -> tuple[float, np.ndarray, float, np.ndarray | None]:
        """At the pose the last penetration_m call placed (palm-placed world frame): one finger's signed distance to
        the object (m, < 0 = penetration, capped at distmax), the unit direction that moves the finger away from the
        object, its tip link's signed distance to the support surface, and the point of the object nearest to the finger
        (None beyond distmax)."""
        m, d = self.mj_model, self.mj_data
        geoms = [g for g in self.hand_geoms if int(m.geom_bodyid[g]) in finger.body_ids]
        best, away, near, ft = self.distmax, np.zeros(3), None, np.zeros(6)
        for g in geoms:
            for o in self.obj_geoms:
                dist = float(mujoco.mj_geomDistance(m, d, g, o, self.distmax, ft))
                if dist < best:
                    v = ft[3:] - ft[:3]
                    n = float(np.linalg.norm(v))
                    best, away = dist, (np.zeros(3) if n < 1e-9 else (v / n if dist < 0 else -v / n))
                    near = self._palm + self._R.T @ (ft[3:] - self._p0)
        tip = [g for g in geoms if int(m.geom_bodyid[g]) == finger.tip_body_id]
        to_sup = self.distmax
        if self.support_geom >= 0:
            for g in tip:
                margin = m.geom_margin[g] if support_margin else 0.
                distance = mujoco.mj_geomDistance(m, d, g, self.support_geom, self.distmax + margin, None)
                to_sup = min(to_sup, distance - margin)
        return best, self._R.T @ away, to_sup, near


def palm_world_to_site_pose_xyzw(
    hand: HandSpec,
    palm_pos_world: np.ndarray,
    palm_mat_world: np.ndarray,
) -> list[float]:
    """Convert palm body world (pos, R) to palm TCP site pose [x, y, z, qx, qy, qz, qw]."""
    s_local_pos = np.asarray(hand.palm_site_local_pos, dtype=float)
    s_local_mat = np.asarray(hand.palm_site_local_mat, dtype=float)
    pos = palm_pos_world + palm_mat_world @ s_local_pos
    mat = palm_mat_world @ s_local_mat
    q_wxyz = np.empty(4, dtype=float)
    mujoco.mju_mat2Quat(q_wxyz, mat.reshape(9))
    return [
        float(pos[0]),
        float(pos[1]),
        float(pos[2]),
        float(q_wxyz[1]),
        float(q_wxyz[2]),
        float(q_wxyz[3]),
        float(q_wxyz[0]),
    ]


@lru_cache(maxsize=8)
def _arm_model(model_xml: str) -> mujoco.MjModel:
    """Hand/arm model for the offline reachability fallback, loaded once per pack (read-only here)."""
    return mujoco.MjModel.from_xml_path(model_xml)


def check_arm_reachability(
    hand: HandSpec,
    wrist_site_pose_world: list[float],
    *,
    execution: Any | None = None,
    robot_instance: str | None = None,
    mount_pose_world: list[float] | None = None,
) -> dict[str, Any]:
    """Check whether an attached arm (if any) can reach the candidate wrist/palm pose."""
    if not hand.attached_arm_tcp or not hand.arm_joints:
        return {
            "attached_arm": False,
            "reachable": None,
            "arm_tcp": None,
            "arm_joints": None,
            "position_error_m": None,
            "orientation_error_rad": None,
            "scene_collisions": [],
        }

    # Live execution path: reuse ARS's own TcpSolver + SceneOverlap so reachability matches ars_ik.
    if execution is not None and robot_instance:
        try:
            from ars.base.contracts.world_frame import tcp_pose_in_base
            from ars.world.robots.tcp import TcpSolver

            solver = TcpSolver(execution, robot_instance, tcp=hand.attached_arm_tcp)
            base_pose = solver.local.ik_base()
            target_in_base = tcp_pose_in_base(base_pose, wrist_site_pose_world)
            ik_out = solver.local.read_kinematics(
                "robot_ik",
                {"instance": robot_instance, "tcp": hand.attached_arm_tcp, "target_pose_in_base": target_in_base, "seed": None},
            )
            res = ik_out.get("residual") or {}
            colls = ik_out.get("scene_collisions") or []
            reachable = bool(ik_out.get("within_tolerance")) and len(colls) == 0
            return {
                "attached_arm": True,
                "reachable": reachable,
                "arm_tcp": hand.attached_arm_tcp,
                "arm_joints": ik_out.get("joints"),
                "position_error_m": float(res.get("position_m", 0.0)),
                "orientation_error_rad": float(res.get("orientation_rad", 0.0)),
                "scene_collisions": colls[:4],
            }
        except Exception as exc:
            return {
                "attached_arm": True,
                "reachable": False,
                "arm_tcp": hand.attached_arm_tcp,
                "arm_joints": None,
                "position_error_m": None,
                "orientation_error_rad": None,
                "scene_collisions": [],
                "error": str(exc),
            }

    # Offline kinematic fallback using the hand's model_xml directly if mount_pose_world is known.
    if hand.model_xml and hand.palm_site:
        try:
            m = _arm_model(hand.model_xml)
            d = mujoco.MjData(m)
            jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in hand.arm_joints]
            if all(j >= 0 for j in jids):
                sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, hand.palm_site)
                if sid >= 0:
                    target_w = np.asarray(wrist_site_pose_world[:3], dtype=float)
                    if mount_pose_world is not None:
                        mp = np.asarray(mount_pose_world[:3], dtype=float)
                        mq = np.array([mount_pose_world[6], *mount_pose_world[3:6]], dtype=float)
                        mR = np.empty(9)
                        mujoco.mju_quat2Mat(mR, mq)
                        target_local = mR.reshape(3, 3).T @ (target_w - mp)
                    else:
                        target_local = target_w
                    q = m.qpos0.copy()
                    qadrs = [int(m.jnt_qposadr[j]) for j in jids]
                    dofadrs = [int(m.jnt_dofadr[j]) for j in jids]
                    lo = np.array([float(m.jnt_range[j, 0]) if m.jnt_limited[j] else -3.14 for j in jids])
                    hi = np.array([float(m.jnt_range[j, 1]) if m.jnt_limited[j] else 3.14 for j in jids])
                    jacp = np.zeros((3, m.nv), dtype=float)
                    for _ in range(30):
                        d.qpos[:] = q
                        mujoco.mj_kinematics(m, d)
                        err = target_local - d.site_xpos[sid]
                        if float(np.linalg.norm(err)) < 2e-3:
                            break
                        mujoco.mj_jacSite(m, d, jacp, None, sid)
                        J = jacp[:, dofadrs]
                        H = J.T @ J + 0.01 * np.eye(len(jids))
                        dq = np.linalg.solve(H, J.T @ err)
                        q_sub = np.clip(q[qadrs] + np.clip(dq, -0.3, 0.3), lo, hi)
                        q[qadrs] = q_sub
                    d.qpos[:] = q
                    mujoco.mj_kinematics(m, d)
                    pos_err = float(np.linalg.norm(target_local - d.site_xpos[sid]))
                    return {
                        "attached_arm": True,
                        "reachable": pos_err < 0.015,
                        "arm_tcp": hand.attached_arm_tcp,
                        "arm_joints": {name: float(q[adr]) for name, adr in zip(hand.arm_joints, qadrs)},
                        "position_error_m": pos_err,
                        "orientation_error_rad": None,
                        "scene_collisions": [],
                    }
        except Exception:
            pass

    return {
        "attached_arm": True,
        "reachable": None,
        "arm_tcp": hand.attached_arm_tcp,
        "arm_joints": None,
        "position_error_m": None,
        "orientation_error_rad": None,
        "scene_collisions": [],
    }
