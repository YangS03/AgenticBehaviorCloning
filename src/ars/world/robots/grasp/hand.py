"""Generic dexterous hand introspection from any MJCF model and ARS semantics.

Discovers hand channels, palm body, fingers, fingertip sites/bodies, joint-to-actuator
couplings (direct joints, fixed/spatial tendons, joint equality constraints), open/close
directions, grasp cavity frame, and optional attached arm TCP purely from kinematics
and metadata — no robot, finger, or joint names are hardcoded.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import mujoco
import numpy as np

from ars.world.robots.ik.coupling import CouplingMap


def _unit(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n > 1e-9:
        return v / n
    if fallback is not None:
        return fallback.copy()
    return np.array([0.0, 0.0, 1.0], dtype=float)


def _mj_name(mjm: mujoco.MjModel, obj_type: int, obj_id: int) -> str:
    name = mujoco.mj_id2name(mjm, obj_type, int(obj_id))
    return name if name else f"{obj_type}_{obj_id}"


def _is_descendant(mjm: mujoco.MjModel, body_id: int, ancestor_id: int) -> bool:
    b = int(body_id)
    while b > 0:
        if b == ancestor_id:
            return True
        b = int(mjm.body_parentid[b])
    return b == ancestor_id


def _lca_body(mjm: mujoco.MjModel, body_ids: list[int]) -> int:
    if not body_ids:
        return 0
    chains = []
    for b in body_ids:
        chain = []
        cur = int(b)
        while cur >= 0:
            chain.append(cur)
            if cur == 0:
                break
            cur = int(mjm.body_parentid[cur])
        chains.append(list(reversed(chain)))
    lca = 0
    for level in zip(*chains):
        if len(set(level)) == 1:
            lca = level[0]
        else:
            break
    return lca


@dataclass(frozen=True)
class ActuatorSpec:
    id: int
    name: str
    trntype: int
    trnid: int
    gear: float
    ctrl_low: float
    ctrl_high: float
    force_low: float
    force_high: float
    joint_weights: tuple[tuple[int, float], ...]  # (joint_id, coefficient)
    is_spatial_tendon: bool = False


@dataclass(frozen=True)
class EqualityCoupling:
    passive_joint_id: int
    driver_joint_id: int
    poly: tuple[float, float, float, float, float]  # MuJoCo eq_data[:5]


@dataclass(frozen=True)
class FingerSpec:
    name: str
    tip_site: str | None
    tip_site_id: int  # -1 if synthesized from leaf geom
    tip_body_id: int
    tip_local_pos: tuple[float, float, float]
    joint_ids: tuple[int, ...]
    joint_names: tuple[str, ...]
    actuator_ids: tuple[int, ...]
    actuator_names: tuple[str, ...]
    body_ids: tuple[int, ...]
    workspace_center_palm: tuple[float, float, float]
    workspace_radius_m: float
    close_dir_palm: tuple[float, float, float]
    open_tip_palm: tuple[float, float, float]
    cage_tip_palm: tuple[float, float, float]
    closed_tip_palm: tuple[float, float, float]
    is_opposable: bool = False


@dataclass
class HandSpec:
    """Generic kinematic and actuation description of a dexterous hand."""

    model_xml: str
    channel_name: str
    palm_body_id: int
    palm_body_name: str
    palm_site: str | None
    palm_site_id: int
    palm_site_local_pos: tuple[float, float, float]
    palm_site_local_mat: tuple[tuple[float, float, float], ...]
    fingers: tuple[FingerSpec, ...]
    actuators: tuple[ActuatorSpec, ...]
    wrist_joint_ids: tuple[int, ...]
    wrist_actuator_ids: tuple[int, ...]
    hand_joint_ids: tuple[int, ...]
    equality_couplings: tuple[EqualityCoupling, ...]
    open_ctrl: dict[int, float]
    cage_ctrl: dict[int, float]
    closed_ctrl: dict[int, float]
    grasp_center_palm: np.ndarray     # 3D in palm body frame
    palm_normal_palm: np.ndarray      # unit vector out of palm face into grasp cavity
    palm_forward_palm: np.ndarray     # unit vector along finger extension
    palm_lateral_palm: np.ndarray     # right-handed completion (forward x normal)
    hand_span_m: float
    cage_radius_m: float
    opposable_finger: str | None
    attached_arm_tcp: str | None = None
    arm_joints: tuple[str, ...] = ()
    arm_actuators: tuple[str, ...] = ()
    all_body_ids: frozenset[int] = field(default_factory=frozenset)
    available_hands: tuple[str, ...] = ()
    home_qpos: np.ndarray | None = None
    _couplings: dict[int, CouplingMap] = field(default_factory=dict, repr=False, compare=False)

    def finger_by_name(self, name: str) -> FingerSpec | None:
        for f in self.fingers:
            if f.name == name or f.tip_site == name:
                return f
        return None

    def select_fingers(self, requested: list[str] | tuple[str, ...] | None) -> tuple[FingerSpec, ...]:
        if not requested:
            return self.fingers
        chosen: list[FingerSpec] = []
        seen: set[str] = set()
        for req in requested:
            req_s = str(req).strip()
            match = None
            for f in self.fingers:
                if (
                    f.name == req_s
                    or f.tip_site == req_s
                    or f.name.endswith("/" + req_s)
                    or (f.tip_site and f.tip_site.endswith("/" + req_s))
                ):
                    match = f
                    break
            if match is None:
                avail = [f.name for f in self.fingers]
                raise ValueError(f"unknown finger {req_s!r}; available: {avail}")
            if match.name not in seen:
                chosen.append(match)
                seen.add(match.name)
        return tuple(chosen)

    def coupling(self, mjm: mujoco.MjModel) -> CouplingMap:
        """CouplingMap over this hand's actuators on `mjm` (servos, fixed and spatial tendons, joint equalities)."""
        cm = self._couplings.get(id(mjm))
        if cm is None or cm.mjm is not mjm:
            home = self.home_qpos if self.home_qpos is not None and len(self.home_qpos) == mjm.nq else mjm.qpos0
            cm = CouplingMap(mjm, [a.id for a in self.actuators], home)
            self._couplings[id(mjm)] = cm
        return cm

    def ctrl_to_qpos(self, mjm: mujoco.MjModel, base_qpos: np.ndarray, ctrl_map: dict[int, float]) -> np.ndarray:
        """Full qpos for hand actuator targets `ctrl_map`; actuators not in it keep their value at `base_qpos`."""
        cm = self.coupling(mjm)
        u = cm.u_project(base_qpos)
        for col, aid in enumerate(cm.actuator_ids):
            if aid in ctrl_map:
                u[col] = float(ctrl_map[aid])
        q_coupled, _ = cm.evaluate(u)
        qpos = np.array(base_qpos, dtype=float)
        adr = [int(mjm.jnt_qposadr[j]) for j in cm.all_jids]
        qpos[adr] = q_coupled[adr]
        return qpos

    def qpos_to_ctrl(self, mjm: mujoco.MjModel, qpos: np.ndarray) -> dict[int, float]:
        """Actuator targets whose coupled configuration is nearest `qpos`."""
        cm = self.coupling(mjm)
        u = cm.u_project(qpos)
        mid = {a.id: 0.5 * (a.ctrl_low + a.ctrl_high) for a in self.actuators}
        return {aid: float(u[col]) if cm.kinds[col][0] != 'other' else mid[aid] for col, aid in enumerate(cm.actuator_ids)}

    def tip_world_pos(self, data: mujoco.MjData, finger: FingerSpec) -> np.ndarray:
        if finger.tip_site_id >= 0:
            return data.site_xpos[finger.tip_site_id].copy()
        bpos = data.xpos[finger.tip_body_id]
        bmat = data.xmat[finger.tip_body_id].reshape(3, 3)
        return bpos + bmat @ np.asarray(finger.tip_local_pos, dtype=float)

    def palm_pose_world(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """Return (pos, R_3x3) of the palm body in world frame."""
        return data.xpos[self.palm_body_id].copy(), data.xmat[self.palm_body_id].reshape(3, 3).copy()

    def palm_site_pose_world(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """Return (pos, R_3x3) of the palm TCP site (or palm body if no site) in world frame."""
        if self.palm_site_id >= 0:
            return data.site_xpos[self.palm_site_id].copy(), data.site_xmat[self.palm_site_id].reshape(3, 3).copy()
        return self.palm_pose_world(data)


def _find_hand_channels(semantics: dict[str, Any]) -> dict[str, dict[str, Any]]:
    channels = semantics.get("channels") or {}
    found: dict[str, dict[str, Any]] = {}
    for name, cfg in channels.items():
        if not isinstance(cfg, dict):
            continue
        acts = cfg.get("actuators") or []
        if not acts:
            continue
        kind = cfg.get("kind")
        if kind == "hand" or (kind is None and "hand" in name.lower()):
            found[name] = cfg
    return found


def _select_channel(found: dict[str, dict[str, Any]], hand: str | None) -> tuple[str, dict[str, Any]]:
    if not found:
        raise ValueError("robot semantics has no dexterous hand channel (kind='hand' or '*hand*')")
    if hand:
        h = hand.strip()
        if h in found:
            return h, found[h]
        for cand in (f"{h}_hand", f"{h}/hand", f"hand_{h}"):
            if cand in found:
                return cand, found[cand]
        matches = [k for k in found if h.lower() in k.lower()]
        if len(matches) == 1:
            return matches[0], found[matches[0]]
        raise ValueError(f"hand {hand!r} not found; available hand channels: {sorted(found)}")
    for pref in ("hand", "right_hand"):
        if pref in found:
            return pref, found[pref]
    for k in sorted(found):
        if k.endswith("/hand") or "right" in k.lower():
            return k, found[k]
    k = sorted(found)[0]
    return k, found[k]


def _extract_actuator_spec(
    mjm: mujoco.MjModel,
    data: mujoco.MjData,
    base_qpos: np.ndarray,
    aid: int,
) -> ActuatorSpec:
    name = _mj_name(mjm, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
    trntype = int(mjm.actuator_trntype[aid])
    trnid = int(mjm.actuator_trnid[aid, 0])
    gear = float(mjm.actuator_gear[aid, 0])
    if abs(gear) < 1e-12:
        gear = 1.0
    weights: list[tuple[int, float]] = []
    is_spatial = False
    if trntype == int(mujoco.mjtTrn.mjTRN_JOINT):
        if 0 <= trnid < mjm.njnt:
            weights.append((trnid, 1.0))
    elif trntype == int(mujoco.mjtTrn.mjTRN_TENDON) and 0 <= trnid < mjm.ntendon:
        adr = int(mjm.tendon_adr[trnid])
        num = int(mjm.tendon_num[trnid])
        for w in range(adr, adr + num):
            if int(mjm.wrap_type[w]) == int(mujoco.mjtWrap.mjWRAP_JOINT):
                weights.append((int(mjm.wrap_objid[w]), float(mjm.wrap_prm[w])))
        if not weights:
            # Spatial tendon: compute d(ten_length)/dq via finite differences around base_qpos.
            is_spatial = True
            data.qpos[:] = base_qpos
            mujoco.mj_kinematics(mjm, data)
            mujoco.mj_tendon(mjm, data)
            eps = 1e-3
            for jid in range(mjm.njnt):
                if int(mjm.jnt_type[jid]) not in (2, 3):
                    continue
                qadr = int(mjm.jnt_qposadr[jid])
                q0 = float(base_qpos[qadr])
                data.qpos[:] = base_qpos
                data.qpos[qadr] = q0 + eps
                mujoco.mj_kinematics(mjm, data)
                mujoco.mj_tendon(mjm, data)
                lp = float(data.ten_length[trnid])
                data.qpos[qadr] = q0 - eps
                mujoco.mj_kinematics(mjm, data)
                mujoco.mj_tendon(mjm, data)
                lm = float(data.ten_length[trnid])
                deriv = (lp - lm) / (2.0 * eps)
                if abs(deriv) > 1e-4:
                    weights.append((jid, float(deriv)))
            data.qpos[:] = base_qpos
            mujoco.mj_kinematics(mjm, data)

    if mjm.actuator_ctrllimited[aid]:
        lo, hi = float(mjm.actuator_ctrlrange[aid, 0]), float(mjm.actuator_ctrlrange[aid, 1])
    else:
        lo, hi = -math.inf, math.inf

    # Intersect with physical joint limits for direct & fixed-tendon actuators.
    if not is_spatial and weights:
        j_lo_sum, j_hi_sum = 0.0, 0.0
        all_limited = True
        for jid, c in weights:
            if mjm.jnt_limited[jid]:
                a_v = float(mjm.jnt_range[jid, 0]) * c / gear
                b_v = float(mjm.jnt_range[jid, 1]) * c / gear
                j_lo_sum += min(a_v, b_v)
                j_hi_sum += max(a_v, b_v)
            else:
                all_limited = False
                break
        if all_limited:
            lo = max(lo, j_lo_sum)
            hi = min(hi, j_hi_sum)
    if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
        if mjm.actuator_ctrllimited[aid]:
            lo, hi = float(mjm.actuator_ctrlrange[aid, 0]), float(mjm.actuator_ctrlrange[aid, 1])
        else:
            lo, hi = -1.5, 1.5

    if mjm.actuator_forcelimited[aid]:
        flo, fhi = float(mjm.actuator_forcerange[aid, 0]), float(mjm.actuator_forcerange[aid, 1])
    else:
        flo, fhi = -math.inf, math.inf

    return ActuatorSpec(
        id=aid,
        name=name,
        trntype=trntype,
        trnid=trnid,
        gear=gear,
        ctrl_low=float(lo),
        ctrl_high=float(hi),
        force_low=flo,
        force_high=fhi,
        joint_weights=tuple(weights),
        is_spatial_tendon=is_spatial,
    )


def _distal_tip_local_pos(mjm: mujoco.MjModel, body_id: int) -> tuple[float, float, float]:
    """Estimate fingertip point in leaf body local frame from its geoms (no hardcoded axes)."""
    pts: list[np.ndarray] = []
    for gid in range(mjm.ngeom):
        if int(mjm.geom_bodyid[gid]) != body_id:
            continue
        gtype = int(mjm.geom_type[gid])
        gpos = mjm.geom_pos[gid].copy()
        gmat = np.empty(9)
        mujoco.mju_quat2Mat(gmat, mjm.geom_quat[gid])
        R = gmat.reshape(3, 3)
        size = mjm.geom_size[gid]
        if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(mjm.geom_dataid[gid])
            if 0 <= mid < mjm.nmesh:
                vadr = int(mjm.mesh_vertadr[mid])
                vnum = int(mjm.mesh_vertnum[mid])
                verts = mjm.mesh_vert[vadr : vadr + vnum]
                world_v = verts @ R.T + gpos
                norms = np.linalg.norm(world_v, axis=1)
                if len(norms):
                    pts.append(world_v[int(np.argmax(norms))])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            for s in (-1.0, 1.0):
                pts.append(gpos + R @ np.array([0.0, 0.0, s * (size[1] + size[0])]))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    for sz in (-1.0, 1.0):
                        pts.append(gpos + R @ np.array([sx * size[0], sy * size[1], sz * size[2]]))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            pts.append(gpos + _unit(gpos, np.array([0.0, 0.0, 1.0])) * size[0])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            for s in (-1.0, 1.0):
                pts.append(gpos + R @ np.array([0.0, 0.0, s * size[1]]))
        else:
            pts.append(gpos)
    if not pts:
        return (0.0, 0.0, 0.0)
    arr = np.asarray(pts, dtype=float)
    best = arr[int(np.argmax(np.linalg.norm(arr, axis=1)))]
    return (float(best[0]), float(best[1]), float(best[2]))


def _clean_finger_name(raw: str, prefix_strip: str = "") -> str:
    s = raw
    if prefix_strip and s.startswith(prefix_strip):
        s = s[len(prefix_strip) :]
    if "/" in s:
        s = s.split("/")[-1]
    for suf in ("_fingertip", "_tip", "_distal", "_proximal", "_intermediate", "_joint", "_link", "_base", "_1"):
        if s.endswith(suf) and len(s) > len(suf):
            s = s[: -len(suf)]
    for pre in ("right_", "left_", "R_", "L_", "rh_", "lh_"):
        if s.startswith(pre) and len(s) > len(pre):
            s = s[len(pre) :]
    return s

