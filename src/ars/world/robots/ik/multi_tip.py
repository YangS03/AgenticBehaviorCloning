"""Multi-fingertip (+ optional wrist) IK for arbitrary MJCF hands and arms, solved with mink (one QP per iteration).

Per-site mink tasks (FrameTask for positions/orientations, AxisAlignTask for contact normals), a posture task towards
the seed, the ARS actuator/joint bounds and max_joint_delta as a ConfigurationLimit, finger-finger collision avoidance
(CollisionAvoidanceLimit) and the non-hand dofs frozen (DofFreezingTask). Couplings are a thin adapter
(coupling.coupling_task) holding the coupled dofs on the actuator manifold; the answer is read back in actuator space
and re-evaluated through the coupling, so reported joints always satisfy it.

Robot-agnostic: derives all kinematics, actuator limits, fixed/spatial tendon couplings, and joint
equality constraints directly from the compiled MuJoCo model. Handles 1:1 joint servos (LEAP, Allegro,
Dexee, Wuji, Sharpa, Dex3), fixed joint tendons (Shadow Hand E), polynomial joint equalities (Inspire,
BrainCo), and spatial tendons with passive springs (TetherIA Aero Hand).
"""
import math
import time

import mujoco
import numpy as np

from ars.world.robots.ik.coupling import CouplingMap, ancestors, coupling_task
from ars.world.robots.ik.mink_backend import load_mink
from ars.world.robots.ik.problem import ORIENTATION_SUCCESS_RAD, POSITION_SUCCESS_M, rotation_error

COUPLING_COST = 1e2   # coupled dofs off their actuator manifold (rad) cost far more than tip error (m)
MAX_STEP_RAD = 0.35   # largest joint change per IK iteration


def _normalize(v):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError('zero-length vector')
    return v / n


def _quat_xyzw_to_wxyz(q):
    q = np.asarray(q, dtype=float)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        raise ValueError('zero quaternion')
    q = q / n
    return np.array([q[3], q[0], q[1], q[2]], dtype=float)


def _quat_wxyz_to_xyzw(q):
    return [float(q[1]), float(q[2]), float(q[3]), float(q[0])]


def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=float)


def _parse_site_target(raw, label):
    """Parse site target specification into (pos_3 | None, quat_wxyz_4 | None, normal_3 | None, normal_axis_3, weight)."""
    weight = 1.0
    pos = quat_wxyz = normal = None
    normal_axis = np.array([0.0, 0.0, 1.0], dtype=float)
    if isinstance(raw, (list, tuple, np.ndarray)):
        arr = [float(v) for v in raw]
        if len(arr) == 3:
            pos = np.array(arr, dtype=float)
        elif len(arr) == 7:
            pos = np.array(arr[:3], dtype=float)
            quat_wxyz = _quat_xyzw_to_wxyz(arr[3:])
        else:
            raise ValueError(f'{label}: expected [x,y,z] or [x,y,z,qx,qy,qz,qw]')
    elif isinstance(raw, dict):
        if 'position' in raw and raw['position'] is not None:
            p = [float(v) for v in raw['position']]
            if len(p) != 3:
                raise ValueError(f'{label}.position must have 3 elements')
            pos = np.array(p, dtype=float)
        if 'quaternion' in raw and raw['quaternion'] is not None:
            q = [float(v) for v in raw['quaternion']]
            if len(q) != 4:
                raise ValueError(f'{label}.quaternion must have 4 elements (xyzw)')
            quat_wxyz = _quat_xyzw_to_wxyz(q)
        if 'normal' in raw and raw['normal'] is not None:
            n = [float(v) for v in raw['normal']]
            if len(n) != 3:
                raise ValueError(f'{label}.normal must have 3 elements')
            normal = _normalize(n)
        if 'normal_axis' in raw and raw['normal_axis'] is not None:
            na = [float(v) for v in raw['normal_axis']]
            if len(na) != 3:
                raise ValueError(f'{label}.normal_axis must have 3 elements')
            normal_axis = _normalize(na)
        if 'weight' in raw and raw['weight'] is not None:
            weight = float(raw['weight'])
            if weight <= 0:
                raise ValueError(f'{label}.weight must be positive')
        if pos is None and quat_wxyz is None and normal is None:
            raise ValueError(f'{label}: target must specify position, quaternion, or normal')
    else:
        raise ValueError(f'{label}: invalid target format')
    return pos, quat_wxyz, normal, normal_axis, weight


def _relevant_actuators(mjm, site_ids, *, allowed_actuators=None):
    """Find all actuators in `model` that can move any body in the ancestor chain of `site_ids`."""
    chain_bodies = set()
    for sid in site_ids:
        chain_bodies |= ancestors(mjm, int(mjm.site_bodyid[sid]))

    chain_jids = {j for j in range(mjm.njnt) if int(mjm.jnt_bodyid[j]) in chain_bodies}
    changed = True
    while changed:
        changed = False
        for ei in range(mjm.neq):
            if int(mjm.eq_type[ei]) == int(mujoco.mjtEq.mjEQ_JOINT) and mjm.eq_active0[ei]:
                j1, j2 = int(mjm.eq_obj1id[ei]), int(mjm.eq_obj2id[ei])
                if j1 in chain_jids and j2 >= 0 and j2 not in chain_jids:
                    chain_jids.add(j2)
                    changed = True

    selected = []
    for aid in range(mjm.nu):
        aname = mjm.actuator(aid).name
        if allowed_actuators is not None and aname not in allowed_actuators:
            continue
        trn = int(mjm.actuator_trntype[aid])
        tid = int(mjm.actuator_trnid[aid, 0])
        affects = False
        if trn == int(mujoco.mjtTrn.mjTRN_JOINT):
            affects = tid in chain_jids
        elif trn == int(mujoco.mjtTrn.mjTRN_TENDON) and 0 <= tid < mjm.ntendon:
            adr, num = int(mjm.tendon_adr[tid]), int(mjm.tendon_num[tid])
            for w in range(adr, adr + num):
                wt, oid = int(mjm.wrap_type[w]), int(mjm.wrap_objid[w])
                if wt == int(mujoco.mjtWrap.mjWRAP_JOINT) and oid in chain_jids:
                    affects = True
                    break
                if wt == int(mujoco.mjtWrap.mjWRAP_SITE) and int(mjm.site_bodyid[oid]) in chain_bodies:
                    affects = True
                    break
        if affects:
            selected.append(aid)
    return selected


def _finger_pairs(mjm, tip_sids):
    """Collision geom pairs between the distal chains of different fingertips (below their common ancestors)."""
    chains = [ancestors(mjm, int(mjm.site_bodyid[s])) for s in tip_sids]
    if len(chains) < 2:
        return []
    common = set.intersection(*chains)
    geoms = [[g for g in range(mjm.ngeom) if int(mjm.geom_bodyid[g]) in chain - common
              and (mjm.geom_contype[g] or mjm.geom_conaffinity[g])] for chain in chains]
    return [(a, b) for i, a in enumerate(geoms) for b in geoms[i + 1:] if a and b]


def _self_collisions(mjm, data):
    """Run mj_collision on current data.qpos and return list of {bodies, depth_m}."""
    mujoco.mj_collision(mjm, data)
    pairs = {}
    for ci in range(int(data.ncon)):
        con = data.contact[ci]
        if con.dist >= -1e-4:
            continue
        b1 = mjm.body(int(mjm.geom_bodyid[con.geom1])).name
        b2 = mjm.body(int(mjm.geom_bodyid[con.geom2])).name
        key = tuple(sorted((b1, b2)))
        depth = float(-con.dist)
        if depth > pairs.get(key, 0.0):
            pairs[key] = depth
    return [dict(bodies=list(k), depth_m=round(v, 5)) for k, v in sorted(pairs.items())]


class MultiTipSolver:
    """Multi-fingertip (+ optional wrist) IK solver on a single robot's kinematic MuJoCo model."""

    def __init__(self, model_or_xml, *, mount_pose=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0), semantics=None):
        if isinstance(model_or_xml, mujoco.MjModel):
            self.mjm = model_or_xml
        else:
            self.mjm = mujoco.MjModel.from_xml_path(str(model_or_xml))
        self.data = mujoco.MjData(self.mjm)
        self.semantics = semantics or {}
        self.mount_position = np.array(mount_pose[:3], dtype=float)
        self.mount_quat_wxyz = np.array([mount_pose[6], mount_pose[3], mount_pose[4], mount_pose[5]], dtype=float)
        rot = np.empty(9, dtype=float)
        mujoco.mju_quat2Mat(rot, self.mount_quat_wxyz)
        self.mount_rotation = rot.reshape(3, 3)
        self._coupling_cache = {}

    def _world_to_base_pos(self, p):
        return self.mount_rotation.T @ (p - self.mount_position)

    def _world_to_base_vec(self, v):
        return self.mount_rotation.T @ v

    def _world_to_base_quat(self, q_wxyz):
        inv = self.mount_quat_wxyz.copy()
        inv[1:] *= -1.0
        out = np.empty(4, dtype=float)
        mujoco.mju_mulQuat(out, inv, q_wxyz)
        return out

    def _base_to_world_pos(self, p):
        return self.mount_position + self.mount_rotation @ p

    def _base_to_world_quat(self, q_wxyz):
        out = np.empty(4, dtype=float)
        mujoco.mju_mulQuat(out, self.mount_quat_wxyz, q_wxyz)
        return out

    def _default_wrist_site(self):
        tcp = self.semantics.get('tcp') or {}
        if 'site' in tcp and mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_SITE, tcp['site']) >= 0:
            return tcp['site']
        for cand in ('palm', 'tcp', 'ars_tcp', 'wrist_site'):
            if mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_SITE, cand) >= 0:
                return cand
        return None

    def _resolve_site(self, name):
        """Resolve site name directly or via semantics.hand_tips / tcp_frames aliases."""
        sid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_SITE, name)
        if sid >= 0:
            return name, sid
        tf = (self.semantics.get('tcp_frames') or {}).get(name)
        if tf and 'site' in tf:
            sid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_SITE, tf['site'])
            if sid >= 0:
                return tf['site'], sid
        matches = []
        for ch_tips in (self.semantics.get('hand_tips') or {}).values():
            if name in ch_tips:
                s = ch_tips[name]['site']
                sid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_SITE, s)
                if sid >= 0:
                    matches.append((s, sid))
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f'ambiguous finger site alias {name!r}; specify one of {[m[0] for m in matches]}')
        raise ValueError(f'unknown fingertip/wrist site: {name!r}')

    def _servo_limit(self, mink, coupling, u_lo, u_hi):
        """mink ConfigurationLimit of the pack joint ranges, narrowed on servo joints to the actuator bounds (and
        max_joint_delta); the model itself is not modified."""
        limit = mink.ConfigurationLimit(self.mjm)
        for col, kind in enumerate(coupling.kinds):
            if kind[0] != 'joint':
                continue
            _, jid, gear = kind
            lo, hi = sorted((u_lo[col] / gear, u_hi[col] / gear))
            adr = int(self.mjm.jnt_qposadr[jid])
            limit.lower[adr], limit.upper[adr] = max(limit.lower[adr], lo), min(limit.upper[adr], hi)
        return limit

    def _get_coupling(self, act_ids, base_qpos):
        key = tuple(act_ids)
        if key not in self._coupling_cache:
            self._coupling_cache[key] = CouplingMap(self.mjm, act_ids, base_qpos)
        else:
            self._coupling_cache[key].base_qpos = np.array(base_qpos, dtype=float)
        return self._coupling_cache[key]

    def solve(
        self,
        tip_targets,
        *,
        wrist=None,
        frame='base',
        base_qpos=None,
        seed=None,
        max_joint_delta=None,
        allowed_actuators=None,
        max_iterations=80,
        restarts=3,
        budget_s=0.25,
        position_tolerance=POSITION_SUCCESS_M,
        orientation_tolerance=ORIENTATION_SUCCESS_RAD,
        normal_tolerance=0.15,
        orientation_weight=0.2,
        normal_weight=0.05,
        reg_weight=1e-3,
        self_collision_limit=True,
    ):
        """Solve multi-fingertip (+ optional wrist) IK in base or world frame."""
        t0 = time.perf_counter()
        if frame not in ('base', 'world'):
            raise ValueError("frame must be 'base' or 'world'")
        if not isinstance(tip_targets, dict) or not tip_targets:
            raise ValueError('tip_targets must be a non-empty dict of {site: target}')

        m, d = self.mjm, self.data
        if base_qpos is None:
            q0 = m.key_qpos[0].copy() if m.nkey > 0 else m.qpos0.copy()
        else:
            q0 = np.array(base_qpos, dtype=float)

        tasks = []
        site_ids = []
        for req_name, raw in tip_targets.items():
            sname, sid = self._resolve_site(req_name)
            pos, quat, norm, naxis, w = _parse_site_target(raw, f'tip_targets[{req_name}]')
            if frame == 'world':
                if pos is not None:
                    pos = self._world_to_base_pos(pos)
                if quat is not None:
                    quat = self._world_to_base_quat(quat)
                if norm is not None:
                    norm = self._world_to_base_vec(norm)
            tasks.append((req_name, sname, sid, pos, quat, norm, naxis, w, False))
            site_ids.append(sid)

        if wrist is not None:
            if isinstance(wrist, dict) and 'site' in wrist and wrist['site']:
                wname, wsid = self._resolve_site(wrist['site'])
            else:
                wsite = self._default_wrist_site()
                if wsite is None:
                    raise ValueError('wrist target specified but no palm/wrist/TCP site found; pass wrist.site')
                wname, wsid = self._resolve_site(wsite)
            pos, quat, norm, naxis, w = _parse_site_target(wrist, 'wrist')
            if frame == 'world':
                if pos is not None:
                    pos = self._world_to_base_pos(pos)
                if quat is not None:
                    quat = self._world_to_base_quat(quat)
                if norm is not None:
                    norm = self._world_to_base_vec(norm)
            tasks.append(('wrist', wname, wsid, pos, quat, norm, naxis, w, True))
            site_ids.append(wsid)

        act_ids = _relevant_actuators(m, site_ids, allowed_actuators=allowed_actuators)
        if not act_ids:
            raise ValueError('no controllable actuators affect the requested sites')
        coupling = self._get_coupling(act_ids, q0)
        act_names = [m.actuator(aid).name for aid in act_ids]

        u_seed = coupling.u_from_qpos(q0)
        if isinstance(seed, dict):
            q_tmp = q0.copy()
            for k, v in seed.items():
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, k)
                if jid >= 0:
                    q_tmp[int(m.jnt_qposadr[jid])] = float(v)
            u_seed = coupling.u_from_qpos(q_tmp)
            for col, aname in enumerate(act_names):
                if aname in seed:
                    u_seed[col] = float(seed[aname])
            u_seed = np.clip(u_seed, coupling.u_lo, coupling.u_hi)

        u_lo = coupling.u_lo.copy()
        u_hi = coupling.u_hi.copy()
        if max_joint_delta is not None:
            if isinstance(max_joint_delta, (int, float)):
                delta = float(max_joint_delta)
                u_lo = np.maximum(u_lo, u_seed - delta)
                u_hi = np.minimum(u_hi, u_seed + delta)
            elif isinstance(max_joint_delta, dict):
                for col, aname in enumerate(act_names):
                    if aname in max_joint_delta:
                        delta = float(max_joint_delta[aname])
                        u_lo[col] = max(u_lo[col], u_seed[col] - delta)
                        u_hi[col] = min(u_hi[col], u_seed[col] + delta)

        mid = np.where(np.isfinite(u_lo) & np.isfinite(u_hi), 0.5 * (u_lo + u_hi), u_seed)
        low_mid = np.where(np.isfinite(u_lo) & np.isfinite(u_hi), 0.75 * u_lo + 0.25 * u_hi, u_seed)
        hi_mid = np.where(np.isfinite(u_lo) & np.isfinite(u_hi), 0.25 * u_lo + 0.75 * u_hi, u_seed)
        candidates_u = [u_seed, np.clip(mid, u_lo, u_hi), np.clip(hi_mid, u_lo, u_hi), np.clip(low_mid, u_lo, u_hi)]
        candidates_u = candidates_u[: max(1, 1 + int(restarts))]

        mink = load_mink()
        model = m
        configuration = mink.Configuration(model)
        q_seed, _ = coupling.evaluate(u_seed)
        site_tasks = []
        for _, sname, sid, pos_t, quat_t, norm_t, naxis, w, _ in tasks:
            if pos_t is not None or quat_t is not None:
                ftask = mink.FrameTask(sname, 'site', position_cost=w if pos_t is not None else 0.0,
                                       orientation_cost=w * orientation_weight if quat_t is not None else 0.0,
                                       lm_damping=1e-3)
                site_tasks.append((ftask, sid, pos_t, quat_t))
            if norm_t is not None:
                align = mink.AxisAlignTask(sname, 'site', axis=naxis, cost=w * normal_weight, lm_damping=1e-3)
                align.set_target(np.asarray(norm_t, dtype=float))
                site_tasks.append((align, None, None, None))
        posture = mink.PostureTask(model, cost=reg_weight)
        posture.set_target(q_seed)
        held = coupling_task(mink, coupling, COUPLING_COST)
        task_list = [t for t, *_ in site_tasks] + [posture] + ([held] if held is not None else [])
        moving = {int(m.jnt_dofadr[j]) for j in coupling.all_jids}
        frozen = [i for i in range(m.nv) if i not in moving]
        constraints = [mink.DofFreezingTask(model, dof_indices=frozen)] if frozen else []
        bounds = self._servo_limit(mink, coupling, u_lo, u_hi)
        pairs = _finger_pairs(m, [t[2] for t in tasks if not t[8]]) if self_collision_limit else []

        def set_targets(data):
            for ftask, sid, pos_t, quat_t in site_tasks:
                if sid is None:
                    continue
                p = pos_t if pos_t is not None else data.site_xpos[sid]
                if quat_t is not None:
                    rot = mink.SO3(np.asarray(quat_t, dtype=float))
                else:
                    cur = np.empty(4)
                    mujoco.mju_mat2Quat(cur, data.site_xmat[sid])
                    rot = mink.SO3(cur)
                ftask.set_target(mink.SE3.from_rotation_and_translation(rot, np.asarray(p, dtype=float)))

        def tip_error(data):
            return max([float(np.linalg.norm(data.site_xpos[sid] - pos_t))
                        for _, _, sid, pos_t, *_ in tasks if pos_t is not None] or [0.0])

        def converged(data):
            for _, _, sid, pos_t, quat_t, norm_t, naxis, _, _ in tasks:
                if pos_t is not None and np.linalg.norm(data.site_xpos[sid] - pos_t) > 0.25 * position_tolerance:
                    return False
                if quat_t is not None:
                    cur = np.empty(4)
                    mujoco.mju_mat2Quat(cur, data.site_xmat[sid])
                    if np.linalg.norm(rotation_error(cur, quat_t)) > 0.25 * orientation_tolerance:
                        return False
                if norm_t is not None and float(data.site_xmat[sid].reshape(3, 3) @ naxis @ norm_t) < math.cos(0.25 * normal_tolerance):
                    return False
            return held is None or float(np.max(np.abs(held.compute_error(configuration)))) < 1e-4

        def run(u_init, limits, budgeted):
            q = np.clip(coupling.evaluate(u_init)[0], bounds.lower, bounds.upper)
            configuration.update(q)
            set_targets(configuration.data)
            for _ in range(max_iterations):
                if converged(configuration.data):
                    break
                try:
                    velocity = mink.solve_ik(configuration, task_list, 1.0, 'daqp', damping=1e-6, limits=limits,
                                             constraints=constraints or None)
                except mink.NoSolutionFound:
                    velocity = mink.solve_ik(configuration, task_list, 1.0, 'daqp', damping=1e-6, limits=limits[:1],
                                             constraints=constraints or None)
                if not np.isfinite(velocity).all() or float(np.max(np.abs(velocity))) < 1e-10:
                    break
                step = float(np.max(np.abs(velocity)))
                configuration.integrate_inplace(velocity * min(1.0, MAX_STEP_RAD / step), 1.0)
                if budgeted and time.perf_counter() - t0 > budget_s:
                    break
            u = coupling.u_project(configuration.q)
            u = np.clip(u, u_lo, u_hi)
            q_sol, _ = coupling.evaluate(u)
            return u, q_sol

        best = None

        def keep(u_sol, q_sol):
            nonlocal best
            d.qpos[:] = q_sol
            mujoco.mj_kinematics(m, d)
            max_pos = tip_error(d)
            self_cols = _self_collisions(m, d)
            score = (len(self_cols) > 0, max_pos)
            if best is None or score < best[0]:
                best = (score, u_sol, q_sol, self_cols)
            return max_pos <= position_tolerance and not self_cols

        # Restarts without collision limits first (fast, reaches targets that touch); the first runs to its iteration
        # cap, later ones within budget_s. Fingers left interpenetrating: one more solve from the best answer with
        # mink's finger-finger CollisionAvoidanceLimit.
        for idx, u_init in enumerate(candidates_u):
            if idx > 0 and (time.perf_counter() - t0) > budget_s:
                break
            if keep(*run(u_init, [bounds], idx > 0)):
                break
        if best[3] and pairs:
            avoid = mink.CollisionAvoidanceLimit(model, pairs, minimum_distance_from_collisions=0.0,
                                                 collision_detection_distance=0.01)
            keep(*run(best[1], [bounds, avoid], False))

        _, u_best, q_best, self_cols = best
        d.qpos[:] = q_best
        mujoco.mj_kinematics(m, d)

        per_tip = {}
        wrist_report = None
        max_pos_err = 0.0
        within = True
        for req_name, sname, sid, pos_t, quat_t, norm_t, naxis, _, is_wrist in tasks:
            p_base = d.site_xpos[sid].copy()
            q_base = np.empty(4, dtype=float)
            mujoco.mju_mat2Quat(q_base, d.site_xmat[sid])
            R_base = d.site_xmat[sid].reshape(3, 3)

            pos_err = float(np.linalg.norm(p_base - pos_t)) if pos_t is not None else None
            ori_err = float(np.linalg.norm(rotation_error(q_base, quat_t))) if quat_t is not None else None
            norm_err = None
            if norm_t is not None:
                n_cur = R_base @ naxis
                norm_err = float(math.acos(float(np.clip(n_cur @ norm_t, -1.0, 1.0))))

            if pos_err is not None:
                max_pos_err = max(max_pos_err, pos_err)
                if pos_err > position_tolerance:
                    within = False
            if ori_err is not None and ori_err > orientation_tolerance:
                within = False
            if norm_err is not None and norm_err > normal_tolerance:
                within = False

            p_out = self._base_to_world_pos(p_base) if frame == 'world' else p_base
            q_out = self._base_to_world_quat(q_base) if frame == 'world' else q_base
            entry = {
                'site': sname,
                'position_error_m': None if pos_err is None else round(pos_err, 6),
                'orientation_error_rad': None if ori_err is None else round(ori_err, 6),
                'normal_error_rad': None if norm_err is None else round(norm_err, 6),
                'achieved_position': [round(float(v), 6) for v in p_out],
                'achieved_quaternion': [round(float(v), 6) for v in _quat_wxyz_to_xyzw(q_out)],
            }
            if is_wrist:
                wrist_report = entry
            else:
                per_tip[req_name] = entry

        joints_out = {m.joint(jid).name: float(q_best[int(m.jnt_qposadr[jid])]) for jid in coupling.all_jids}
        coupled_jids = {j1 for j1, _, _ in coupling.equalities}
        coupled_out = {m.joint(jid).name: float(q_best[int(m.jnt_qposadr[jid])]) for jid in coupled_jids}
        actuators_out = {aname: float(u_best[col]) for col, aname in enumerate(act_names)}

        return {
            'frame': frame,
            'within_tolerance': bool(within),
            'max_position_error_m': round(max_pos_err, 6),
            'per_tip': per_tip,
            'wrist': wrist_report,
            'joints': joints_out,
            'actuators': actuators_out,
            'coupled_joints': coupled_out,
            'collision_free': len(self_cols) == 0,
            'self_collisions': self_cols,
            'scene_collisions': [],
            'time_ms': round((time.perf_counter() - t0) * 1000.0, 2),
        }


def solve_multi_tip(execution, instance, tip_targets, *, wrist=None, frame='base', seed=None,
                    max_joint_delta=None, scene_avoidance=False, ignore_bodies=None, **kwargs):
    """Worker-level helper: run MultiTipSolver on an active Execution's robot instance with live state + scene collision check."""
    from ars.base.sim.readback import body_poses, joint_positions

    binding = next((b for b in execution.model_bindings if b.instance == instance), None)
    if binding is None:
        raise ValueError('unknown robot instance: ' + instance)
    mount_pose = binding.mount_pose
    if binding.semantics.get('base', {}).get('kind') in ('dynamic_planar', 'physics', 'planar3'):
        with execution.read_state() as state:
            mount_pose = body_poses(state)[binding.base_body].tolist()

    solver = MultiTipSolver(binding.kinematic_xml, mount_pose=mount_pose, semantics=binding.semantics)
    m = solver.mjm
    qpos = m.qpos0.copy()
    with execution.read_state() as state:
        initial = joint_positions(state)
        for jname, gidx in (binding.coordinates or {}).items():
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                qpos[int(m.jnt_qposadr[jid])] = float(initial[gidx])
        if binding.semantics.get('base', {}).get('kind') == 'physics':
            from ars.base.contracts.world_frame import tcp_pose_in_base
            roots = np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
            if len(roots):
                adr = int(m.jnt_qposadr[roots[0]])
                chassis = tcp_pose_in_base(binding.mount_pose, body_poses(state)[binding.base_body])
                qpos[adr:adr + 7] = [*chassis[:3], chassis[6], *chassis[3:6]]

    res = solver.solve(
        tip_targets,
        wrist=wrist,
        frame=frame,
        base_qpos=qpos,
        seed=seed,
        max_joint_delta=max_joint_delta,
        **kwargs,
    )
    res['robot'] = instance

    if scene_avoidance:
        from ars.world.robots.ik.overlap import SceneOverlap
        if SceneOverlap.supported(execution):
            jnames = list(res['joints'])
            overlap = SceneOverlap(execution, binding, jnames)
            q_vec = [res['joints'][j] for j in jnames]
            hits = overlap.check_configuration(q_vec) or []
            ignore = set(ignore_bodies or ())
            if ignore:
                hits = [h for h in hits if h.get('scene_body') not in ignore and h.get('scene_body', '').split('/')[0] not in ignore]
            res['scene_collisions'] = hits[:12]
            if hits:
                res['collision_free'] = False
    return res

