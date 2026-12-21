"""Actuator-space coupling of a compiled MuJoCo hand (native `mjm`): maps selected actuator inputs to full qpos and
the chain-rule Jacobian dq/du across 1:1 servos, fixed/spatial tendons and joint equality couplings. Used by
multi_tip.MultiTipSolver, whose mink IK holds the coupled dofs with coupling_task."""
import math

import mujoco
import numpy as np


def ancestors(mjm, body_id):
    out = set()
    cur = int(body_id)
    while cur > 0:
        out.add(cur)
        cur = int(mjm.body_parentid[cur])
    return out


class CouplingMap:
    """Maps a selected actuator vector `u` to full MuJoCo `qpos` and exact chain-rule Jacobian `dq/du` (nv x nu)."""

    def __init__(self, mjm, actuator_ids, base_qpos):
        self.mjm = mjm
        self.actuator_ids = list(actuator_ids)
        self.base_qpos = np.array(base_qpos, dtype=float)
        self.nv = int(mjm.nv)
        self.nu = len(self.actuator_ids)

        self.u_lo = np.full(self.nu, -np.inf, dtype=float)
        self.u_hi = np.full(self.nu, np.inf, dtype=float)
        self.kinds = []
        self.all_jids = []
        driven_set = set()

        for col, aid in enumerate(self.actuator_ids):
            trn = int(mjm.actuator_trntype[aid])
            tid = int(mjm.actuator_trnid[aid, 0])
            gear = float(mjm.actuator_gear[aid, 0]) or 1.0
            if mjm.actuator_ctrllimited[aid]:
                lo, hi = float(mjm.actuator_ctrlrange[aid, 0]), float(mjm.actuator_ctrlrange[aid, 1])
            else:
                lo, hi = -np.inf, np.inf

            if trn == int(mujoco.mjtTrn.mjTRN_JOINT):
                jid = tid
                if mjm.jnt_limited[jid]:
                    jlo, jhi = float(mjm.jnt_range[jid, 0]), float(mjm.jnt_range[jid, 1])
                    glo, ghi = sorted((jlo * gear, jhi * gear))
                    lo, hi = max(lo, glo), min(hi, ghi)
                self.u_lo[col], self.u_hi[col] = lo, hi
                self.kinds.append(('joint', jid, gear))
                driven_set.add(jid)
                if jid not in self.all_jids:
                    self.all_jids.append(jid)
            elif trn == int(mujoco.mjtTrn.mjTRN_TENDON):
                adr = int(mjm.tendon_adr[tid])
                num = int(mjm.tendon_num[tid])
                wraps = [(int(mjm.wrap_type[w]), int(mjm.wrap_objid[w]), float(mjm.wrap_prm[w]))
                         for w in range(adr, adr + num)]
                if wraps and all(wt == int(mujoco.mjtWrap.mjWRAP_JOINT) for wt, _, _ in wraps):
                    members = [(oid, prm * gear) for _, oid, prm in wraps]  # actuator length = gear * tendon
                    tlo, thi = 0.0, 0.0
                    for jid, coef in members:
                        if mjm.jnt_limited[jid]:
                            a, b = sorted((float(mjm.jnt_range[jid, 0]) * coef, float(mjm.jnt_range[jid, 1]) * coef))
                            tlo += a
                            thi += b
                        else:
                            tlo, thi = -np.inf, np.inf
                            break
                    lo, hi = max(lo, tlo), min(hi, thi)
                    self.u_lo[col], self.u_hi[col] = lo, hi
                    self.kinds.append(('fixed_tendon', members))
                    for jid, _ in members:
                        driven_set.add(jid)
                        if jid not in self.all_jids:
                            self.all_jids.append(jid)
                else:
                    if not (math.isfinite(lo) and math.isfinite(hi)):
                        lo, hi = -1.0, 1.0
                    self.u_lo[col], self.u_hi[col] = lo, hi
                    knots_u, knots_q, moved_jids = self._calibrate_spatial_tendon(aid, lo, hi)
                    self.kinds.append(('spatial_tendon', knots_u, knots_q, moved_jids))
                    for jid in moved_jids:
                        driven_set.add(jid)
                        if jid not in self.all_jids:
                            self.all_jids.append(jid)
            else:
                self.u_lo[col], self.u_hi[col] = lo, hi
                self.kinds.append(('other',))

        # Collect active polynomial joint equalities: q[j1] = sum_k poly[k] * q[j2]^k
        self.equalities = []
        raw_eqs = []
        for ei in range(mjm.neq):
            if int(mjm.eq_type[ei]) != int(mujoco.mjtEq.mjEQ_JOINT):
                continue
            if not mjm.eq_active0[ei]:
                continue
            j1, j2 = int(mjm.eq_obj1id[ei]), int(mjm.eq_obj2id[ei])
            if j1 >= 0 and j2 >= 0:
                raw_eqs.append((j1, j2, np.array(mjm.eq_data[ei, :5], dtype=float)))
        known = set(driven_set)
        changed = True
        while changed:
            changed = False
            for j1, j2, poly in raw_eqs:
                if j2 in known and j1 not in known:
                    self.equalities.append((j1, j2, poly))
                    known.add(j1)
                    if j1 not in self.all_jids:
                        self.all_jids.append(j1)
                    changed = True

    def _calibrate_spatial_tendon(self, aid, lo, hi, n_knots=9):
        """Sweep one spatial tendon actuator quasi-statically with contacts off to obtain q(u)."""
        m = self.mjm
        d = mujoco.MjData(m)
        old_disable = int(m.opt.disableflags)
        old_grav = m.opt.gravity.copy()
        m.opt.disableflags = old_disable | int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        m.opt.gravity[:] = 0.0
        try:
            d.qpos[:] = self.base_qpos
            d.qvel[:] = 0.0
            mujoco.mj_forward(m, d)
            ctrl0 = np.zeros(m.nu)
            for a in range(m.nu):
                trn = int(m.actuator_trntype[a])
                tid = int(m.actuator_trnid[a, 0])
                if trn == int(mujoco.mjtTrn.mjTRN_JOINT):
                    ctrl0[a] = d.qpos[m.jnt_qposadr[tid]] * (m.actuator_gear[a, 0] or 1.0)
                elif trn == int(mujoco.mjtTrn.mjTRN_TENDON):
                    ctrl0[a] = d.ten_length[tid] * (m.actuator_gear[a, 0] or 1.0)
                elif m.actuator_ctrllimited[a]:
                    ctrl0[a] = 0.5 * (m.actuator_ctrlrange[a, 0] + m.actuator_ctrlrange[a, 1])
            knots_u = np.linspace(lo, hi, n_knots)
            snaps = []
            d.ctrl[:] = ctrl0
            d.ctrl[aid] = knots_u[0]
            for _ in range(120):
                mujoco.mj_step(m, d)
            snaps.append(d.qpos.copy())
            for u_val in knots_u[1:]:
                d.ctrl[aid] = u_val
                for _ in range(60):
                    mujoco.mj_step(m, d)
                snaps.append(d.qpos.copy())
            Q = np.array(snaps)
            moved = []
            for jid in range(m.njnt):
                if int(m.jnt_type[jid]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                    continue
                adr = int(m.jnt_qposadr[jid])
                if float(np.ptp(Q[:, adr])) > 5e-3:
                    moved.append(jid)
            knots_q = np.array([[Q[k, int(m.jnt_qposadr[j])] for j in moved] for k in range(n_knots)], dtype=float)
            return knots_u, knots_q, moved
        finally:
            m.opt.disableflags = old_disable
            m.opt.gravity[:] = old_grav

    def u_from_qpos(self, qpos):
        """Extract actuator vector u corresponding to a given qpos."""
        m = self.mjm
        u = np.zeros(self.nu, dtype=float)
        for col, kind in enumerate(self.kinds):
            tag = kind[0]
            if tag == 'joint':
                _, jid, gear = kind
                u[col] = float(qpos[int(m.jnt_qposadr[jid])]) * gear
            elif tag == 'fixed_tendon':
                _, members = kind
                u[col] = sum(float(qpos[int(m.jnt_qposadr[jid])]) * coef for jid, coef in members)
            elif tag == 'spatial_tendon':
                _, knots_u, knots_q, moved = kind
                if moved:
                    q_cur = np.array([float(qpos[int(m.jnt_qposadr[j])]) for j in moved], dtype=float)
                    dists = np.linalg.norm(knots_q - q_cur, axis=1)
                    u[col] = float(knots_u[int(np.argmin(dists))])
                else:
                    u[col] = 0.5 * (self.u_lo[col] + self.u_hi[col])
            else:
                u[col] = 0.0
        return np.clip(u, self.u_lo, self.u_hi)

    def evaluate(self, u):
        """Return (qpos, C) where C (nv x nu) = dq/du."""
        m = self.mjm
        qpos = self.base_qpos.copy()
        C = np.zeros((self.nv, self.nu), dtype=float)
        u = np.clip(np.asarray(u, dtype=float), self.u_lo, self.u_hi)

        for col, kind in enumerate(self.kinds):
            tag = kind[0]
            if tag == 'joint':
                _, jid, gear = kind
                qadr = int(m.jnt_qposadr[jid])
                dadr = int(m.jnt_dofadr[jid])
                q = u[col] / gear
                if m.jnt_limited[jid]:
                    q = float(np.clip(q, m.jnt_range[jid, 0], m.jnt_range[jid, 1]))
                qpos[qadr] = q
                C[dadr, col] = 1.0 / gear
            elif tag == 'fixed_tendon':
                _, members = kind
                rem = float(u[col])
                active = list(range(len(members)))
                q_vals = [0.0] * len(members)
                for _ in range(len(members) + 1):
                    if not active:
                        break
                    share = rem / len(active)
                    clamped_any = False
                    next_active = []
                    for idx in active:
                        jid, coef = members[idx]
                        qv = share / coef
                        if m.jnt_limited[jid]:
                            lo, hi = float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])
                            if qv < lo - 1e-12:
                                q_vals[idx] = lo
                                rem -= coef * lo
                                clamped_any = True
                                continue
                            if qv > hi + 1e-12:
                                q_vals[idx] = hi
                                rem -= coef * hi
                                clamped_any = True
                                continue
                        q_vals[idx] = qv
                        next_active.append(idx)
                    active = next_active
                    if not clamped_any:
                        break
                n_act = max(1, len(active))
                active_set = set(active)
                for idx, (jid, coef) in enumerate(members):
                    qadr = int(m.jnt_qposadr[jid])
                    dadr = int(m.jnt_dofadr[jid])
                    qpos[qadr] = q_vals[idx]
                    if idx in active_set:
                        C[dadr, col] = (1.0 / coef) / n_act
            elif tag == 'spatial_tendon':
                _, knots_u, knots_q, moved = kind
                if not moved:
                    continue
                val = float(u[col])
                idx = int(np.searchsorted(knots_u, val) - 1)
                idx = max(0, min(len(knots_u) - 2, idx))
                du = float(knots_u[idx + 1] - knots_u[idx])
                t = (val - float(knots_u[idx])) / du if abs(du) > 1e-12 else 0.0
                t = float(np.clip(t, 0.0, 1.0))
                for k, jid in enumerate(moved):
                    q0, q1 = float(knots_q[idx, k]), float(knots_q[idx + 1, k])
                    qadr = int(m.jnt_qposadr[jid])
                    dadr = int(m.jnt_dofadr[jid])
                    qpos[qadr] = q0 + t * (q1 - q0)
                    C[dadr, col] = (q1 - q0) / du if abs(du) > 1e-12 else 0.0

        for j1, j2, poly in self.equalities:
            q2 = float(qpos[int(m.jnt_qposadr[j2])])
            q1 = poly[0] + poly[1] * q2 + poly[2] * q2**2 + poly[3] * q2**3 + poly[4] * q2**4
            dq1_dq2 = poly[1] + 2 * poly[2] * q2 + 3 * poly[3] * q2**2 + 4 * poly[4] * q2**3
            if m.jnt_limited[j1]:
                lo, hi = float(m.jnt_range[j1, 0]), float(m.jnt_range[j1, 1])
                if q1 <= lo or q1 >= hi:
                    q1 = float(np.clip(q1, lo, hi))
                    dq1_dq2 = 0.0
            qpos[int(m.jnt_qposadr[j1])] = q1
            C[int(m.jnt_dofadr[j1]), :] = dq1_dq2 * C[int(m.jnt_dofadr[j2]), :]

        return qpos, C


    def u_project(self, qpos):
        """Actuator vector whose coupled configuration is nearest `qpos`: exact for servos and fixed tendons, the
        closest point on the calibrated polyline for spatial tendons."""
        m = self.mjm
        u = self.u_from_qpos(qpos)
        for col, kind in enumerate(self.kinds):
            if kind[0] != 'spatial_tendon' or not kind[3]:
                continue
            _, knots_u, knots_q, moved = kind
            q = np.array([float(qpos[int(m.jnt_qposadr[j])]) for j in moved])
            best = None
            for k in range(len(knots_u) - 1):
                seg = knots_q[k + 1] - knots_q[k]
                n2 = float(seg @ seg)
                t = 0.0 if n2 < 1e-18 else float(np.clip((q - knots_q[k]) @ seg / n2, 0.0, 1.0))
                dist = float(np.linalg.norm(knots_q[k] + t * seg - q))
                if best is None or dist < best[0]:
                    best = (dist, float(knots_u[k] + t * (knots_u[k + 1] - knots_u[k])))
            u[col] = best[1]
        return np.clip(u, self.u_lo, self.u_hi)

    def u_jacobian(self, qpos, C=None):
        """du/dq (nu x nv) of u_project at `qpos` (spatial tendons: the polyline tangent's pseudo-inverse); `C` is
        evaluate(u_project(qpos))[1] when the caller already has it."""
        m = self.mjm
        G = np.zeros((self.nu, self.nv))
        if C is None:
            _, C = self.evaluate(self.u_project(qpos))
        for col, kind in enumerate(self.kinds):
            if kind[0] == 'joint':
                G[col, int(m.jnt_dofadr[kind[1]])] = kind[2]
            elif kind[0] == 'fixed_tendon':
                for jid, coef in kind[1]:
                    G[col, int(m.jnt_dofadr[jid])] = coef
            elif kind[0] == 'spatial_tendon':
                dofs = [int(m.jnt_dofadr[j]) for j in kind[3]]
                t = C[dofs, col]
                n2 = float(t @ t)
                if n2 > 1e-18:
                    G[col, dofs] = t / n2
        return G

    def coupled_dofs(self):
        """Dofs whose value follows another coordinate (tendon members, equality followers): 1:1 servos excluded."""
        m = self.mjm
        dofs = []
        for kind in self.kinds:
            if kind[0] == 'fixed_tendon' and len(kind[1]) > 1:
                dofs += [int(m.jnt_dofadr[jid]) for jid, _ in kind[1]]
            elif kind[0] == 'spatial_tendon':
                dofs += [int(m.jnt_dofadr[j]) for j in kind[3]]
        dofs += [int(m.jnt_dofadr[j1]) for j1, _, _ in self.equalities]
        return sorted(set(dofs))


def coupling_task(mink, coupling, cost):
    """mink task holding the coupled dofs on the actuator manifold q = f(u(q)) (the thin adapter between mink's
    configuration-space IK and tendon/mimic/spatial-tendon hands): error q_c - f(u(q))_c, Jacobian (I - C G)_c."""
    dofs = coupling.coupled_dofs()
    adr = [_qadr(coupling.mjm, d) for d in dofs]
    memo = {}

    def at(q):
        # error and Jacobian are asked for several times per IK iteration at the same q: evaluate the coupling once
        key = q.tobytes()
        if memo.get('key') != key:
            target, C = coupling.evaluate(coupling.u_project(q))
            memo.update(key=key, error=q[adr] - target[adr],
                        jac=(np.eye(coupling.nv) - C @ coupling.u_jacobian(q, C))[dofs])
        return memo

    class CouplingTask(mink.Task):
        k = len(dofs)

        def compute_error(self, configuration):
            return at(configuration.q)['error'].copy()

        def compute_jacobian(self, configuration):
            return at(configuration.q)['jac'].copy()

    return CouplingTask(cost=np.full(len(dofs), float(cost))) if dofs else None


def _qadr(mjm, dof):
    """qpos address of a hinge/slide dof (coupled dofs are always 1-dof joints)."""
    return int(mjm.jnt_qposadr[int(mjm.dof_jntid[dof])])
