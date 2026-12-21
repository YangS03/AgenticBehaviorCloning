"""MuJoCo health metadata and last-substep contacts; no stepping or mutation."""
import numpy as np
from ars.base.contracts.physics.seam import MUJOCO_CAPACITY_BITS


class MuJoCoHealthSignals:
    def __init__(self, execution):
        self.execution = execution
        self.solver = (execution.solver.rigid if execution.config.one_way or execution.config.fba_coupling or execution.config.particles
                       else execution.solver)
        model = self.solver.mj_model
        self.geom_body = np.asarray(model.geom_bodyid)
        self.mjc_body_to_newton = self.solver.mjc_body_to_newton.numpy()[0].copy()
        self.iterations_cap = int(model.opt.iterations)
        self._limit_masks = None
        import mujoco
        dofs = self.solver.mjc_dof_to_newton_dof.numpy()[0]
        self.drives = []
        drive_joints = []
        for a in range(model.nu):
            kind, target = int(model.actuator_trntype[a]), int(model.actuator_trnid[a, 0])
            gear = float(model.actuator_gear[a, 0])
            if kind in (int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT)):
                joints, coefficients = [target], [gear]
            elif kind == int(mujoco.mjtTrn.mjTRN_TENDON):
                wraps = range(int(model.tendon_adr[target]), int(model.tendon_adr[target] + model.tendon_num[target]))
                if any(int(model.wrap_type[k]) != int(mujoco.mjtWrap.mjWRAP_JOINT) for k in wraps):
                    continue
                joints = [int(model.wrap_objid[k]) for k in wraps]
                coefficients = [gear * float(model.wrap_prm[k]) for k in wraps]
            else:
                continue
            if not all(model.jnt_limited[j] for j in joints):
                continue
            ranges = np.array([model.jnt_range[j] * c for j, c in zip(joints, coefficients)])
            lo, hi = ranges.min(axis=1).sum(), ranges.max(axis=1).sum()
            drive_joints.append(joints)
            self.drives.append((a, [(int(dofs[model.jnt_dofadr[j]]), c) for j, c in zip(joints, coefficients)], lo, hi))

        scalar = {j for j in range(model.njnt) if int(model.jnt_type[j]) in
                  (int(mujoco.mjtJoint.mjJNT_SLIDE), int(mujoco.mjtJoint.mjJNT_HINGE))}
        parents = {j: j for j in scalar}
        def find(j):
            while parents[j] != j:
                parents[j] = parents[parents[j]]
                j = parents[j]
            return j
        def body_path(body):
            path = []
            while body:
                path.append(body)
                body = int(model.body_parentid[body])
            return path + [0]
        for kind, obj1, obj2 in zip(model.eq_type, model.eq_obj1id, model.eq_obj2id):
            if int(kind) == int(mujoco.mjtEq.mjEQ_JOINT):
                group = {int(obj1), int(obj2)} & scalar
            elif int(kind) in (int(mujoco.mjtEq.mjEQ_CONNECT), int(mujoco.mjtEq.mjEQ_WELD)):
                left, right = body_path(int(obj1)), body_path(int(obj2))
                common = next(b for b in left if b in right)
                bodies = set(left[:left.index(common)] + right[:right.index(common)])
                group = {j for j in scalar if int(model.jnt_bodyid[j]) in bodies}
            else:
                continue
            if group:
                first = next(iter(group))
                for j in group:parents[find(j)] = find(first)
        actuated = {j for joints in drive_joints for j in joints}
        for i, joints in enumerate(drive_joints):
            groups = {find(j) for j in joints if j in scalar}
            coupled = [int(dofs[model.jnt_dofadr[j]]) for j in scalar - actuated
                       if model.jnt_limited[j] and find(j) in groups]
            self.drives[i] += (coupled,)

    def driven_limits(self, limits, q):
        """Limits toward which a fixed-gain actuator commands force at zero velocity."""
        s, m = self.solver, self.solver.mj_model
        ctrl = s.mj_data.ctrl if s.use_mujoco_cpu else s.mjw_data.ctrl.numpy()[0]
        # Per-table index arrays (the limit table is static): drives (A), their (drive, dof) pairs and the limit rows
        # of each pair's dof and of each drive's coupled dofs.
        if self._limit_masks is None or self._limit_masks[0] is not limits:
            rows = limits[:, 0]
            pairs = [(i, dof, coefficient) for i, (_, dofs, *_) in enumerate(self.drives) for dof, coefficient in dofs]
            pair_rows = np.array([rows == dof for _, dof, _ in pairs], bool).reshape(len(pairs), len(rows))
            self._limit_masks = (limits, np.array([a for a, *_ in self.drives], np.int64),
                                 np.array([lo for _, _, lo, _, _ in self.drives]), np.array([hi for _, _, _, hi, _ in self.drives]),
                                 np.array([i for i, _, _ in pairs], np.int64), np.array([c for _, _, c in pairs]),
                                 pair_rows, pair_rows.argmax(axis=1),
                                 np.array([np.isin(rows, coupled) for *_, coupled in self.drives], bool).reshape(len(self.drives), len(rows)))
        _, a, lo, hi, drive, coefficient, pair_rows, first_row, coupled = self._limit_masks
        biastype = m.actuator_biastype[a]
        fixed = (m.actuator_gaintype[a] == 0) & ((biastype == 0) | (biastype == 1))
        bias = np.where((biastype == 1)[:, None], m.actuator_biasprm[a, :2], 0.)
        force = m.actuator_gainprm[a, 0] * ctrl[a] + bias[:, 0]
        length = np.zeros(len(a))
        np.add.at(length, drive, coefficient * q[first_row])
        driven = coupled[fixed & (force + bias[:, 1] * length != 0)].any(axis=0)
        lower, upper = force + bias[:, 1] * lo, force + bias[:, 1] * hi
        stiff = bias[:, 1] < 0
        low = np.where(stiff, lower <= 0, lower < 0)[drive]
        high = np.where(stiff, upper >= 0, upper > 0)[drive]
        positive = coefficient > 0
        at_lower, at_upper = np.where(positive, low, high), np.where(positive, high, low)
        below, above = q < limits[:, 2], q > limits[:, 3]
        hit = pair_rows & ((below & at_lower[:, None]) | (above & at_upper[:, None]))
        return driven | hit[fixed[drive]].any(axis=0)

    def read(self):
        s = self.solver
        if not s.use_mujoco_cpu:
            d = s.mjw_data
            count, capacity = int(d.nacon.numpy()[0]), int(d.naconmax)
            n = min(count, capacity)
            # Whole-array copies, then host slices: a sliced warp view costs more than the few KB it saves.
            dist, geom = d.contact.dist.numpy()[:n], d.contact.geom.numpy()[:n]
            return (dist, geom, *self._bodies(geom), count, capacity, int(d.nefc.numpy().max()), int(d.njmax),
                    int(d.overflow.numpy()[0]) & MUJOCO_CAPACITY_BITS, int(d.solver_niter.numpy().max()))
        import mujoco
        d = s.mj_data
        n = int(d.ncon)
        warned = int(d.warning[mujoco.mjtWarning.mjWARN_CONTACTFULL].number)
        warned += int(d.warning[mujoco.mjtWarning.mjWARN_CNSTRFULL].number)
        return (d.contact.dist[:n], d.contact.geom[:n], *self._bodies(d.contact.geom[:n]), n, 0, int(d.nefc), 0,
                int(warned > 0), int(np.asarray(d.solver_niter).max()))

    def _bodies(self, geom):
        valid = (geom >= 0).all(axis=1)
        bodies = self.mjc_body_to_newton[self.geom_body[np.maximum(geom, 0)]]
        bodies[~valid] = -1
        return bodies[:, 0], bodies[:, 1]


def cloth_health(execution, points, bodies):
    end = execution.particle_spans[len(execution.config.cloths)-1][2]
    from ars.world.physics.probes.cloth.observation import contact_measurement
    from ars.world.physics.probes.cloth.intersection import cloth_hull_intersections
    depth = excess = 0.
    if execution.config.solver == 'fba' or execution.config.fba_coupling:
        _, depth, _, excess = contact_measurement(execution, 0, end, points)
    faces = execution.model.tri_indices.numpy().reshape(-1, 3)
    faces = faces[(faces < end).all(axis=1)]
    intersections = cloth_hull_intersections(execution, points, faces, bodies)
    return depth, excess, intersections
