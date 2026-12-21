"""COM Jacobians and their mobility-weighted columns from the rigid step, in world axes.

The weight is the matrix A the rigid step's own integrator inverts to turn the generalized forces of one step into a
velocity change, dv = h A^-1 f. A load returned as a force over the step (an impulse P = h f) therefore changes the
body velocity by J A^-1 J^T P, and a coupled solver that predicts the rigid response with the same A sees the
velocity the rigid step will reach. A is M for RK4, M + h B (joint and actuator damping B, integrated implicitly) for
Euler, and M - h dqfrc/dqvel (damping and actuator velocity gains) for implicitfast and implicit (the implicit
integrator's Coriolis derivative is left out, as in implicitfast). Using M alone overstates the mobility of a damped or
servo-held body by (M + h B)/M, a factor that changes with the step length: for a 0.12 kg slide with a kv = 30 N s/m
servo it is 2.1 at 240 Hz and 1.5 at 480 Hz, so the coupled contact response depended on dt.
"""
import numpy as np
import warp as wp


@wp.kernel
def _jacobian(mapping: wp.array2d[int], flags: wp.array[int], kinematic: int,
              ancestors: wp.array2d[int], root: wp.array[int], subtree: wp.array2d[wp.vec3],
              centres: wp.array2d[wp.vec3], axes: wp.array2d[wp.spatial_vector],
              jac: wp.array2d[wp.spatial_vector]):
    body, dof = wp.tid()
    b = mapping[0, body]
    if b >= 0 and ancestors[body, dof] != 0 and (flags[b] & kinematic) == 0:
        axis = axes[0, dof]
        w = wp.spatial_top(axis)
        v = wp.spatial_bottom(axis) + wp.cross(w, centres[0, body] - subtree[0, root[body]])
        jac[b, dof] = wp.spatial_vector(v, w)


@wp.kernel
def _weight(jac: wp.array2d[wp.spatial_vector], packed: wp.array2d[float], address: wp.array[int],
            tree: wp.array[int], starts: wp.array[int], sizes: wp.array[int], out: wp.array2d[wp.spatial_vector]):
    b, j = wp.tid()
    start = starts[tree[j]]
    n = sizes[tree[j]]
    offset = address[j] + (j - start) * n
    value = wp.spatial_vector()
    for k in range(n):
        value += packed[0, offset + k] * jac[b, start + k]
    out[b, j] = value


def _cpu_step_matrix_inverse(m, d, scratch):
    """A^-1 (dense, nv x nv) of the CPU MuJoCo integrator at the state in d (kinematics and M current)."""
    import mujoco
    mass = np.empty((m.nv, m.nv))
    mujoco.mj_fullM(m, d, mass)
    integrator = m.opt.integrator
    damped = bool(np.any(m.dof_damping > 0)) or bool(np.any(getattr(m, 'actuator_damping', np.zeros(1)) > 0))
    implicit = integrator in (mujoco.mjtIntegrator.mjINT_IMPLICITFAST, mujoco.mjtIntegrator.mjINT_IMPLICIT)
    euler = integrator == mujoco.mjtIntegrator.mjINT_EULER and damped and \
        not m.opt.disableflags & (mujoco.mjtDisableBit.mjDSBL_EULERDAMP | mujoco.mjtDisableBit.mjDSBL_DAMPER)
    if not (implicit or euler):
        return np.linalg.inv(mass)
    # The integrator factors A into qH; run it on a scratch copy and solve with that factor.
    mujoco.mj_copyData(scratch, m, d)
    mujoco.mj_forward(m, scratch)
    if implicit:
        saved = m.opt.integrator
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        try:
            mujoco.mj_implicit(m, scratch)
        finally:
            m.opt.integrator = saved
    else:
        mujoco.mj_Euler(m, scratch)
    scratch.qLD[:] = scratch.qH
    scratch.qLDiagInv[:] = scratch.qHDiagInv
    inverse = np.empty((m.nv, m.nv))
    mujoco.mj_solveM(m, scratch, inverse, np.eye(m.nv))
    return inverse


class EffectiveMasses:
    """Columns of J and J A^-1 at the body COM (A: the rigid integrator's step matrix, see the module docstring),
    refreshed from MuJoCo once per rigid step."""

    def __init__(self, rigid):
        import newton
        self.rigid = rigid
        self.kinematic = int(newton.BodyFlags.KINEMATIC)
        self.nv = rigid.mj_model.nv
        self.jac = wp.zeros((rigid.model.body_count, self.nv), dtype=wp.spatial_vector, device=rigid.model.device)
        self.weighted = wp.zeros_like(self.jac)
        self._scratch = None
        self._step = {}
        if not rigid.use_mujoco_cpu:
            m = rigid.mjw_model
            self.inverse = wp.empty((1, m.Minv_block_total), dtype=float, device=self.jac.device)

    def refresh(self, state=None):
        if not self.nv:
            return
        r = self.rigid
        if r.use_mujoco_cpu:
            import mujoco
            m, d = r.mj_model, r.mj_data
            if state is not None:
                r._update_mjc_data(d, r.model, state)
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                mujoco.mj_crb(m, d)
            jac = np.zeros((*self.jac.shape, 6))
            flags = r.model.body_flags.numpy()
            for body, b in enumerate(r.mjc_body_to_newton.numpy()[0]):
                if b < 0 or flags[b] & self.kinematic:
                    continue
                jp, jr = np.empty((3, m.nv)), np.empty((3, m.nv))
                mujoco.mj_jacBodyCom(m, d, jp, jr, body)
                jac[b] = np.concatenate((jp, jr)).T
            if self._scratch is None:
                self._scratch = mujoco.MjData(m)
            self.jac.assign(jac)
            self.weighted.assign(np.einsum('ij,bjk->bik', _cpu_step_matrix_inverse(m, d, self._scratch), jac))
        else:
            from mujoco_warp._src.smooth import inv_m
            self.jac.zero_()
            m, d = r.mjw_model, r.mjw_data
            if state is not None:
                from mujoco_warp._src import smooth
                r._update_mjc_data(d, r.model, state)
                smooth.kinematics(m, d)
                smooth.com_pos(m, d)
                smooth.crb(m, d)
                smooth.factor_m(m, d)
                smooth.transmission(m, d)
            wp.launch(_jacobian, (m.nbody, m.nv), [r.mjc_body_to_newton, r.model.body_flags, self.kinematic,
                      m.body_isdofancestor, m.body_rootid, d.subtree_com, d.xipos, d.cdof, self.jac], device=self.jac.device)
            factor = self._cuda_step_factor(m, d)
            if factor is None:
                inv_m(m, d, self.inverse)
            else:
                # inv_m solves with d's factor; hand it the step matrix's factor for this call.
                saved = d.qLD, d.qLDiagInv
                d.qLD, d.qLDiagInv = factor
                try:
                    inv_m(m, d, self.inverse)
                finally:
                    d.qLD, d.qLDiagInv = saved
            wp.launch(_weight, self.jac.shape, [self.jac, self.inverse, m.Minv_block_adr, m.dof_treeid,
                      m.tree_dofadr, m.tree_dofnum, self.weighted], device=self.jac.device)

    def _cuda_step_factor(self, m, d):
        """(L, D) factor of the MuJoCo-Warp step matrix A as the integrator builds it, or None when A is M."""
        from mujoco_warp._src import derivative, forward, smooth
        from mujoco_warp._src.types import DisableBit, IntegratorType
        integrator = int(m.opt.integrator)
        device = self.jac.device
        if integrator in (IntegratorType.IMPLICITFAST, IntegratorType.IMPLICIT):
            flags = DisableBit.ACTUATION | DisableBit.SPRING | DisableBit.DAMPER
            if (m.opt.disableflags & flags) == flags:
                return None
            A = self._buffer('A', (d.nworld, m.nC))
            derivative.deriv_smooth_vel(m, d, A)  # M - h dqfrc/dqvel
            if m.body_freeadr.size:
                # Free bodies keep M here; the integrator treats their gyroscopic term on its own.
                wp.launch(forward._implicit_free_body_reset_m(False), dim=(d.nworld, m.body_freeadr.size),
                          inputs=[m.body_dofadr, m.body_treeid, m.M_rownnz, m.M_rowadr, m.body_freeadr, d.M,
                                  d.tree_awake], outputs=[A], device=device)
        elif integrator == IntegratorType.EULER:
            if m.opt.disableflags & (DisableBit.EULERDAMP | DisableBit.DAMPER):
                return None
            damping = self._buffer('damping', (d.nworld, m.nv))
            wp.launch(forward._compute_damping_deriv(False), dim=(d.nworld, m.nv),
                      inputs=[m.jnt_actuatorid, m.dof_jntid, m.dof_treeid, m.dof_damping, m.dof_dampingpoly,
                              m.actuator_trntype, m.actuator_trnid, m.actuator_damping, m.actuator_dampingpoly,
                              m.actuator_gear, d.qvel, d.tree_awake], outputs=[damping], device=device)
            A = self._buffer('A', d.M.shape)
            wp.copy(A, d.M)
            wp.launch(forward._euler_damp_qfrc(False), dim=(d.nworld, m.nv),
                      inputs=[m.opt.timestep, m.dof_treeid, m.M_rownnz, m.M_rowadr, d.tree_awake, damping],
                      outputs=[A], device=device)
        else:
            return None
        L, D = self._buffer('L', d.qLD.shape), self._buffer('D', d.qLDiagInv.shape)
        x, y = self._buffer('x', (d.nworld, m.nv)), self._buffer('y', (d.nworld, m.nv))
        x.zero_()
        y.zero_()
        smooth.factor_solve_i(m, d, A, L, D, x, y, store_factor=True)
        return L, D

    def _buffer(self, name, shape):
        """Scratch array reused across refreshes (the model's sizes are fixed)."""
        shape = tuple(shape)
        a = self._step.get(name)
        if a is None or a.shape != shape:
            a = self._step[name] = wp.empty(shape, dtype=float, device=self.jac.device)
        return a
