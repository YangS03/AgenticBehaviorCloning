"""Resolve the chassis-fixed effective axle of each roller at every physics substep."""
import numpy as np
import warp as wp

from ars.base.contracts.physics.effects import ROLLER_AXES, Effect
from ars.base.sim.solvers import mujoco_solver


@wp.kernel
def _axes(q: wp.array(dtype=float), address: wp.array(dtype=int), zero: wp.array(dtype=float),
          worlds: wp.array(dtype=int), rollers: wp.array(dtype=int), parallel: wp.array(dtype=wp.vec3),
          transverse: wp.array(dtype=wp.vec3), normal: wp.array(dtype=wp.vec3), result: wp.array2d(dtype=wp.vec3)):
    i = wp.tid()
    phase = q[address[i]] - zero[i]
    result[worlds[i], rollers[i]] = parallel[i] + wp.cos(phase)*transverse[i] - wp.sin(phase)*normal[i]


class RollerAxes(Effect):
    info = ROLLER_AXES

    def __init__(self, execution, drives):
        rigid = self.rigid = mujoco_solver(execution.solver)
        model = rigid.mj_model
        starts = execution.model.joint_q_start.numpy()
        mapping = rigid.mjc_jnt_to_newton_jnt.numpy()
        addr, zero, worlds, rollers, parallel, transverse, normal = [], [], [], [], [], [], []
        for drive in drives:
            b = drive.binding
            row = mapping[b.world_id] if mapping.ndim == 2 else mapping
            ids = {int(starts[n]):j for j,n in enumerate(row) if n >= 0}
            for name, roller in zip(drive.spin, drive.rollers):
                local = b.coordinates[name]
                hub, joint = ids[local], ids[b.coordinates[roller]]
                a, r = model.jnt_axis[[hub, joint]]
                along = a * (a @ r)
                addr.append(local)
                zero.append(model.qpos0[model.jnt_qposadr[hub]])
                worlds.append(b.world_id)
                rollers.append(joint)
                parallel.append(along)
                transverse.append(r-along)
                normal.append(np.cross(a,r))
        self.values = list(map(np.asarray, (addr,zero,worlds,rollers,parallel,transverse,normal)))
        self.device = execution.model.device
        self.count = len(addr)
        if not rigid.use_mujoco_cpu:
            axes = rigid.mjw_model.jnt_axis
            if axes.shape[0] < execution.model.world_count:
                rigid.mjw_model.jnt_axis = wp.array(np.repeat(axes.numpy(), execution.model.world_count, axis=0),
                                                     dtype=wp.vec3, device=self.device)
            self.args = [wp.array(v, dtype=t, device=self.device) for v,t in zip(self.values,
                         (int,float,int,int,wp.vec3,wp.vec3,wp.vec3))]

    def before_solve(self, state):
        self.update(state.joint_q)

    def update(self, q):
        if self.rigid.use_mujoco_cpu:
            addr, zero, _, joints, along, transverse, normal = self.values
            phase = (q.numpy()[addr] - zero)[:,None]
            self.rigid.mj_model.jnt_axis[joints] = along + np.cos(phase)*transverse - np.sin(phase)*normal
        else:
            wp.launch(_axes, self.count, inputs=[q, *self.args, self.rigid.mjw_model.jnt_axis], device=self.device)
