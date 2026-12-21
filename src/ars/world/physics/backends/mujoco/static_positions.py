"""Live declared-static translation at the existing owner control boundary."""
import warp as wp
import newton
from ars.base.contracts.validate import vector
from ars.world.physics.backends.mujoco.bvh import refresh_body_bvh


class StaticPositions:
    def __init__(self, execution):
        self.execution = execution
        model = execution.model
        labels = list(model.shape_label)
        bodies = model.shape_body.numpy()
        poses = model.shape_transform.numpy()
        self.indices = {s.name:labels.index(s.name) for s in execution.config.statics
                        if s.name in labels and bodies[labels.index(s.name)] < 0}
        self.initial = {name:poses[index].tolist() for name,index in self.indices.items()}
        self.version = 0
        self.supported = (not execution.config.rods and execution.config.self_contact is None
            and all(getattr(e, 'supports_static_edits', True) for e in execution.effects))

    def snapshot(self):
        poses = self.execution.model.shape_transform.numpy()
        return {name:poses[index].tolist() for name,index in self.indices.items()}

    def _sync(self, index, pose):
        execution = self.execution
        execution.model.shape_transform[index:index+1].assign([pose])
        solver = getattr(execution.solver, 'rigid', execution.solver)
        if isinstance(solver, newton.solvers.SolverMuJoCo):
            solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
            # Newton's property update writes MJWarp buffers; the CPU model mirrors them on both devices (CPU physics
            # steps it; on CUDA readers such as ars.world.robots.ik.overlap collide on it). MuJoCo C's broadphase reads
            # the body trees, which keep the compiled geom bounds until refitted: unrefitted, a moved static collided
            # nowhere on CPU.
            solver.mj_model.geom_pos[:] = solver.mjw_model.geom_pos.numpy()[0]
            solver.mj_model.geom_quat[:] = solver.mjw_model.geom_quat.numpy()[0]
            # MuJoCo C skips geom_pos/geom_quat of a geom compiled in its body's frame (geom_sameframe 1 = static at the
            # origin, 3 = identity rotation), so a moved static stayed put. Clearing it is the documented safe direction
            # (https://mujoco.readthedocs.io/en/stable/programming/simulation.html#sichange); MJWarp never reads it.
            solver.mj_model.geom_sameframe[solver.mjc_geom_to_newton_shape.numpy()[0] == index] = 0
            refresh_body_bvh(solver.mj_model)
            if solver.use_mujoco_cpu:
                solver._mujoco.mj_forward(solver.mj_model, solver.mj_data)
        for owner in execution.effects:
            if hasattr(owner, 'sync_static_pose'):
                owner.sync_static_pose(index, pose)
        execution.invalidate_graph()
        wp.synchronize_device(execution.model.device)

    def set(self, entity, position):
        if not self.supported: raise ValueError('live static position is not validated for this backend combination')
        if entity not in self.indices: raise ValueError('unknown declared static object')
        position = vector(position, 3, 'static.position')
        old = self.snapshot()[entity]
        pose = list(position) + old[3:]
        try: self._sync(self.indices[entity], pose)
        except Exception:
            self._sync(self.indices[entity], old)
            raise
        self.version += 1
        return {'pose':self.snapshot()[entity], 'environment_version':self.version}

    def reset(self):
        current = self.snapshot()
        for name, pose in self.initial.items():
            if current[name] != pose: self._sync(self.indices[name], pose)
        self.version += 1
