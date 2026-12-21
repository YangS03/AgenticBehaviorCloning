"""FBA cache/target adaptation; core retains boundary state and interpolation."""
import numpy as np
import warp as wp
from newton import ModelFlags


@wp.kernel
def _commit(held: wp.array[wp.int32], count: wp.array[wp.int32], target: wp.array[wp.vec3],
            velocity: wp.array[wp.vec3], q: wp.array[wp.vec3], qd: wp.array[wp.vec3]):
    i = wp.tid()
    if i < count[0]:
        p = held[i]
        q[p] = target[p]
        qd[p] = velocity[p]


class FBABoundaries:
    def __init__(self, solver, constraints):
        self.solver, self.constraints = solver, constraints
        self.targets = wp.clone(solver.model.particle_q)
        self.velocities = wp.zeros_like(self.targets)
        self.mass = solver.model.particle_mass.numpy().copy()
        self.inv_mass = solver.model.particle_inv_mass.numpy().copy()

    def before_substep(self, state, dt):
        mass, inverse = self.solver.model.particle_mass.numpy(), self.solver.model.particle_inv_mass.numpy()
        if not np.array_equal(mass,self.mass) or not np.array_equal(inverse,self.inv_mass):
            self.solver.notify_model_changed(ModelFlags.SHAPE_PROPERTIES)
            self.mass, self.inv_mass = mass.copy(), inverse.copy()
        self.solver.prepare(dt)
        wp.copy(self.targets,state.particle_q)
        self.velocities.zero_()
        self.constraints.write_targets(self.targets,self.velocities,dt)
        self.solver.set_pin_targets(self.targets)

    def after_substep(self, state):
        for slot in self.constraints.slots.values():
            wp.launch(_commit, len(slot['indices']),
                      inputs=[slot['held'],slot['count'],self.targets,self.velocities],
                      outputs=[state.particle_q,state.particle_qd],device=self.solver.model.device)
