# SPDX-License-Identifier: Apache-2.0
"""Read final applied loads; world-origin moments include every shape row."""
from dataclasses import dataclass
import numpy as np
import warp as wp


@dataclass(frozen=True)
class ContactReactions:
    sample_time: float
    dt: float
    shape_indices: np.ndarray
    body_indices: np.ndarray
    anchors: np.ndarray
    forces: np.ndarray
    origin_torques: np.ndarray
    valid: bool
    source: str = 'fba.final-applied-contact-rows'

    def body_impulses(self, body_count):
        result = np.zeros((body_count, 6), dtype=np.float64)
        moving = self.body_indices >= 0
        np.add.at(result[:, :3], self.body_indices[moving], self.forces[moving] * self.dt)
        np.add.at(result[:, 3:], self.body_indices[moving], self.origin_torques[moving] * self.dt)
        return result


def read_reactions(solver, *, dt, sample_time):
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(sample_time):
        raise ValueError('reaction sampling requires finite time and positive dt')
    empty = np.empty((0, 3), dtype=np.float64)
    if not solver._reaction_valid:
        return ContactReactions(sample_time, dt, np.empty(0, np.int32), np.empty(0, np.int32),
                                empty.copy(), empty.copy(), empty.copy(), False)
    if dt != solver._reaction_dt:
        raise ValueError('reaction dt differs from the completed substep')
    count = solver._contact_count
    if not count:
        return ContactReactions(sample_time, dt, np.empty(0, np.int32), np.empty(0, np.int32),
                                empty.copy(), empty.copy(), empty.copy(), True)
    rows = 3 if solver.friction else 1
    forces = solver._nsn_lam_apply_d
    if solver._rc_n and not solver._two_way:
        from ..kernels.core import compute_lam_apply_kernel
        forces = wp.empty(rows * count, dtype=wp.float64, device=solver._device)
        lam = solver._lam_coulomb_persistent_d if solver.friction else solver._lam_unilateral_persistent_d
        omega = solver._omega_coulomb_persistent_d if solver.friction else solver._omega_unilateral_persistent_d
        wp.launch(compute_lam_apply_kernel, rows * count,
                  inputs=[lam, omega, wp.float64(dt)],
                  outputs=[forces], device=solver._device)
    lam = forces.numpy()[:rows * count].reshape(count, rows).astype(np.float64)
    normal = solver._contact_normal_d.numpy()[:count].astype(np.float64)
    shape = solver._contact_shape_d.numpy()[:count].copy()
    anchors = solver._contact_world_anchor_d.numpy()[:count].astype(np.float64)
    load = -normal * lam[:, :1]
    if rows == 3:
        load -= solver._contact_tangent1_d.numpy()[:count] * lam[:, 1:2]
        load -= solver._contact_tangent2_d.numpy()[:count] * lam[:, 2:3]
    # Negative shape IDs are internal particle/particle rows, never external loads.
    external = shape >= 0
    shape, anchors, load = shape[external], anchors[external], load[external]
    bodies = solver.model.shape_body.numpy()[shape].copy()
    torque = np.cross(anchors, load)
    if not (np.isfinite(load).all() and np.isfinite(torque).all()):
        raise FloatingPointError('non-finite FBA contact reaction')
    return ContactReactions(sample_time, dt, shape, bodies, anchors, load, torque, True)
