"""Reversible mixed-mode cohesive springs over a registered shell patch."""
import numpy as np

from ars.base.sim.cohesive import bilinear_damage
from ars.world.physics.effects.uipc.cohesive import CohesiveState


class RebondState(CohesiveState):
    def __init__(self, law, **geometry):
        super().__init__(**geometry)
        self.law = law
        if not law.initially_bonded:
            self.damage[self.detachable_mask] = 1.
            self._init_damage[:] = self.damage
        self.cycles = np.zeros(len(self.areas), dtype=np.int32)
        self.force_n = np.zeros(3)
        self.owner = np.full(len(self.areas), -1, dtype=np.int32)
        self.faces = np.zeros((len(self.areas), 3), dtype=np.int32)
        self.weights = np.zeros((len(self.areas), 3))
        self.height = np.zeros(len(self.areas))
        self.softening = np.zeros(len(self.areas))
        self.matches = [('owner', self.owner), ('faces', self.faces), ('weights', self.weights), ('height', self.height), ('softening', self.softening)]
        self.stiffness = self.areas * law.peel_n / (self.areas[self.detachable_mask].sum() * law.break_m * law.onset_ratio)

    def step(self, positions, *, host_pose=None, host_points=None, host_normals_world=None, engage=None):
        anchors, normals = self.host_world(host_pose, host_points, host_normals_world)
        delta = positions - anchors
        normal = (delta * normals).sum(axis=1)
        tangent = delta - normal[:, None] * normals
        opening = np.maximum(normal, 0.)
        law = self.law
        mixed = np.hypot(opening, np.linalg.norm(tangent, axis=1) * law.peel_n / law.shear_n)
        detach = self.detachable_mask & (self.damage == 0) & (mixed > law.break_m)
        if engage is None:
            engage = np.zeros_like(detach)
        self.damage[detach] = 1.
        self.damage[engage] = 0.
        self.was_peeled |= detach
        self.readhered[detach] = False
        self.readhered[engage] = self.was_peeled[engage]
        self.cycles[engage] += self.was_peeled[engage]
        if law.onset_ratio < 1.:
            np.maximum(self.softening, bilinear_damage(mixed, law.break_m * law.onset_ratio, law.break_m),
                       out=self.softening)
            self.softening[engage] = 0.
        k = (1. - self.softening) * self.stiffness * law.tack_retention ** self.cycles * (1. - self.damage)
        target = anchors + np.minimum(normal, 0.)[:, None] * normals
        force = k[:, None] * (positions - target)
        normal_force = (k * opening)[:, None] * normals
        self.force_n[:] = [np.linalg.norm(component.sum(axis=0)) for component in
                           (force, normal_force, k[:, None] * tangent)]
        return target, k, force, anchors

    def reset(self):
        super().reset()
        self.cycles.fill(0)
        self.force_n.fill(0)
        for name, arr in self.matches:
            arr.fill(-1 if name == 'owner' else 0)

    def restore_arrays(self, data):
        super().restore_arrays(data)
        self.cycles[:] = data['cycles']
        self.force_n[:] = data['force_n']
        for name, arr in self.matches:
            arr[:] = data[name]

    def metrics(self):
        return {**super().metrics(), 'bond_force_n': float(self.force_n[0]),
                'peel_force_n': float(self.force_n[1]), 'shear_force_n': float(self.force_n[2]),
                'rebond_cycles': float(self.cycles[self.detachable_mask].min())}

    def live_arrays(self):
        return super().live_arrays() + [('cycles', self.cycles), ('force_n', self.force_n)] + self.matches
