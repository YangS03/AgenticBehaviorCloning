"""Stable native constraint lifetimes for checkpoint-enabled Host boundaries."""
import numpy as np


class HostConstraintPool:
    def __init__(self, host):
        self.host = host
        self.slots = {}
        selections = sorted((s for s in host.sets if not s['fixed']), key=lambda s: (s['entity'], s['name']))
        for selection in selections:
            key = (selection['entity'], selection['name'])
            indices = tuple(map(int, selection['indices']))
            if key in self.slots or not indices or len(set(indices)) != len(indices):
                raise ValueError('invalid checkpoint Host constraint selection')
            constraints = []
            for node in indices:
                constraints.append(host.scene.create_deformable_node_position_constraint(
                    stiffness=0., damping=0., saturation=-1., node_index=node,
                    position=host.entry['rest'][node].tolist(), actor=host.entry['actor'].get_handle()))
            self.slots[key] = dict(indices=indices, constraints=tuple(constraints))

    def acquire(self, key, points):
        slot = self.slots[key]
        if key in self.host.pins or np.asarray(points).shape != (len(slot['indices']), 3):
            raise ValueError('invalid checkpoint Host pin activation')
        for constraint, point in zip(slot['constraints'], points, strict=True):
            constraint.set_target_position(point.tolist())
            constraint.update_old_target()
            constraint.set_stiffness(2000.)
            constraint.set_damping(10.)
        return list(slot['constraints'])

    def deactivate(self, key):
        for constraint in self.slots[key]['constraints']:
            constraint.set_stiffness(0.)
            constraint.set_damping(0.)

    def set_active(self, key, active):
        # Targets and their previous-stage values come from the native snapshot.
        for constraint in self.slots[key]['constraints']:
            constraint.set_stiffness(2000. if active else 0.)
            constraint.set_damping(10. if active else 0.)
