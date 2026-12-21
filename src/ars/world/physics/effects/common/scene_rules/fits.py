"""Force-threshold fits of the behaviour sidecar (base.contracts.scene.behavior.Fit) at run time.

Once per control step, after the behaviour script: an attached fit (its weld on) reads the weld's constraint force
on body2 and lets go when it holds body2 against a pull of at least pull_force out along -axis; a detached fit reads
the contact forces between body1 and body2 and switches the weld on when body2 sits within the tolerances of the
weld pose and the contacts push it in along axis with at least insert_force. Forces come from the last substep of the
step, read through the solver probes (probes.contact_forces, probes.constraint_forces). The counts, latest steps
and forces are a checkpointed array (SceneRules.arrays 'behavior.fits').
"""
import math

import numpy as np

from ars.base.contracts.scene.rules import resolve
from ars.world.physics.probes.constraint_forces import weld_force
from ars.world.physics.probes.contact_forces import body_contact_forces

# Columns of FitRules.log.
ATTACHES, DETACHES, ATTACH_STEP, DETACH_STEP, INSERT_FORCE, PULL_FORCE = range(6)


def _rotate(q, v):
    u, w = np.asarray(q[:3], dtype=np.float64), float(q[3])
    v = np.asarray(v, dtype=np.float64)
    return 2 * np.dot(u, v) * u + (w * w - np.dot(u, u)) * v + 2 * w * np.cross(u, v)


def _multiply(a, b):
    x, y, z, w = a
    X, Y, Z, W = b
    return np.array((w*X+x*W+y*Z-z*Y, w*Y-x*Z+y*W+z*X, w*Z+x*Y-y*X+z*W, w*W-x*X-y*Y-z*Z))


def _inverse(q):
    return np.array((-q[0], -q[1], -q[2], q[3]))


def relative(poses, parent, child):
    """(position, xyzw) of body `child` in body `parent` (-1: world) for rows (px, py, pz, qx, qy, qz, qw)."""
    p, q = poses[child, :3].astype(np.float64), poses[child, 3:].astype(np.float64)
    if parent < 0:
        return p, q
    inverse = _inverse(poses[parent, 3:].astype(np.float64))
    return _rotate(inverse, p - poses[parent, :3]), _multiply(inverse, q)


class FitRules:
    def __init__(self, model, solver, spec, eq):
        self.model, self.solver, self.rows = model, solver, spec.fits
        constraints = {c.id: c for c in spec.constraints}
        poses = model.body_q.numpy()
        self.pairs, self.poses, self.eq = [], [], []
        for fit in self.rows:
            c = constraints[fit.constraint]
            b1 = -1 if c.body1 == 'world' else resolve(model.body_label, c.body1)
            b2 = resolve(model.body_label, c.body2)
            self.pairs.append((b1, b2))
            self.poses.append((np.asarray(c.relpose[:3]), np.asarray(c.relpose[3:])) if c.relpose else relative(poses, b1, b2))
            self.eq.append(np.asarray(eq[c.id]))
        self.log = np.zeros((len(self.rows), 6), dtype=np.float64)

    def reset(self):
        self.log[:] = 0.

    # ------------------------------------------------------------------ measurement
    def contact_forces(self):
        """[(body a, body b, world force on b)] of the last solved contacts (probes.contact_forces)."""
        return body_contact_forces(self.solver, self.model)

    def weld_force(self, eq):
        """World force the weld of MuJoCo equality `eq` puts on its body2 (probes.constraint_forces)."""
        return weld_force(self.solver, eq)

    # ------------------------------------------------------------------ rule
    def update(self, state, step, view):
        """[(MuJoCo equality indices, on)] to switch after this control step; updates `view` and the log."""
        poses, contacts, changes = state.body_q.numpy(), None, []
        for i, fit in enumerate(self.rows):
            b1, b2 = self.pairs[i]
            axis = _rotate(poses[b1, 3:], fit.axis) if b1 >= 0 else np.asarray(fit.axis)
            if view[fit.state] > .5:
                pull = float(self.weld_force(self.eq[i]) @ axis)
                if pull >= fit.pull_force:
                    view[fit.state] = 0.
                    self.log[i, [DETACHES, DETACH_STEP, PULL_FORCE]] = (self.log[i, DETACHES] + 1, step, pull)
                    changes.append((self.eq[i], False))
                continue
            p, q = relative(poses, b1, b2)
            seat_p, seat_q = self.poses[i]
            angle = 2 * math.acos(min(1., abs(float(np.dot(q, seat_q)))))
            if np.linalg.norm(p - seat_p) > fit.position_tolerance or angle > fit.angle_tolerance:
                continue
            if contacts is None:
                contacts = self.contact_forces()
            on_b2 = sum((f if (a, b) == (b1, b2) else -f for a, b, f in contacts if {a, b} == {b1, b2}), np.zeros(3))
            insert = -float(on_b2 @ axis)
            if insert >= fit.insert_force:
                view[fit.state] = 1.
                self.log[i, [ATTACHES, ATTACH_STEP, INSERT_FORCE]] = (self.log[i, ATTACHES] + 1, step, insert)
                changes.append((self.eq[i], True))
        return changes

    def events(self):
        out = []
        for fit, row in zip(self.rows, self.log):
            if row[ATTACHES]:out.append(dict(rule_id=fit.id + '/attach', step=int(row[ATTACH_STEP])))
            if row[DETACHES]:out.append(dict(rule_id=fit.id + '/detach', step=int(row[DETACH_STEP])))
        return out

    def states(self):
        return {name: float(value) for fit, row in zip(self.rows, self.log)
                for name, value in zip(fit.metrics(), (row[INSERT_FORCE], row[PULL_FORCE], row[ATTACHES], row[DETACHES]))}
