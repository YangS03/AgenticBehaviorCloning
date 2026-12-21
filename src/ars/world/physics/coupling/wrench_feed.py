"""WrenchFeed: the one path by which a deformable or particle backend returns its contact load to rigid bodies.

A feed belongs to one wrench pairing (base.contracts.physics.coupling.WRENCH_PAIRINGS: producer backend, rigid
backend, owner, timing). The producer writes the feed; the rigid backend sees only State.body_f; neither imports the
other. Several feeds may load the same body in one scene: each adds its own row to body_f.

Rows are spatial vectors (force, torque) in world axes, N and N m, the torque about the body's centre of mass. An
origin_mode feed takes the torque about the world origin, moves it to the body's current centre when staged and
records the impulse it applied (applied_impulse).

Timing (pairing.timing), with the step on which a load acts:
- 'held': the producer computes the wrench for the coming interval and assign()s it; every stage() adds it to body_f
  until the next assign(). Any lag is the producer's own schedule (the pairing's `lag`).
- 'same_step': the producer gathers impulses before the rigid solve; stage() applies and clears them for that solve.
- 'next_step': the producer add()s contact impulses while rigid step k runs; the stage() that opens step k+1 turns
  their sum into impulse / dt, adds it to body_f, keeps it in `array` (the wrench of the current step) and clears the
  sum. A load gathered over step k acts over step k+1: one rigid step late (Newton's two-way MPM pattern).

Determinism: add() sums rows per body in a fixed order (CHUNK-row partial sums, then the chunks in order; no float
atomics), so a run repeats bit for bit; state_arrays() are all the feed carries from one step to the next, and
restoring them continues a run exactly.

"""
import numpy as np
import warp as wp

from ars.base.contracts.physics.coupling import TIMINGS

# Rows summed by one thread of the first reduction pass.
CHUNK = wp.constant(256)


@wp.kernel
def add_body_wrench(source: wp.array(dtype=wp.spatial_vector), body_f: wp.array(dtype=wp.spatial_vector)):
    # One thread per body: the staged wrench goes on top of what the step has already put in State.body_f.
    body = wp.tid()
    body_f[body] = body_f[body] + source[body]


@wp.kernel
def _add_origin_wrench(wrench: wp.array(dtype=wp.spatial_vector), body_q: wp.array(dtype=wp.transform),
                       body_com: wp.array(dtype=wp.vec3), body_f: wp.array(dtype=wp.spatial_vector),
                       applied: wp.array(dtype=wp.spatial_vector), dt: float):
    i = wp.tid()
    force = wp.spatial_top(wrench[i])
    torque = wp.spatial_bottom(wrench[i])
    centre = wp.transform_point(body_q[i], body_com[i])
    body_f[i] = body_f[i] + wp.spatial_vector(force, torque - wp.cross(centre, force))
    applied[i] = applied[i] + wrench[i] * dt


@wp.kernel
def _commit_impulse(dt: float, impulse: wp.array(dtype=wp.spatial_vector), force: wp.array(dtype=wp.spatial_vector),
                    body_f: wp.array(dtype=wp.spatial_vector)):
    b = wp.tid()
    f = impulse[b] / dt
    force[b] = f
    body_f[b] = body_f[b] + f
    impulse[b] = wp.spatial_vector()


@wp.kernel
def _partial_sums(body: wp.array(dtype=int), linear: wp.array(dtype=wp.vec3), angular: wp.array(dtype=wp.vec3),
                  bodies: wp.array(dtype=int), count: int, partial: wp.array2d(dtype=wp.spatial_vector)):
    k, c = wp.tid()
    b = bodies[k]
    total = wp.spatial_vector()
    for i in range(c * CHUNK, wp.min((c + 1) * CHUNK, count)):
        if body[i] == b:
            total += wp.spatial_vector(linear[i], angular[i])
    partial[k, c] = total


@wp.kernel
def _add_sums(partial: wp.array2d(dtype=wp.spatial_vector), bodies: wp.array(dtype=int),
              impulse: wp.array(dtype=wp.spatial_vector)):
    k = wp.tid()
    total = wp.spatial_vector()
    for c in range(partial.shape[1]):
        total += partial[k, c]
    impulse[bodies[k]] = impulse[bodies[k]] + total


class WrenchFeed:
    """The per-body load one producer backend returns to the rigid bodies (see the module docstring).

    pairing: a base.contracts.physics.coupling.WrenchPairing. bodies (impulse feeds): the bodies add() may load,
    the only rows its reduction visits. Fields: `array` the wrench staged on body_f, `impulse` the sum add() gathered since the last stage (impulse feeds only), `applied_impulse` the
    impulse an origin_mode feed applied since its owner last cleared it."""

    def __init__(self, model, pairing, *, origin_mode=False, bodies=()):
        if pairing.timing not in TIMINGS:
            raise ValueError(f'wrench feed: timing {pairing.timing!r} not in {TIMINGS}')
        accumulates = pairing.timing in ('same_step', 'next_step')
        if accumulates and origin_mode:
            raise ValueError('wrench feed: an impulse feed sums COM impulses; origin_mode is for held feeds')
        self.model, self.pairing, self.origin_mode, self.device = model, pairing, origin_mode, model.device
        self.array = wp.zeros(int(model.body_count), dtype=wp.spatial_vector, device=self.device)
        self.applied_impulse = wp.zeros_like(self.array) if origin_mode else None
        self.impulse = wp.zeros_like(self.array) if accumulates else None
        self.bodies = (wp.array(sorted(set(int(b) for b in bodies if b >= 0)) or [0], dtype=int, device=self.device)
                       if accumulates else None)
        self._partials = {}

    # ---- producer side
    def assign(self, wrench):
        """held: the wrench (numpy [body_count, 6], float32) every stage() adds until the next assign()."""
        self.array.assign(wrench)

    def add(self, body, linear, angular, count=None):
        """Adds `count` rows (body index or -1, linear impulse N s, angular impulse N m s about the body's
        centre of mass, world axes) to the per-body sum in a fixed order."""
        count = len(body) if count is None else count
        chunks = max(1, (count + CHUNK - 1) // CHUNK)
        partial = self._partials.get(chunks)
        if partial is None:
            partial = self._partials[chunks] = wp.zeros((len(self.bodies), chunks), dtype=wp.spatial_vector,
                                                        device=self.device)
        wp.launch(_partial_sums, (len(self.bodies), chunks), [body, linear, angular, self.bodies, count, partial],
                  device=self.device)
        wp.launch(_add_sums, len(self.bodies), [partial, self.bodies, self.impulse], device=self.device)

    def rigid_prediction(self, rigid):
        from .rigid_prediction import RigidPrediction
        return RigidPrediction(rigid)

    def effective_masses(self, rigid):
        from .effective_masses import EffectiveMasses
        return EffectiveMasses(rigid)

    # ---- rigid side
    def stage(self, state, dt):
        """Adds the feed's wrench for the interval of length dt that starts now to state.body_f (a kernel on fixed
        buffers, so it may run inside a captured CUDA graph). Impulse feeds retire the sum here."""
        if state.body_f is None:
            return
        n = self.array.shape[0]
        if self.impulse is not None:
            wp.launch(_commit_impulse, n, [dt, self.impulse, self.array, state.body_f], device=self.device)
        elif self.origin_mode:
            wp.launch(_add_origin_wrench, dim=n, inputs=[self.array, state.body_q, self.model.body_com, state.body_f,
                                                         self.applied_impulse, float(dt)], device=self.device)
        else:
            wp.launch(add_body_wrench, dim=n, inputs=[self.array, state.body_f], device=self.device)

    # ---- state
    def reset(self):
        for array in self.state_arrays().values():
            array.zero_()

    def state_arrays(self):
        """{name: wp.array} the feed carries from one step to the next (its checkpoint fields)."""
        arrays = dict(array=self.array, impulse=self.impulse, applied_impulse=self.applied_impulse)
        return {k: v for k, v in arrays.items() if v is not None}

    def forces(self):
        """{body label: [fx, fy, fz]} (N, world) of the wrench staged in the current step, nonzero rows of the
        feed's bodies (all bodies for a held feed)."""
        rows = self.array.numpy()
        bodies = self.bodies.numpy() if self.bodies is not None else range(len(rows))
        return {self.model.body_label[b]: [float(v) for v in rows[b, :3]] for b in bodies
                if b < len(rows) and np.any(rows[b, :3])}
