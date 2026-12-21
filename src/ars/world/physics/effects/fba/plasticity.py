# SPDX-License-Identifier: Apache-2.0
"""Fill compaction plasticity of FBA tets (base.contracts.scene.deformables.SoftPlasticity), on the solver's existing
per-tet rest growth: the step projects each tet onto F G(a, n)^-1 with G = I - a n n^T (``control.tet_activations``
holds a, the solver's activation directions n) and its gauged Lame pair (``_tet_lame_d``). Nothing is refactored: the
stretch weight mu stays, only lambda ramps.

After every control step ``update`` returns each plastic tet to its yield surface: the compressive strain
1 - |F n| along n (the tet's softest axis, locked at its first yield) beyond yield_strain sets a to
hardening_ratio*(strain - yield_strain) when that is larger, up to max_compaction; stretch of the compacted length beyond
1 + fluff_yield lowers a by fluff_rate per unit of excess (re-fluffing). Before every control step ``apply`` writes n
and the densified lambda into the live solver arrays, which the solver rebuilds on a new dt or a checkpoint restore.
The first unloading leaves a dent. On later cycles the fill loosens with recovered volume, shared across the soft.
Newton checkpoints a. FBAHistory saves n and the volume turning point, phase and unloading time per fill (FillCompaction,
the FbaExtension of this effect)."""
import numpy as np
import warp as wp

from ars.world.physics.backends.fba.integration.extension import FbaExtension

# One row per plastic soft.
PARAMETERS = ('yield_strain', 'hardening_ratio', 'max_compaction', 'densification', 'densification_power',
              'fluff_yield', 'fluff_rate', 'cycle_rate')
_YIELDED = wp.constant(1.0e-4)  # an activation above it counts as yielded (direction locked)


@wp.kernel
def _update(q: wp.array(dtype=wp.vec3), tets: wp.array(dtype=wp.int32), rest_inv: wp.array(dtype=wp.mat33),
            material: wp.array(dtype=wp.int32), params: wp.array(dtype=wp.float32, ndim=2),
            activation: wp.array(dtype=wp.float32), direction: wp.array(dtype=wp.vec3),
            weights: wp.array(dtype=float), compression: wp.array(dtype=wp.int64)):
    t = wp.tid()
    m = material[t]
    if m < 0:
        return
    x0 = q[tets[4 * t]]
    F = wp.matrix_from_cols(q[tets[4 * t + 1]] - x0, q[tets[4 * t + 2]] - x0, q[tets[4 * t + 3]] - x0) * rest_inv[t]
    # Fixed-point sum keeps the volume reduction independent of GPU thread order.
    wp.atomic_add(compression, m, wp.int64(weights[t] * (1.0 - wp.determinant(F))))
    U = wp.mat33()
    sigma = wp.vec3()
    V = wp.mat33()
    wp.svd3(F, U, sigma, V)
    k = int(0)
    if sigma[1] < sigma[k]:
        k = 1
    if sigma[2] < sigma[k]:
        k = 2
    softest = wp.vec3(V[0, k], V[1, k], V[2, k])
    a = activation[t]
    n = direction[t]
    unyielded = a < _YIELDED
    if unyielded:
        n = softest
    stretch = wp.length(F * n)
    target = wp.clamp(params[m, 1] * (1.0 - stretch - params[m, 0]), 0.0, params[m, 2])
    if target > a:
        a = target
        if unyielded:
            direction[t] = softest
    elastic = stretch / wp.max(1.0 - a, 0.2)
    if a > _YIELDED and elastic > 1.0 + params[m, 5]:
        a = wp.max(0.0, a - params[m, 6] * (elastic - 1.0 - params[m, 5]))
    activation[t] = a


@wp.kernel
def _cycle(compression: wp.array(dtype=wp.int64), dt: float, history: wp.array(dtype=wp.vec3),
           recovered: wp.array(dtype=float)):
    m = wp.tid()
    h = history[m]
    strain = float(compression[m]) * 1.e-9
    extreme, phase, elapsed = h[0], h[1], h[2]
    release = float(0.)
    # Initial loading, first unloading, reloading, cyclic unloading.
    if phase == 0. or phase == 2.:
        extreme = wp.max(extreme, strain)
        # An impact rebounds while the box is still loading the fill. Arm the first
        # cycle only after a substantial fraction of the peak compression is relieved.
        reversal = wp.max(0.015, 0.25 * extreme) if phase == 0. else 0.015
        if extreme - strain > reversal:
            if phase == 2.:
                release = extreme - strain
            phase += 1.
            extreme = strain
    elif phase == 1. and elapsed < 0.2:
        # Let the first unloading transient pass before measuring a new squeeze.
        elapsed += dt
        extreme = strain
    else:
        if phase == 3.:
            release = wp.max(0., extreme - strain)
        extreme = wp.min(extreme, strain)
        # Ringing under a sustained load grows with the remaining compression.
        if strain - extreme > wp.max(0.015, 0.1 * extreme):
            phase = 2.
            extreme = strain
    history[m] = wp.vec3(extreme, phase, elapsed)
    recovered[m] = release


@wp.kernel
def _loosen(material: wp.array(dtype=wp.int32), params: wp.array(dtype=float, ndim=2),
            recovered: wp.array(dtype=float), activation: wp.array(dtype=float)):
    t = wp.tid()
    m = material[t]
    if m >= 0:
        activation[t] *= wp.exp(-params[m, 7] * recovered[m])


@wp.kernel
def _apply(activation: wp.array(dtype=wp.float32), material: wp.array(dtype=wp.int32),
           params: wp.array(dtype=wp.float32, ndim=2), base: wp.array(dtype=wp.vec2), lame: wp.array(dtype=wp.vec2)):
    t = wp.tid()
    m = material[t]
    if m < 0:
        return
    frac = wp.clamp(activation[t] / params[m, 2], 0.0, 1.0)
    b = base[t]
    lame[t] = wp.vec2(b[0], b[1] + params[m, 3] * b[0] * wp.pow(frac, params[m, 4]))


class CompactionPlasticity:
    """The plastic tets of one FBA execution: ``softs`` are the scene's SoftGrid rows and ``spans`` their particle
    spans (name, start, end); tets of softs without plasticity stay elastic."""

    def __init__(self, model, control, softs, spans):
        self.model, self.control = model, control
        device = model.device
        tets = model.tet_indices.numpy().reshape(-1, 4)
        material = np.full(len(tets), -1, dtype=np.int32)
        volumes = 1. / np.abs(np.linalg.det(model.tet_poses.numpy()))
        weights = np.zeros_like(volumes)
        rows = []
        bounds = {name: (start, end) for name, start, end in spans}
        for soft in softs:
            if soft.plasticity is None:
                continue
            start, end = bounds[soft.name]
            mask = (tets[:, 0] >= start) & (tets[:, 0] < end)
            material[mask] = len(rows)
            weights[mask] = volumes[mask] * (1.e9 / volumes[mask].sum())
            rows.append([float(getattr(soft.plasticity, key)) for key in PARAMETERS])
        if control.tet_activations is None or control.tet_activations.shape != (len(tets),):
            raise ValueError('FBA plasticity needs the control tet activations of every tet')
        self.count = int((material >= 0).sum())
        self.material = wp.array(material, dtype=wp.int32, device=device)
        self.params = wp.array(np.asarray(rows, dtype=np.float32), dtype=wp.float32, device=device)
        self.direction = wp.zeros(len(tets), dtype=wp.vec3, device=device)
        self.weights = wp.array(weights, dtype=float, device=device)
        self.compression = wp.zeros(len(rows), dtype=wp.int64, device=device)
        self.recovered = wp.zeros(len(rows), dtype=float, device=device)
        self.cycle = wp.zeros(len(rows), dtype=wp.vec3, device=device)
        self._base = None   # the solver's own gauged Lame pairs, read when it (re)builds them
        self._built = None  # the solver array they were read from

    def apply(self, solver):
        """Writes the directions and the densified Lame pairs into the solver's current arrays."""
        if solver._tet_activation_direction_d is None or solver._tet_lame_d is None:
            return  # not set up yet: the first step builds them, and every activation is still zero
        if solver._tet_lame_d is not self._built:
            self._built, self._base = solver._tet_lame_d, wp.clone(solver._tet_lame_d)
        wp.copy(solver._tet_activation_direction_d, self.direction)
        wp.launch(_apply, dim=self.direction.shape[0], inputs=[self.control.tet_activations, self.material, self.params,
                  self._base], outputs=[solver._tet_lame_d], device=self.model.device)

    def update(self, solver, state, dt):
        """Returns every plastic tet to its yield surface after a control step."""
        if solver._tet_rest_inv_d is None:
            return
        self.compression.zero_()
        wp.launch(_update, dim=self.direction.shape[0], inputs=[state.particle_q, solver._tet_indices_d,
                  solver._tet_rest_inv_d, self.material, self.params],
                  outputs=[self.control.tet_activations, self.direction, self.weights, self.compression], device=self.model.device)
        wp.launch(_cycle, dim=len(self.cycle), inputs=[self.compression, dt, self.cycle],
                  outputs=[self.recovered], device=self.model.device)
        wp.launch(_loosen, dim=len(self.direction), inputs=[self.material, self.params, self.recovered,
                  self.control.tet_activations], device=self.model.device)

    def reset(self):
        self.cycle.zero_()
        self.direction.zero_()
        self.control.tet_activations.zero_()

    def readout(self):
        """Mean and largest compaction of the plastic tets (host floats)."""
        a = self.control.tet_activations.numpy()[self.material.numpy() >= 0]
        return dict(tets=self.count, mean_compaction=float(a.mean()) if a.size else 0., max_compaction=float(a.max()) if a.size else 0.)


class FillCompaction(FbaExtension):
    """Fill compaction as an FBA material extension (backends/fba/integration/extension.py): applies to a scene whose softs declare
    plasticity; its history is the locked directions and the volume turning points (CompactionPlasticity)."""
    name = 'plasticity'

    @classmethod
    def applies(cls, config):
        return any(s.plasticity is not None for s in config.softs)

    def __init__(self, execution):
        self.execution = execution
        self.model = CompactionPlasticity(execution.model, execution.control, execution.config.softs,
                                          execution.particle_spans)

    def before_control(self, soft):
        self.model.apply(soft)

    def after_control(self, soft, state, dt):
        self.model.update(soft, state, dt)

    def reset(self):
        self.model.reset()

    def diagnostics(self):
        return self.model.readout()

    def history(self):
        return dict(direction=self.model.direction, cycle=self.model.cycle)

    def validate_history(self, arrays):
        if np.any(np.abs(np.linalg.norm(arrays['direction'], axis=1) - .5) > .5 + 1e-4):
            raise ValueError('invalid FBA plasticity direction')
