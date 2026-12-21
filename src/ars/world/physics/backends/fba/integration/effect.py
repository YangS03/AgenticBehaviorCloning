"""FBA as a physics effect (base.contracts.physics.effects.FBA): particle boundaries, the coupler's control clock and
graphs, the per-substep finite check and the checkpoint provider; material extensions plug in through
backends/fba/integration/extension.py (ExtendedFBA). The solver (SolverFBA, or FBACoupler when fba_coupling is set) stays
Execution.solver; the coupling runs inside its step."""
import warp as wp

from ars.base.contracts.physics.effects import FBA as INFO, PARTICLE_CONSTRAINTS, Effect, effect


@wp.kernel
def _flag_nonfinite(values: wp.array(dtype=wp.float32), slot: int, flags: wp.array(dtype=wp.int32)):
    if not wp.isfinite(values[wp.tid()]):
        flags[slot] = 1


class FBA(Effect):
    info = INFO
    extensions = ()  # ExtendedFBA: the FbaExtension instances that apply to the scene (backends/fba/integration/extension.py)
    checkpoint_particles = True
    _FINITE_FIELDS = ('particle_q', 'particle_qd', 'body_q', 'body_qd')

    def __init__(self, execution, extensions=()):
        self.execution = execution
        self.declared = tuple(extensions)  # the registry's extension classes (named in the checkpoint)
        self.coupler = execution.solver if execution.config.fba_coupling is not None else None
        self._finite = None
        # Held particles (particle constraints) follow FBA pin targets; their commit replaces the constraints' own.
        self.boundaries = None
        constraints = effect(execution, PARTICLE_CONSTRAINTS.name)
        if constraints is not None:
            from ars.world.physics.backends.fba.integration.boundaries import FBABoundaries
            self.boundaries = FBABoundaries(getattr(execution.solver, 'soft', execution.solver), constraints)
            if self.coupler is not None:
                self.coupler.boundaries = self.boundaries

    def before_control(self, state):
        if self.coupler is not None:
            self.coupler.begin_control()

    def before_substep(self, state, dt):
        if self.boundaries is not None:
            self.boundaries.before_substep(state, dt)

    def after_substep(self, state, dt):
        if self.boundaries is not None:
            self.boundaries.after_substep(state)
        self._check_finite(state)
        self.execution._check_capacity()

    def invalidate_graph(self):
        if self.coupler is not None:
            self.coupler.invalidate_graph()

    def checkpoint(self, execution, providers):
        from ars.world.physics.backends.fba.checkpoint import FBAHistory
        return FBAHistory(self.execution, self.boundaries, self.extensions, self.declared)

    def _check_finite(self, state):
        # One flag per field set on the device; a single 4-int readback replaces copying the four arrays to the host.
        if self._finite is None:
            self._finite = (wp.zeros(len(self._FINITE_FIELDS), dtype=wp.int32, device=self.execution.model.device), {})
        flags, views = self._finite
        flags.zero_()
        for slot, name in enumerate(self._FINITE_FIELDS):
            value = getattr(state, name, None)
            if value is None or not value.size:
                continue
            key = (name, value.ptr, value.size)
            view = views.get(key)
            if view is None:
                if getattr(value.dtype, '_wp_scalar_type_', value.dtype) is not wp.float32 or not value.is_contiguous:
                    raise TypeError(f'FBA state field {name} is not a contiguous float32 array')
                width = wp.types.type_size(value.dtype)
                view = wp.array(ptr=value.ptr, dtype=wp.float32, shape=(value.size * width,), device=value.device)
                view._ref = value
                if len(views) >= 16:
                    views.clear()
                views[key] = view
            wp.launch(_flag_nonfinite, dim=view.shape[0], inputs=[view, slot], outputs=[flags], device=value.device)
        bad = flags.numpy()
        for slot, name in enumerate(self._FINITE_FIELDS):
            if bad[slot]:
                raise FloatingPointError('FBA non-finite output: ' + name)


class ExtendedFBA(FBA):
    """FBA with the material extensions (FbaExtension) that apply to the scene, e.g. fill compaction; a separate class
    so scenes without any keep no per-control-step hook (Execution defers their device waits)."""

    def __init__(self, execution, extensions=()):
        super().__init__(execution, extensions)
        self.extensions = tuple(cls(execution) for cls in extensions if cls.applies(execution.config))

    def _soft(self):
        return getattr(self.execution.solver, 'soft', self.execution.solver)

    def before_control(self, state):
        super().before_control(state)
        for extension in self.extensions:
            extension.before_control(self._soft())

    def after_control(self, state, dt):
        for extension in self.extensions:
            extension.after_control(self._soft(), state, dt)

    def reset(self, states):
        for extension in self.extensions:
            extension.reset()

    def diagnostics(self):
        return {extension.name: extension.diagnostics() for extension in self.extensions}
