"""Particle coupler (namespace `particle_solver`): the particle solver's carried state (PBF, Newton implicit MPM, or
a composite of both) and the two-way wrench feed. The rigid half is the `mujoco` provider on the coupler's rigid
solver and the particle positions/velocities are Newton State fields of the `native` provider (world.physics.core.registry
registers all three).

Each adapter names its carried arrays (checkpoint_arrays): PBF keeps the substep collider poses, densities and
container measures; MPM keeps its particle history (elastic strain, plastic volume ratio, stress warm start, velocity
gradient), the last collider poses, the keyed contact-impulse and grid warm starts and the sparse-grid status words.
A composite namespaces each stage's arrays under `<solver>.<name>` and shares the coupler's two-way wrench feed arrays.
Per-substep scratch (hash grid, MPM scratchpad, contact rows) is rebuilt from these before it is read.
"""
import hashlib
import inspect
from pathlib import Path

from ars.base.sim.checkpoint.composer import ArrayProvider
from ars.world.physics.coupling import wrench_feed
from ars.world.physics.core.particles.coupling import CompositeParticleSolver, ParticleCoupler

GUARD = 'particles.control_boundary.v1'
# Backend modules whose state meaning this file pins (pin-coverage test, tests/unit/test_checkpoint_providers.py).
PINNED = frozenset({'ars.world.physics.core.particles'})
_OWN = ('coupling.py', 'emitters.py', 'emitter_ledger.py', 'measures.py', 'geometry.py', 'support.py')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ParticleSolverCheckpoint(ArrayProvider):
    namespace = 'particle_solver'
    version = 'ars.particle-solver-checkpoint.v1'
    admission_guards = (GUARD,)

    def __init__(self, execution):
        self.e = execution
        self.owner = owner = execution.solver
        if type(owner) is not ParticleCoupler:
            raise ValueError('unexpected particle coupler owner')
        self.adapter = owner.pbf
        root = Path(inspect.getfile(ParticleCoupler)).parent
        sources = {name: _sha(root / name) for name in _OWN}
        sources['wrench_feed'] = _sha(wrench_feed.__file__)
        if owner.prediction is not None:
            sources['rigid_prediction'] = _sha(inspect.getfile(type(owner.prediction)))
        if getattr(self.adapter, 'shell', None) is not None:
            sources['shell'] = _sha(inspect.getfile(type(self.adapter.shell)))
        if getattr(self.adapter, 'shell_collider', None) is not None:
            sources['shell_collider'] = _sha(inspect.getfile(type(self.adapter.shell_collider)))
        if owner.surface_fluids is not None:  # the effect names its own sources
            sources.update({f'surface_fluid.{role}': sha for role, sha in owner.surface_fluids.sources().items()})
        if getattr(owner, 'lifecycle', None) is not None:
            sources.update({f'lifecycle.{role}': sha for role, sha in owner.lifecycle.sources().items()})
        is_composite = isinstance(self.adapter, CompositeParticleSolver)
        if is_composite:
            sources['adapter'] = _sha(inspect.getfile(type(self.adapter)))
            if self.adapter.boundary_exchange is not None:
                sources['boundary_exchange'] = _sha(inspect.getfile(type(self.adapter.boundary_exchange)))
            for name, stage, _ in self.adapter.stages:
                sources[f'adapter.{name}'] = _sha(inspect.getfile(type(stage)))
                if getattr(stage, 'shell', None) is not None:
                    sources['shell'] = _sha(inspect.getfile(type(stage.shell)))
                if getattr(stage, 'shell_collider', None) is not None:
                    sources['shell_collider'] = _sha(inspect.getfile(type(stage.shell_collider)))
                mpm = getattr(stage, 'mpm', None)
                if mpm is not None:
                    sources['newton_mpm'] = _sha(inspect.getfile(type(mpm)))
            stage_substeps = {name: inner for name, _, inner in self.adapter.stages}
            self.fixed = dict(guard=GUARD, adapter=type(self.adapter).__name__, sources=sources,
                              inner_substeps=owner.inner_substeps, stage_substeps=stage_substeps,
                              two_way=owner.feed is not None,
                              spans=[list(s) for s in self.adapter.spans])
            self.stage_owners = tuple(stage for _, stage, _ in self.adapter.stages)
            has_history = any(hasattr(stage, 'history') for stage in self.stage_owners)
        else:
            sources['adapter'] = _sha(inspect.getfile(type(self.adapter)))
            # The MPM adapter's carried state is Newton's implicit MPM history: pin the solver source that defines it.
            mpm = getattr(self.adapter, 'mpm', None)
            if mpm is not None:
                sources['newton_mpm'] = _sha(inspect.getfile(type(mpm)))
            self.fixed = dict(guard=GUARD, adapter=type(self.adapter).__name__, sources=sources,
                              inner_substeps=owner.inner_substeps, two_way=owner.feed is not None,
                              spans=[list(s) for s in self.adapter.spans])
            self.stage_owners = ()
            has_history = hasattr(self.adapter, 'history')
        if owner.surface_fluids is not None:
            layers = []
            for layer in owner.surface_fluids.layers:
                spec = layer.spec
                identity = [layer.name, layer.cavity.name, spec.vel_n, spec.dye_n]
                if spec.base_materials or spec.surface_materials:
                    identity.extend((list(spec.base_materials), list(spec.surface_materials)))
                layers.append(identity)
            self.fixed['surface_fluids'] = layers
        if getattr(owner, 'lifecycle', None) is not None:
            self.fixed['lifecycle'] = [
                [s.name, s.kind, s.body, s.capacity_ml] for s in owner.lifecycle.sink_specs
            ]
        for stage in self.stage_owners or (self.adapter,):
            for name, source in stage.measures.emitters.items():
                sources[f'particle_source.{name}'] = _sha(inspect.getfile(type(source)))
            if response := getattr(stage, 'response', None):
                sources['contact_response'] = _sha(inspect.getfile(type(response)))
                sources['effective_masses'] = _sha(inspect.getfile(type(response.masses)))
        emitting = {p.name for p in execution.config.particles if p.fill.deferred}
        self.emitter_spans = tuple((a, b) for name, a, b in execution.particle_spans if name in emitting)
        self.owners = (owner.model, owner.rigid, self.adapter, owner.feed)
        # Newton gives every State of an MPM model an `mpm` namespace; the adapter steps its own history State and
        # never reads the Execution's (its history arrays are saved here instead).
        self.unused_state = ('mpm',) if has_history else ()
        self.check_live()

    def identity(self):
        return self.fixed

    def check_live(self):
        o = self.owner
        if (self.e.solver is not o or o.model is not self.e.model
                or any(a is not b for a, b in zip(self.owners, (o.model, o.rigid, o.pbf, o.feed)))):
            raise ValueError('particle coupler owner changed')
        if self.stage_owners:
            live_stages = tuple(stage for _, stage, _ in o.pbf.stages)
            if len(live_stages) != len(self.stage_owners) or any(a is not b for a, b in zip(self.stage_owners, live_stages)):
                raise ValueError('particle composite stage owner changed')

    def arrays(self):
        pairs = [(f'particle_solver.{name}', value) for name, value in sorted(self.adapter.checkpoint_arrays().items())]
        if self.owner.feed is not None:
            pairs += [(f'particle_solver.feed.{name}', value) for name, value in self.owner.feed.state_arrays().items()]
        lifecycle = getattr(self.owner, 'lifecycle', None)
        if self.owner.surface_fluids is not None or lifecycle is not None:
            pairs.append(('particle_solver.particle_flags', self.owner.model.particle_flags))
        if self.owner.surface_fluids is not None:
            pairs += [(f'particle_solver.{name}', value)
                      for name, value in sorted(self.owner.surface_fluids.checkpoint_arrays().items())]
        if lifecycle is not None:
            pairs += [(f'particle_solver.{name}', value)
                      for name, value in sorted(lifecycle.checkpoint_arrays().items())]
        return pairs

    def restore(self, fields, step):
        super().restore(fields, step)
        if self.owner.surface_fluids is not None:
            self.owner.surface_fluids.on_restore()
