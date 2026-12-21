"""Volumetric absorption on FBA tetrahedra, with a separate PBF particle domain."""
from types import SimpleNamespace
import hashlib
import inspect
from pathlib import Path

import newton
import numpy as np
import warp as wp

from ars.base.contracts.physics.effects import Effect, POROUS_ABSORPTION, effect
from ars.base.sim.checkpoint.composer import ArrayProvider
from ars.base.contracts.scene.particles import ParticleOptions, ParticleSink
from .pores import Pores


class PorousAbsorption(Effect):
    info = POROUS_ABSORPTION
    provides_surface = True

    def __init__(self, execution, liquid_domain, declare_rows):
        self.e = execution
        scene = execution.config
        self.spec = scene.porous_bath
        sink = ParticleSink(self.spec.body, kind='absorb', body=self.spec.body)
        config = SimpleNamespace(particles=(self.spec.liquid,), particle_options=ParticleOptions(sinks=(sink,)),
                                 substeps=scene.substeps, control_hz=scene.control_hz, cloth_uipc=None,
                                 objects=(), model_robots=())
        self.pbf, self.inner = liquid_domain(execution, config)
        self.lc = self.pbf.lifecycle
        m = execution.model
        start, end = next((a,b) for name,a,b in execution.particle_spans if name == self.spec.body)
        self.nodes = np.arange(start, end)
        tets = m.tet_indices.numpy().reshape(-1, 4)
        self.rows = np.flatnonzero((tets[:, 0] >= start) & (tets[:, 0] < end))
        self.pores = Pores(m.particle_q.numpy(), tets[self.rows], self.lc.init_vol_q_host[0],
                           self.lc.n_particles, self.spec.porosity)
        self.dry_mass = m.particle_mass.numpy()[self.nodes].copy()
        self.dry_material = m.tet_materials.numpy()[self.rows].copy()
        self.constraints = effect(execution, 'particle_constraints')
        if self.constraints:
            self.constraints.variable_mass[self.nodes] = True
        self.writes = {key:declare_rows(execution, key, rows) for key,rows in (
            ('tet_materials',self.rows), ('particle_mass',self.nodes), ('particle_inv_mass',self.nodes))}
        model = self.pbf.model
        self.states = [SimpleNamespace(particle_q=wp.clone(model.particle_q), particle_qd=wp.clone(model.particle_qd),
                                       body_q=model.body_q) for _ in range(2)]

        self._display = None
        self._pbf_graphs = {}
        self._pbf_warmed = set()

    def render(self):
        from .display import Drops
        if self._display is None:
            self._display = Drops(self.spec.liquid, self.lc, self.e.model.device)
        self._display.update(self.states[0])
        return self._display.mesh

    def _material(self):
        m = self.e.model
        nl = self.pores.stored_nl
        water = nl * (self.lc.entity_kinds[0].density * 1.e-12)
        mass = self.dry_mass.astype(np.float64)
        np.add.at(mass, (self.pores.tets-self.nodes[0]).ravel(), np.repeat(water / 4., 4))
        masses, inverse, materials = m.particle_mass.numpy(), m.particle_inv_mass.numpy(), m.tet_materials.numpy()
        movable = inverse[self.nodes] > 0
        masses[self.nodes] = mass
        inverse[self.nodes[movable]] = 1. / masses[self.nodes[movable]]
        scale = 1. - (1.-self.spec.wet_stiffness_ratio)*np.minimum(1., nl/self.pores.capacity)
        materials[self.rows, :2] = self.dry_material[:, :2]*scale[:, None]
        m.particle_mass.assign(masses)
        m.particle_inv_mass.assign(inverse)
        m.tet_materials.assign(materials)
        getattr(self.e.solver, 'soft', self.e.solver).notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

    def _pbf_step(self, state, dt):
        if self.pbf.body_q_sub is not None:
            wp.copy(self.pbf.body_q_sub, state.body_q)
        for _ in range(self.inner):
            self.pbf.step(*self.states, None, None, dt / self.inner)
            self.states.reverse()

    def _run_pbf(self, state, dt):
        dev = wp.get_device(self.e.model.device)
        if not dev.is_cuda or self._pbf_graphs is False:
            self._pbf_step(state, dt)
            return
        key = (id(state.body_q), id(self.states[0].particle_q), float(dt))
        graph = self._pbf_graphs.get(key)
        if graph is None:
            if key not in self._pbf_warmed:
                self._pbf_warmed.add(key)
                self._pbf_step(state, dt)
                return
            if dev.stream.cuda_stream is None:
                dev.set_stream(wp.Stream(dev))
            order = list(self.states)
            try:
                self.pbf.before_replay(self.states[0])
                with wp.ScopedCapture(device=dev) as capture:
                    self._pbf_step(state, dt)
                graph = capture.graph
            except Exception:
                self._pbf_graphs = False
                self.states[:] = order
                self._pbf_step(state, dt)
                return
            self.states[:] = order
            if len(self._pbf_graphs) >= 4:
                self._pbf_graphs.clear()
            self._pbf_graphs[key] = graph
        self.pbf.before_replay(self.states[0])
        wp.capture_launch(graph)
        if self.inner % 2:
            self.states.reverse()

    def invalidate_graph(self):
        if isinstance(self._pbf_graphs, dict):
            self._pbf_graphs.clear()

    def after_substep(self, state, dt):
        self._run_pbf(state, dt)
        liquid = self.states[0]
        active = self.pbf.model.particle_flags.numpy() & int(newton.ParticleFlags.ACTIVE)
        consumed, released, x, v = self.pores.exchange(state.particle_q.numpy(), state.particle_qd.numpy(),
            liquid.particle_q.numpy(), active.astype(bool), self.lc.entity_spacings[0])
        if len(consumed) or len(released):
            self.lc.exchange_parcels(liquid, 0, 0, consumed, released, x, v)
            self._material()

        if self._display is not None:
            self._display.update(liquid)

    def reset(self, states):
        model = self.pbf.model
        self.pores.owner.fill(-1)
        self.pores.wet_fraction.fill(0.)
        self.lc.reset()
        model.particle_flags.fill_(int(newton.ParticleFlags.ACTIVE))
        for state in self.states:
            wp.copy(state.particle_q, model.particle_q)
            state.particle_qd.zero_()
        self.pbf.reset(self.states[0])
        if self._display is not None:
            self._display.update(self.states[0])
        self._material()

    def diagnostics(self):
        return dict(saturation=(self.pores.stored_nl/self.pores.capacity).tolist(),
                    absorbed_ml=self.pores.stored_nl.sum().item()*1.e-6)

    def invariants(self, state):
        """EFF-02: the bath liquid's volume ledger (its particles, the pores' sink); EFF-04 reports the fullest pore
        against its rest void (a stretched pore may hold more: reported, not judged)."""
        fill = self.pores.stored_nl / self.pores.capacity
        return dict(ledger=self.lc.ledger(), rest={}, transitions=[], drawn={},
                    bounds=[dict(signal='pore_fill_fraction', unit='fraction', value=float(fill.max(initial=0.)), limit=None,
                                 limit_source='rest pore void (reported)', window='manipulation')])

    def snapshot(self):
        vel = self.states[0].particle_qd.numpy()
        return dict(particle_regions=self.pbf.measures.regions(vel, lifecycle=self.lc),
                    particle_sinks=self.lc.snapshot_sinks())

    def checkpoint(self, execution, providers):
        return PoreCheckpoint(self)


class PoreCheckpoint(ArrayProvider):
    namespace = 'porous_absorption'
    version = 'ars.porous-absorption.v2'

    def __init__(self, porous):
        self.porous = porous

    def identity(self):
        p = self.porous
        sources = (type(p), type(p.pores), type(p.pbf), type(p.lc))
        hashes = {cls.__name__: hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest()
                  for cls in sources}
        hashes.update(p.lc.sources())
        return dict(sources=hashes, inner_substeps=p.inner, parcel_nl=int(p.pores.parcel_nl))

    def model_writes(self):
        return self.porous.writes

    def arrays(self):
        p = self.porous
        arrays = dict(owner=p.pores.owner, wet_fraction=p.pores.wet_fraction, q=p.states[0].particle_q, qd=p.states[0].particle_qd,
                      flags=p.pbf.model.particle_flags)
        arrays.update(p.pbf.checkpoint_arrays())
        arrays.update(p.lc.checkpoint_arrays())
        return [(f'{self.namespace}.{k}', a) for k,a in arrays.items()]

    def restore(self, fields, step):
        super().restore(fields, step)
        self.porous._material()
        if self.porous._display is not None:
            self.porous._display.update(self.porous.states[0])
