"""Contact-gated thermal network sampled at each control boundary."""
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from ars.base.contracts.physics.effects import THERMAL, Effect
from ars.base.sim.checkpoint.composer import ArrayProvider
from .contacts import contacts
from .network import advance


class ThermalCheckpoint(ArrayProvider):
    namespace = 'thermal'
    version = 'ars.thermal.v1'

    def __init__(self, field):
        self.field = field

    def arrays(self):
        return [('thermal.temperature', self.field.values), ('thermal.energy', self.field.energy)]

    def restore(self, fields, step):
        super().restore(fields, step)
        self.field.publish()


class ThermalField(Effect):
    info = THERMAL

    def __init__(self, execution):
        model = execution.model
        self.config = execution.config.thermal
        boxes = {b.name: b.half_extents for b in execution.config.bodies}
        spans = {name: (start, end) for name, start, end in execution.particle_spans}
        self.boxes, self.spans, self.indices = {}, {}, {}
        rows = []
        self.radius = model.particle_radius.numpy() if model.particle_count else np.empty(0)
        self.flags = model.particle_flags
        for node in self.config.nodes:
            start = len(rows)
            if node.name in boxes:
                self.boxes[node.name] = model.body_label.index(node.name), boxes[node.name]
                rows.append(node)
            else:
                lo, hi = spans[node.name]
                self.spans[node.name] = np.arange(lo, hi)
                rows.extend([node] * (hi - lo))
            self.indices[node.name] = np.arange(start, len(rows))
        self.capacity = np.array([r.capacity_j_k for r in rows], dtype=float)
        self.loss = np.array([r.ambient_w_k for r in rows])
        self.power = np.array([r.power_w for r in rows])
        self.fixed = np.array([r.setpoint_k is not None for r in rows])
        self.initial = np.array([r.initial_k if r.setpoint_k is None else r.setpoint_k for r in rows], dtype=float)
        self.values = self.initial.copy()
        self.energy = np.zeros(2)
        self.particle_temperature = wp.full(model.particle_count, self.config.ambient_k, dtype=wp.float64, device=model.device)
        self.celsius_outputs = [state.particle_temperature_c for state in (execution.state_0, execution.state_1)
                                if hasattr(state, 'particle_temperature_c')]
        self.publish()

    def publish(self):
        if self.spans:
            values = np.full(len(self.radius), self.config.ambient_k, dtype=float)
            for name, span in self.spans.items():
                values[span] = self.values[self.indices[name]]
            self.particle_temperature.assign(values)
            for output in self.celsius_outputs:
                for name, span in self.spans.items():
                    output[int(span[0]):int(span[-1])+1].assign(self.values[self.indices[name]] - 273.15)

    def carry_from(self, previous, mapping):
        for name, ids in self.indices.items():
            self.values[ids] = previous.values[previous.indices[name]]
        self.energy[:] = previous.energy
        self.publish()

    def particle_field(self, name, quantity):
        if quantity == 'temperature_k' and name in self.spans:
            ids = self.indices[name]
            return self.values[ids[0]:ids[-1]+1]
        return None

    def active(self):
        return (self.flags.numpy() & 1) != 0

    def after_control(self, state, dt):
        groups = {}
        active = np.ones(len(self.values), dtype=bool)
        if self.boxes:
            poses = state.body_q.numpy()
            for name, (body, half) in self.boxes.items():
                pose = poses[body]
                groups[name] = self.indices[name], pose[None, :3], half, Rotation.from_quat(pose[3:]).as_matrix()
        if self.spans:
            positions, flags = state.particle_q.numpy(), self.active()
            for name, span in self.spans.items():
                ids = self.indices[name]
                active[ids] = flags[span]
                sel = span[flags[span]]
                groups[name] = ids[flags[span]], positions[sel], self.radius[sel], None
        left, right, weights = [], [], []
        for link in self.config.links:
            i, j = contacts(groups[link.a], groups[link.b], link.gap_m)
            left.extend(i)
            right.extend(j)
            weights.extend(np.full(len(i), link.conductance_w_k))
        pairs = np.asarray(left, dtype=int), np.asarray(right, dtype=int), np.asarray(weights)
        self.values[:], flux = advance(self.values, self.capacity, self.config.ambient_k, self.loss * active,
                                       self.power * active, self.fixed, pairs, dt)
        self.energy += flux
        self.publish()

    def reset(self, states):
        self.values[:] = self.initial
        self.energy.fill(0)
        self.publish()

    def snapshot(self):
        values = {}
        flags = self.active() if self.spans else None
        for name, ids in self.indices.items():
            if name in self.spans:
                ids = ids[flags[self.spans[name]]]
            if len(ids):
                values[name] = float(self.values[ids].mean())
        return dict(temperature_k=values, thermal_energy_j=dict(heater=float(self.energy[0]),
                    ambient_loss=float(self.energy[1]), stored_change=float(self.capacity @ (self.values-self.initial))))

    def invariants(self, state):
        """EFF-02 energy ledger: the heat stored since the start equals the heater input less the ambient loss; EFF-04
        reports the stored heat beyond that input (thermal_excess_j)."""
        heater, loss = float(self.energy[0]), float(self.energy[1])
        stored = float(self.capacity @ (self.values-self.initial))
        return dict(ledger=[dict(quantity='thermal energy', unit='J', initial=0., sources=heater, sinks=loss,
                                 parts=dict(stored=stored), tol_abs=1e-6*max(1., abs(heater), abs(loss)))],
                    bounds=[dict(signal='thermal_excess_j', unit='J', value=stored-(heater-loss), limit=None,
                                 limit_source='EFF-04.thermal_excess_j', window='manipulation')])

    def checkpoint(self, execution, providers):
        return ThermalCheckpoint(self)
