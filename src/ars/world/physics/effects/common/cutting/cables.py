"""Cuttable cables (base.contracts.scene.cables cut_force_n, cutters): the pieces of each cable, the cut detected from
the last solved flex contacts, the state carried into the rebuilt model and the checkpoint provider (namespace
`cable_cuts`).

A cable piece is an interval [s0, s1] of its cable's material coordinate (metres from the cable's start vertex). Its
rest polyline is the straight rest line of the cable at the cable's own vertices inside the interval plus the two ends
(an interior vertex closer than END_MERGE segment lengths to an end is dropped, so no piece has a tiny end segment), so
each piece keeps the cable's rest length, straight rest shape and mass per metre. The cable itself (no cut yet) is the
single piece [0, length] named like the cable; a cut of piece p at s gives the pieces <cable>/<n> and <cable>/<n+1>
(lower s first) and removes p. world.scene.cable_cutting rebuilds the model after a cut; the checkpoint provider saves
the cut history, so a restore rebuilds the same pieces first (as rigid cutting does).
"""
from dataclasses import dataclass
import json

import numpy as np

from ars.base.contracts.physics.effects import CABLE_CUTTING, Effect, effect
from ars.base.contracts.scene.cables import CUT_REACH_SEGMENTS
from ars.base.sim.checkpoint.composer import ArrayProvider, json_field, read_json

# Interior vertices closer than this many segment lengths to a piece end are dropped from the piece.
END_MERGE = .3
# A cut is refused when either new piece would be shorter than this many segment lengths (no stubs, and a blade still
# pressing on a fresh tip does not cut again).
MIN_PIECE_SEGMENTS = 1.
STATE = 'cable_cuts.state'
# Backend modules whose state meaning this file pins (tests/unit/test_checkpoint_providers.py).
PINNED = frozenset({'ars.world.physics.effects.common.cutting.cables'})


@dataclass(frozen=True)
class CablePiece:
    name: str
    cable: str
    s0: float
    s1: float

    @property
    def length(self):
        return self.s1 - self.s0


class CableCuts:
    """The pieces of every cable of a scene and the cut history; shared by every topology the cable cutting wrapper
    builds (world.scene.cable_cutting)."""

    def __init__(self, config):
        self.cables = {c.name: c for c in config.cables}
        self.cuttable = {c.name: c for c in config.cables if c.cuttable}
        self.reset()

    def reset(self):
        self.pieces = {name: [CablePiece(name, name, 0., float(c.length))] for name, c in self.cables.items()}
        self.next_id = {name: 1 for name in self.cuttable}
        self.history = []

    # ------------------------------------------------------------------ layout
    def segment(self, cable):
        c = self.cables[cable]
        return c.length / c.segments

    def coordinates(self, piece):
        """Material coordinates (m from the cable start) of the piece's vertices, ascending."""
        c = self.cables[piece.cable]
        if piece.s0 == 0. and piece.s1 == c.length:
            return np.arange(c.segments + 1, dtype=np.float64) * (c.length / c.segments)
        h = c.length / c.segments
        inner = [k * h for k in range(1, c.segments) if piece.s0 + END_MERGE * h < k * h < piece.s1 - END_MERGE * h]
        return np.asarray([piece.s0, *inner, piece.s1], dtype=np.float64)

    def layout(self, cable):
        """[(piece, material coordinates)] of one cable in build order (ascending s)."""
        return [(p, self.coordinates(p)) for p in self.pieces[cable.name]]

    def piece(self, name):
        for rows in self.pieces.values():
            for p in rows:
                if p.name == name:
                    return p
        raise KeyError(name)

    def lengths(self):
        """{cable: {piece: rest length in m}} of the cuttable cables."""
        return {name: {p.name: p.length for p in self.pieces[name]} for name in self.cuttable}

    # ------------------------------------------------------------------ cutting
    def can_split(self, piece, s):
        h = self.segment(piece.cable)
        return piece.s0 + MIN_PIECE_SEGMENTS * h <= s <= piece.s1 - MIN_PIECE_SEGMENTS * h

    def split(self, name, s, **evidence):
        """Cuts piece `name` at material coordinate s; returns the two new pieces (lower s first)."""
        piece = self.piece(name)
        if piece.cable not in self.cuttable:
            raise ValueError(f'cable {piece.cable} is not cuttable')
        if not self.can_split(piece, s):
            raise ValueError(f'cut of {name} at {s:.4f} m leaves a piece shorter than one segment')
        n = self.next_id[piece.cable]
        a = CablePiece(f'{piece.cable}/{n}', piece.cable, piece.s0, float(s))
        b = CablePiece(f'{piece.cable}/{n + 1}', piece.cable, float(s), piece.s1)
        self.next_id[piece.cable] = n + 2
        rows = self.pieces[piece.cable]
        i = rows.index(piece)
        rows[i:i + 1] = [a, b]
        self.history.append(dict(cable=piece.cable, parent=name, s=float(s), children=[a.name, b.name], **evidence))
        return a, b

    def replay(self, history):
        """Rebuilds the pieces from a cut history (the evidence fields are kept as recorded)."""
        self.reset()
        for event in history:
            evidence = {k: v for k, v in event.items() if k not in ('cable', 'parent', 's', 'children')}
            a, b = self.split(event['parent'], event['s'], **evidence)
            if [a.name, b.name] != list(event['children']):
                raise ValueError('cable cut history does not rebuild its pieces')

    def state(self):
        return json.loads(json.dumps(dict(history=self.history, next_id=self.next_id)))


def config_cuts(config):
    """Whether a scene has cuttable cables."""
    return any(c.cuttable for c in getattr(config, 'cables', ()))


# ---------------------------------------------------------------------- contacts
def flex_contacts(solver):
    """[(flex id, element id, geom id, world point, normal force N)] of the last solved flex-geom contacts."""
    if solver.use_mujoco_cpu:
        import mujoco
        m, d = solver.mj_model, solver.mj_data
        rows, wrench = [], np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            side = 0 if c.flex[0] >= 0 else 1 if c.flex[1] >= 0 else -1
            if side < 0 or c.geom[1 - side] < 0 or c.efc_address < 0:
                continue
            mujoco.mj_contactForce(m, d, i, wrench)
            rows.append((int(c.flex[side]), int(c.elem[side]), int(c.geom[1 - side]), c.pos.copy(), float(wrench[0])))
        return rows
    import mujoco_warp
    import warp as wp
    d = solver.mjw_data
    count = min(int(d.nacon.numpy()[0]), d.naconmax)
    if not count:
        return []
    c = d.contact
    flex, elem, geom = c.flex.numpy()[:count], c.elem.numpy()[:count], c.geom.numpy()[:count]
    side = np.where(flex[:, 0] >= 0, 0, np.where(flex[:, 1] >= 0, 1, -1))
    other = geom[np.arange(count), np.clip(1 - side, 0, 1)]
    keep = np.flatnonzero((side >= 0) & (other >= 0) & (c.efc_address.numpy()[:count, 0] >= 0))
    if not len(keep):
        return []
    ids = wp.array(keep.astype(np.int32), dtype=wp.int32, device=solver.model.device)
    forces = wp.zeros(len(keep), dtype=wp.spatial_vector, device=solver.model.device)
    mujoco_warp.contact_force(solver.mjw_model, d, ids, False, forces)
    force, pos = forces.numpy(), c.pos.numpy()
    return [(int(flex[i, side[i]]), int(elem[i, side[i]]), int(other[i]), pos[i].astype(np.float64), float(force[k, 0]))
            for k, i in enumerate(keep)]


class CableCutting(Effect):
    """The cut state of one compiled topology (base.contracts.physics.effects CABLE_CUTTING): find() reads the flex
    contacts after a control step and returns the cuts to make; the wrapper (world.scene.cable_cutting) makes them
    and rebuilds. Its checkpoint provider saves the cut history; the native provider saves the vertex state."""
    info = CABLE_CUTTING
    checkpoint_particles = True

    def __init__(self, execution, cuts):
        self.execution, self.cuts = execution, cuts
        self.flexes = None

    def _bind(self):
        """Flex id -> piece name, geom -> body and the cutter body indices of the compiled model (on first use: the
        execution's spans and solver exist only once it is built)."""
        import mujoco
        from ars.base.contracts.scene.rules import resolve
        model, solver = self.execution.model, self.execution.solver
        self.spans = {name: (start, end) for name, start, end in self.execution.particle_spans}
        self.flexes = {}
        for i in range(solver.mj_model.nflex):
            name = mujoco.mj_id2name(solver.mj_model, mujoco.mjtObj.mjOBJ_FLEX, i)
            if name in self.spans:
                self.flexes[i] = name
        shape_body = model.shape_body.numpy()
        mapping = solver.mjc_geom_to_newton_shape.numpy()[0]
        self.geom_body = np.where(mapping >= 0, shape_body[np.maximum(mapping, 0)], -1)
        labels = list(model.body_label)
        self.cutters = {name: [tuple(resolve(labels, b) for b in cutter) for cutter in c.cutters]
                        for name, c in self.cuts.cuttable.items()}

    def find(self, state, step):
        """[(piece name, s, evidence)] to cut after this control step: at most one cut per piece."""
        if self.flexes is None:
            self._bind()
        bodies = {b for rows in self.cutters.values() for cutter in rows for b in cutter}
        if not bodies:
            return []
        loads = {}  # (piece, body) -> [(s, force, point)]
        q = None
        for flex, elem, geom, point, force in flex_contacts(self.execution.solver):
            name = self.flexes.get(flex)
            body = int(self.geom_body[geom]) if geom < len(self.geom_body) else -1
            if name is None or body not in bodies or force <= 0.:
                continue
            piece = self.cuts.piece(name)
            if piece.cable not in self.cutters:
                continue
            if q is None:
                q = state.particle_q.numpy()
            start, _ = self.spans[name]
            s = self.cuts.coordinates(piece)
            a, b = q[start + elem].astype(np.float64), q[start + elem + 1].astype(np.float64)
            t = float(np.clip((point - a) @ (b - a) / max((b - a) @ (b - a), 1e-18), 0., 1.))
            loads.setdefault((name, body), []).append((s[elem] + t * (s[elem + 1] - s[elem]), force, point))
        cuts, done = [], set()
        for (name, _), _ in list(loads.items()):
            if name in done:
                continue
            piece = self.cuts.piece(name)
            cable = self.cuts.cuttable[piece.cable]
            reach = CUT_REACH_SEGMENTS * self.cuts.segment(piece.cable)
            for declared, cutter in zip(cable.cutters, self.cutters[piece.cable]):
                rows = [loads.get((name, b), []) for b in cutter]
                forces = [sum(f for _, f, _ in r) for r in rows]
                if not all(rows) or min(forces) < cable.cut_force_n:
                    continue
                at = [sum(s * f for s, f, _ in r) / F for r, F in zip(rows, forces)]
                if max(at) - min(at) > reach:
                    continue
                s = float(np.mean(at))
                if not self.cuts.can_split(piece, s):
                    continue
                point = np.mean([np.average([p for _, _, p in r], axis=0, weights=[f for _, f, _ in r])
                                 for r in rows], axis=0)
                cuts.append((name, s, dict(step=int(step), position=[float(x) for x in point],
                                           cutter=list(declared), forces_n=[float(f) for f in forces])))
                done.add(name)
                break
        return cuts

    def invariants(self, state):
        """EFF-02: each cuttable cable's rest length is its pieces'; EFF-09: every cut met the cable's cut force at
        each cutter body; EFF-06b: each piece is a particle span of the compiled model."""
        cuts = self.cuts
        ledger = [dict(quantity=f'{name} length', unit='m', initial=float(cuts.cables[name].length), sources=0., sinks=0.,
                       parts=rows, tol_abs=1e-9) for name, rows in cuts.lengths().items()]
        transitions = [dict(kind='cut', step=event.get('step'), measured=dict(force_n_min=min(event['forces_n'])),
                            required=dict(force_n_min=float(cuts.cables[event['cable']].cut_force_n)))
                       for event in cuts.history[-20:] if event.get('forces_n')]
        spans = {name for name, _, _ in self.execution.particle_spans}
        drawn = {name: dict(pieces=sum(p.name in spans for p in cuts.pieces[name]), physical_pieces=len(cuts.pieces[name]))
                 for name in cuts.cuttable}
        return dict(ledger=ledger, bounds=[], rest={}, transitions=transitions, drawn=drawn)

    def checkpoint(self, execution, providers):
        return CableCutCheckpoint(execution, self.cuts)


def cuts_after_step(execution):
    """[(piece name, s, evidence)] the cable cutting effect finds after the last control step (CableCutting.find)."""
    return effect(execution, CABLE_CUTTING.name).find(execution.state_0, execution.step_count)


def carry(old, new, cuts, sources):
    """Carries `old` into the rebuilt `new`: the rigid and robot state (and a checkpointed action's permit) as rigid
    cutting carries it (backend.carry_state), then the cable vertices piece by piece (carry_particles)."""
    from ars.world.physics.effects.common.cutting.effect import carry_state
    carry_state(old, new, {})
    carry_particles(old, new, cuts, sources)


def withdraw_permit(execution):
    """backend.withdraw_permit: ends the action permit of the topology live at the end of a checkpointed action."""
    from ars.world.physics.effects.common.cutting.effect import withdraw_permit as withdraw
    withdraw(execution)


def carry_particles(old, new, cuts, sources):
    """Writes the vertex positions and velocities of `old` into `new` (state_0 and state_1): a piece that exists in
    both copies its rows; a new piece interpolates its parent's vertices at its own material coordinates (sources:
    {new piece: (parent piece, parent's material coordinates)})."""
    spans_old = {name: (a, b) for name, a, b in old.particle_spans}
    q_old, v_old = old.state_0.particle_q.numpy(), old.state_0.particle_qd.numpy()
    q, v = new.state_0.particle_q.numpy().copy(), new.state_0.particle_qd.numpy().copy()
    for name, a, b in new.particle_spans:
        if name in sources:
            parent, s_old = sources[name]
            oa, ob = spans_old[parent]
            s_new = cuts.coordinates(cuts.piece(name))
            for k in range(3):
                q[a:b, k] = np.interp(s_new, s_old, q_old[oa:ob, k])
                v[a:b, k] = np.interp(s_new, s_old, v_old[oa:ob, k])
        elif name in spans_old:
            oa, ob = spans_old[name]
            q[a:b], v[a:b] = q_old[oa:ob], v_old[oa:ob]
    for state in (new.state_0, new.state_1):
        state.particle_q.assign(q)
        state.particle_qd.assign(v)


class CableCutCheckpoint(ArrayProvider):
    """The cut history as one JSON field. The pieces are rebuilt from it (CableCuttingExecution.restore_checkpoint
    rebuilds the topology before the providers restore); the vertex state is the native provider's particle state."""
    namespace = 'cable_cuts'
    version = 'ars.cable-cuts-checkpoint.v1'
    json_fields = frozenset((STATE,))

    def __init__(self, execution, cuts):
        self.execution, self.cuts = execution, cuts
        self._identity = dict(cables=[[c.name, c.segments, c.length, c.cut_force_n, [list(x) for x in c.cutters]]
                                      for c in execution.config.cables])

    def identity(self):
        return self._identity

    def capture(self):
        return (json_field(STATE, self.cuts.state()),)

    def validate(self, fields, step):
        extra = set(fields) - {STATE}
        if extra:
            raise ValueError('unexpected checkpoint fields: ' + ','.join(sorted(extra)))
        state = read_json(fields, STATE)
        if not isinstance(state, dict) or set(state) != {'history', 'next_id'}:
            raise ValueError('invalid cable cut state')
        if state != self.cuts.state():
            raise ValueError('checkpoint cable pieces differ from the live pieces; restore through the cable cutting '
                             'execution')

    def restore(self, fields, step):
        pass

    def ledger(self):
        return []


def saved_history(checkpoint):
    fields = checkpoint.provider_fields('cable_cuts')
    if STATE not in fields:
        raise ValueError('checkpoint carries no cable cut state')
    return read_json(fields, STATE)['history']
