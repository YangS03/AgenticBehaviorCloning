"""Checkpoint provider of rigid cutting (namespace `cutting`): the cut state (world.physics.effects.common.cutting.pieces.Pieces) as
one JSON field and the cut wrenches the next control step applies. The pieces themselves are not saved: they are
rebuilt from the cut history (CuttingExecution.restore_checkpoint rebuilds the topology before this provider
restores). Kerf cross sections are saved as their polygons, which manifold3d rebuilds exactly."""
import importlib.metadata

import manifold3d as m3d
import numpy as np

from ars.base.sim.checkpoint.composer import ArrayProvider, json_field, read_json
from ars.world.physics.effects.common.cutting.geometry import Kerf

# Backend modules whose state meaning this file pins (tests/unit/test_checkpoint_providers.py); the guard is identity():
# the manifold3d version and the cuttable/blade layout.
PINNED = frozenset({'ars.world.physics.effects.common.cutting'})
STATE = 'cutting.state'


def _polygons(section):
    return [p.tolist() for p in section.to_polygons()]


def _section(polygons):
    return m3d.CrossSection([np.asarray(p, dtype=float).reshape(-1, 2) for p in polygons], m3d.FillRule.EvenOdd)


def _kerf_state(kerf):
    before = getattr(kerf, 'before_stroke', None)
    return dict(origin=kerf.origin.tolist(), axes=kerf.axes.tolist(), section=_polygons(kerf.section),
                remaining=_polygons(kerf.remaining), stroke=[s.tolist() for s in kerf.stroke],
                before_stroke=None if before is None else _polygons(before))


def _kerf(row):
    kerf = Kerf.__new__(Kerf)
    kerf.origin, kerf.axes = np.asarray(row['origin'], dtype=float), np.asarray(row['axes'], dtype=float)
    kerf.section, kerf.remaining = _section(row['section']), _section(row['remaining'])
    kerf.stroke = [np.asarray(s, dtype=float) for s in row['stroke']]
    if row['before_stroke'] is not None:
        kerf.before_stroke = _section(row['before_stroke'])
    return kerf


def state_of(pieces):
    """The cut state as JSON values; parts, openings, edges and approach keep their insertion order."""
    openings = []
    for (name, blade), kerf in pieces.openings.items():
        index = next((i for i, k in enumerate(pieces.parts[name].kerfs) if k is kerf), None)
        if index is None:
            raise ValueError(f'open kerf of {name} is not one of its kerfs')
        openings.append([name, blade.body, index])
    return dict(
        history=pieces.history, next_id=pieces.next_id, openings=openings,
        parts=[[name, [_kerf_state(k) for k in part.kerfs]] for name, part in pieces.parts.items()],
        edges=[[blade, name, edge.tolist()] for (blade, name), edge in pieces.edges.items()],
        approach=[[blade, name, [e.tolist() for e in trace]] for (blade, name), trace in pieces.approach.items()])


def topology(state):
    """What the built model depends on: the cut history and the open kerf planes (they split the collision hulls)."""
    kerfs = dict((name, rows) for name, rows in state['parts'])
    return (state['history'], [p[0] for p in state['parts']],
            [[name, blade, kerfs[name][i]['origin'], kerfs[name][i]['axes']] for name, blade, i in state['openings']])


def apply_state(pieces, state, blades):
    """Writes a saved cut state into pieces whose parts were rebuilt from the same history."""
    for name, rows in state['parts']:
        pieces.parts[name].kerfs[:] = [_kerf(row) for row in rows]
    blades = {b.body: b for b in blades}
    pieces.openings.clear()
    pieces.openings.update(((name, blades[blade]), pieces.parts[name].kerfs[i]) for name, blade, i in state['openings'])
    pieces.edges.clear()
    pieces.edges.update(((blade, name), np.asarray(edge, dtype=float)) for blade, name, edge in state['edges'])
    pieces.approach.clear()
    pieces.approach.update(((blade, name), [np.asarray(e, dtype=float) for e in trace])
                           for blade, name, trace in state['approach'])


def saved_state(checkpoint):
    """The cut state a SceneCheckpoint carries."""
    fields = checkpoint.provider_fields('cutting')
    if STATE not in fields:
        raise ValueError('checkpoint carries no cutting state')
    return read_json(fields, STATE)


class CuttingCheckpoint(ArrayProvider):
    namespace = 'cutting'
    version = 'ars.cutting-checkpoint.v1'
    json_fields = frozenset((STATE,))

    def __init__(self, execution, pieces, events=None):
        self.events = events
        self.execution = execution
        self.pieces = pieces
        config = execution.config
        self._identity = dict(manifold3d=importlib.metadata.version('manifold3d'),
                              cuttables=[c.name for c in config.cuttables],
                              blades=[[b.body, b.half_thickness] for b in config.blades])

    def identity(self):
        return self._identity

    def arrays(self):
        return [('cutting.wrenches', self.execution.cut_wrenches)]

    def capture(self):
        state = state_of(self.pieces)
        if self.events:
            state["impact_events"] = self.events
        return super().capture() + (json_field(STATE, state),)

    def validate(self, fields, step):
        extra = set(fields) - set(self.check_arrays(fields)) - {STATE}
        if extra:
            raise ValueError('unexpected checkpoint fields: ' + ','.join(sorted(extra)))
        state = read_json(fields, STATE)
        if not isinstance(state, dict) or set(state) - {'impact_events'} != {'history', 'next_id', 'openings', 'parts', 'edges', 'approach'}:
            raise ValueError('invalid cutting state')
        live = read_json({STATE: json_field(STATE, state_of(self.pieces))}, STATE)
        if topology(state) != topology(live) or state['next_id'] != live['next_id']:
            raise ValueError('checkpoint cut topology differs from the live pieces; restore through the cutting execution')
        blades = {b.body for b in self.execution.config.blades}
        if any(blade not in blades for blade, _, _ in state['edges'] + state['approach']):
            raise ValueError('checkpoint cutting state names an unknown blade')

    def restore(self, fields, step):
        self.assign_arrays(fields)
        state = read_json(fields, STATE)
        if self.events is not None:
            self.events.clear()
            self.events.update(state.get("impact_events", {}))
        apply_state(self.pieces, state, self.execution.config.blades)
