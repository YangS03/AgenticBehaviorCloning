"""Checkpoint provider for WritingEffect (namespace ``writing``): bit-identical ink, wetness, and nL ledger."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from ars.base.sim.checkpoint.composer import ArrayProvider, json_field, read_json

META_FIELD = 'writing.meta'


class WritingCheckpoint(ArrayProvider):
    namespace = 'writing'
    version = 'ars.writing-checkpoint.v1'
    json_fields = frozenset((META_FIELD,))

    def __init__(self, effect):
        self.effect = effect
        self._identity = dict(
            surfaces=[dict(name=s.spec.name, n=s.canvas.n, target=s.spec.target, kind=s.spec.target_kind)
                      for s in effect.surfaces],
            displays=[dict(name=d.spec.name, n=d.canvas.n, target=d.label, keys=len(d.spec.keys)) for d in effect.displays],
            config=hashlib.sha256(json.dumps(repr(effect.config)).encode()).hexdigest(),
        )

    def identity(self):
        return self._identity

    def arrays(self):
        out = []
        for s in self.effect.surfaces:
            p = f'writing.{s.spec.name}'
            out.append((f'{p}.ink', s.canvas.ink))
            out.append((f'{p}.ink_rgb', s.canvas.ink_rgb))
            out.append((f'{p}.absorbed_nl', s.canvas.absorbed_nl))
            out.append((f'{p}.wetness', s.canvas.wetness))
            out.append((f'{p}.ledger_nl', s.canvas.ledger_nl))
            if s.applied_scales is not None:
                out.append((f'{p}.bending_scales', s.applied_scales))
        if self.effect.particle_rem_q is not None:
            out.append(('writing.particle_rem_q', self.effect.particle_rem_q))
        return out

    def capture(self):
        meta = dict(
            surfaces={
                s.spec.name: dict(
                    stroke_length_m=float(s.canvas.stroke_length_m),
                    prev_uv={k: (None if v is None else [float(v[0]), float(v[1])]) for k, v in s.prev_uv.items()},
                    ink_remaining={k: (None if v is None else float(v)) for k, v in s.ink_remaining.items()},
                )
                for s in self.effect.surfaces
            },
            displays={d.spec.name: d.state() for d in self.effect.displays},
        )
        return super().capture() + (json_field(META_FIELD, meta),)

    def validate(self, fields, step):
        meta = read_json(fields, META_FIELD)
        if not isinstance(meta, dict) or 'surfaces' not in meta:
            raise ValueError('invalid writing checkpoint metadata')
        names = {s.spec.name for s in self.effect.surfaces}
        if set(meta['surfaces']) != names:
            raise ValueError('writing checkpoint surface mismatch')
        if set(meta.get('displays', {})) != {d.spec.name for d in self.effect.displays}:
            raise ValueError('writing checkpoint display mismatch')
        return super().validate({k: v for k, v in fields.items() if k != META_FIELD}, step)

    def restore(self, fields, step):
        super().restore(fields, step)
        meta = read_json(fields, META_FIELD)
        for d in self.effect.displays:
            d.load(meta['displays'][d.spec.name])
        meta = meta['surfaces']
        for s in self.effect.surfaces:
            m = meta[s.spec.name]
            s.canvas.stroke_length_m = float(m['stroke_length_m'])
            s.canvas._generation += 1
            s.prev_uv = {k: (None if v is None else (float(v[0]), float(v[1]))) for k, v in m['prev_uv'].items()}
            s.ink_remaining = {k: (None if v is None else float(v)) for k, v in m['ink_remaining'].items()}
            if s.applied_scales is not None and self.effect.shell_provider is not None:
                self.effect.shell_provider.set_edge_bending_scale(s.spec.target, s.applied_scales)
