"""Checkpoint provider of the wiping effect (namespace `wiping`): the texel mask (and per-texel deposited colour map
when liquid deposition is declared) of every contamination field, in declaration order, and the friction the polish
surfaces apply now. Restore bumps each field's stroke counter (revision) instead of saving it, so readers that cache
by revision (published masks, trial snapshots) see the restored mask as a change. The polish shapes' friction rows are
run-time model writes this provider owns (model_writes)."""
from ars.base.sim.checkpoint.composer import ArrayProvider, saved_array

# Backend modules whose state meaning this file pins (tests/unit/test_checkpoint_providers.py); the guard is identity():
# the surfaces and their atlas sizes.
PINNED = frozenset({'ars.world.physics.effects.common.wiping'})


class WipingCheckpoint(ArrayProvider):
    namespace = 'wiping'
    version = 'ars.wiping-checkpoint.v2'

    def __init__(self, effect):
        self.effect = effect

    def identity(self):
        return dict(surfaces=[[f.spec['name'], list(f.initial.shape)] for f in self.effect.fields.values()])

    def model_writes(self):
        return {'shape_material_mu': tuple(self.effect.polish)} if self.effect.polish else {}

    def arrays(self):
        rows = []
        for i, f in enumerate(self.effect.fields.values()):
            rows.append((f'wiping.{i}.mask', f.wipe_atlas.mask))
            if f.has_color_map:
                rows.append((f'wiping.{i}.color', f.color_array))
            if f.absorbed_vol is not None:
                rows.append((f'wiping.{i}.absorbed_vol', f.absorbed_vol))
        if self.effect.polish:  # the friction the polish surfaces apply now (Wiping.polish_mu)
            rows.append(('wiping.polish_mu', self.effect.polish_mu))
        return rows

    def restore(self, fields, step):
        for i, field in enumerate(self.effect.fields.values()):
            color = saved_array(fields[f'wiping.{i}.color']) if field.has_color_map else None
            abs_vol = saved_array(fields[f'wiping.{i}.absorbed_vol']) if field.absorbed_vol is not None else None
            field.restore(saved_array(fields[f'wiping.{i}.mask']), color=color, absorbed_vol=abs_vol)
        self.effect._snapshots.clear()
        if self.effect.polish:
            self.effect.polish_mu.assign(saved_array(fields['wiping.polish_mu']))
            self.effect.write_polish_friction()
