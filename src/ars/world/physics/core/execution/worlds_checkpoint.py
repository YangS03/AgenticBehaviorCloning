"""Whole-layout XPBD clocks; input generations are refreshed only on commit."""
from dataclasses import asdict
import numpy as np
from ars.base.contracts.checkpoint import Field

PINNED = frozenset()


class WorldCheckpoint:
    namespace = 'world'
    version = 'ars.world-checkpoint.v3'
    json_fields = frozenset()

    def __init__(self, execution):
        from ars.world.physics.core.execution.worlds import WorldExecution, WorldLayout
        if type(execution) is not WorldExecution or type(execution.layout) is not WorldLayout:
            raise ValueError('unadapted world checkpoint owner')
        if execution.config.solver != 'xpbd' or execution.model_bindings:
            raise ValueError('world checkpoint requires XPBD without imported model controls')
        self.e = execution
        self.layout = execution.layout
        self.fixed = asdict(self.layout)
        self.check_live()

    def check_live(self):
        e = self.e
        if e.layout is not self.layout or asdict(e.layout) != self.fixed:
            raise ValueError('checkpoint world layout changed')
        e.layout.validate(e.model)
        for name in ('world_steps', 'world_generations'):
            value = getattr(e, name)
            if (type(value) is not list or len(value) != e.layout.count
                    or any(type(v) is not int or v < 0 or (name == 'world_steps' and v >= 2**63) for v in value)):
                raise ValueError('invalid checkpoint world context: ' + name)
        if any(v > e.step_count for v in e.world_steps):
            raise ValueError('world clock exceeds global completed steps')

    def identity(self):
        return dict(layout=self.fixed)

    def capture(self):
        self.check_live()
        values = np.asarray(self.e.world_steps, dtype='<i8')
        return (Field('world.steps', values.shape, values.dtype.str, values.tobytes()),)

    def validate(self, fields, step):
        if set(fields) != {'world.steps'}:
            raise ValueError('checkpoint world field ledger mismatch')
        saved = fields['world.steps']
        if (saved.name != 'world.steps' or saved.shape != (self.layout.count,)
                or saved.dtype != '<i8' or len(saved.data) != 8*self.layout.count):
            raise ValueError('checkpoint world clock layout mismatch')
        values = np.frombuffer(saved.data, dtype='<i8')
        if np.any(values < 0) or np.any(values > step):
            raise ValueError('invalid saved world clocks')

    def restore(self, fields, step):
        self.e.world_steps[:] = np.frombuffer(fields['world.steps'].data, dtype='<i8').tolist()

    def commit(self):
        # Never restore old anti-replay tokens, including in a cold instance.
        self.e.world_generations[:] = [v+1 for v in self.e.world_generations]

    def ledger(self):
        return [dict(owner='world',field='world.steps',strategy='SAVE',shape=[self.layout.count],
                     dtype='<i8',phase='post-control',semantics='completed control steps per world'),
                dict(owner='world',field='world_generations',strategy='REBASE_ON_COMMIT',
                     shape=[self.layout.count],dtype='int',phase='restore-commit',
                     semantics='fresh per-world input tokens; never revive pre-restore commands')]
