"""OneWay exchange (namespace `one_way`): the previous rigid pose. Its MuJoCo rigid and VBD particle halves are
the `mujoco` and `particles` providers (world.scene.checkpoints registers all three)."""
import hashlib
from pathlib import Path
import inspect
import numpy as np
from ars.base.sim.checkpoint.composer import ArrayProvider
from ars.world.physics.coupling.one_way.coupling import OneWay
from ars.world.physics.core.pins import methods_pinned
from ars.world.physics.backends.vbd.history_patch import require_supported_versions

GUARD = 'one_way.control_boundary.v1'
# Backend modules whose state meaning this file pins (pin-coverage test, tests/unit/test_checkpoint_providers.py).
PINNED = frozenset({'ars.world.physics.core.pins', 'ars.world.physics.coupling.one_way.coupling', 'ars.world.physics.coupling.one_way.texture_sdf_history',
                    'ars.world.physics.backends.vbd.checkpoint', 'ars.world.physics.backends.vbd.history_patch'})


class OneWayCheckpoint(ArrayProvider):
    namespace = 'one_way'
    version = 'ars.one-way-checkpoint.v3'

    def __init__(self, execution):
        require_supported_versions()  # the soft side is VBD: refuse before any provider is built
        self.e=execution
        self.owner=owner=execution.solver
        if type(owner) is not OneWay:
            raise ValueError('unexpected OneWay owner')
        self.methods=methods_pinned(OneWay,Path(inspect.getfile(OneWay)),('__init__','step','reset'))
        self.owners=(owner.model,owner.rigid,owner.rigid.model,owner.rigid.model.particle_flags,
                     owner.soft,owner.collision,owner.contacts,owner._previous)
        self.texture_sdf=None
        indices=execution.model._shape_sdf_index
        if indices is not None and np.any(indices.numpy() >= 0):
            from ars.world.physics.coupling.one_way.texture_sdf_history import TextureSdfHistory
            self.texture_sdf=TextureSdfHistory(execution.model)
        self.check_live()

    def identity(self):
        return dict(exchange=GUARD, source=hashlib.sha256(Path(inspect.getfile(OneWay)).read_bytes()).hexdigest(),
                    texture_sdf=self.texture_sdf.fixed if self.texture_sdf else None)

    def check_live(self):
        o=self.owner;e=self.e
        if self.texture_sdf:self.texture_sdf.check_live()
        if (e.solver is not o or set(vars(o))!={'model','rigid','soft','collision','contacts','_previous'}
                or any(a is not b for a,b in zip(self.owners,(o.model,o.rigid,o.rigid.model,o.rigid.model.particle_flags,
                                                               o.soft,o.collision,o.contacts,o._previous)))
                or o.model is not e.model or o.rigid.model.parent is not e.model or o.soft.model is not e.model
                or o.collision.model is not e.model
                or any(getattr(stage, 'blocks_one_way_checkpoint', False) for stage in e.effects)):
            raise ValueError('OneWay owner or exchange layout changed')
        if any(getattr(cls,name) is not fn for cls,name,fn in self.methods):
            raise ValueError('OneWay source method changed')
        if o._previous.shape != e.state_0.body_q.shape or o._previous.dtype != e.state_0.body_q.dtype:
            raise ValueError('OneWay previous pose layout mismatch')

    def arrays(self):
        return [('one_way.previous',self.owner._previous)]

    def ledger(self):
        rows = super().ledger()
        if self.texture_sdf:
            rows.append(dict(owner='texture_sdf',field='model._texture_sdf_data',strategy='FIXED_RESOURCE',
                phase='construction',shape=[len(self.texture_sdf.entries)],dtype='TextureSDFData',
                semantics='texture samples and metadata define portable identity; live table handles bind rebuilt local resources'))
        return rows
