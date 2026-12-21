"""One blade and one fruit. The analytical skin contact complements the rigid hull."""
import numpy as np
import warp as wp

from ars.base.contracts.physics.effects import Effect, PEELING
from ars.base.contracts.scene.rules import resolve
from ars.base.contracts.world_frame import rotation_matrix
from ars.base.sim.checkpoint.composer import ArrayProvider
from ars.world.physics.effects.common.cutting.peeling.atlas import Atlas
from ars.world.physics.effects.common.cutting.peeling.ribbons import Ribbons


class StripFields(ArrayProvider):
    namespace = "peeling"

    def __init__(self, ribbons):
        self.r = ribbons

    def arrays(self):
        r = self.r
        return [('peeling.'+key, getattr(r,key)) for key in r.panels+r.pieces+('fronts',)]


class PeelingCheckpoint(ArrayProvider):
    namespace = 'peeling'
    version = 'ars.peeling-checkpoint.v5'

    def __init__(self, effect):
        self.effect = effect

    def identity(self):
        return {'spec': repr(self.effect.spec)}

    def arrays(self):
        e = self.effect
        return [('peeling.'+key, getattr(obj, key)) for obj, keys in (
            (e, ('wrench', 'pose')), (e.atlas, ('previous', 'depth', 'flags', 'sweeps', 'count')),
            (e.ribbons, ('stroke', 'breaks', 'last_velocity'))) for key in keys]

    def ledger(self):
        return super().ledger()+[dict(row, shape=['variable']) for row in StripFields(self.effect.ribbons).ledger()]

    def capture(self):
        return super().capture()+StripFields(self.effect.ribbons).capture()

    def validate(self, fields, step):
        fixed = self.check_arrays(fields)
        trial = Ribbons()
        trial.resize(*fields['peeling.gauge'].shape)
        trial.fronts = np.empty((fields['peeling.fronts'].shape[0],11))
        StripFields(trial).validate({k:v for k,v in fields.items() if k not in fixed}, step)

    def restore(self, fields, step):
        self.assign_arrays(fields)
        r = self.effect.ribbons
        r.resize(*fields['peeling.gauge'].shape)
        r.fronts = np.empty(fields['peeling.fronts'].shape)
        StripFields(r).assign_arrays(fields)
        self.effect.refresh()


def _check_peeling_body(config, peeling_name, role, name):
    """Reject non-rigid entities as peeling fruit or blade tools with a clear build-time error naming the tool."""
    for entity in getattr(config, 'particles', ()):
        if entity.name == name:
            raise ValueError(
                f'peeling {peeling_name!r}: unsupported {role} {name!r} '
                f'(particle entity {entity.material!r}; peeling requires a rigid MuJoCo body)'
            )
    for kind, items in (
        ('cable', getattr(config, 'cables', ())),
        ('cloth', getattr(config, 'cloths', ())),
        ('soft body', getattr(config, 'softs', ())),
        ('rod', getattr(config, 'rods', ())),
        ('static shape', getattr(config, 'statics', ())),
    ):
        if any(item.name == name for item in items):
            raise ValueError(
                f'peeling {peeling_name!r}: unsupported {role} {name!r} '
                f'({kind}; peeling requires a rigid MuJoCo body)'
            )
    uipc = getattr(config, 'cloth_uipc', None)
    if uipc is not None:
        uipc_items = (*uipc.cloths, *uipc.films, *uipc.soft_substrates, *uipc.cargo, *uipc.needles, *uipc.threads)
        if any(item.name == name for item in uipc_items) or (uipc.rind is not None and uipc.rind.name == name):
            raise ValueError(
                f'peeling {peeling_name!r}: unsupported {role} {name!r} '
                f'(cloth_uipc entity; peeling requires a rigid MuJoCo body)'
            )
    if name == 'world':
        raise ValueError(
            f'peeling {peeling_name!r}: unsupported {role} {name!r} '
            f'(world is not a rigid body; peeling requires a rigid MuJoCo body)'
        )


class PeelingEffect(Effect):
    info = PEELING

    def __init__(self, execution, feed):
        self.execution = execution
        self.spec = s = execution.config.peeling
        self.atlas = Atlas(s)
        self.ribbons = r = Ribbons(s.thickness,s.tensile_strength,s.toughness_across,s.seed)
        model = execution.model
        body_labels = list(model.body_label)
        _check_peeling_body(execution.config, s.name, 'target body', s.body)
        _check_peeling_body(execution.config, s.name, 'blade tool', s.blade.body)
        self.fruit, self.tool = [resolve(body_labels, name) for name in (s.body, s.blade.body)]
        self.com = model.body_com.numpy()
        self.feed = feed
        self.wrench = np.zeros((model.body_count, 6))
        self.pose = execution.initial_state.body_q.numpy()[self.fruit].copy()
        self.provider = PeelingCheckpoint(self)
        self.vertices = None
        self.refresh()

    def refresh(self):
        self.feed.assign(self.wrench.astype(np.float32))
        size = self.ribbons.x.size//3*2
        if self.vertices is None or len(self.vertices) != size:
            self.vertices = wp.empty(size, dtype=wp.vec3, device=self.execution.model.device)
        self.vertices.assign(self.ribbons.vertices().astype('f'))

    def before_control(self, state):
        q = state.body_q.numpy()
        blade = self.spec.blade
        self.pose[:] = q[self.fruit]
        centre = self.pose[:3]
        fruit, tool = [np.asarray(rotation_matrix(q[i, 3:])) for i in (self.fruit, self.tool)]
        edge = q[self.tool, :3] + np.asarray(blade.edge) @ tool.T
        local = (edge-centre) @ fruit
        travel = np.linalg.norm((local-self.atlas.previous).mean(0))
        feed = fruit.T @ tool @ blade.feed
        force, cut = self.atlas.sweep(local, feed)
        for i, rot, f in ((self.tool, tool, fruit @ force), (self.fruit, fruit, -fruit @ force)):
            self.wrench[i, :3] = f
            self.wrench[i, 3:] = np.cross(centre+fruit @ self.atlas.contact-q[i, :3]-rot @ self.com[i], f)
        self.ribbons.extrude(cut, centre, fruit, travel, feed, self.atlas.cut_depth if cut else None)
        c = self.execution.config
        self.wrench[self.fruit,:3] += self.ribbons.step(1/c.control_hz, c.gravity, c.ground_height if c.implicit_ground else -np.inf,
                          centre, fruit, self.atlas.radii, state.body_qd.numpy()[self.tool,:3])
        self.refresh()

    def before_substep(self, state, dt):
        self.feed.stage(state, dt)

    def reset(self, states):
        for _, array in self.provider.arrays():
            array.fill(0)
        self.ribbons.resize(0, 128)
        self.ribbons.fronts = np.zeros((0, 11))
        self.pose[:] = self.execution.initial_state.body_q.numpy()[self.fruit]
        self.refresh()

    def checkpoint(self, execution, providers):
        return self.provider

    def render(self):
        a, r = self.atlas, self.ribbons
        return dict(surfaces=(), vertices=self.vertices, ribbons=(self.spec, r.x.shape[:2]),
                    cut=(self.pose, a.sweeps, a.count, r.used, r.stroke, r.side, r.gauge, r.active, r.roots, self.vertices))

    def states(self):
        a, r = self.atlas, self.ribbons
        values = dict(removed=float(a.area[a.depth > 0].sum()/a.area.sum()), strips=int(np.count_nonzero(r.used)),
                      longest_m=float(r.length.max(initial=0.)), depth_m=float(a.depth.max()), gouges=int(a.flags[1]),breaks=int(r.breaks[0]))
        return {self.spec.name+'_'+k: v for k, v in values.items()}

    def snapshot(self):
        return {'object_states': self.execution.object_states()}
