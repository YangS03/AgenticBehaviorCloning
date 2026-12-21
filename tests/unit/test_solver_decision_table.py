"""Golden decision table of the solver choice, kept byte-identical while the solver registry replaces the if-chains.

Over a grid of scene fields (solver x vbd_backend x coupler x self_contact x entity presence x cloth_coupling, plus a
few solver_options/Host/FBA value cells and PBF particles, rigid cutting and libuipc cloth cells) it records what the
code decides today:
  scene        SceneConfig.from_dict: 'ok', or the exception type and message;
  combination  world.physics.core.registry.check_combination per run mode (worlds, device, CUDA graph, checkpoints);
  preflight    base.contracts.checkpoint.assess_configuration per mode (issues, guards, state);
  dispatch     world.physics.core.assembly.make_solver/make_collision with recording constructors (no Warp model);
  providers    world.physics.core.registry.providers_for on a fake execution (provider classes and their arguments).
The table must stay byte-identical while the solver registry replaces the if-chains. Regenerate it only for a reviewed
behaviour change, and review the fixture diff:  python tests/unit/test_solver_decision_table.py --write
"""
from contextlib import ExitStack
import importlib
import itertools
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

FIXTURE = Path(__file__).resolve().parents[1] / 'fixtures' / 'solver_decision_table.json'
SCHEMA = 'ars.solver-decision-table.v1'

SOLVERS = ('xpbd', 'vbd', 'mujoco', 'fba')
BACKENDS = ('vbd', 'nedo')
COUPLERS = ('none', 'one_way', 'host', 'fba', 'fba+fba_coupling', 'particles')
SELF_CONTACT = (False, True)
CLOTH_COUPLING = ('one_way', 'net_force')
ENTITIES = ('bodies', 'model_robots', 'objects', 'robots', 'cloths', 'softs', 'rods', 'statics')

ROBOT = {'name': 'fixtureA', 'effector_id': 'tool_blue', 'position': [0., 0., 1.], 'quaternion': [0., 0., 0., 1.],
         'definition': {'pack_id': 'neutral-slide', 'joints': [{
             'name': 'travel', 'kind': 'prismatic', 'axis': [1., 0., 0.], 'half_extents': [.08, .08, .08], 'lower': -.4,
             'upper': .4, 'home': .1, 'parent_position': [0., 0., 0.], 'child_position': [0., 0., 0.],
             'shape_position': [0., 0., 0.], 'density': 1000.}]},
         'control': {'kp': [1000.], 'kd': [100.]}}
# Model packs are resolved absolute paths (never read here); the anchor keeps them absolute on every host.
PACKS = str(Path(Path.cwd().anchor, 'ars-fixture-packs'))
ENTITY = {
    'bodies': {'name': 'box', 'position': [0., 0., .1], 'half_extents': [.05, .05, .05]},
    'model_robots': {'name': 'arm', 'pack': str(Path(PACKS, 'arm')), 'pack_sha256': '0' * 64, 'source_root': PACKS},
    'objects': {'name': 'mug', 'pack': str(Path(PACKS, 'mug')), 'pack_sha256': '1' * 64, 'source_root': PACKS},
    'robots': ROBOT,
    'cloths': {'name': 'towel', 'position': [0., 0., .3], 'size': [.1, .1], 'cells': [2, 2], 'areal_density': .3,
               'particle_radius': .004, 'tri_ke': 25., 'tri_ka': 50., 'tri_kd': 0., 'edge_ke': 1e-3, 'edge_kd': 0.},
    'softs': {'name': 'sponge', 'position': [0., 0., .5], 'size': [.05, .05, .02], 'cells': [2, 2, 1], 'density': 100.,
              'young': 1e4, 'poisson': .3, 'stiffness_damping': 0., 'particle_radius': .005},
    'rods': {'name': 'cable', 'start': [0., 0., .7], 'direction': [1., 0., 0.], 'length': .2, 'segments': 4,
             'radius': .004, 'density': 1000., 'stretch_ke': 1e4, 'stretch_kd': 0., 'bend_ke': 1., 'bend_kd': 0.,
             'contact_ke': 1e3, 'contact_kd': 1., 'friction': .5, 'contact_gap': .001},
    'statics': {'name': 'shelf', 'kind': 'box', 'position': [0., .5, .1], 'half_extents': [.1, .1, .01]},
}
PARTICLES = [{'name': 'grain', 'material': 'sand', 'fill': {'volume_ml': 10., 'region': [[0., 0., 0.], [.1, .1, .1]]}}]
# Rigid cutting: one cuttable mesh (never read here) and a blade on the free box.
CUTTING = {'cuttables': [{'name': 'carrot', 'surface': {'root': PACKS, 'path': 'carrot.obj', 'sha256': '2' * 64,
                                                       'license': 'CC0'},
                          'position': [.2, 0., .05], 'density': 1000., 'entry_force_n': 5., 'cutting_force_n_per_m': 100.,
                          'material_source': 'fixture prior', 'color': [1., .5, 0.], 'cut_color': [1., .7, .3]}],
           'blades': [{'body': 'box', 'edge': [[-.05, 0., -.05], [.05, 0., -.05]], 'feed': [0., 0., -1.],
                       'half_thickness': .001}]}
# libuipc cloth: one grid shell outside the Newton model.
CLOTH_UIPC = {'cloth_uipc': {'cloths': [{'name': 'sheet', 'position': [0., 0., .4], 'size': [.1, .1], 'cells': [2, 2]}]}}
COUPLER_FIELDS = {
    'none': {}, 'one_way': {'one_way': {}}, 'host': {'host': {}}, 'fba': {'fba': {}},
    'fba+fba_coupling': {'fba': {}, 'fba_coupling': {'direction': 'two_way'}}, 'particles': {'particles': PARTICLES},
}
# Value cells the presence grid cannot reach: name -> (couplers it applies to or None for all, fields merged in).
EXTRAS = {
    'noslip': (None, {'solver_options': {'noslip_iterations': 2}}),
    'noslip_tolerance': (None, {'solver_options': {'noslip_iterations': 2, 'noslip_tolerance': 0.}}),
    'sleep': (None, {'solver_options': {'sleep': True}}),
    'speculative': (None, {'solver_options': {'speculative': True}}),
    'nonfinite': (None, {'solver_options': {'nonfinite': 'fault'}}),
    'deterministic': (None, {'solver_options': {'deterministic': 'run_to_run'}}),
    'particle_body_dat': (None, {'particle_body_dat': 'off'}),
    'host_impulse': (('host',), {'host': {'feedback': 'contact_impulse', 'torque_max': 1., 'exchange_substeps': 2,
                                          'alpha': 1.}}),
    'host_points': (('host',), {'host': {'feedback': 'contact_points', 'torque_max': 1.}}),
    'host_threads': (('host',), {'host': {'threads': 2}}),
    'fba_compliant': (('fba', 'fba+fba_coupling'), {'fba': {'contact_stiffness': 1e4}}),
    'fba_one_way': (('fba+fba_coupling',), {'fba': {}, 'fba_coupling': {'direction': 'one_way'}}),
    'fba_lite': (('fba', 'fba+fba_coupling'), {'fba': {'nsn_schur_mode': 'lite'}}),
    'particles_coupled': (('one_way', 'host', 'fba', 'fba+fba_coupling'), {'particles': PARTICLES}),
    'particles_mixed': (('particles',), {'particles': [PARTICLES[0],
        {'name': 'water', 'material': 'water', 'fill': {'volume_ml': 10., 'region': [[.2, 0., 0.], [.3, .1, .1]]}}]}),
    'cutting': (None, CUTTING),
    'cloth_uipc': (None, CLOTH_UIPC),
    'nedo_iterations': (None, {'nedo_iterations': 30}),
}
EXTRA_MASKS = ('bodies', 'model_robots', 'objects', 'cloths', 'softs', 'rods', 'bodies+cloths', 'bodies+softs',
               'bodies+rods', 'model_robots+cloths', 'model_robots+softs', 'objects+cloths', 'objects+softs',
               'bodies+statics+cloths', 'bodies+model_robots+objects+cloths', 'model_robots+objects+softs+statics')

RUNS = [(w, d, g, c) for w in (None, 2) for d in ('cpu', 'cuda:0') for g in (False, True) for c in (False, True)]
PREFLIGHT = [(d, g, w) for d in ('cpu', 'cuda:0') for g in (False, True) for w in (None, 2)]
# make_solver variants: (device is cuda, world count, particle count, checkpoints)
DISPATCH = ((False, 1, 1, False), (True, 1, 1, False), (False, 2, 1, False), (False, 1, 0, True))
PROVIDERS = ((1, False), (0, False), (1, True))  # (particle count, replicated layout)


def scene(solver, backend, coupler, self_contact, mask, cloth_coupling, extra=None):
    data = {'schema_version': 1, 'solver': solver, 'vbd_backend': backend, 'cloth_coupling': cloth_coupling,
            'bodies': [ENTITY['bodies']] if 'bodies' in mask else []}
    data.update({k: [ENTITY[k]] for k in mask if k != 'bodies'})
    data.update(json.loads(json.dumps(COUPLER_FIELDS[coupler])))
    if self_contact:
        data['self_contact'] = {}
    for key, value in (EXTRAS[extra][1] if extra else {}).items():
        data[key] = {**data[key], **value} if isinstance(value, dict) and isinstance(data.get(key), dict) else value
    return data


def error(exc):
    return f'{type(exc).__name__}: {exc}'


class Token:
    """A named stand-in value; attributes the code under test sets on it are shown with it."""
    def __init__(self, text):
        self.text = text

    def describe(self):
        written = {k: show(v) for k, v in sorted(vars(self).items()) if k != 'text'}
        return self.text + (f'{written}' if written else '')


def show(value):
    if isinstance(value, (Token, Recorded)):
        return value.describe()
    if isinstance(value, FakeModel):
        return 'model'
    if isinstance(value, FakeExecution):
        return 'execution'
    if isinstance(value, np.ndarray):
        return 'ndarray'
    if hasattr(value, 'solver') and hasattr(value, 'bodies'):
        return 'config'
    return repr(value)


class Recorded:
    """A constructor stand-in: records its arguments; `rigid` is argument 1 of a coupler."""
    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs
        if len(args) > 1:
            self.rigid = args[1]
        if type(self).__name__ == 'OneWayCheckpoint':
            self.owner, self.texture_sdf = Token('one_way.owner'), Token('texture_sdf')
            self.owner.rigid = Token('one_way.owner.rigid')

    def describe(self):
        parts = [show(a) for a in self.args] + [f'{k}={show(v)}' for k, v in sorted(self.kwargs.items())]
        return f"{type(self).__name__}({', '.join(parts)})"


def recorder(name, base=Recorded):
    return type(name, (base,), {})


class FakeModel:
    def __init__(self, cuda, worlds, particles):
        self.device = SimpleNamespace(is_cuda=cuda)
        self.world_count, self.particle_count, self.rigid_contact_max = worlds, particles, 99
        self.mujoco = SimpleNamespace(actuator_trntype=None)
        self.particle_flags = SimpleNamespace(numpy=lambda: np.zeros(1, dtype=np.int32), dtype='flags')

    def written(self):
        fixed = {'device', 'world_count', 'particle_count', 'rigid_contact_max', 'mujoco', 'particle_flags'}
        return sorted(f'{k}={show(v)}' for k, v in vars(self).items() if k not in fixed)


class FakeExecution(SimpleNamespace):
    pass


def patches(calls):
    """Recording stand-ins for every constructor and model-reading helper make_solver, make_collision and
    providers_for reach; returns the context managers."""
    import newton
    from ars.world.physics.core import assembly

    class MuJoCo(Recorded, newton.solvers.SolverMuJoCo):
        def __init__(self, *args, **kwargs):
            Recorded.__init__(self, *args, **kwargs)
            self.use_mujoco_cpu = kwargs.get('use_mujoco_cpu')
            self.mj_model = SimpleNamespace(opt=SimpleNamespace(noslip_iterations=0, noslip_tolerance=None, enableflags=0))
            if hasattr(self, 'rigid'):
                del self.rigid

        def get_max_contact_count(self):
            return 77

        def describe(self):
            return Recorded.describe(self) + f'[opt={sorted(vars(self.mj_model.opt).items())}]'
    MuJoCo.__name__ = 'SolverMuJoCo'

    def logged(name, result=None):
        def call(*args, **kwargs):
            calls.append(name)
            return result
        return call

    def model_view(model, kind):
        return Token(f'ModelView(model, {kind!r})')

    def cpu_worlds(cls):
        calls.append('cpu_worlds')
        return type('cpu_worlds_' + cls.__name__, (cls,), {})

    def prepare(model, config, spans, surface_fluids=None, boundary_exchange=None):
        calls.append('particles.prepare')
        return Token('pbf'), {'inner_substeps': 3}

    def nedo_class():
        calls.append('nedo.solver_class')
        return recorder('SolverNeDO')

    targets = {
        'ars.world.physics.backends.mujoco.sleep.policies': lambda model, config, driven: None,
        'ars.world.physics.core.assembly.sleep_driven': lambda model, config: set(),
        'ars.world.physics.backends.mujoco.bvh.SolverMuJoCo': MuJoCo,
        'ars.world.physics.effects.mujoco.plasticity.declared': logged('plasticity.declared', False),
        'ars.world.physics.effects.mujoco.tendons.turns': logged('tendons.turns', False),
        'ars.world.physics.effects.mujoco.tendons.damped_cables': logged('tendons.damped_cables', False),
        'ars.world.physics.backends.mujoco.flex_rows.bound_flex_rows': lambda solver: None,   # buffer sizing, not a decision
        'ars.world.physics.backends.mujoco.cpu_worlds.cpu_worlds': cpu_worlds,
        'newton._src.solvers.coupled.ModelView': model_view,  # newton.solvers.experimental.coupled forwards to it lazily
        'ars.world.physics.backends.fba.integration.assembly.build': recorder('fba_build'),
        'ars.world.physics.backends.fba.integration.coupling.FBACoupler': recorder('FBACoupler'),
        'ars.world.physics.core.particles.coupling.prepare': prepare,
        'ars.world.physics.core.particles.coupling.ParticleCoupler': recorder('ParticleCoupler'),
        'ars.world.physics.coupling.one_way.coupling.OneWay': recorder('OneWay'),
        'ars.world.physics.coupling.one_way.net_force.NetForceOneWay': recorder('NetForceOneWay'),
        'ars.world.physics.backends.nedo.solver.solver_class': nedo_class,
        'ars.world.physics.backends.vbd.history_patch.install': logged('history_patch.install'),
        'ars.world.physics.backends.vbd.history_patch.bind': logged('history_patch.bind'),
        'newton.solvers.SolverVBD': recorder('SolverVBD'),
        'newton.solvers.SolverXPBD': recorder('SolverXPBD'),
        'newton.CollisionPipeline': recorder('CollisionPipeline'),
        'ars.world.physics.core.execution.checkpoint.NativeCheckpoint': recorder('NativeCheckpoint'),
        'ars.world.physics.core.execution.checkpoint.RuntimeCheckpoint': recorder('RuntimeCheckpoint'),
        'ars.world.physics.backends.vbd.checkpoint.VBDRigidCheckpoint': recorder('VBDRigidCheckpoint'),
        'ars.world.physics.core.execution.worlds_checkpoint.WorldCheckpoint': recorder('WorldCheckpoint'),
        'ars.world.physics.coupling.one_way.checkpoint.OneWayCheckpoint': recorder('OneWayCheckpoint'),
        'ars.world.physics.backends.vbd.checkpoint.ParticleHistory': recorder('ParticleHistory'),
        'ars.world.physics.backends.mujoco.checkpoint.MuJoCoCheckpoint': recorder('MuJoCoCheckpoint'),
        'ars.world.physics.core.particles.checkpoint.ParticleSolverCheckpoint': recorder('ParticleSolverCheckpoint'),
    }
    helpers = {name: logged(name, (1024, 256, None) if name == 'mujoco_capacity' else None)
               for name in ('mujoco_capacity', 'contact_defaults', 'require_default_mixing', '_disable', 'adhesion_contacts')}
    # Patch the module `from x import y` reads (sys.modules), not the attribute path mock.patch resolves (newton aliases).
    return ([mock.patch.object(importlib.import_module(t.rsplit('.', 1)[0]), t.rsplit('.', 1)[1], v) for t, v in targets.items()]
            + [mock.patch.object(assembly, name, value) for name, value in helpers.items()]
            + [mock.patch.object(assembly.wp, 'array', lambda *a, **k: Token('array'))])


def dispatch(config, variant, calls):
    from ars.world.physics.core.assembly import make_collision, make_solver
    cuda, worlds, particles, checkpoints = variant
    model = FakeModel(cuda, worlds, particles)
    del calls[:]
    try:
        collision = None if config.solver == 'mujoco' else make_collision(model, config)
        solver = make_solver(model, config, checkpoints=checkpoints, particle_spans=(Token('spans'),))
        if config.solver == 'mujoco':
            collision = make_collision(model, config, solver)
        result = f'solver={show(solver)} collision={show(collision)}'
    except Exception as exc:  # noqa: BLE001 - the decision itself is recorded
        result = 'raises ' + error(exc)
    return f"{result} calls={calls} model={model.written()}"


def providers(config, variant):
    from ars.world.physics.core.registry import providers_for
    particles, layout = variant
    execution = FakeExecution(config=config, model=SimpleNamespace(particle_count=particles),
                                solver=SimpleNamespace(rigid=Token('execution.solver.rigid')), effects=[])
    if layout:
        execution.layout = object()
    try:
        return [show(p) for p in providers_for(execution)]
    except Exception as exc:  # noqa: BLE001
        return ['raises ' + error(exc)]


def decide(data, calls, values):
    from ars.base.contracts.checkpoint import CheckpointMode, assess_configuration
    from ars.base.contracts.scene.config import SceneConfig
    from ars.world.physics.core.registry import check_combination

    def index(value):
        text = json.dumps(value, sort_keys=True)
        return values.setdefault(text, len(values))
    try:
        config = SceneConfig.from_dict(data)
    except Exception as exc:  # noqa: BLE001
        return {'scene': index(error(exc))}
    combination = []
    for worlds, device, graph, checkpoints in RUNS:
        try:
            check_combination(config, worlds, CheckpointMode.parse(checkpoints), graph, device=device)
            combination.append(index('ok'))
        except Exception as exc:  # noqa: BLE001
            combination.append(index(error(exc)))
    preflight = []
    for device, graph, worlds in PREFLIGHT:
        result = assess_configuration(config, device=device, use_cuda_graph=graph, num_worlds=worlds)
        preflight.append(index({k: result[k] for k in ('state', 'issues', 'required_guards')}))
    return {'scene': index('ok'), 'combination': combination, 'preflight': preflight,
            'dispatch': [index(dispatch(config, v, calls)) for v in DISPATCH],
            'providers': [index(providers(config, v)) for v in PROVIDERS]}


def masks():
    for bits in itertools.product((False, True), repeat=len(ENTITIES)):
        yield tuple(name for name, on in zip(ENTITIES, bits) if on)


def table():
    """The decision table as the fixture's text."""
    calls, values, outcomes = [], {}, {}

    def outcome(data):
        text = json.dumps(decide(data, calls, values), sort_keys=True)
        return outcomes.setdefault(text, len(outcomes))
    grid, extras = {}, {}
    with ExitStack() as stack:
        for patch in patches(calls):
            stack.enter_context(patch)
        for solver, backend, coupler, self_contact, cloth_coupling in itertools.product(
                SOLVERS, BACKENDS, COUPLERS, SELF_CONTACT, CLOTH_COUPLING):
            key = f'{solver}|{backend}|{coupler}|self_contact={int(self_contact)}|{cloth_coupling}'
            grid[key] = [outcome(scene(solver, backend, coupler, self_contact, m, cloth_coupling)) for m in masks()]
        for extra, (applies, _) in EXTRAS.items():
            for solver, backend, coupler, self_contact in itertools.product(SOLVERS, BACKENDS, COUPLERS, SELF_CONTACT):
                if applies is not None and coupler not in applies:
                    continue
                key = f'{extra}|{solver}|{backend}|{coupler}|self_contact={int(self_contact)}'
                extras[key] = [outcome(scene(solver, backend, coupler, self_contact, m.split('+'), 'one_way', extra))
                               for m in EXTRA_MASKS]
    lines = ['{', f'"schema": {json.dumps(SCHEMA)},',
             '"axes": ' + json.dumps(dict(entities=ENTITIES, entity_masks='bit i of the grid index = ENTITIES[i] '
                                          'present, ENTITIES[0] the most significant', extra_masks=EXTRA_MASKS,
                                          runs=RUNS, preflight=PREFLIGHT, dispatch=DISPATCH, providers=PROVIDERS)) + ',',
             '"values": [']
    lines += [v + ',' for v in values][:-1] + [list(values)[-1]]
    lines += ['],', '"outcomes": [']
    lines += [o + ',' for o in outcomes][:-1] + [list(outcomes)[-1]]
    lines += ['],', '"grid": {']
    rows = [f'{json.dumps(k)}: {json.dumps(v, separators=(",", ":"))}' for k, v in grid.items()]
    lines += [r + ',' for r in rows[:-1]] + [rows[-1], '},', '"extras": {']
    rows = [f'{json.dumps(k)}: {json.dumps(v, separators=(",", ":"))}' for k, v in extras.items()]
    lines += [r + ',' for r in rows[:-1]] + [rows[-1], '}', '}']
    return '\n'.join(lines) + '\n'


class SolverDecisionTable(unittest.TestCase):
    def test_table_is_unchanged(self):
        expected = FIXTURE.read_text(encoding='utf-8')
        actual = table()
        if actual != expected:
            changed = [f'{i}: -{a}\n{i}: +{b}' for i, (a, b) in enumerate(zip(expected.splitlines(), actual.splitlines()))
                       if a != b][:10]
            self.fail('solver decision table changed (first differing lines):\n' + '\n'.join(changed))


if __name__ == '__main__':
    if sys.argv[1:] == ['--write']:
        FIXTURE.write_text(table(), encoding='utf-8', newline='\n')
    else:
        unittest.main()
