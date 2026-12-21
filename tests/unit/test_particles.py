import hashlib
import json
import math
from pathlib import Path
import unittest

import newton
import numpy as np
import warp as wp

from ars.base.contracts.scene.config import SceneConfig
from ars.world.physics.core.particles.cavity import build_cavity
from ars.world.physics.core.particles.coupling import append_particles, prepare
from ars.world.physics.core.particles.geometry import colliders
from ars.world.physics.core.particles.measures import particle_fraction, particle_level
from ars.world.physics.core.particles.seeding import park_positions, seed

ROOT = Path(__file__).resolve().parents[2]


def scene(volume=150):
    return dict(schema_version=1, bodies=[], solver='mujoco',
                particles=[dict(name='water', material='water', fill=dict(container='cup', volume_ml=volume))])


def cup(config, angle=0., builder=None):
    b = newton.ModelBuilder() if builder is None else builder
    body = b.add_body(label='cup', xform=wp.transform((0.,0.,0.),wp.quat_from_axis_angle(wp.vec3(1,0,0),angle)))
    for pos,extent in [((0,0,-.0015),(.028,.028,.0015)),((-.0265,0,.0425),(.0015,.028,.0425)),
                       ((.0265,0,.0425),(.0015,.028,.0425)),((0,-.0265,.0425),(.025,.0015,.0425)),
                       ((0,.0265,.0425),(.025,.0015,.0425))]:
        b.add_shape_box(body,xform=wp.transform(pos,wp.quat_identity()),hx=extent[0],hy=extent[1],hz=extent[2])
    spans = append_particles(b,config)
    return b.finalize(device='cpu'),spans


class ParticleTest(unittest.TestCase):
    def test_granular_hardening_history(self):
        from ars.world.physics.core.particles.registry import material
        from ars.world.physics.backends.mpm.solver import SolverPlasticMPM
        builder = newton.ModelBuilder()
        grain = SolverPlasticMPM.particle_attributes(builder, material('rice'))
        dough = SolverPlasticMPM.particle_attributes(builder, material('dough'))
        for rate in ('mpm:hardening_rate', 'mpm:softening_rate'):
            self.assertEqual(grain[rate], 0.)
            self.assertNotIn(rate, dough)

    def test_scene_sets_solver_iterations(self):
        raw = scene()
        solvers = {}
        for iterations in (None, 3):
            row = dict(raw['particles'][0], iterations=iterations)
            config = SceneConfig.from_dict({**raw, 'particles': [row], 'particle_options': {'min_rtf': 1e-6}})
            self.assertEqual(config, SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))))
            model, spans = cup(config)
            solvers[iterations] = prepare(model, config, spans)[0].iterations
        self.assertEqual(solvers, {None: 8, 3: 3})
        for wrong in (0, 2.5, True):
            with self.assertRaisesRegex(ValueError, 'iterations must be an integer'):
                SceneConfig.from_dict({**raw, 'particles': [dict(raw['particles'][0], iterations=wrong)]})

    def test_neighbour_lists_match_grid_query(self):
        from ars.world.physics.backends.pbf import solver as pbf
        config = SceneConfig.from_dict({**scene(), 'particle_options': {'min_rtf': 1e-6}})
        model, spans = cup(config)
        solver = prepare(model, config, spans)[0]
        near, fluid, n = solver.near, solver.fluid, model.particle_count
        rng = np.random.default_rng(3)
        x = model.particle_q.numpy()+rng.uniform(-3e-4, 3e-4, (n, 3)).astype(np.float32)
        p = wp.array(x, dtype=wp.vec3, device=model.device)
        solver.grid.build(p, solver.h)
        wp.copy(near.built, p)
        wp.copy(near.place, p)
        near.moves.fill_(int(pbf.MOVED)+1)
        wp.launch(pbf.find_near, n, [near, fluid], device=model.device)
        # A few particles leave their place, then many: the first refinds the lists around them, the second all lists.
        for moving, distance in ((n, 2e-5), (5, 3e-3), (n, 1e-3)):
            some = rng.choice(n, moving, replace=False)
            x[some] += rng.uniform(-distance, distance, (moving, 3)).astype(np.float32)
            p.assign(x)
            near.moves.zero_()
            wp.launch(pbf.check_drift, n, [near, fluid, p], device=model.device)
            wp.launch(pbf.find_near, n, [near, fluid], device=model.device)
            self.assertEqual(int(near.full.numpy()[0]), 0)
            results = []
            for full in (0, 1):
                near.full.fill_(full)
                wp.launch(pbf.lambdas, n, [near, fluid, p, solver.lam, solver.rho], device=model.device)
                wp.launch(pbf.deltas, n, [near, fluid, p, solver.lam, solver.dp], device=model.device)
                results.append([a.numpy().copy() for a in (solver.lam, solver.rho, solver.dp)])
            near.full.zero_()
            for listed, queried in zip(*results):
                np.testing.assert_array_equal(listed, queried)

    def test_config(self):
        raw = scene()
        c = SceneConfig.from_dict(raw)
        self.assertEqual(c,SceneConfig.from_dict(json.loads(json.dumps(c.to_dict()))))
        for key in ('cloths','softs','rods','one_way','host','fba','num_worlds'):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError,'particles cannot be combined with '+key):
                SceneConfig.from_dict({**raw,key:1})
        folder = ROOT / 'examples/articulated/special-objects/radish-cut'
        cut = json.loads((folder / 'scene.json').read_text())
        cut['cuttables'][0]['surface']['root'] = str(folder)
        self.assertEqual(SceneConfig.from_dict({**cut, 'particles': raw['particles']}).particles, c.particles)
        sand = dict(raw['particles'][0], material='sand')
        with self.assertRaisesRegex(ValueError, 'MPM contact history cannot span a split'):
            SceneConfig.from_dict({**cut, 'particles': [sand]})
        with self.assertRaisesRegex(ValueError,'particles require solver mujoco'):
            SceneConfig.from_dict({**raw,'solver':'xpbd'})
        with self.assertRaisesRegex(ValueError,'particle_options requires particles'):
            SceneConfig.from_dict({**raw,'particles':[],'particle_options':{}})
        for owner in ('entity','fill','particle_options'):
            changed = scene()
            row = changed['particles'][0]
            target = row if owner=='entity' else row['fill'] if owner=='fill' else changed.setdefault(owner,{})
            target['unknown'] = 1
            with self.assertRaisesRegex(ValueError,'unknown fields'):
                SceneConfig.from_dict(changed)
        hashes = {}
        for path in sorted((ROOT/'tests/fixtures').rglob('*.json')):
            data = json.loads(path.read_text(encoding='utf-8-sig'))
            if isinstance(data,dict) and 'schema_version' in data and 'bodies' in data:
                try:
                    old = SceneConfig.from_dict(data)
                except (TypeError,ValueError):
                    continue
                self.assertTrue({'particles','particle_options'}.isdisjoint(old.to_dict()))
                hashes[path.relative_to(ROOT).as_posix()] = old.sha256
        # baseline fixtures unchanged, plus tests/fixtures/film-transmission (nyx film transmission)
        self.assertEqual(hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
                         'd752084c06e2b46860c461e05067a2e082bb1376c390cb5ca50531e5de4b3bbc')

    def test_cavity(self):
        c = SceneConfig.from_dict(scene(1))
        m,_ = cup(c)
        cavity = build_cavity(m,*colliders(m),'cup',.0025)
        self.assertAlmostEqual(cavity.cavity_ml,212.5,delta=212.5*.05)
        self.assertAlmostEqual(cavity.min_wall_m,.003,delta=cavity.r)
        tilted,_ = cup(c,math.radians(30))
        with self.assertRaisesRegex(ValueError,'container cup must stand upright'):
            build_cavity(tilted,*colliders(tilted),'cup',.0025)

    def test_seed(self):
        config = SceneConfig.from_dict(scene())
        m,_ = cup(config)
        c = build_cavity(m,*colliders(m),'cup',.0025)
        points = seed(config.particles[0],c)
        self.assertEqual(len(points),9600)
        np.testing.assert_array_equal(points,seed(config.particles[0],c))
        self.assertTrue((np.diff(points[:,2])>=0).all())
        indices = np.floor((points-c.origin)/c.r).astype(int)
        self.assertTrue((c.grid[tuple(indices.T)]==1).all())

    def test_water_and_milk_keep_distinct_contact_and_smoothing(self):
        raw = scene(1)
        raw['particles'].append(dict(raw['particles'][0], name='foam', material='milk'))
        cfg = SceneConfig.from_dict(raw)
        model, spans = cup(cfg)
        solver, _ = prepare(model, cfg, spans)
        for (_, start, end), xsph, friction in zip(spans, (.01, .02), (0., .02), strict=True):
            np.testing.assert_allclose(solver.fluid.xsph.numpy()[start:end], xsph)
            np.testing.assert_allclose(solver.fluid.friction.numpy()[start:end], friction)

    def spill_fixture(self, count):
        config = SceneConfig.from_dict(scene(volume=count * .015625))
        builder = newton.ModelBuilder()
        platform = builder.add_body(xform=wp.transform((.2, 0., -.06), wp.quat_identity()))
        builder.add_shape_box(platform, hx=.1, hy=.1, hz=.01)
        model, spans = cup(config, builder=builder)
        solver, _ = prepare(model, config, spans)
        return solver, model.state(), model.state()

    def test_mid_air_droplets_below_cup_floor(self):
        solver, a, b = self.spill_fixture(2)
        a.particle_q.assign([[.18, 0., -.02], [.22, 0., -.02]])
        a.particle_qd.assign([[0., 0., 0.], [0., 0., -.3]])
        solver.reset(a)
        for _ in range(2):
            row = solver.measures.regions(a.particle_qd.numpy())['water']
            self.assertEqual(row['fractions']['in_flight'], 1.)
            self.assertEqual(row['volumes_ml']['spilled'], 0.)
            solver.step(a, b, None, None, 1/240)
            a, b = b, a

    def test_splash_then_settle_on_platform(self):
        solver, a, b = self.spill_fixture(1)
        a.particle_q.assign([[.2, 0., -.04875]])
        solver.reset(a)
        def advance(n):
            nonlocal a, b
            for _ in range(n):
                solver.step(a, b, None, None, 1/240)
                a, b = b, a
            return solver.measures.regions(a.particle_qd.numpy())['water']['fractions']
        self.assertEqual(advance(2)['spilled'], 1.)
        a.particle_qd.assign([[.1, 0., .4]])
        self.assertEqual(advance(4)['in_flight'], 1.)
        self.assertEqual(advance(32)['spilled'], 1.)
        self.assertGreater(a.particle_qd.numpy()[0, 0], .05)

    def test_inactive(self):
        config = SceneConfig.from_dict(scene(1))
        m,spans = cup(config)
        pbf,_ = prepare(m,config,spans)
        flags = m.particle_flags.numpy()
        flags[::2] &= ~int(newton.ParticleFlags.ACTIVE)
        m.particle_flags.assign(flags)
        a,b = m.state(),m.state()
        positions = a.particle_q.numpy()
        positions[::2] = park_positions(len(flags)//2,pbf.h)
        a.particle_q.assign(positions)
        pbf.step(a,b,None,None,1/240)
        np.testing.assert_array_equal(b.particle_q.numpy()[::2],positions[::2])
        row = pbf.measures.regions(b.particle_qd.numpy())['water']
        self.assertEqual(row['active'],len(flags)//2)
        self.assertEqual(row['fractions']['cup'],1.)
        # Each particle holds spacing^3 of liquid: 32 active particles of 2.5 mm hold 0.5 mL.
        self.assertAlmostEqual(row['volumes_ml']['cup'],.5)
        self.assertEqual((row['volumes_ml']['spilled'],row['volumes_ml']['in_flight']),(0.,0.))

    def test_liquid_volume_goal(self):
        from ars.base.tasks.definition import Goal, GoalReferenceError
        from ars.base.tasks.goals import GoalEvaluator
        config = SceneConfig.from_dict({**scene(),'particle_options':dict(containers=['bowl'])})
        raw = dict(kind='liquid_volume',subject='water',container='bowl',lower=100.,upper=200.)
        goal = Goal.parse(raw)
        self.assertEqual(goal.to_dict(),raw)
        goal.bind(config)
        Goal.parse({**raw,'container':'cup'}).bind(config)
        for bad,text in ((dict(subject='oil'),r'unknown goal liquid .oil.*liquids \[.water.\]'),
                         (dict(container='table'),r"unknown goal liquid container 'table'.*\['cup', 'bowl'\]")):
            with self.subTest(bad=bad), self.assertRaisesRegex(GoalReferenceError,text):
                Goal.parse({**raw,**bad}).bind(config)
        without = {k:v for k,v in raw.items() if k != 'container'}
        for bad in (without,{**raw,'container':''},{**raw,'index':0},{**without,'other':'bowl'}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Goal.parse(bad)
        regions = lambda ml: dict(water=dict(volumes_ml=dict(cup=150.-ml,bowl=ml)))
        evaluate = GoalEvaluator(goal)
        self.assertEqual([evaluate(dict(particle_regions=regions(ml))).success for ml in (99.,100.,150.)],[False,True,True])
        self.assertEqual(evaluate(dict(particle_regions=regions(120.))).metrics['goal.value'],120.)

    def test_region_measures(self):
        snap = dict(particle_regions=dict(water=dict(fractions=dict(cup=.75,spilled=.25),levels=dict(cup=.03))))
        self.assertEqual(particle_fraction(snap,'water','spilled'),.25)
        self.assertEqual(particle_level(snap,'water','cup'),.03)


class LiquidTools(unittest.IsolatedAsyncioTestCase):
    async def test_set_liquids_fields_and_tiers(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from ars.front.agent_terminal.tools.scene import SceneTools
        from ars.front.agent_terminal.tools.core import ArsTools, TOOL_NODES
        from ars.front.agent_terminal.backend import tags
        tools = SceneTools()
        tools._repo = lambda: SimpleNamespace(scene=lambda: dict(particle_options=dict(max_speed_mps=.5)))
        tools._scene_fields = AsyncMock(return_value={})
        row = dict(name='water', fill=dict(container='cup/body', volume_ml=120))
        await tools.ars_scene_set_liquids([row], containers=['bowl/body'])
        fields = tools._scene_fields.call_args.args[1]
        self.assertEqual(fields, dict(particles=[dict(row, material='water')],
                                      particle_options=dict(max_speed_mps=.5, containers=['bowl/body'])))
        # The written fields are scene fields: they parse as a scene.
        SceneConfig.from_dict(dict(schema_version=1, bodies=[], solver='mujoco', **fields))
        await tools.ars_scene_set_liquids([])
        self.assertEqual(tools._scene_fields.call_args.args[1], dict(particles=[], particle_options=None))
        from ars.base.contracts.scene.particles import parse_particles
        self.assertEqual(parse_particles(tools._scene_fields.call_args.args[1]), dict(particles=(), particle_options=None))
        self.assertEqual(TOOL_NODES['ars_scene_set_liquids'], '3.3.1')
        for tier in (1, 2, 3):
            self.assertEqual('ars_scene_set_liquids' in {t['name'] for t in ArsTools.catalogue(tags.access(tier))}, tier == 1)
