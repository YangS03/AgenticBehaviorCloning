"""Carry a sealed water pouch across a CUDA checkpoint."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ars.base.contracts.physics.effects import effect
from ars.base.project.loading import load_project
from ars.base.tasks.definition import Goal
from ars.base.tasks.goals import GoalEvaluator
from ars.world.scene.compiler import compile_scene

from _uipc_replay import REPLAYS, replay_bound, replay_spread

DEVICE = os.environ.get('ARS_TEST_DEVICE','cpu')
ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT/'examples/fluids-granular/water-bag/bag.py'


def example(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, 'path', [str(path.parent), *sys.path]):
        spec.loader.exec_module(module)
    return module


bag = example(DEMO)


class PourAim(unittest.TestCase):
    def test_follow_open_rim_from_offset_rail(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as folder:
            bag.pouch(Path(folder), opened=True)
            with np.load(Path(folder)/'film.npz') as mesh:
                rest = mesh['vertices'] + [.41,-.04,.1785]
        moved = rest.copy()
        moved[(rest[:,2] == rest[:,2].max()) & (rest[:,0] < .43),0] += .007
        for tilt in (.9, 1.6):
            lip = bag.rail_target(rest,rest,.373,tilt) + .373
            for x in np.linspace(.363,.383,5):
                self.assertAlmostEqual(x+bag.rail_target(rest,moved,x,tilt), lip+.007)


@unittest.skipUnless(DEVICE.startswith('cuda') and importlib.util.find_spec('uipc'), 'CUDA and pyuipc required')
class WaterBag(unittest.TestCase):
    def mixed_scene(self, root):
        from ars.base.contracts.scene.config import SceneConfig
        def particles(name, material, spacing, x):
            return dict(name=name, material=material, spacing_m=spacing,
                        fill=dict(volume_ml=1., region=[[x, -.05, .16], [x+.04, -.02, .19]]))
        return SceneConfig.from_dict(dict(schema_version=1, solver='mujoco', bodies=[],
            cloth_uipc=dict(cloths=[bag.pouch(root)], liquid_shell='bag'), particle_options=dict(min_rtf=.001),
            particles=[particles('stream', 'water', .008, .1), particles('residue', 'dough', .006, .2),
                       particles('fill', 'water', .005, .4), particles('coffee', 'milk', .009, .6),
                       particles('grains', 'rice', .006, .7)]))

    def mixed_execution(self):
        tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(tmp.cleanup)
        execution = compile_scene(self.mixed_scene(Path(tmp.name)), device=DEVICE, use_cuda_graph=False,
                                  cache=Path(os.environ['ARS_CACHE_ROOT']))
        self.addCleanup(execution.close)
        return execution

    def test_mixed_shell_render(self):
        from ars.world.render.registry import renderers
        execution = self.mixed_execution()
        specs = renderers({'ARS_RENDER_OVRTX': '1'})
        for backend in ('nyx_fast', 'ovrtx_fast'):
            with self.subTest(renderer=backend):
                renderer = specs[backend].create(execution, Path(os.environ['ARS_CACHE_ROOT']))
                self.addCleanup(renderer.close)
                splats = {s[0]: s for s in renderer.scene.particle_splats}
                for name, style, radius in [('stream', 'refractive_surface', .8*.008),
                                            ('residue', 'opaque_surface', .8*.006), ('fill', 'points', .4*.005),
                                            ('coffee', 'opaque_liquid', .8*.009), ('grains', 'points', .8*.006)]:
                    self.assertEqual(splats[name][5], style)
                    self.assertAlmostEqual(splats[name][3], radius)
                self.assertEqual(splats['grains'][7], (.003, .0012, .0009))

    def test_shell_interface_uses_fill_material(self):
        shell = effect(self.mixed_execution(), 'cloth_uipc').extension('liquid').shell
        self.assertAlmostEqual(shell.spacing, .005)
        self.assertEqual(shell.density, 1000.)

    def test_kitchen_modes_start_on_the_board(self):
        demo = example(DEMO.with_name('demo.py'))
        for mode in ('carry', 'squeeze', 'pour', 'grasp'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as folder:
                root = Path(folder)
                path = root/'scene.json'
                with patch.object(sys, 'path', list(sys.path)):
                    path.write_text(json.dumps(demo.kitchen(root, mode)))
                e = compile_scene(load_project(path)[0], device=DEVICE, use_cuda_graph=True,
                                  cache=Path(os.environ.get('ARS_CACHE_ROOT', root)))
                try:
                    names = list(e.model.shape_label)
                    board = next(i for i, name in enumerate(names) if name.endswith('/prep_board'))
                    room = e.model.body_q.numpy()[e.model.shape_body.numpy()[board]]
                    top = float(room[2] + e.model.shape_transform.numpy()[board][2] + e.model.shape_scale.numpy()[board][2])
                    film = effect(e, 'cloth_uipc')
                    for i in range(30):
                        bag.control(e, i, mode)
                    bottom = float(film.cloth_positions('bag')[:,2].min())
                    self.assertGreater(bottom, top)
                    self.assertLess(bottom, top + .004)
                finally:
                    e.close()

    def test_carry_checkpoint(self):
        tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        path = root/'scene.json'
        path.write_text(json.dumps(bag.scene(root, bag.carriage(root/'rig'))))
        e = compile_scene(load_project(path)[0], device=DEVICE, use_cuda_graph=True, checkpoints='boundaries',
                          cache=Path(os.environ.get('ARS_CACHE_ROOT',root)))
        self.addCleanup(e.close)
        u = effect(e, 'cloth_uipc')
        self.assertFalse(u.clamps)
        for i in range(170):
            bag.control(e, i, 'carry')
        point = e.capture_checkpoint()
        goal = Goal.parse(dict(kind='liquid_volume', subject='water', container='bag', lower=179, upper=181))
        goal.bind(e.config)

        from uipc import view
        pbf = e.solver.pbf

        def water():
            return pbf.measures.regions(e.state_0.particle_qd.numpy())['water']

        def frame():
            velocity = view(u.extension('liquid').membrane.geometry.vertices().find("velocity"))
            return dict(particles=e.state_0.particle_q.numpy().copy(), velocity=e.state_0.particle_qd.numpy().copy(),
                        film=u.cloth_positions('bag'), film_velocity=velocity.copy().reshape(-1,3),
                        impulse=u.extension('liquid').shell.impulse.numpy().copy(), filtered=u.extension('liquid').shell.previous_velocity.numpy().copy())

        def saved():
            # The accessor geometry is a scratch buffer, refreshed by the next solve.
            u.extension('liquid').membrane.access.copy_to(u.extension('liquid').membrane.geometry)
            arrays = {**frame(), **{k:v.numpy() for k,v in pbf.checkpoint_arrays().items()}}
            return {k:v.tobytes() for k,v in arrays.items()}

        volume = water()['volumes_ml']['bag']
        initial = saved()

        def replay():
            frames = []
            for i in range(170,200):
                bag.control(e, i, 'carry')
                row = water()
                self.assertEqual(row['active'], 180)
                self.assertEqual(row['volumes_ml']['bag'], volume)
                self.assertTrue(np.all(pbf.measures.region.numpy() == 0))
                frames.append(frame())
            self.assertTrue(GoalEvaluator(goal)(e.snapshot()).success)
            self.assertGreater(u.positions[:,0].mean(), .47)
            self.assertGreater(u.positions[:,2].min(), .145)
            self.assertLess(u.proxy_force[:,1].min(), -1.)
            self.assertGreater(u.proxy_force[:,1].max(), 1.)
            return frames

        def restore():
            e.restore_checkpoint(point)
            for name, data in saved().items():
                self.assertEqual(data, initial[name], name)

        straight = replay()
        first = []
        for _ in range(REPLAYS):
            restore()
            bag.control(e, 170, 'carry')
            first.append(frame())
        for name in ('film', 'particles'):
            error, noise = replay_spread(straight[0][name], [f[name] for f in first])
            self.assertLessEqual(error, replay_bound(noise), name)
        restore()
        replay()  # the restored run carries the water the same way: same volume, goal, bag height and grip forces
        e.reset()
        self.assertFalse(u.extension('liquid').shell.impulse.numpy().any())
        self.assertFalse(u.extension('liquid').shell.previous_velocity.numpy().any())
