"""Fixtures as root parts (rigid): a torso frame carrying two arms (contacts, torque, reach); an actuated lifting column."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import mujoco
from ars.base.project.loading import load_project
from ars.world.robots.manager import RobotManager
from ars.world.robots.parts.playtest.reports import pack_coverage
from ars.world.robots.parts import fixtures
from ars.world.robots.parts.checks import fixture_checks
from ars.world.robots.parts.compose import compose_tree
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
ARM, GRIPPER = {'pack': 'content/robots/arms/ur5e'}, {'pack': 'content/robots/grippers/robotiq-2f85'}


def bimanual_spec(torso, name):
    return {'schema': 'ars.robot-composition.v1', 'name': name, 'root': {'part': {'pack': str(torso)}, 'instance': 'torso'},
            'edges': [{'parent': 'torso', 'port': 'shoulder_left', 'child': {'part': ARM, 'instance': 'left'}, 'child_port': 'base'},
                      {'parent': 'torso', 'port': 'shoulder_right', 'child': {'part': ARM, 'instance': 'right'}, 'child_port': 'base',
                       'yaw_offset_deg': {'value': 180, 'source': 'mirrored shoulder', 'level': 'designed'}},
                      {'parent': 'left', 'child': {'part': GRIPPER, 'instance': 'left/gripper'}},
                      {'parent': 'right', 'child': {'part': GRIPPER, 'instance': 'right/gripper'}}],
            'composer': 'ars-compose-tree-1'}


def rows(checks):
    return {r['check']: r for r in checks}


class FixtureCompositionTests(unittest.TestCase):
    def test_torso_frame_carries_two_arms(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            fixtures.design('torso_frame', {'profile': 'HFS8-8080', 'pillars': 2, 'height_m': 0.45, 'crossbar_m': 0.9, 'shoulder_spacing_m': 0.6,
                                            'shoulder_height_m': 0.45}, folder / 'torso', name='torso')
            result = compose_tree(bimanual_spec(folder / 'torso', 'dual-ur5e'), folder / 'robot', repo=ROOT,
                                  source_root=ROOT / 'third_party/mujoco_menagerie', cache_root=folder / 'cache')
            # The designed shoulder plates (standard *) are drilled for the UR base: no adapter plate, yaw designed.
            self.assertEqual([(e['ports']['direct'], e['ports']['yaw_level']) for e in result['edges'][:2]], [(True, 'designed')] * 2)
            checks = rows(fixture_checks(result['manifest'], samples=60))
            print('torso:', json.dumps({k: (round(v['value'], 4), v['passed']) for k, v in checks.items()}))
            self.assertEqual(checks['clearance.home_contacts']['value'], 0)
            self.assertEqual({k for k in checks if k.startswith('reach.')}, {'reach.left', 'reach.right'})
            self.assertEqual([k for k, v in checks.items() if v['passed'] is False], [])
            self.assertFalse([k for k in checks if k.startswith('fixture.')])  # rigid support: no structural rows

    def test_composed_column_stages_cover_the_stroke(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for count in (1, 2):
                with self.subTest(columns=count):
                    params = dict(profile='HFS8-8080', height_m=.5, stroke_m=.3, rated_force_N=1500)
                    if count == 2:
                        params.update(pillars={'value': 2, 'level': 'designed', 'source': 'Twin-column test fixture'}, pitch_m=.1)
                    lift = folder / f'lift-{count}'
                    fixtures.design('lifting_column', params, lift, name='lift')
                    coverage = pack_coverage(lift, folder/'cache')['bodies']
                    self.assertEqual({name: row['deviation_m'] for name, row in coverage.items()},
                                     {'fixture_base': 0., 'carriage': 0.})
                    spec = dict(schema='ars.robot-composition.v1', name='lift-arm',
                                root=dict(instance='lift', part=dict(pack=str(lift))),
                                edges=[dict(parent='lift', port='top', child_port='base', child=dict(instance='arm', part=ARM))])
                    pack = folder / f'pack-{count}'
                    compose_tree(spec, pack, repo=ROOT, source_root=ROOT/'third_party/mujoco_menagerie', cache_root=folder/'cache')
                    model = mujoco.MjModel.from_xml_path(str(pack/json.loads((pack/'manifest.json').read_bytes())['entry']))
                    data = mujoco.MjData(model)
                    fixed, moving = (model.body(n).id for n in ('fixture_base', 'carriage'))
                    plates = [model.geom(n).id for n in ('base_plate', 'carriage_plate')]
                    stages = [[i for i in range(model.ngeom) if model.geom_bodyid[i] == b and i not in plates]
                              for b in (fixed, moving)]
                    self.assertEqual([len(ids) for ids in stages], [count, count])
                    for q in (0., .15, .3):
                        data.qpos[model.joint('lift').qposadr] = q
                        mujoco.mj_forward(model, data)
                        for outer, inner in zip(*stages):
                            np.testing.assert_allclose(data.geom_xpos[outer,:2], data.geom_xpos[inner,:2])
                            ids = [plates[0], outer, inner, plates[1]]
                            z, half = data.geom_xpos[ids,2], model.geom_size[ids,2]
                            self.assertTrue(np.all(model.geom_rgba[ids,3] > 0))
                            self.assertTrue(np.all(model.geom_contype[ids] & model.geom_conaffinity[ids]))
                            self.assertLessEqual(max((z-half)[1:] - (z+half)[:-1]), 1e-7)
                            self.assertLess((z-half)[2], (z+half)[1])
                            self.assertAlmostEqual(z[-1]+half[-1] - (z[0]-half[0]), .5+q)

    def test_lifting_column_carries_an_arm_and_holds(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            fixtures.design('lifting_column', {'profile': 'HFS8-8080', 'height_m': 0.5, 'stroke_m': 0.3, 'rated_force_N': 1500,
                                               'kp_N_m': 1e6, 'top_standard': 'ur:base-4xM8'}, folder / 'lift', name='lift')
            spec = {'schema': 'ars.robot-composition.v1', 'name': 'ur5e-on-lift', 'root': {'part': {'pack': str(folder / 'lift')}, 'instance': 'lift'},
                    'edges': [{'parent': 'lift', 'port': 'top', 'child': {'part': ARM, 'instance': 'arm'}, 'child_port': 'base'},
                              {'parent': 'arm', 'child': {'part': GRIPPER, 'instance': 'arm/gripper'}}], 'composer': 'ars-compose-tree-1'}
            result = compose_tree(spec, folder / 'robot', repo=ROOT, source_root=ROOT / 'third_party/mujoco_menagerie', cache_root=folder / 'cache')
            self.assertFalse(any('physics_options' in edge for edge in result['edges']))
            prepared = RobotManager(folder / 'robot', folder / 'cache').prepare(result['manifest'])
            semantics = prepared.ir.semantics
            self.assertEqual(semantics['channels']['lift']['kind'], 'torso'); self.assertEqual(set(semantics['tcp_frames']), {'arm'})
            self.assertNotIn('lift', semantics['tcp_frames']['arm']['joints'])
            checks = rows(fixture_checks(result['manifest'], samples=40))
            self.assertTrue(checks['lift.rated_force_N']['passed'])
            manifest = Path(result['manifest']); scene = folder / 'scene.json'
            scene.write_text(json.dumps(dict(schema_version=1, solver='mujoco', bodies=[], ground_height=-10,
                robots=[dict(name='robot', pack=str(manifest), source_root=str(manifest.parent), position=[0, 0, 0])])))
            execution = compile_scene(load_project(scene)[0], device='cpu', use_cuda_graph=False, cache=folder / 'cache')
            self.addCleanup(execution.close)
            carriage = next(i for i, label in enumerate(execution.model.body_label) if label.endswith('/carriage'))
            with execution.read_state() as state: z0 = float(state.body_q.numpy()[carriage, 2])
            execution.step(200)
            self.assertIsNone(execution.fault)
            with execution.read_state() as state: z1 = float(state.body_q.numpy()[carriage, 2])
            print('lifting column carriage sag under UR5e + 2F-85 over 200 steps (m):', z0 - z1)
            self.assertLess(abs(z0 - z1), 1e-3)


if __name__ == '__main__': unittest.main()
