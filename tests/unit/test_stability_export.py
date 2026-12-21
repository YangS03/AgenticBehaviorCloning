"""PHY-02b rest probe export (rubric proposal 6.7): robots are held as ARS holds them, never pinned, and a scene whose
physics the native rigid model lacks (particles, effects writing rigid or particle state) is judged in ARS."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ars.base.contracts.physics.effects import CONTROL_STACK, FBA, PASSIVE_FORCE, STEP_STATE, WIPING, WRITING, Effect
from ars.world.physics.probes.stability import unrepresented

REPO = Path(__file__).resolve().parents[2]
LIMITS = {'displacement_max_m': .001, 'rotation_max_deg': .5}


def fake(particles, *infos):
    effects = []
    for info in infos:
        effect = Effect()
        effect.info = info
        effects.append(effect)
    return SimpleNamespace(model=SimpleNamespace(particle_count=particles), effects=effects)


class Unrepresented(unittest.TestCase):
    def test_particles_and_state_writers_are_named(self):
        self.assertEqual(unrepresented(fake(0, WRITING, WIPING)), [])
        self.assertEqual(unrepresented(fake(12, FBA, WRITING)), ['12 particles', 'fba'])
        self.assertEqual(unrepresented(fake(0, PASSIVE_FORCE, CONTROL_STACK)), ['control_stack', 'passive_force'])

    def test_control_stack_writes_joint_forces_only_with_a_feed_forward(self):
        from ars.world.physics.control.stack import ControlStack
        self.assertIn('joint_f', CONTROL_STACK.writes)
        self.assertTrue(set(CONTROL_STACK.writes) <= set(STEP_STATE))
        stack = ControlStack(None)
        stack.gravity = {'arm': None}  # the pack declares no gravity factors other than 1: native actuators suffice
        self.assertEqual(unrepresented(SimpleNamespace(model=SimpleNamespace(particle_count=0), effects=[stack])), [])
        stack.gravity['arm'] = object()
        self.assertEqual(unrepresented(SimpleNamespace(model=SimpleNamespace(particle_count=0), effects=[stack])),
                         ['control_stack'])


class Export(unittest.TestCase):
    def test_robot_is_not_pinned(self):
        from ars.base.contracts.scene.solver import SolverOptions
        from ars.base.project.loading import load_project
        from ars.world.scene.compiler import compile_scene
        from ars.world.physics.probes.stability import export_rigid, simulate
        config = load_project(REPO / 'tests/fixtures/joints.json')[0]  # two neutral-pack robots, no initial_ctrl
        config = replace(config, solver='mujoco', gravity=-9.81,
                         solver_options=replace(config.solver_options or SolverOptions(), sleep=False))
        with tempfile.TemporaryDirectory() as cache:
            ex = compile_scene(config, device='cpu', use_cuda_graph=False, cache=cache, warmup=False)
            try:
                armature = ex.solver.mj_model.dof_armature.copy()
                model, data, labels, info = export_rigid(ex, config)
            finally:
                ex.close()
        self.assertNotIn('held', info)
        self.assertEqual(info.pop('unrepresented'), [])
        np.testing.assert_array_equal(model.dof_armature, armature)  # no pinning armature on the robot joints
        self.assertEqual(set(info['links'].values()), {'fixtureA', 'fixtureB'})
        result = simulate(model, data, labels, LIMITS, .001, horizon=.5, budget=np.inf, **info)
        self.assertEqual(set(result['robot_drift']), {'fixtureA', 'fixtureB'})


MOBILE = '''<mujoco model="mobile"><option timestep=".002"/><worldbody><body name="chassis" pos="0 0 .5"><geom type="box" size=".1 .1 .05" mass="5"/>
  <body name="wheel" pos="0 .15 -.05"><joint name="spin" axis="0 1 0" damping="1"/><geom type="cylinder" zaxis="0 1 0" size=".05 .02" mass="1"/></body>
  <body name="wrist" pos=".3 0 0"><joint name="roll" axis="1 0 0" damping="1"/><geom size=".02" mass=".5"/>
    <body name="palm" pos=".05 0 0"><geom type="box" size=".01 .05 .01" mass=".2"/>
      <body name="jaw_a" pos=".03 .03 0"><joint name="slide_a" type="slide" axis="0 -1 0" range="0 .03" damping="5"/>
        <geom type="box" size=".02 .005 .01" mass=".05"/><body name="pad" pos=".02 0 0"><geom type="box" size=".005 .005 .01" mass=".01"/></body></body>
      <body name="jaw_b" pos=".03 -.03 0"><joint name="slide_b" type="slide" axis="0 1 0" range="0 .03" damping="5"/>
        <geom type="box" size=".02 .005 .01" mass=".05"/></body></body>
    <body name="lamp" pos="0 0 .05"><joint name="tilt" axis="0 1 0" damping="1"/><geom size=".01" mass=".05"/></body></body>
  </body></worldbody>
  <equality><joint joint1="slide_b" joint2="slide_a"/></equality>
  <actuator><position name="drive" joint="spin" kp="50"/><position name="turn" joint="roll" kp="50"/>
    <position name="aim" joint="tilt" kp="5"/><position name="close" joint="slide_a" kp="200" ctrlrange="0 .03"/></actuator>
  <keyframe><key name="home" ctrl="0 0 0 0"/></keyframe></mujoco>'''


class GrippingLinks(unittest.TestCase):
    def links(self, xml, actuators):
        import mujoco as mj
        from ars.world.physics.probes.stability import gripping_links
        model = mj.MjModel.from_xml_string(xml)
        found = gripping_links(model, mj.MjData(model), [model.actuator(a).id for a in actuators], set(range(1, model.nbody)))
        return {model.body(b).name for b in found}

    def test_jaws_their_mimic_and_the_palm(self):
        self.assertEqual(self.links(MOBILE, ['close']), {'palm', 'jaw_a', 'pad', 'jaw_b'})

    def test_linkage_and_tendon_fingers_and_suction_cup(self):
        xml = '''<mujoco><worldbody><body name="arm"><joint name="lift"/><geom size=".1"/><body name="base"><geom size=".01"/>
          <body name="crank"><joint name="c" axis="0 1 0"/><geom size=".01"/></body>
          <body name="follower" pos=".1 0 0"><joint name="f" axis="0 1 0"/><geom size=".01"/><body name="tip"><geom size=".01"/></body></body>
          <body name="thumb"><joint name="t" axis="0 1 0"/><geom size=".01"/></body></body>
          <body name="cup"><geom size=".01"/></body></body></worldbody>
          <tendon><fixed name="pull"><joint joint="c" coef="1"/><joint joint="t" coef="-1"/></fixed></tendon>
          <equality><connect body1="crank" body2="follower" anchor="0 0 0"/></equality>
          <actuator><motor name="grip" tendon="pull"/><adhesion name="vacuum" body="cup" ctrlrange="0 1"/></actuator></mujoco>'''
        self.assertEqual(self.links(xml, ['grip']), {'base', 'crank', 'follower', 'tip', 'thumb'})
        self.assertEqual(self.links(xml, ['vacuum']), {'cup'})

    def test_exported_holders_and_a_support_under_a_moving_wheel(self):
        """The wheel turns on a free plank that lies still: the plank is judged in the world, not in the wheel."""
        from xml.etree import ElementTree
        from ars.base.contracts.scene.solver import SolverOptions
        from ars.base.project.loading import load_project
        from ars.world.robots.library.authoring import publish
        from ars.world.scene.compiler import compile_scene
        from ars.world.physics.probes.stability import export_rigid, simulate
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            channel = lambda name, kind: dict(actuators=[name], kind=kind, meaning='joint position')
            publish(root / 'pack', 'mobile', ElementTree.fromstring(MOBILE), dict(home='home', channels=dict(
                wheels=channel('drive', 'base'), arm=channel('turn', 'arm'), lamp=channel('aim', 'head'), claw=channel('close', 'gripper'))),
                dict(schema='ars.robot-provenance.v1'))
            (root / 'scene.json').write_text(json.dumps(dict(
                schema_version=1, solver='mujoco', implicit_ground=False, control_hz=50, substeps=10, contact_gap=0,
                statics=[dict(name='floor', kind='box', position=[0, 0, .3502], half_extents=[2, 2, .01])],
                bodies=[dict(name='plank', position=[0, .15, .3802], half_extents=[.04, .04, .02], density=5000.)],
                robots=[dict(name='rover', pack='pack/manifest.json', source_root='pack', position=[0, 0, 0],
                             initial_ctrl=dict(drive=.0, close=.0))])))
            config = load_project(root / 'scene.json')[0]
            config = replace(config, solver_options=replace(config.solver_options or SolverOptions(), sleep=False))
            ex = compile_scene(config, device='cpu', use_cuda_graph=False, cache=root / 'cache', warmup=False)
            try:
                model, data, labels, info = export_rigid(ex, config)
            finally:
                ex.close()
            info.pop('unrepresented')
            held = {info['contact_names'][b].rsplit('/', 1)[-1] for b in info['holders']}
            self.assertEqual(held, {'palm', 'jaw_a', 'pad', 'jaw_b'})
            self.assertEqual(sorted(labels.values()), ['plank'])
            # Turn the wheel a quarter of a turn on the frictionless plank.
            model.geom_friction[:] = [1e-5, 1e-5, 1e-5]
            wheel = next(b for b in info['links'] if model.body(b).name.endswith('wheel'))
            data.ctrl[:] = 0
            data.ctrl[next(a for a in range(model.nu) if model.jnt_bodyid[model.actuator_trnid[a, 0]] == wheel)] = np.pi / 2
            result = simulate(model, data, labels, LIMITS, .001, horizon=2., **info)
            self.assertGreater(result['robot_drift']['rover']['max_rotation_deg'], 30)
            self.assertIsNone(result['failure'])
            every_link = dict(info, holders=sorted(info['links']))  # what a wheel counted as a gripper reports
            self.assertIn('plank', simulate(model, data, labels, LIMITS, .001, horizon=2., **every_link)['failure'] or '')


class WatchRoute(unittest.TestCase):
    def test_unrepresented_scene_goes_to_the_coupled_route(self):
        from ars.base.process.stability import StabilityWatch
        from ars.front.cli.stability_watch import _check
        from test_stability_watch import scene
        with tempfile.TemporaryDirectory() as folder:
            repo = scene(Path(folder), 1.)  # a block 1 m above the shelf: the native probe alone reports a fall
            watch = StabilityWatch.for_repo(repo)
            tree = repo.tree()
            watch.current.write_text(tree)
            watch.generation.write_text('one')
            (Path(folder) / 'scratch').mkdir()
            with patch('ars.world.physics.probes.stability.unrepresented', return_value=['40 particles']):
                _check(repo.scene_json, tree, Path(folder) / 'scratch', 'one')
            record = json.loads(watch.record(tree).read_text())
            self.assertEqual((record['failure'], record['coupled'], record['unrepresented']), (None, True, ['40 particles']))


if __name__ == '__main__':
    unittest.main()
