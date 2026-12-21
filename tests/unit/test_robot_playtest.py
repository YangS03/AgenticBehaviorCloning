"""Cited playtest configuration and action/state unit mapping."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import mujoco

import numpy as np

from ars.base.contracts.robots.playtest_config import read_config
from ars.world.robots.parts.playtest.config import mapped_columns, object_parameters

ROOT = Path(__file__).resolve().parents[2]


class PlaytestVideo(unittest.TestCase):
    def test_rendered_views_and_sample_times(self):
        import av
        from ars.world.robots.parts.playtest.media import Recorder
        front = np.full((360, 480, 3), [220, 30, 40], dtype=np.uint8)
        side = np.full((360, 480, 3), [30, 210, 50], dtype=np.uint8)
        render = Mock(return_value=[front, side])
        with TemporaryDirectory() as directory:
            out = Path(directory)
            recorder = Recorder(out, render)
            for time in (0., .01, .09, .1):
                recorder.capture(time, 'moving')
            recorder.close()
            self.assertEqual(render.call_count, 2)
            self.assertEqual(recorder.times, [0., .1])
            with av.open(str(out / 'front-side.mp4')) as video:
                frames = [frame.to_ndarray(format='rgb24') for frame in video.decode(video=0)]
            self.assertEqual(len(frames), 2)
            for frame in frames:
                np.testing.assert_allclose(frame[180, 240], front[180, 240], atol=5)
                np.testing.assert_allclose(frame[180, 720], side[180, 240], atol=5)
            self.assertTrue((out / 'contact-sheet.png').is_file())


class PlaytestConfig(unittest.TestCase):
    def test_verified_step_and_override(self):
        from ars.app.evaluation.robots import playtest
        from ars.world.robots.parts.playtest import scenarios

        manifest = ROOT / 'content/robots/arms/so101/manifest.json'
        with TemporaryDirectory() as out, patch.object(playtest, 'pack_coverage', return_value={}), \
                patch.object(scenarios, 'hold', return_value={'passed': True}) as hold:
            for dt, expected in ((None, .005), (.0025, .0025)):
                report = playtest.run(manifest, out, scenarios=['hold'], dt=dt)
                self.assertEqual(hold.call_args.args[1]['physics_step']['substeps'], round(.01 / expected))
                self.assertEqual(report['dt_s'], expected)

    def test_configuration_and_mapping(self):
        config = read_config(ROOT / 'content/robots/assemblies/franka-panda-robotiq-2f85/playtest.json')
        result = mapped_columns({'joint_position': [[0., 1., 2., 3., 4., 5., 6.], [1., 2., 3., 4., 5., 6., 7.]]}, config['rollout']['actions'])
        np.testing.assert_allclose(result['joint7'], [6., 7.])
        grip = mapped_columns({'gripper_position': [0., .5, 1.]}, {'grip': config['rollout']['gripper']['action']})
        np.testing.assert_allclose(grip['grip'], [0., 127.5, 255.])
        spec = {'shape': 'box', 'size_m': {'value': [.2, .2, .12], 'source': 'unit fixture'},
                'mass_kg': {'value': .35, 'source': 'unit fixture'}}
        clamped = object_parameters(config, spec)
        np.testing.assert_allclose(clamped['size_m'], [.0765 / np.sqrt(2), .0765 / np.sqrt(2), .12])
        angle = {'angle': {'column': 'a', 'units': 'deg', 'scale': {'value': -1., 'source': 'fixture'},
                           'offset': {'value': .1, 'source': 'fixture'}}}
        np.testing.assert_allclose(mapped_columns({'a': [180.]}, angle)['angle'], [.1 - np.pi])

    def test_static_sag_from_rollout(self):
        from ars.world.robots.parts.playtest.rollout import static_sag
        time = np.arange(0, 3, .02)
        command = np.where(time >= 1, .5, 0.)
        state = np.where(time >= 1, .48 * (1 - np.exp(-(time - 1) / .05)), 0.)
        data = dict(state_time=time, action_time=time, actions=dict(a=command, b=np.zeros_like(time)),
                    states=dict(a=state, b=np.full_like(time, -.01)))
        reference = static_sag(data, ['a', 'b'], 'synthetic rollout')
        points = reference['points']['value']
        self.assertEqual([p['command']['a'] for p in points], [0., .5])
        np.testing.assert_allclose([[p['gap']['a'], p['gap']['b']] for p in points], [[0., .01], [.02, .01]], atol=1e-6)
        self.assertIn('synthetic rollout', reference['tolerance']['source'])
        # The second point keeps the recorded step into it, so the playtest reaches it from the same side.
        approach = points[1]['approach']
        self.assertEqual(approach['t_s'][-1], 0.)
        self.assertEqual(approach['commands']['a'][0], 0.)
        self.assertEqual(approach['commands']['a'][-1], .5)
        self.assertAlmostEqual(approach['window_s'], .5, places=6)

    def test_hand_transit_checks_the_swept_path(self):
        from ars.world.robots.grasp.approach import Stage, preview

        model = mujoco.MjModel.from_xml_string("""<mujoco><option gravity="0 0 0"/>
          <worldbody><body name="palm"><joint name="drive" type="slide" axis="1 0 0"/>
          <geom type="sphere" size=".01" mass=".5"/></body><body name="part" pos=".05 0 0">
          <freejoint/><geom type="cylinder" size=".01 .02"/></body></worldbody>
          <actuator><position joint="drive" kp="1000" kv="10"/></actuator></mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        initial = data.qpos.copy()
        robot = np.arange(model.nbody) == model.body('palm').id
        # Both endpoints clear the target. The sweep between them hits its side.
        stage = Stage('clearance', np.array([.1]), 1.)
        self.assertEqual(preview(model, data, model.body('part').id, robot, [stage]), 'target contact in transit')
        np.testing.assert_array_equal(data.qpos, initial)

    def test_sweep_stops_at_filtered_self_contact(self):
        """A pack that excludes a non-adjacent pair still stops where the real links meet."""
        from ars.world.robots.parts.playtest.scenarios import self_contact_free
        from ars.world.robots.parts.playtest.self_collision import SelfCollision
        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody><body name="base"><geom type="box" size=".05 .05 .05"/>
          <body name="l1"><joint name="j1" axis="0 1 0" range="-3.1 3.1"/><geom type="capsule" fromto="0 0 0 0 0 .4" size=".03"/>
          <body name="l2" pos="0 0 .4"><joint name="j2" axis="0 1 0" range="-3.1 3.1"/>
          <geom type="capsule" fromto="0 0 0 0 0 .3" size=".01"/>
          <body name="l3" pos="0 0 .3"><joint name="j3" axis="0 1 0" range="-3.1 3.1"/><geom type="sphere" size=".05"/>
          </body></body></body></body></worldbody><contact><exclude body1="l1" body2="l3"/></contact></mujoco>""")
        checker = SelfCollision(model, np.zeros(3))
        names = sorted(tuple(checker.describe(k, 0.)['bodies']) for k in range(len(checker.first)))
        self.assertEqual(names, [('base', 'l2'), ('base', 'l3'), ('l1', 'l3')])  # parent-child pairs are not checked
        self.assertEqual(checker.summary()['filtered_pairs'], 1)
        rig = SimpleNamespace(self_collision=checker, problem=SimpleNamespace(joints=('j1', 'j2', 'j3'), qpos_indices=(0, 1, 2)),
                              live_qpos=lambda: np.zeros(3))
        reachable, contact = self_contact_free(rig, {'j1': 0., 'j2': 3.1, 'j3': 0.})
        # The sphere (r 5 cm) on l2's tip (30 cm) meets l1 (r 3 cm) when .3 sin(pi - q) = .08.
        self.assertAlmostEqual(reachable['j2'], np.pi - np.arcsin(.08 / .3), delta=.006)
        self.assertEqual(contact['bodies'], ['l1', 'l3'])
        self.assertTrue(contact['filtered_by_model'])
        self.assertEqual(self_contact_free(rig, {'j1': 0., 'j2': 2., 'j3': 0.}), ({'j1': 0., 'j2': 2., 'j3': 0.}, None))

    def test_sweep_targets_of_continuous_joints(self):
        """Kinova Gen3 (continuous joints 1, 3, 5, 7): the targets of an unlimited range were NaN and the sweep failed
        with 'cannot convert float NaN to integer'; an unlimited joint sweeps one turn centred on its home angle."""
        from ars.world.robots.parts.playtest.scenarios import sweep_targets
        self.assertEqual(sweep_targets(-1., 1., .5), (-.9, .9))
        lo, hi = sweep_targets(-np.inf, np.inf, np.pi)
        self.assertAlmostEqual(lo, np.pi - .9 * np.pi)
        self.assertAlmostEqual(hi, np.pi + .9 * np.pi)


    def test_timelapse_refuses_pack_directory(self):
        import tempfile
        from ars.world.robots.parts.playtest.media import timelapse
        with tempfile.TemporaryDirectory() as folder:
            pack = Path(folder) / 'sample-pack'
            pack.mkdir()
            (pack / 'manifest.json').write_text('{}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'refuses to write inside a robot pack'):
                timelapse(Path(folder) / 'in.mp4', pack / 'motion.mp4')


if __name__ == '__main__':
    unittest.main()
