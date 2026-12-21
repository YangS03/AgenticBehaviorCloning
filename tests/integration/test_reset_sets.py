"""Reset-set builder on a Panda and one cube (CPU, MuJoCo C): every family yields validated states, same seed same set."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from ars.base.records.artifacts import RunContext
from ars.base.contracts.learning.reset_set import COLUMNS, StateLayout, validate_reset_set
from ars.app.learning.init_state.reset_sets import PENETRATION_M, Builder, build, family_params, instant
from ars.base.tasks.goals import GoalEvaluator
from ars.base.tasks.definition import load_task

ROOT = Path(__file__).resolve().parents[2]
HEAD = 'a' * 40


def scene_files(root):
    scene = dict(schema_version=1, solver='mujoco', control_hz=100, substeps=2, solver_iterations=100, ground_height=0.,
                 contact_gap=0., bodies=[dict(name='cube', position=[.5, 0., .025], half_extents=[.025] * 3, density=500.,
                                              friction=.8)],
                 robots=[dict(name='arm', pack=str(ROOT / 'content/robots/arms/franka-panda/manifest.json'),
                              source_root=str(ROOT / 'third_party/mujoco_menagerie'), position=[0, 0, 0])])
    (root / 'scene.json').write_text(json.dumps(scene))
    task = dict(schema='ars.task.v1', name='cube_to_region', scene='scene.json',
                scene_sha256=hashlib.sha256((root / 'scene.json').read_bytes()).hexdigest(),
                goal=dict(kind='all', of=[dict(kind='body_axis', subject='cube', index=0, lower=.55, upper=.6),
                                          dict(kind='body_axis', subject='cube', index=1, lower=.1, upper=.15),
                                          dict(kind='body_axis', subject='cube', index=2, lower=.07, upper=.1)]),
                max_steps=500, seed=0, instructions=['push the cube'], terminate_on_success=True)
    (root / 'task.json').write_text(json.dumps(task))
    return load_task(root / 'task.json')


class ResetSets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.config.enable_cuda = False
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.cache = RunContext.create(task_id='reset-sets', candidate_commit=HEAD, repository=ROOT).cache
        cls.task = scene_files(cls.root)
        # A replay report of this scene: the arm driven from home towards the cube, one sample per 10 steps.
        builder = Builder(cls.task, {}, device='cpu', cache=cls.cache)
        samples = []
        for k in range(8):
            builder.e.robots.set_actuator_controls('arm', {'actuator2': .1 * k, 'actuator4': -2. + .1 * k})
            builder.e.step(10)
            state = builder.e.snapshot()
            samples.append(dict(t_s=state['time_s'], state=state))
        builder.close()
        cls.cube = samples[0]['state']['body_names'].index('cube')
        (cls.root / 'replay.json').write_text(json.dumps(dict(schema='ars.replay.v1', samples=samples)))
        cls.spec = dict(seed=5, attempts=50, families=dict(replay=dict(count=2, report='replay.json'),
                                              **{f: dict(count=2) for f in ('reaching', 'near_object', 'grasp', 'near_goal')}))
        cls.first = build(cls.task, cls.spec, cls.root / 'a', device='cpu', cache=cls.cache, spec_dir=cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_every_family_yields_validated_states(self):
        manifest = validate_reset_set(json.loads((self.root / 'a/reset_set.json').read_text()))
        self.assertEqual({f: d['count'] for f, d in manifest['families'].items()},
                         dict(replay=2, reaching=2, near_object=2, grasp=2, near_goal=2), self.first['rejections'])
        self.assertEqual(manifest['validation']['max_initial_penetration_m'], PENETRATION_M)
        layout = StateLayout(**manifest['layout'])
        with np.load(self.root / 'a/states.npz') as states:
            self.assertEqual({c: states[c].shape for c, _, _ in COLUMNS}, {c: (10, layout.width(c)) for c, _, _ in COLUMNS})
            self.assertFalse(states['joint_qd'].any())
            # Grasp rows hold the cube off the ground (its centre rests at 0.025 m) by contact alone.
            grasps = [i for i, r in enumerate(manifest['index']) if r['family'] == 'grasp']
            self.assertTrue((states['body_q'][grasps].reshape(len(grasps), -1, 7)[:, self.cube, 2] > .05).all())
        for record in manifest['index']:
            self.assertIn('goal', record['provenance'])
        replayed = [r['provenance'] for r in manifest['index'] if r['family'] == 'replay']
        self.assertTrue(all(len(p['report_sha256']) == 64 and 0 <= p['sample'] < 8 for p in replayed))

    def test_same_seed_same_set(self):
        second = build(self.task, self.spec, self.root / 'b', device='cpu', cache=self.cache, spec_dir=self.root)
        self.assertEqual(second['reset_set_sha256'], self.first['reset_set_sha256'])
        self.assertEqual((self.root / 'a/states.npz').read_bytes(), (self.root / 'b/states.npz').read_bytes())

    def test_parallel_build_equals_serial(self):
        parallel = build(self.task, self.spec, self.root / 'parallel', device='cpu', cache=self.cache, spec_dir=self.root,
                         workers=3)
        self.assertEqual(parallel['reset_set_sha256'], self.first['reset_set_sha256'])
        self.assertEqual((self.root / 'a/states.npz').read_bytes(), (self.root / 'parallel/states.npz').read_bytes())
        self.assertEqual(parallel['rejections'], self.first['rejections'])

    def test_family_geometry(self):
        manifest = json.loads((self.root / 'a/reset_set.json').read_text())
        for family in ('near_goal', 'near_object', 'reaching'):
            self.assertEqual(manifest['families'][family]['count'], 2, manifest['rejections'])
        builder = Builder(self.task, {}, device='cpu', cache=self.cache)
        self.addCleanup(builder.close)
        with np.load(self.root / 'a/states.npz') as states:
            for record in manifest['index']:
                family, i = record['family'], record['id']
                if family not in ('near_goal', 'near_object', 'reaching'):
                    continue
                builder.write(states['joint_q'][i], states['ctrl'][i])
                tcp = builder.tcp_pose()
                params = manifest['families'][family]['params']
                if family == 'reaching':
                    box = np.asarray(params['tcp_box'])
                    self.assertTrue(np.all(tcp[:3] >= box[0]) and np.all(tcp[:3] <= box[1]))
                    self.assertLessEqual(Rotation.from_quat(tcp[3:]).apply(builder.approach)[2], -.5)
                    continue
                obj = builder.body_q()[self.cube]
                grasp = obj[:3] + Rotation.from_quat(obj[3:]).apply(record['provenance']['grasp_local'])
                error = np.max(np.abs(tcp[:3] - grasp)) if family == 'near_goal' else np.linalg.norm(tcp[:3] - grasp)
                # near_object (omnireset.NearObject): the TCP noise is per TCP axis (+-offset_m), the closing moves the part
                # by at most moved_m, the servos hold within a few mm.
                self.assertLessEqual(error, .01 if family == 'near_goal'
                                     else np.sqrt(3) * params['offset_m'] + params['moved_m'] + .005)
                if family == 'near_goal':
                    source = manifest['index'][record['provenance']['held_source']]
                    self.assertEqual(source['family'], 'grasp')
                    self.assertFalse(GoalEvaluator(instant(self.task.goal))(builder.e.snapshot()).success)
                    for leaf in self.task.goal.of:
                        centre, radius = (leaf.lower + leaf.upper) / 2, (leaf.upper - leaf.lower) / 2
                        self.assertLessEqual(abs(obj[leaf.index] - centre), 1.5 * radius)
                    builder.e.step(1)
                    self.assertEqual(builder.held([self.cube]), [self.cube])

    def test_trajectory_frames_and_held_pose(self):
        """trajectory rows of state rest: the settle path (relax, rest validation), unchanged."""
        from collections import Counter
        from dataclasses import replace
        from ars.base.contracts.learning.reset_set import state_row
        from ars.app.learning.init_state.reset_sets import Rejected
        from ars.app.learning.init_state.trajectories import write
        from ars.base.tasks.definition import Goal
        builder = Builder(self.task, {}, device='cpu', cache=self.cache)
        self.addCleanup(builder.close)
        manifest = json.loads((self.root / 'a/reset_set.json').read_text())
        # A grasp can pass a single settle window and still rotate out during a longer hold.
        # Use a source that also survived the carry to a validated near-goal row.
        grasp = next(r['provenance']['held_source'] for r in manifest['index'] if r['family'] == 'near_goal')
        with np.load(self.root / 'a/states.npz') as arrays:
            builder.write(arrays['joint_q'][grasp], arrays['ctrl'][grasp])
        builder.e.step(1)
        snapshot = builder.e.snapshot()
        self.assertEqual(builder.held([self.cube]), [self.cube])
        before_tcp, before_body = builder.tcp_pose(), builder.body_q()[self.cube]
        source = dict(state=snapshot, held=[self.cube])
        params = family_params('trajectory', dict(state='rest'))
        q, ctrl, info = builder.candidate('trajectory', params, np.random.default_rng(8), source)
        builder.write(q, ctrl)
        after_tcp, after_body = builder.tcp_pose(), builder.body_q()[self.cube]
        def relative(tcp, body):
            rotation = Rotation.from_quat(tcp[3:]).inv()
            return rotation.apply(body[:3] - tcp[:3]), (rotation * Rotation.from_quat(body[3:])).as_matrix()
        for before, after in zip(relative(before_tcp, before_body), relative(after_tcp, after_body)):
            np.testing.assert_allclose(before, after, atol=2e-6)
        self.assertGreater(info['perturbation']['joint_max_rad'], 0.)
        trajectories = []
        for i in range(2):
            # 3.5 s runs on after the recorded success (step 300) and must never be sampled
            states = [dict(snapshot, time_s=t, step=round(t * 100)) for t in (2., 2.01, 2.8, 3., 3.5)]
            metadata = dict(scene_file_id=self.task.scene_file_sha256, scene_sha256=self.task.scene_file_sha256,
                            task_sha256=self.task.task_sha256, plan_id=None, code_commit=HEAD,
                            source=dict(kind='agent', tier=1, role='recon', usage={}, episode_id=str(i)),
                            outcome=dict(state='succeeded', reason='goal', step=300, goal_results={'success': True}),
                            control_dt_s=.01)
            trajectories.append(write(self.root / f'trajectory-{i}', states, metadata))
        # stride 0.5 s over the recorded times 0, 0.01, 0.8, 1.0: frames 0, 2 (nearest to 0.5) and 3 of each trajectory
        spec = dict(seed=3, attempts=30, families=dict(trajectory=dict(trajectories=trajectories, stride_s=.5,
                                                                      state='rest', joint_rad=.001, object_xy_m=.001)))
        output = self.root / 'trajectory-set'
        report = build(self.task, spec, output, device='cpu', cache=self.cache)
        self.assertEqual(report['counts']['trajectory'], 6, report)
        records = json.loads((output / 'reset_set.json').read_text())['index']
        self.assertEqual({r['state'] for r in records}, {'rest'})
        with np.load(output / 'states.npz') as states:
            self.assertFalse(states['joint_qd'].any() or states['body_qd'].any())   # settled
        counts = Counter((r['provenance']['sample'], r['provenance']['trajectory_id']) for r in records)
        names = sorted({r['provenance']['trajectory_id'] for r in records})
        self.assertEqual(len(names), 2)
        self.assertEqual(sorted(counts), [(i, name) for i in (0, 2, 3) for name in names])
        for row in records:
            self.assertTrue({'trajectory_id', 'trajectory_sha256', 'sample', 't_s', 'tau', 'held',
                             'joint_max_rad', 'object_shift_m', 'seed'} <= row['provenance'].keys())
            self.assertFalse({'time_bin', 't_norm'} & row['provenance'].keys())
            self.assertIn(row['provenance']['t_s'], [0., .7999999999999998, 1.])
            self.assertAlmostEqual(row['provenance']['tau'], row['provenance']['t_s'])  # success at 1.0 s
        self.assertEqual([(q['trajectory'], q['frame'], q['requested'], q['accepted']) for q in report['quotas']['trajectory']],
                         [(j, i, 1, 1) for j in (0, 1) for i in (0, 2, 3)])
        with self.assertRaisesRegex(ValueError, 'one row per frame at stride_s'):
            build(self.task, dict(spec, families=dict(trajectory=dict(spec['families']['trajectory'], count=8))),
                  self.root / 'trajectory-count', device='cpu', cache=self.cache)
        # Parallel workers and the optional trajectory checks: the same set as one process; options recorded when given.
        options = dict(penetration_check='after_relax', goal_satisfied_give_up=5)
        spec['families']['trajectory'].update(options)
        serial = build(self.task, spec, self.root / 'trajectory-options', device='cpu', cache=self.cache)
        parallel = build(self.task, spec, self.root / 'trajectory-parallel', device='cpu', cache=self.cache, workers=2)
        self.assertEqual(parallel['reset_set_sha256'], serial['reset_set_sha256'])
        self.assertEqual(parallel['quotas'], serial['quotas'])
        params = json.loads((self.root / 'trajectory-parallel/reset_set.json').read_text())['families']['trajectory']['params']
        self.assertEqual({k: params[k] for k in options}, options)
        default = json.loads((output / 'reset_set.json').read_text())['families']['trajectory']['params']
        self.assertFalse(set(options) & set(default))
        builder.source(np.asarray(state_row(snapshot, builder.layout), np.float32))
        builder.task = replace(self.task, goal=Goal('body_axis', subject='cube', index=0, lower=-10., upper=10.))
        with self.assertRaisesRegex(Rejected, 'goal_satisfied'):
            builder.attempt('trajectory', dict(params, joint_rad=0, object_xy_m=0, object_yaw_deg=0),
                            np.random.default_rng(0), source)

    def expert_trajectory(self, name):
        """The replay of setUpClass (the arm moving towards the cube) as a successful expert trajectory."""
        from ars.app.learning.init_state.trajectories import write
        samples = json.loads((self.root / 'replay.json').read_text())['samples']
        metadata = dict(scene_file_id=self.task.scene_file_sha256, scene_sha256=self.task.scene_file_sha256,
                        task_sha256=self.task.task_sha256, plan_id=None, code_commit=HEAD,
                        source=dict(kind='agent', tier=1, role='recon', usage={}, episode_id=name),
                        outcome=dict(state='succeeded', reason='goal', step=samples[-1]['state']['step'] + 10,
                                     goal_results={'success': True}),
                        control_dt_s=.01)
        return write(self.root / name, [s['state'] for s in samples], metadata), samples

    def test_dynamic_trajectory_rows_keep_expert_dynamics(self):
        """trajectory rows of state dynamic (the default): the expert's velocities and command kept exactly, no
        settle; a row written back is the stored row bitwise; a state that would explode is rejected."""
        from ars.app.learning.init_state.reset_sets import Rejected
        from ars.app.learning.init_state.trajectory_rows import TRAJECTORY_STATES, current_row, write_row
        path, samples = self.expert_trajectory('expert-dynamic')
        self.assertTrue(any(np.any(s['state']['joint_qd']) for s in samples))   # the expert moves
        spec = dict(seed=4, attempts=20, families=dict(trajectory=dict(trajectories=[path], stride_s=.1)))
        output = self.root / 'dynamic-set'
        report = build(self.task, spec, output, device='cpu', cache=self.cache)
        self.assertGreaterEqual(report['counts']['trajectory'], 4, report)
        self.assertEqual(report['counts']['trajectory'], len(report['quotas']['trajectory']), report)
        manifest = validate_reset_set(json.loads((output / 'reset_set.json').read_text()))
        params = manifest['families']['trajectory']['params']
        self.assertEqual({k: params[k] for k in TRAJECTORY_STATES['dynamic']}, TRAJECTORY_STATES['dynamic'])
        self.assertEqual(params['state'], 'dynamic')
        self.assertFalse({'relax_steps', 'max_object_tilt_deg'} & set(params))
        self.assertEqual({r['state'] for r in manifest['index']}, {'dynamic'})
        layout = StateLayout(**manifest['layout'])
        builder = Builder(self.task, {}, device='cpu', cache=self.cache)
        self.addCleanup(builder.close)
        from ars.base.contracts.learning.reset_set import state_row
        with np.load(output / 'states.npz') as states:
            rows = np.concatenate([states[c] for c, _, _ in COLUMNS], axis=1)
            self.assertTrue(states['joint_qd'].any())   # not settled
            for record, row in zip(manifest['index'], rows):
                source = builder.columns(np.asarray(state_row(samples[record['provenance']['sample']]['state'], layout),
                                                    np.float32))
                stored = builder.columns(row)
                # the expert's joint velocities exactly; the arm jitter moves joint and command alike, within joint_rad
                np.testing.assert_array_equal(stored['joint_qd'], source['joint_qd'])
                arm_q = stored['joint_q'][builder.arm_q] - source['joint_q'][builder.arm_q]
                arm_u = (stored['ctrl'] - source['ctrl'])[[builder.actuators.index(a) for a in builder.arm_u]]
                self.assertLessEqual(np.abs(arm_q).max(), params['joint_rad'] + 1e-6)
                np.testing.assert_allclose(arm_u, arm_q, atol=1e-6)
                # the row restored as RLEnv restores it: the same row, bitwise
                write_row(builder, row)
                self.assertTrue(np.array_equal(current_row(builder), row))
            self.assertEqual(report['rejections'].get('trajectory', {}).get('exploded', 0), 0)
            source = dict(state=samples[3]['state'], held=[])
            with self.assertRaisesRegex(Rejected, 'exploded'):
                builder.attempt('trajectory', dict(params, max_speed_m_s=0.), np.random.default_rng(0), source)

    def test_stopped_build_keeps_rows_and_resumes(self):
        """Rows are journaled as quotas finish: a build stopped partway assembles them (PARTIAL), and resuming it in
        the same directory gives the set of an uninterrupted build."""
        from unittest import mock
        from ars.app.learning.init_state import reset_sets
        from ars.app.learning.init_state.journal import assemble
        path, _ = self.expert_trajectory('expert-journal')
        spec = dict(seed=6, attempts=20, families=dict(trajectory=dict(trajectories=[path], stride_s=.1)))
        full = build(self.task, spec, self.root / 'journal-full', device='cpu', cache=self.cache)
        self.assertEqual(full['status'], 'COMPLETE')
        self.assertEqual(assemble(self.root / 'journal-full', 'COMPLETE')['reset_set_sha256'], full['reset_set_sha256'])
        evaluate, calls = reset_sets._evaluate, []
        def stop_at_third(*args):
            calls.append(args[4])
            if len(calls) == 3:
                raise KeyboardInterrupt
            return evaluate(*args)
        stopped = self.root / 'journal-stopped'
        with mock.patch.object(reset_sets, '_evaluate', stop_at_third), self.assertRaises(KeyboardInterrupt):
            build(self.task, spec, stopped, device='cpu', cache=self.cache)
        partial = json.loads((stopped / 'report.json').read_text())
        self.assertEqual(partial['status'], 'PARTIAL')
        manifest = validate_reset_set(json.loads((stopped / 'reset_set.json').read_text()))
        self.assertTrue(1 <= manifest['states']['count'] < sum(full['counts'].values()), manifest['states'])
        with self.assertRaisesRegex(ValueError, 'resume it'):
            build(self.task, spec, stopped, device='cpu', cache=self.cache)
        resumed = build(self.task, spec, stopped, device='cpu', cache=self.cache, resume=True)
        self.assertEqual(resumed['status'], 'COMPLETE')
        self.assertEqual(resumed['reset_set_sha256'], full['reset_set_sha256'])
        self.assertEqual(resumed['quotas'], full['quotas'])


if __name__ == '__main__':
    unittest.main()
