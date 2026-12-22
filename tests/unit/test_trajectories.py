"""Trajectory contract/export and replay v1/v2 loader share the same published states."""
import copy
import hashlib
import json
import importlib.util
from pathlib import Path
import tempfile
import unittest

from ars.base.contracts.recording.trajectory import trajectory_id, validate_trajectory
from ars.base.records.samples import write_samples
from ars.app.learning.init_state.trajectories import export, load, write


class Trajectories(unittest.TestCase):
    def test_grasp_onsets(self):
        from ars.app.learning.init_state.trajectories import grasp_onsets
        held = [(0, []), (5, [1]), (10, [1, 2]), (15, []), (20, [1])]
        self.assertEqual(grasp_onsets(held, [1, 2]), [(5, 1), (10, 2), (20, 1)])
        self.assertEqual(grasp_onsets(held, [2]), [(10, 2)])

    def test_formats_export_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            states = [dict(schema='ars.robot-state.v6', body_names=['object'], time_s=t, step=step,
                           body_q=[[0, 0, 0, 0, 0, 0, 1]], usage={'tokens': 3}) for t, step in [(2., 200), (2.1, 210), (3., 300)]]
            result = dict(episode_id='demo', state='succeeded', reason='goal', coord=dict(step=300), usage={})
            (root / 'episode-demo-outcome.json').write_text(json.dumps(result))
            (root / 'episode-demo-task.json').write_text(json.dumps(dict(scene_sha256='a' * 64)))
            replay = root / 'episode-demo-replay.json'
            inline = [dict(t_s=s['time_s'], state=s) for s in states]
            replay.write_text(json.dumps(dict(schema='ars.replay.v1', samples=inline, goal_results={'success': True})))
            self.assertEqual(load(replay, ['object'])[0], inline)
            metadata = dict(scene_file_id='b' * 64, code_commit='c' * 40)
            from contextlib import redirect_stdout
            from io import StringIO
            from ars.front.cli.main import main
            metadata_path = root / 'metadata.json'
            metadata_path.write_text(json.dumps(metadata))
            with redirect_stdout(StringIO()):
                self.assertEqual(main(['trajectories', 'export', str(replay), '--out', str(root / 'v1'),
                                       '--metadata', str(metadata_path)]), 0)
            first = root / 'v1/trajectory.json'
            write_samples(root / 'replay.npz', states)
            replay.write_text(json.dumps(dict(schema='ars.replay.v2', goal_results={'success': True},
                samples=dict(file='replay.npz', sha256=hashlib.sha256((root / 'replay.npz').read_bytes()).hexdigest(),
                             t_s=[s['time_s'] for s in states]))))
            self.assertEqual(load(replay)[0], inline)
            second = export(replay, root / 'v2', metadata=metadata)[0]
            self.assertEqual(load(first)[0], load(second)[0])
            self.assertEqual(load(export(root, root / 'run-export', metadata=metadata)[0])[0], load(first)[0])
            from ars.base.project.store import ProjectStore, pack
            payload = root / 'pack-identity'
            payload.mkdir()
            (payload / 'manifest.json').write_text(json.dumps(dict(episodes=[dict(trajectory='episode/trajectory.json')])))
            store = ProjectStore.create(root / 'store', 'exec')
            store.save({'identity': payload, 'episode': Path(first).parent}, label='recorded')
            pack(store.path, root / 'recorded.arsexec')
            self.assertEqual(load(export(root / 'recorded.arsexec', root / 'packed-export')[0])[0], load(first)[0])
            header = json.loads(Path(first).read_bytes())
            clean = [s['state'] for s in load(first)[0]]
            self.assertNotIn('usage', clean[0])
            self.assertEqual(header['t_s'], [0., .10000000000000009, 1.])
            header['segment'] = dict(kind='full', source=dict(episode_id='demo'),
                                     range=dict(t_start_s=2., t_end_s=3., step_start=200, step_end=300,
                                                sample_start=0, sample_end=2),
                                     curator=dict(role='teacher', tier=2), reason='successful placement')
            particles = [dict(s, schema='ars.robot-particle-state.v1') for s in clean]
            self.assertEqual(load(write(root / 'particles', particles, header))[0][0]['state']['schema'],
                             'ars.robot-particle-state.v1')  # a robot scene with a liquid, grains or cloth
            segmented = write(root / 'segment', clean, header)
            self.assertEqual(json.loads(Path(segmented).read_bytes())['segment'], header['segment'])
            curated = dict(header, outcome=dict(header['outcome'], state='subgoal'),
                           agent_log=dict(file='student.jsonl', sha256='d' * 64),
                           segment=dict(kind='subgoal',
                               source=dict(episode_id='demo', attempt_id='attempt-1', attempt_index=0,
                                           trace_trajectory_id='e' * 64, trace_sha256='f' * 64),
                               range=dict(step_start=200, step_end=300, sample_start=0, sample_end=2,
                                          t_start_s=2., t_end_s=3.),
                               start_origin=dict(kind='cold', ref=None),
                               curator=dict(session=1, tier=2, role='teacher', model='test', tool_call_seq=4),
                               label=dict(phase='place', text='placement'), reason='predicate satisfied',
                               end_evidence=dict(kind='predicate', predicate_sha256='a' * 64, satisfied_step=300),
                               hints=dict(before_start=0, inside=1, intervention_ids=['hint-1'], hint_free=False),
                               student=dict(session=2, fresh=True)))
            for name, document in [('subgoal', curated), ('whole', dict(header, segment=None))]:
                saved = write(root / name, clean, document)
                self.assertEqual(load(saved)[0], load(first)[0])
                restored = json.loads(Path(saved).read_bytes())
                for key in ('segment', 'outcome', 'agent_log'):
                    self.assertEqual(restored.get(key), document.get(key))
            for field, value in [('t_end_s', 2.), ('step_end', 199)]:
                bad = copy.deepcopy(header)
                bad['segment']['range'][field] = value
                bad['trajectory_id'] = trajectory_id(bad)
                with self.assertRaisesRegex(ValueError, 'segment range'):
                    validate_trajectory(bad, clean, header['samples']['sha256'])
            bad = copy.deepcopy(header)
            bad['segment']['source_episode_id'] = 'demo'
            bad['trajectory_id'] = trajectory_id(bad)
            with self.assertRaisesRegex(ValueError, 'segment provenance'):
                validate_trajectory(bad, clean, header['samples']['sha256'])
            header['trajectory_id'] = trajectory_id(header)
            for field, value, message in [('t_s', [0., .9, .1], 'times'), ('trajectory_id', '0' * 64, 'header hash')]:
                bad = copy.deepcopy(header); bad[field] = value
                if field != 'trajectory_id':bad['trajectory_id'] = trajectory_id(bad)
                with self.assertRaisesRegex(ValueError, message):
                    validate_trajectory(bad, clean, header['samples']['sha256'])
            with self.assertRaisesRegex(ValueError, 'samples hash'):
                validate_trajectory(header, clean, '0' * 64)
            changed = copy.deepcopy(clean); changed[-1]['body_names'] = ['other']
            with self.assertRaisesRegex(ValueError, 'bodies'):
                validate_trajectory(header, changed, header['samples']['sha256'])
            with self.assertRaisesRegex(ValueError, 'bodies'):
                load(replay, ['other'])

    @unittest.skipUnless(importlib.util.find_spec('rsl_rl'), 'rsl_rl not installed')
    def test_two_iteration_cpu_curves(self):
        """Real PPO/logger and RLEnv statistics; deterministic CPU transitions (MJCF fleets require CUDA)."""
        import copy
        import time
        from types import SimpleNamespace
        import torch
        from ars.app.learning.ppo.runner import DEFAULT_PPO, _runner_class
        from ars.app.learning.init_state.samplers import ResetSampler
        from ars.app.learning.tasks.goal.env import RLEnv

        class Env(RLEnv):
            def __init__(self):
                self.device = torch.device('cpu')
                self.num_envs, self.num_actions, self.num_obs = 2, 1, 1
                self.joint_mode = 'absolute'
                self.reward = SimpleNamespace(terms=['joint_vel'])
                provenance = [dict(tau=.05 * (i % 2), trajectory_id=str(i // 2)) for i in range(4)]  # display groups 0, 1
                self.sampler = ResetSampler(dict(kind='uniform'), ['trajectory'] * 4,
                                            provenance=provenance, seed=3, device='cpu')
                self.state_of = self.sampler.sample(2)
                self.episode_length_buf = torch.zeros(2, dtype=torch.long)
                self.max_episode_length = 2
                self._clear_stats()

            def get_observations(self):
                return self.state_of[:, None].float(), {'observations': {}}

            def step(self, actions):
                self.episode_length_buf += 1
                done = self.episode_length_buf == 2
                hits = done & (self.state_of % 2 == 0)
                self.state_totals.index_add_(0, self.state_of, torch.stack((done, hits), 1).long())
                self.family_totals[0, :2] += torch.stack((done.sum(), hits.sum()))
                self.totals[0] += 1
                self.totals[1] += done.sum()
                self.totals[2] += hits.sum()
                self.totals[self.STATS.index('length')] += 2 * done.sum()
                self.sampler.record_where(done, self.state_of, hits)
                states = self.sampler.sample_where(done)
                self.state_of.copy_(torch.where(done, states, self.state_of))
                self.episode_length_buf[done] = 0
                return self.state_of[:, None].float(), hits.float(), done, {'observations': {}}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = copy.deepcopy(DEFAULT_PPO)
            cfg.update(num_steps_per_env=4, empirical_normalization=False)
            cfg['policy'].update(actor_hidden_dims=[8], critic_hidden_dims=[8])
            cfg['algorithm'].update(num_mini_batches=1, num_learning_epochs=1)
            runner = _runner_class()(Env(), cfg, log_dir=str(root / 'logs'), device='cpu')
            runner.ars_started, runner.ars_gpu_hours, runner.ars_sampler_every = time.time(), 1., 10
            with (root / 'curves.jsonl').open('w') as runner.ars_curves:
                runner.learn(num_learning_iterations=2)
            runner.writer.close()
            curves = [json.loads(line) for line in (root / 'curves.jsonl').read_text().splitlines()]
            self.assertEqual([line['iteration'] for line in curves], [0, 1])
            for line in curves:
                self.assertEqual(set(line['strata']), {'trajectory/bin0', 'trajectory/bin1'})
                self.assertEqual(sum(s['episodes'] for s in line['strata'].values()), line['episodes'])
                self.assertEqual(set(line['trajectories']), {'0', '1'})
                for name, row in line['strata'].items():
                    self.assertEqual(set(row), {'states', 'episodes', 'success', 'draws', 'sgs_p'})
                    self.assertEqual(row['states'], 2)
                    self.assertEqual(row['success'], (1. if name.endswith('bin0') else 0.) if row['episodes'] else None)
                self.assertEqual(line['earliest_bin_success'], line['strata']['trajectory/bin0']['success'])
                source_episodes = sum(t['overall']['episodes'] for t in line['trajectories'].values())
                self.assertEqual(source_episodes, line['episodes'])
