"""Run profile aggregator (ars.agent_workflows_verified.driver.run_profile): agent events and run files -> profile.json and profile.md."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from ars.agent_workflows_verified.driver import run_profile

T0 = 1000.


def ev(t, kind, **fields):
    return dict(schema='ars.agent-event.v1', t=T0 + t, kind=kind, session=fields.pop('session', 1), **fields)


def service(usage):
    """A stand-in agent service whose session 1 reports `usage` (the dict the test mutates)."""
    return SimpleNamespace(sessions={1: SimpleNamespace(backend=SimpleNamespace(usage=usage))})


class RunProfileTest(unittest.TestCase):
    def recorder(self):
        """One turn 0..100 s: model 0..10, shell checks 10..40, model 40..45, ars tool 45..50, the same checks again
        50..80 (failed), model 80..100; the run ends at 200 s (100 s with no agent turn)."""
        times = iter([T0, T0 + 200])
        recorder = run_profile.Recorder(clock=lambda: next(times))
        usage = {}
        listen = recorder.listener(service(usage))
        check = "/bin/bash -lc 'python -m ars.agent_workflows_verified.driver.checks --scene scene --phase pre-trial'"
        listen(ev(0, 'input', state='requested', origin='user', text='go'))
        listen(ev(0, 'session', state='busy'))
        listen(ev(5, 'message', id='m', role='assistant', delta='x'))
        usage.update(input=1000, cached_input=800, output=50)
        listen(ev(10, 'tool_call', id='a', tool='shell', title=check, status='running'))
        listen(ev(20, 'tool_call', id='a', delta='partial output'))
        listen(ev(40, 'tool_call', id='a', tool='shell', title=check, status='completed', output='x' * 300, exit_code=0,
                  final=True))
        usage.update(input=3000, cached_input=2600, output=80)
        listen(ev(45, 'tool_call', id='b', tool='ars/ars_docs_read', title='{"names": ["guides/look.md"]}', status='running'))
        listen(ev(50, 'tool_call', id='b', tool='ars/ars_docs_read', title='{"names": ["guides/look.md"]}',
                  status='completed', output='y' * 70000, final=True))
        listen(ev(50, 'tool_call', id='c', tool='shell', title=check, status='running'))
        listen(ev(80, 'tool_call', id='c', tool='shell', title=check, status='failed', output='boom', exit_code=1, final=True))
        listen(ev(90, 'message', id='m2', role='assistant', text='done here', final=True))
        listen(ev(95, 'compaction', id='k', turn='t'))
        usage.update(input=6000, cached_input=5000, output=120)
        listen(ev(100, 'done', turn='t', status='completed', usage=dict(input=6000, cached_input=5000, output=120)))
        listen(ev(100, 'session', state='idle'))
        return recorder

    def run_dir(self, root):
        h, w, p = 'a' * 32, 'c' * 32, 'b' * 32
        worker = root / f'recon/{h}/data/runs/worker/{w}'
        worker.mkdir(parents=True)
        for n, (stage, t) in enumerate((('config_loading', 0.), ('model_physics_initialization', .5), ('worker_ready', 4.5)), 1):
            (worker / f'startup-{n:04d}.json').write_text(json.dumps(dict(sequence=n, stage=stage, elapsed_s=t)))
        (worker / 'manifest.json').write_text(json.dumps(dict(status='CLOSED', profile=dict(
            steps=300, step_s=1.5, control_hz=100, warp_compiles=2, warp_compile_s=12., warp_cached=5, peak_rss_bytes=2**30,
            vram_high_bytes=2**29, commands=dict(step=dict(n=3, s=1.6, max_s=.9, status=dict(APPLIED=3)),
                                                 observe_cameras=dict(n=1, s=.4, max_s=.4, status=dict(REJECTED=1)))))))
        run = root / f'recon/{h}/data/runs/pipeline/{p}'
        run.mkdir(parents=True)
        (run / 'episode-1-outcome.json').write_text(json.dumps(dict(state='failed', usage=dict(wall_s=20., sim_steps=100))))
        (run / 'episode-2-outcome.json').write_text(json.dumps(dict(state='succeeded', usage=dict(wall_s=10., sim_steps=200))))
        (root / f'recon/{h}/commands.log').write_text(
            '== 2026 start: -m ars.agent_workflows_verified.driver.checks --scene s --phase trial-start\nlog line\n'
            '== 2026 end: exit 0 after 33.5 s\n')
        return SimpleNamespace(out=root, summary=dict(profile='video-human', agent='video-human-single', state='budget', stages=dict(
            recon=dict(state='budget', started_at=T0, finished_at=T0 + 190, usage=dict(output=120, turns=1)))))

    def test_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = self.recorder().write(self.run_dir(Path(tmp)))
            stored = json.loads((Path(tmp) / 'profile.json').read_text(encoding='utf-8'))
            text = (Path(tmp) / 'profile.md').read_text(encoding='utf-8')
        self.assertEqual(stored, json.loads(json.dumps(profile)))
        wall = profile['wall']
        self.assertEqual((wall['total_s'], wall['model_s'], wall['tool_s'], wall['driver_s']), (200., 35., 65., 100.))
        self.assertEqual((wall['model_pct'], wall['tool_pct'], wall['driver_pct']), (17.5, 32.5, 50.))
        self.assertEqual(wall['tool_union_s'], dict(ars=5., shell=60.))
        agent = profile['agent']
        self.assertEqual(agent['model_calls'], dict(n=3, total=35., p50=10., p95=20., max=20.))
        self.assertEqual((agent['turns'], agent['compactions'], agent['driver_messages']), (1, 1, 1))
        self.assertEqual(agent['tool_calls_per_turn']['max'], 3)
        shell = profile['tools']['shell']
        self.assertEqual((shell['n'], shell['total'], shell['failed'], shell['failed_s']), (2, 60., 1, 30.))
        self.assertEqual(profile['tools']['ars/ars_docs_read']['clipped'], 1)
        self.assertEqual(list(profile['shell']), ['checks'])
        self.assertEqual(profile['waste'], dict(repeated_calls=1, repeated_s=30., same_result_calls=0, same_result_s=0.,
            failed_calls=1, failed_call_s=30., repeated_top=[dict(tool='shell', n=1, s=30., same_result=0, same_result_s=0.,
                                                                  args=profile['slowest'][0]['args'])]))
        self.assertEqual(profile['tokens']['per_turn_output']['max'], 120)
        self.assertEqual(profile['tokens']['per_model_call_input']['total'], 6000)  # samples 1000, 2000, 3000
        sim = profile['sim']
        self.assertEqual((sim['workers'], sim['steps'], sim['sim_s'], sim['rtf'], sim['warp_compile_s'], sim['warp_cached']), (1, 300, 3., 2., 12., 5))
        self.assertEqual(sim['startup']['phases_s'], dict(model_physics_initialization=4., config_loading=.5))
        self.assertEqual(sim['commands']['observe_cameras']['status'], dict(REJECTED=1))
        self.assertEqual((profile['episodes']['n'], profile['episodes']['failed_wall_s']), (2, 20.))
        self.assertEqual(profile['driver_commands']['driver.checks trial-start']['total'], 33.5)
        self.assertEqual(profile['stages']['recon']['wall_s'], 190.)
        self.assertLess(len(json.dumps(profile)), 50_000)
        self.assertIn('| tool | 65 | 32.5 |', text)
        self.assertIn('| checks | 2 | 60.0 |', text)
        self.assertIn('| wall s | 200.0 | 200.0 | 0.0 |', run_profile.diff(profile, profile))

    def test_open_turn_and_call_at_the_end(self):
        """A budget stop leaves the turn and a tool call open: both end at the run end, keeping the call's name and the
        turn's tokens since the previous turn end."""
        usage = dict(input=100, cached_input=0, output=10)
        recorder = run_profile.Recorder(clock=lambda: T0)
        listen = recorder.listener(service(usage))
        listen(ev(0, 'session', state='busy'))
        listen(ev(1, 'done', turn='t', status='completed', usage=dict(usage)))
        listen(ev(2, 'session', state='busy'))
        usage.update(input=500, output=70)
        listen(ev(3, 'tool_call', id='a', tool='ars/ars_checks', title='{}', status='running'))
        agent = recorder.agent(T0 + 10)
        self.assertEqual(agent['tools']['ars/ars_checks']['total'], 7.)
        self.assertEqual(agent['tokens']['per_turn_output']['max'], 60)
        self.assertEqual(agent['agent']['turn_states'], dict(completed=1, open=1))

    def test_abandoned_calls_end_with_their_turn(self):
        """A call with no result when its turn ends is abandoned, by the backend's abandoned event or (a log without
        one) at `done`: an ars/* call lasts as long as its tools.jsonl row says, 0 s without a row; a shell command lasts
        to the turn's end."""
        compose = dict(spec=dict(name='arm'))
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = self.run_dir(Path(tmp))
            log = next(Path(tmp).glob('recon/*/data/runs/pipeline/*')) / 'agent/session-001'
            log.mkdir(parents=True)
            (log / 'tools.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in (
                dict(t=T0 + 4, session=1, tool='ars_robot_compose', arguments=compose, duration=3., status='completed'),
                dict(t=T0 + 19, session=1, tool='ars_robot_compose', arguments=compose, duration=9., status='failed'))))
            times = iter([T0, T0 + 200])
            recorder = run_profile.Recorder(clock=lambda: next(times))
            listen = recorder.listener(service({}))
            listen(ev(0, 'session', state='busy'))
            listen(ev(10, 'tool_call', id='a', tool='ars/ars_robot_compose', title=json.dumps(compose), status='running'))
            listen(ev(30, 'tool_call', id='b', tool='ars/ars_step', title='{"steps": 5}', status='running'))
            listen(ev(40, 'tool_call', id='c', tool='shell', title='sleep 60', status='running'))
            listen(ev(50, 'tool_call', id='c', tool='shell', title='sleep 60', status='abandoned', output='', final=True))
            listen(ev(50, 'done', turn='t', status='interrupted'))  # a and b end here
            listen(ev(50, 'session', state='idle'))
            profile = recorder.write(pipeline)
            text = (Path(tmp) / 'profile.md').read_text(encoding='utf-8')
        self.assertEqual(profile['abandoned']['n'], 3)
        self.assertEqual([(c['tool'], c['s'], c['at_s']) for c in profile['abandoned']['calls']],
                         [('shell', 10., 40.), ('ars/ars_robot_compose', 9., 10.), ('ars/ars_step', 0., 30.)])
        wall = profile['wall']
        self.assertEqual((wall['model_s'], wall['tool_s'], wall['driver_s']), (31., 19., 150.))
        self.assertEqual(profile['agent']['tool_calls_per_turn']['max'], 3)
        self.assertEqual(profile['waste']['failed_calls'], 0)
        self.assertIn('abandoned calls (no result when their turn ended) 3.', text)

    def test_same_result_repeats(self):
        """A repeated call counts as same-result only when its output equals the previous identical call's: a read
        after a state change (new output) is a repeat but not a same-result one."""
        recorder = run_profile.Recorder(clock=lambda: T0)
        listen = recorder.listener(service({}))
        state = '{"entity": "cup"}'
        for n, (tool, output) in enumerate((('ars/ars_state', 'pose A'), ('ars/ars_state', 'pose A'),
                                            ('ars/ars_tcp_target', 'moved'), ('ars/ars_state', 'pose B'),
                                            ('ars/ars_state', 'pose B'))):
            title = state if tool == 'ars/ars_state' else '{"steps": 10}'
            listen(ev(10 * n, 'tool_call', id=str(n), tool=tool, title=title, status='running'))
            listen(ev(10 * n + 2, 'tool_call', id=str(n), tool=tool, title=title, status='completed', output=output,
                      final=True))
        waste = recorder.agent(T0 + 100)['waste']
        self.assertEqual((waste['repeated_calls'], waste['repeated_s']), (3, 6.))
        self.assertEqual((waste['same_result_calls'], waste['same_result_s']), (2, 4.))

    def test_shell_kind(self):
        for command, kind in (("/bin/bash -lc 'cd scene && git status'", 'git'),
                              ("/bin/bash -lc 'python -m ars.agent_workflows_verified.scene_tools.rec script x'", 'rec'),
                              ("/bin/bash -lc 'ars run --config c'", 'ars run'),
                              ("/bin/bash -lc 'python -m ars knowledge query x'", 'ars knowledge'),
                              ("/bin/bash -lc 'sed -n 1,80p guides/look.md'", 'read'),
                              ("/bin/bash -lc 'python probe.py'", 'python'),
                              ("/bin/bash -lc '\"$ARS_PYTHON\" - <<'\"'PY\nimport json\nPY'", 'python'),
                              ("/bin/bash -lc '\"$ARS_PYTHON\" -m ars.agent_workflows_verified.flows.human2sim.checks.card check --scene s'",
                               'checks.card'),
                              ("/bin/bash -lc \"mkdir -p e\ncat >> scene/log.md <<'END'\nx\nEND\"", 'write'),
                              ("/bin/bash -lc 'echo hi'", 'other')):
            self.assertEqual(run_profile.shell_kind(command), kind, command)


if __name__ == '__main__':
    unittest.main()
