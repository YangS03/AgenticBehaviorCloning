"""A controller module in the worker (command `controller_run`, app/runtime/control/controller.py) on the slide-arm
fixture of test_guarded_motion: a child process closes the loop on observed joints through the actuators path, stops
by its own rule, a watcher, a refused command, an exception and a slow step, and a replay re-runs it to the same step."""
import hashlib
import shutil
import sys
import textwrap
import unittest

import test_guarded_motion as guarded

PD = textwrap.dedent('''
    def init(ctx):
        assert ctx['robots']['arm']['actuators'] == ['a']
        return dict(calls=0, target=ctx['params']['target'])

    def step(obs, mem):
        mem['calls'] += 1
        q = obs['slide']['j.q']
        if q >= mem['target']:
            return None, f'reached q={q:.4f}'
        return {'actuators': {'instance': 'arm', 'values': {'a': mem['target']}}}, None
''')


def payload(source, **extra):
    return dict(source=source, sha256=hashlib.sha256(source.encode()).hexdigest(), path='pd.py', **extra)


class WorkerController(unittest.TestCase):
    fixture = guarded.GuardedMotion.fixture
    command = guarded.GuardedMotion.command

    def run_controller(self, c, conn, source, rid='ctl', **extra):
        extra.setdefault('max_steps', 400)
        return self.command(c, conn, 'controller_run', payload(source, **extra), rid=rid)

    def test_closed_loop_stops_on_its_own_rule(self):
        e, service, c, conn, _ = self.fixture()
        result = self.run_controller(c, conn, PD, restricted=sys.platform == 'linux' and bool(shutil.which('bwrap')), params=dict(target=.02), every=2,
                                     observe=[dict(name='slide', kind='joint', entity='arm', values=['q'])])
        self.assertEqual(result['status'], 'APPLIED', result)
        data = result['data']
        self.assertEqual(data['stopped_by'], 'controller', data)
        self.assertTrue(data['reason'].startswith('controller: reached q=0.0'), data['reason'])
        self.assertEqual(data['steps_advanced'], e.step_count)
        self.assertLess(data['steps_advanced'], 400)
        self.assertEqual(data['code_sha256'], hashlib.sha256(PD.encode()).hexdigest())
        self.assertEqual(data['mem']['calls'], data['calls'])
        rows = data['trajectories']['slide']['rows']
        self.assertEqual([r[0] for r in rows[:3]], [0, 2, 4])
        self.assertGreaterEqual(rows[-1][1], .02)
        self.assertLess(rows[-2][1], .02)
        self.assertEqual(data['commands_applied'], data['calls'] - 1)
        self.assertGreater(data['timing']['controller_ms']['mean'], 0)
        # The run is a recorded command (journal row with its source and hash), as a gripper ramp is.
        self.assertEqual(result['command']['payload']['sha256'], data['code_sha256'])
        # A journal replay executes the recorded command again: the same source reaches the same step.
        e2, _, c2, conn2, _ = self.fixture()
        again = c2.dispatch(conn2, dict(kind='command', command=result['command']))
        self.assertEqual((again['after'], again['data']['reason']), (result['after'], data['reason']))

    def test_max_steps_and_held_command(self):
        e, service, c, conn, _ = self.fixture()
        source = "def step(obs, mem):\n    return ({'actuators': {'instance': 'arm', 'values': {'a': 0.1}}} if obs['step'] == 0 else None), None\n"
        data = self.run_controller(c, conn, source, max_steps=60)['data']
        self.assertEqual((data['steps_advanced'], data['stopped_by'], data['reason']), (60, 'max_steps', None))
        self.assertEqual(data['commands_applied'], 1)

    def test_failures_end_the_run_with_their_reason(self):
        e, service, c, conn, _ = self.fixture()
        cases = {
            'error': ("def step(obs, mem):\n    raise RuntimeError('boom')\n", 'RuntimeError: boom'),
            'refused': ("def step(obs, mem):\n    return {'actuators': {'instance': 'arm', 'values': {'nope': 0.0}}}, None\n", 'command refused'),
            'timeout': ("import time\ndef step(obs, mem):\n    time.sleep(1.0)\n    return None, None\n", 'longer than 0.2 s'),
        }
        for by, (source, text) in cases.items():
            with self.subTest(by=by):
                start = e.step_count
                data = self.run_controller(c, conn, source, rid='f-' + by, step_timeout_s=.2)['data']
                self.assertEqual(data['stopped_by'], by, data)
                self.assertIn(text, data['reason'] + (data.get('error') or ''))
                self.assertEqual(e.step_count, start)
        # The controller sees no ARS internals.
        data = self.run_controller(c, conn, "import ars\ndef step(obs, mem):\n    return None, None\n", rid='imp')['data']
        self.assertEqual(data['stopped_by'], 'error')
        self.assertIn('import of ars halted', data['error'])
        # Only the session's robots can be commanded.
        source = "def step(obs, mem):\n    return {'actuators': {'instance': 'arm', 'values': {'a': 0.0}}}, None\n"
        data = self.run_controller(c, conn, source, rid='other', robots=['someone-else'])['data']
        self.assertIn("robot 'arm' is not this session's", data['reason'])

    def test_watcher_stop_and_rejections(self):
        e, service, c, conn, _ = self.fixture(box=True)
        result = self.command(c, conn, 'watch', dict(session=1, action='set', watchers=[
            dict(name='push', kind='contact', a='arm', b='box', stop={'any': [dict(field='force_N', op='>', value=.5)]})]), rid='w')
        self.assertEqual(result['status'], 'APPLIED', result)
        source = "def step(obs, mem):\n    return {'actuators': {'instance': 'arm', 'values': {'a': 0.15}}}, None\n"
        data = self.run_controller(c, conn, source)['data']
        self.assertEqual(data['stopped_by'], 'watch', data)
        self.assertTrue(data['reason'].startswith('watch push:'))
        self.assertLess(data['steps_advanced'], 400)
        bad = self.run_controller(c, conn, source, rid='bad-obs', observe=[dict(name='x', kind='joint', entity='nobody')])
        self.assertEqual(bad['status'], 'REJECTED')
        self.assertIn("observe 'x'", bad['error'])
        paused = self.run_controller(c, conn, source, rid='paused', require_running=True)
        self.assertEqual(paused['status'], 'REJECTED')
        self.assertIn('only while physics plays', paused['error'])


if __name__ == '__main__':
    unittest.main()
