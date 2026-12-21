"""Step watchers in the real worker command path (CommandService + owner loop) on the neutral slide-arm fixture of
test_guarded_motion: every kind samples, a stop rule ends `step` and `robot_motion` at the step it holds, continuous
play pauses on it, and no watcher means one Execution.step call per batch."""
import time
import unittest
from unittest.mock import patch

import test_guarded_motion as guarded


class StepWatchWorker(unittest.TestCase):
    fixture = guarded.GuardedMotion.fixture
    command = guarded.GuardedMotion.command
    motion = guarded.GuardedMotion.motion

    def watch(self, c, conn, watchers, session=1):
        result = self.command(c, conn, 'watch', dict(session=session, action='set', watchers=watchers), rid='w-set')
        self.assertEqual(result['status'], 'APPLIED', result)
        return result['data']

    def drain(self, c, conn, session=1):
        result = self.command(c, conn, 'watch', dict(session=session, action='read'), rid='w-read')
        self.assertEqual(result['status'], 'APPLIED', result)
        return result['data']

    def test_every_kind_samples_and_contact_stop_ends_the_step(self):
        e, service, c, conn, _ = self.fixture(box=True)
        fields = self.watch(c, conn, [
            dict(name='tcp', kind='tcp', instance='arm', every=2),
            dict(name='tcpw', kind='tcp', instance='arm', frame='world'),
            dict(name='j', kind='joint', entity='arm'),
            dict(name='a', kind='actuator', instance='arm', values=['ctrl', 'error', 'force']),
            dict(name='box', kind='body_pose', body='box', every=3),
            dict(name='rel', kind='relative_pose', body='box', frame='arm'),
            dict(name='push', kind='contact', a='arm', b='box', stop={'any': [dict(field='force_N', op='>', value=.5)]})])
        self.assertEqual(fields['j']['fields'], ['j.q', 'j.qd', 'j.tau'])
        self.assertEqual(fields['a']['fields'], ['a.ctrl', 'a.error', 'a.force'])
        self.assertEqual(self.command(c, conn, 'actuators', dict(instance='arm', values={'a': .1}), rid='act')['status'], 'APPLIED')
        result = self.command(c, conn, 'step', dict(count=400), rid='s1')
        self.assertEqual(result['status'], 'APPLIED', result)
        advanced, reason = result['data']['steps_advanced'], result['data']['reason']
        self.assertLess(advanced, 400)
        self.assertTrue(reason.startswith('watch push: force_N > 0.5'), reason)
        self.assertEqual(e.step_count, advanced)
        data = self.drain(c, conn)
        self.assertEqual(data['stop'], dict(stopped_at=advanced, stop_reason=reason))
        push = data['watchers']['push']['rows']
        self.assertEqual(push[-1][0], advanced)
        self.assertGreater(push[-1][1], .5)
        self.assertTrue(all(row[1] <= .5 for row in push[:-1]))
        self.assertEqual(len(data['watchers']['j']['rows']), advanced)
        self.assertEqual([r[0] for r in data['watchers']['tcp']['rows']], list(range(2, advanced + 1, 2)))
        q = data['watchers']['j']['rows'][-1][1]
        self.assertGreater(q, .01)
        tcpw, rel = data['watchers']['tcpw']['rows'], data['watchers']['rel']['rows']
        self.assertAlmostEqual(tcpw[-1][1] - tcpw[0][1], data['watchers']['j']['rows'][-1][1] - data['watchers']['j']['rows'][0][1], places=4)
        self.assertAlmostEqual(tcpw[-1][8], tcpw[-1][1], places=4)   # dpos from the pose before the batch (x only)
        self.assertEqual(len(rel), advanced)
        self.assertAlmostEqual(data['watchers']['a']['rows'][-1][1], .1)
        # The next batch starts afresh: the contact still holds, so it stops at its first step.
        result = self.command(c, conn, 'step', dict(count=50), rid='s2')
        self.assertEqual(result['data']['steps_advanced'], 1)

    def test_motion_stops_on_a_watcher(self):
        e, service, c, conn, _ = self.fixture(box=True)
        self.watch(c, conn, [dict(name='slide', kind='joint', entity='arm', values=['q'],
                                  stop={'any': [dict(field='j.q', op='>=', value=.02)]})])
        result = self.motion(c, conn)
        self.assertEqual(result['data']['reason'][:12], 'watch slide:', result)
        data = self.drain(c, conn)
        self.assertEqual(data['stop']['stopped_at'], e.step_count)
        rows = data['watchers']['slide']['rows']
        self.assertGreaterEqual(rows[-1][1], .02)
        self.assertLess(rows[-2][1], .02)

    def test_steps_run_in_batches_between_samples(self):
        e, service, c, conn, _ = self.fixture()
        calls = []
        step = e.step
        def counted(n):
            calls.append(n)
            return step(n)
        with patch.object(e, 'step', counted):
            self.command(c, conn, 'step', dict(count=120), rid='plain')
            self.assertEqual(calls, [120])
            calls.clear()
            self.watch(c, conn, [dict(name='j', kind='joint', entity='arm', every=50)])
            self.command(c, conn, 'step', dict(count=120), rid='watched')
            self.assertEqual(calls, [30, 50, 40])   # step 120 -> next due 150, 200; ends at 240
            self.watch(c, conn, [])
            calls.clear()
            self.command(c, conn, 'step', dict(count=10), rid='cleared')
            self.assertEqual(calls, [10])
        self.assertFalse(service.watch.active)

    def test_continuous_play_pauses_on_a_stop(self):
        e, service, c, conn, _ = self.fixture(box=True)
        self.watch(c, conn, [dict(name='slide', kind='joint', entity='arm', values=['q'],
                                  stop={'any': [dict(field='j.q', op='>=', value=.01)]})])
        self.command(c, conn, 'actuators', dict(instance='arm', values={'a': .1}), rid='act')
        self.assertEqual(self.command(c, conn, 'play', dict(speed=4.), rid='play')['status'], 'APPLIED')
        deadline = time.monotonic() + 30
        while service.running and time.monotonic() < deadline:
            service.tick()
            time.sleep(.002)
        self.assertFalse(service.running)
        self.assertTrue(service.pause_reason.startswith('watch slide:'), service.pause_reason)
        self.assertEqual(self.drain(c, conn)['stop']['stopped_at'], e.step_count)


if __name__ == '__main__':
    unittest.main()
