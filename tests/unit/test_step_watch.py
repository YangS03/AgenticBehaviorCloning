"""Step watchers (ars_watch): the worker-side StepWatch on a scripted execution, the `watch` command contract, and the
tool layer (install, series attached to advancing tools, thinning, tiers, reinstall after a reload, session end)."""
from contextlib import contextmanager
import json
import unittest
from unittest.mock import patch

import numpy as np

from ars.app.runtime.session.commands import COMMAND_CLASS, INTERVAL_KEEPING, UNRECORDED_READS
from ars.base.contracts.protocol.commands import Command
from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.tools.core import TOOLS, ArsTools
from ars.front.agent_terminal.tools.watch import thin
from ars.world.physics.probes import step_watch
from ars.world.physics.probes.step_watch import StepWatch
from test_agent_proprio_tools import ProprioBridge
from test_agent_tools import POLICY
from ars.front.agent_terminal.backend.policy import check


class Array:
    def __init__(self, value):
        self.value = np.asarray(value, dtype=float)

    def numpy(self):
        return self.value


class Execution:
    """Two bodies; body `box` moves +x by 0.01 m per control step."""
    def __init__(self):
        self.step_count, self.calls = 0, []
        self.model = type('Model', (), dict(body_label=['arm/link', 'box']))()
        self.model_bindings = []

    def body_q(self):
        return Array([[0, 0, .5, 0, 0, 0, 1], [.01 * self.step_count, 0, 0, 0, 0, 0, 1]])

    def step(self, count):
        self.calls.append(count)
        self.step_count += count

    @contextmanager
    def read_state(self):
        yield type('State', (), dict(body_q=self.body_q()))()


def advance(watch, execution, count):
    """CommandService.advance_steps with watchers and no per-step callback: runs up to the next due step."""
    start, reason = execution.step_count, None
    watch.begin()
    while reason is None and execution.step_count - start < count:
        execution.step(min(watch.steps_to_due(), count - (execution.step_count - start)))
        reason = watch.after_step()
    return reason


class StepWatchTests(unittest.TestCase):
    def test_samples_on_due_steps_only_and_steps_in_runs(self):
        e = Execution()
        w = StepWatch(e)
        self.assertFalse(w.active)
        w.set(1, [dict(name='box', kind='body_pose', body='box', every=10)])
        self.assertIsNone(advance(w, e, 35))
        self.assertEqual(e.calls, [10, 10, 10, 5])
        out = w.drain(1)['watchers']['box']
        self.assertEqual(out['fields'], ['step', *step_watch.POSE])
        self.assertEqual([r[0] for r in out['rows']], [10, 20, 30])
        self.assertAlmostEqual(out['rows'][-1][1], .3)
        self.assertAlmostEqual(out['rows'][-1][8], .3)   # dpos from the pose at begin() (step 0)
        self.assertEqual(w.drain(1)['watchers']['box']['rows'], [])

    def test_stop_rule_ends_at_the_step_it_holds(self):
        e = Execution()
        w = StepWatch(e)
        w.set(2, [dict(name='box', kind='body_pose', body='box', stop={'any': [dict(field='x', op='>=', value=.125)]})])
        reason = advance(w, e, 100)
        self.assertEqual(e.step_count, 13)
        self.assertTrue(reason.startswith('watch box: x >= 0.125'), reason)
        out = w.drain(2)
        self.assertEqual(out['stop'], dict(stopped_at=13, stop_reason=reason))
        self.assertEqual(out['watchers']['box']['rows'][-1][0], 13)
        self.assertNotIn('stop', w.drain(2))

    def test_all_rule_and_relative_pose(self):
        e = Execution()
        w = StepWatch(e)
        w.set(1, [dict(name='rel', kind='relative_pose', body='box', frame='arm', every=2,
                       stop={'all': [dict(field='x', op='>', value=.1), dict(field='z', op='<', value=-.4)]})])
        reason = advance(w, e, 100)
        self.assertEqual(e.step_count, 12)
        row = w.drain(1)['watchers']['rel']['rows'][-1]
        self.assertAlmostEqual(row[3], -.5)
        self.assertIn(' and ', reason)

    def test_rows_halve_past_the_cap(self):
        e = Execution()
        w = StepWatch(e)
        w.set(1, [dict(name='box', kind='body_pose', body='box')])
        with patch.object(step_watch, 'ROWS', 8):
            advance(w, e, 20)
        out = w.drain(1)['watchers']['box']
        self.assertEqual((out['sampled'], out['kept_every']), (20, 4))
        self.assertEqual([r[0] for r in out['rows']], [1, 5, 9, 13, 17])

    def test_set_is_checked_and_keeps_unchanged_watchers(self):
        e = Execution()
        w = StepWatch(e)
        spec = dict(name='box', kind='body_pose', body='box')
        w.set(1, [spec])
        advance(w, e, 3)
        for bad, text in [(dict(spec, kind='nope'), 'kind'), (dict(spec, every=0), 'every'), (dict(spec, body='zz'), 'unknown body'),
                          (dict(spec, extra=1), 'unknown keys'), (dict(spec, stop={'any': [dict(field='q', op='>', value=1)]}), 'stop field'),
                          (dict(spec, stop={'some': []}), "'any' or 'all'")]:
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, text):
                w.set(1, [spec, dict(bad, name='other')])
        w.set(1, [spec, dict(spec, name='other')])
        self.assertEqual(len(w.drain(1)['watchers']['box']['rows']), 3)
        w.set(1, [])
        self.assertFalse(w.active)

    def test_unreadable_sample_is_a_null_row_and_never_stops(self):
        e = Execution()
        w = StepWatch(e)
        w.set(1, [dict(name='box', kind='body_pose', body='box', stop={'any': [dict(field='x', op='>', value=-1)]})])
        w.sessions[1]['box'].read = lambda state, cache: cache.update(error='no contacts') or None
        self.assertIsNone(advance(w, e, 2))
        out = w.drain(1)['watchers']['box']
        self.assertEqual((out['rows'][-1], out['error']), ([2, *[None] * 9], 'no contacts'))


class WatchCommandTests(unittest.TestCase):
    def test_watch_is_an_unrecorded_query(self):
        self.assertIn('watch', UNRECORDED_READS)
        self.assertIn('watch', INTERVAL_KEEPING)
        self.assertEqual(COMMAND_CLASS['watch'], 'query')
        base = dict(schema='ars.command.v1', request_id='w1', generation=0, name='watch')
        Command.from_dict(dict(base, payload=dict(session=1, action='set', watchers=[])))
        Command.from_dict(dict(base, payload=dict(session=1, action='read')))
        for payload in (dict(session=1, action='drop'), dict(session='1', action='read'), dict(session=1, action='set'),
                        dict(session=1, action='read', watchers=[])):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                Command.from_dict(dict(base, payload=payload))


class WatchBridge(ProprioBridge):
    """ProprioBridge plus a scripted `watch` command: rows for every step a write advanced."""
    def __init__(self):
        super().__init__()
        self.worker, self.installed, self.pending, self.stop = 'w1', {}, 0, None

    def scene_key(self):
        return self.worker, 'm1'

    async def read(self, kind, command=None, payload=None):
        if command['name'] != 'watch':
            return await super().read(kind, command, payload)
        p = command['payload']
        self.reads.append((kind, 'watch', p, command['generation']))
        if p['action'] == 'set':
            if any(s['kind'] == 'contact' and s.get('a') == 'missing' for s in p['watchers']):
                bad = next(s['name'] for s in p['watchers'] if s.get('a') == 'missing')
                return {'status': 'REJECTED', 'error': f"watcher {bad!r}: unknown body, entity or geom: missing"}
            self.installed[p['session']] = p['watchers']
            return {'status': 'APPLIED', 'data': {s['name']: dict(kind=s['kind'], every=1, fields=['x']) for s in p['watchers']}}
        rows = [[self.step - self.pending + i + 1, float(i)] for i in range(self.pending)]
        self.pending = 0
        data = dict(watchers={s['name']: dict(kind=s['kind'], every=1, fields=['step', 'x'], rows=rows, sampled=len(rows), kept_every=1)
                              for s in self.installed.get(p['session'], [])})
        if self.stop:
            data['stop'], self.stop = self.stop, None
        return {'status': 'APPLIED', 'data': data}

    async def write(self, cmd):
        out = await super().write(cmd)
        self.pending += cmd['payload']['count']
        return out


class WatchToolTests(unittest.IsolatedAsyncioTestCase):
    async def call(self, tools, name, arguments=None, access=tags.FULL):
        text, failed = await tools.call(name, arguments or {}, access)
        return (text if failed else json.loads(text)), failed

    def tools(self):
        async def ask(*args):
            return True
        bridge = WatchBridge()
        return ArsTools(bridge, ask), bridge

    async def test_add_then_step_carries_series_and_stop(self):
        tools, bridge = self.tools()
        out, failed = await self.call(tools, 'ars_watch', dict(action='add', watchers=[
            dict(name='a', kind='actuator', instance='arm'), dict(name='box', kind='body_pose', body='box')],
            stop={'box': {'any': [dict(field='x', op='>', value=1)]}}))
        self.assertFalse(failed, out)
        self.assertEqual(out['watchers']['box']['stop'], {'any': [dict(field='x', op='>', value=1)]})
        self.assertEqual(bridge.installed[0][1]['stop'], {'any': [dict(field='x', op='>', value=1)]})
        bridge.stop = dict(stopped_at=14, stop_reason='watch box: x > 1 (2)')
        out, failed = await self.call(tools, 'ars_step', dict(count=3))
        self.assertFalse(failed, out)
        self.assertEqual(sorted(out['watch']['proprio']), ['a'])
        self.assertEqual(out['watch']['world']['box']['rows'], [[12, 0.], [13, 1.], [14, 2.]])
        self.assertEqual(out['watch']['world']['box']['stopped_at'], 14)
        self.assertEqual((out['stopped_at'], out['stop_reason']), (14, 'watch box: x > 1 (2)'))
        self.assertEqual(tools.untagged, {})
        listed, _ = await self.call(tools, 'ars_watch', dict(action='list'))
        self.assertEqual(sorted(listed['watchers']), ['a', 'box'])
        removed, _ = await self.call(tools, 'ars_watch', dict(action='remove', names=['box']))
        self.assertEqual((removed['removed'], [s['name'] for s in bridge.installed[0]]), (['box'], ['a']))

    async def test_refused_watcher_changes_nothing(self):
        tools, bridge = self.tools()
        await self.call(tools, 'ars_watch', dict(action='add', watchers=[dict(name='a', kind='actuator', instance='arm')]))
        out, failed = await self.call(tools, 'ars_watch', dict(action='add', watchers=[dict(name='c', kind='contact', a='missing')]))
        self.assertTrue(failed)
        self.assertIn("watcher 'c'", out)
        self.assertEqual([s['name'] for s in bridge.installed[0]], ['a'])
        out, failed = await self.call(tools, 'ars_watch', dict(action='add', watchers=[dict(name='x', kind='tcp', instance='arm')],
                                                               stop={'nope': {'any': [dict(field='x', op='>', value=1)]}}))
        self.assertTrue(failed)
        self.assertIn('unknown watchers', out)

    async def test_reinstalled_after_reload_and_removed_at_session_end(self):
        tools, bridge = self.tools()
        await self.call(tools, 'ars_watch', dict(action='add', watchers=[dict(name='a', kind='actuator', instance='arm')]))
        bridge.worker, bridge.installed = 'w2', {}
        out, failed = await self.call(tools, 'ars_step', dict(count=2))
        self.assertFalse(failed, out)
        self.assertEqual(len(out['watch']['proprio']['a']['rows']), 2)
        await tools.cancel_runs(0)
        self.assertEqual(bridge.installed[0], [])
        self.assertEqual(tools.watches, {})

    async def test_no_watchers_no_watch_reads(self):
        tools, bridge = self.tools()
        out, failed = await self.call(tools, 'ars_step', dict(count=2))
        self.assertFalse(failed, out)
        self.assertNotIn('watch', out)
        self.assertNotIn('watch', [r[1] for r in bridge.reads])

    async def test_tiers(self):
        teacher = tags.access(2, 'teacher')
        names = {e['name']: e for e in ArsTools.catalogue(teacher)}
        self.assertNotIn('stop', names['ars_watch']['inputSchema']['properties'])
        self.assertIn('stop', {e['name']: e for e in ArsTools.catalogue(tags.FULL)}['ars_watch']['inputSchema']['properties'])
        self.assertIn('`stop`', ArsTools.refusal('ars_watch', dict(action='add', stop={}), teacher))
        student = tags.access(3, 'student')._replace(policy=check(POLICY))
        self.assertIsNone(ArsTools.refusal('ars_watch', dict(action='list'), student))
        self.assertIsNotNone(ArsTools.refusal('ars_watch', dict(action='list'), tags.access(3, 'student')))
        tools, bridge = self.tools()
        robot = student.policy['robot']
        out, failed = await self.call(tools, 'ars_watch', dict(action='add', watchers=[dict(name='b', kind='body_pose', body='box')]), student)
        self.assertTrue(failed)
        self.assertIn('beyond your robot', out)
        out, failed = await self.call(tools, 'ars_watch', dict(action='add', watchers=[dict(name='o', kind='actuator', instance='other')]), student)
        self.assertTrue(failed)
        self.assertIn('only the policy robot', out)
        # Tag filtering: a series of another kind never reaches tier 3, even if it was installed.
        visible = tags.filtered({'watch': {'world': {'b': {}}, 'proprio': {'a': {'rows': [[1, 2.]]}}, 'note': ''}},
                                TOOLS['ars_step'].fields, student.tags)
        self.assertEqual(visible, {'watch': {'proprio': {'a': {'rows': [[1, 2.]]}}, 'note': ''}})
        self.assertEqual(robot, POLICY['robot'])

    def test_thin_keeps_last_and_stop_rows(self):
        rows = [[i, float(i)] for i in range(1, 1001)]
        out = thin(dict(rows=rows, kept_every=2, stopped_at=777), 2000)
        self.assertLess(len(json.dumps(out['rows'])), 2600)
        self.assertGreater(out['kept_every'], 2)
        self.assertEqual(out['rows'][-1], [1000, 1000.])
        self.assertIn([777, 777.], out['rows'])
        short = dict(rows=rows[:3], kept_every=1)
        self.assertIs(thin(short, 2000), short)


class TcpSiteTests(unittest.TestCase):
    def test_body_offset_tcp_is_the_generated_site(self):
        # A pack TCP given as body + offset (Franka) names no site: the robot importer adds it as ars_tcp.
        e = Execution()
        e.model.shape_body, e.model.shape_transform = Array([0]), Array([[0, 0, .1, 0, 0, 0, 1]])
        e.model_bindings = [type('Binding', (), dict(instance='arm', semantics={'tcp': {'body': 'hand', 'position': [0, 0, .1]}},
                                                     sites={'ars_tcp': 0}, base_body=0, mount_pose=[0, 0, 0, 0, 0, 0, 1]))()]
        fields, read = StepWatch(e).reader(dict(kind='tcp', instance='arm'))
        self.assertEqual(fields[:3], ['x', 'y', 'z'])
        with self.assertRaisesRegex(ValueError, 'unknown TCP'):
            StepWatch(e).reader(dict(kind='tcp', instance='arm', tcp='side'))


if __name__ == '__main__':
    unittest.main()
