"""ars_run_controller without physics: the `controller_run` contract, the controller child process protocol, the
command forms a controller may return, and the tool layer on a scripted worker (file reading, payload, tiers, result
grouping and tags). The real worker run is tests/integration/test_worker_controller.py."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

from ars.app.runtime.control.controller import Child, _commands
from ars.app.runtime.session.commands import COMMAND_CLASS
from ars.base.contracts.protocol.commands import Command
from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.backend.policy import check
from ars.front.agent_terminal.tools.core import CONCURRENCY, TOOLS, ArsTools
from test_agent_proprio_tools import ProprioBridge
from test_agent_tools import POLICY

SOURCE = "def step(obs, mem):\n    return None, 'done'\n"


def run_payload(source=SOURCE, **extra):
    return dict(dict(source=source, sha256=hashlib.sha256(source.encode()).hexdigest(), max_steps=10), **extra)


def parse(payload):
    return Command.from_dict(dict(schema='ars.command.v1', request_id='r1', generation=0, name='controller_run', payload=payload))


class ContractTests(unittest.TestCase):
    def test_envelope(self):
        command = parse(run_payload(path='a.py', observe=[dict(name='j', kind='joint', entity='arm')], params=dict(k=1.5),
                                    every=2, step_timeout_s=.5, wall_s=60, robots=['arm'], require_running=True))
        self.assertEqual(command.payload['every'], 2)
        self.assertEqual(COMMAND_CLASS['controller_run'], 'control')
        bad = [dict(run_payload(), sha256='0' * 64), run_payload(max_steps=0), run_payload(max_steps=100001),
               run_payload(every=0), run_payload(step_timeout_s=31), run_payload(wall_s=0), run_payload(params=[1]),
               run_payload(observe=[1]), run_payload(robots='arm'), run_payload(require_running=1),
               run_payload(source=''), dict(run_payload(), extra=1)]
        for payload in bad:
            with self.subTest(payload={k: v for k, v in payload.items() if k != 'source'}):
                with self.assertRaises(ValueError):
                    parse(payload)

    def test_command_forms(self):
        self.assertEqual(_commands(None), [])
        self.assertEqual(_commands({'actuators': {'instance': 'arm', 'values': {'a': 1}}}),
                         [('actuators', {'instance': 'arm', 'values': {'a': 1}})])
        both = _commands({'tcp': [{'instance': 'arm'}, {'instance': 'b'}], 'actuators': {'instance': 'arm'}})
        self.assertEqual([name for name, _ in both], ['actuators', 'tcp_target', 'tcp_target'])
        for wrong in ({}, {'joints': {}}, [1], {'tcp': 3}, {'reset': {}}, {'set_state': {}}, {'restore': {}}):
            with self.assertRaises(ValueError):
                _commands(wrong)


class ChildTests(unittest.TestCase):
    def test_protocol(self):
        child = Child()
        self.addCleanup(child.close)
        source = ("import json\n"
                  "def init(ctx):\n    print('hello', ctx['params'])\n    return dict(n=0)\n"
                  "def step(obs, mem):\n    mem['n'] += 1\n"
                  "    return ({'actuators': {'instance': 'arm', 'values': {'a': obs['q']}}}, 'enough' if mem['n'] == 2 else None)\n")
        self.assertEqual(child.ask(dict(op='init', source=source, path='c.py', ctx=dict(params=dict(k=1))), 10.), dict(ok=True))
        first = child.ask(dict(op='step', obs=dict(q=.25)), 5.)
        self.assertEqual((first['cmd']['actuators']['values'], first['stop']), ({'a': .25}, None))
        self.assertEqual(child.ask(dict(op='step', obs=dict(q=.5)), 5.)['stop'], 'enough')
        self.assertEqual(child.close(), dict(n=2))
        self.assertIn("hello {'k': 1}", child.log_tail())

    @unittest.skipUnless(sys.platform == 'linux' and shutil.which('bwrap'), 'requires bubblewrap')
    def test_restricted_child(self):
        source = """import os, socket
def init(ctx):
    checks = {}
    for name, fn in [('read', lambda: open(ctx['marker'])),
                     ('write', lambda: open('controller.py', 'a')),
                     ('socket', socket.socket),
                     ('signal', lambda: os.kill(os.getpid(), 0))]:
        try:
            fn()
        except OSError:
            checks[name] = 'denied'
    return dict(checks=checks, cwd=os.getcwd(), files=os.listdir(), env=dict(os.environ))
def step(obs, mem):
    return {'actuators': {'instance': 'arm', 'values': {'a': obs['q']}}}, 'done'
"""
        with tempfile.NamedTemporaryFile() as marker:
            child = Child(True, source)
            self.addCleanup(child.close)
            result = child.ask(dict(op='init', path='controller.py', source=source, ctx={'marker': marker.name}), 5)
            self.assertEqual(result, {'ok': True})
            reply = child.ask(dict(op='step', obs={'q': .25}), 5)
            self.assertEqual(reply['cmd']['actuators']['values'], {'a': .25})
            self.assertEqual(child.close(), dict(cwd='/work', files=['controller.py'], env={},
                             checks=dict.fromkeys(('read', 'write', 'socket', 'signal'), 'denied')))

    def test_errors_and_timeouts(self):
        child = Child()
        self.addCleanup(child.close)
        reply = child.ask(dict(op='init', source='x = 1\n', path='c.py', ctx={}), 10.)
        self.assertIn('no step(obs, mem)', reply['error'])
        child.ask(dict(op='init', source="import time\ndef step(obs, mem):\n    time.sleep(obs['s'])\n    return 1\n",
                       path='c.py', ctx={}), 10.)
        self.assertIn('must return (cmd or None', child.ask(dict(op='step', obs=dict(s=0)), 5.)['error'])
        with self.assertRaises(TimeoutError):
            child.ask(dict(op='step', obs=dict(s=3)), .2)
        self.assertIsNone(child.close())   # a child stuck in step() is killed; no mem


class ControllerBridge(ProprioBridge):
    def __init__(self):
        super().__init__()
        self.sent = []

    async def write(self, cmd):
        if cmd['name'] != 'controller_run':
            return await super().write(cmd)
        self.sent.append(cmd['payload'])
        rows = [[self.step + i, float(i)] for i in range(5)]
        data = dict(steps_advanced=5, reason='controller: done', stopped_by='controller', code_sha256=cmd['payload']['sha256'],
                    path=cmd['payload']['path'], calls=5, commands_applied=4, last_command={'actuators': {}}, mem={'n': 5},
                    timing=dict(wall_s=.1), log='hi\n',
                    trajectories={o['name']: dict(fields=['step', 'x'], rows=rows, sampled=5, kept_every=1) for o in cmd['payload']['observe']})
        self.step += 5
        return {'status': 'APPLIED', 'data': data, 'history_version': 2, 'after': {'step': self.step}}


class ToolTests(unittest.IsolatedAsyncioTestCase):
    def tools(self):
        async def ask(*args):
            return True
        bridge = ControllerBridge()
        tools = ArsTools(bridge, ask)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        agent = Path(folder.name)
        (agent / 'ctl.py').write_text(SOURCE, encoding='utf-8')
        tools._repo = lambda: None
        tools._agent_dir = lambda repo: agent
        return tools, bridge

    async def call(self, tools, arguments, access=tags.FULL):
        text, failed = await tools.call('ars_run_controller', arguments, access)
        return (text if failed else json.loads(text)), failed

    async def test_build_run(self):
        self.assertEqual(CONCURRENCY['ars_run_controller'], 'control')
        self.assertTrue(TOOLS['ars_run_controller'].write)
        tools, bridge = self.tools()
        out, failed = await self.call(tools, dict(path='.agent/ctl.py', max_steps=50, params=dict(k=2), observe=[
            dict(name='j', kind='joint', entity='arm'), dict(name='box', kind='body_pose', body='box')]))
        self.assertFalse(failed, out)
        sent = bridge.sent[0]
        self.assertEqual((sent['source'], sent['sha256']), (SOURCE, hashlib.sha256(SOURCE.encode()).hexdigest()))
        self.assertNotIn('robots', sent)
        self.assertNotIn('require_running', sent)
        self.assertEqual(out['code_sha256'], sent['sha256'])
        self.assertEqual(sorted(out['trajectories']['proprio']), ['j'])
        self.assertEqual(sorted(out['trajectories']['world']), ['box'])
        self.assertEqual((out['reason'], out['mem']), ('controller: done', {'n': 5}))
        self.assertEqual(tools.untagged, {})
        for path in ('../ctl.py', '.agent/missing.py', '.agent/ctl.txt', 'C:\\x.py'):
            text, failed = await self.call(tools, dict(path=path, max_steps=5))
            self.assertTrue(failed, path)
            self.assertIn('.py file', text)

    async def test_nonbuild_controller_platform_gate(self):
        from unittest.mock import patch
        access = tags.access(3, 'eval')._replace(policy=check(POLICY))
        with patch('sys.platform', 'win32'):
            self.assertNotIn('ars_run_controller', {t['name'] for t in ArsTools.catalogue(access)})
            self.assertIsNotNone(ArsTools.refusal('ars_run_controller', {}, access))
        tools, bridge = self.tools()
        if sys.platform == 'linux':
            out, failed = await self.call(tools, dict(path='.agent/ctl.py', max_steps=1), tags.access(2))
            self.assertFalse(failed, out)
            self.assertTrue(bridge.sent[-1]['restricted'])

    async def test_student_and_teacher(self):
        student = tags.access(3, 'student')._replace(policy=check(POLICY))
        self.assertIn('ars_run_controller', {e['name'] for e in ArsTools.catalogue(student)})
        self.assertNotIn('ars_run_controller', {e['name'] for e in ArsTools.catalogue(tags.access(3, 'student'))})
        tools, bridge = self.tools()
        out, failed = await self.call(tools, dict(path='.agent/ctl.py', max_steps=5, observe=[dict(name='b', kind='body_pose', body='box')]), student)
        self.assertTrue(failed)
        self.assertIn('beyond your robot', out)
        out, failed = await self.call(tools, dict(path='.agent/ctl.py', max_steps=5, observe=[
            dict(name='j', kind='joint', entity=POLICY['robot'], values=['q'])]), student)
        self.assertFalse(failed, out)
        joint = dict(name='joint', kind='joint', entity='other', instance=POLICY['robot'])
        self.assertIsNotNone(tools._watch_allowed(joint, student))
        self.assertTrue(bridge.sent[-1]['restricted'])
        self.assertEqual(bridge.sent[-1]['robots'], [POLICY['robot']])
        self.assertIs(bridge.sent[-1]['require_running'], True)
        # Tier 3 sees its robot's series and never world series.
        visible = tags.filtered({'trajectories': {'world': {'b': {}}, 'proprio': {'j': {}}, 'note': ''}, 'timing': {}},
                                TOOLS['ars_run_controller'].fields, student.tags)
        self.assertEqual(visible, {'trajectories': {'proprio': {'j': {}}, 'note': ''}, 'timing': {}})


    async def test_tier3_paused_run_needs_running_outside_eval(self):
        # Teacher-student behaviour as on main: a tier 3 student's controller run carries require_running (the worker
        # refuses it while paused); only the eval role (tier 3, role eval) drops it for its policy controller.
        student = tags.access(3, 'student')._replace(policy=check(POLICY))
        evaluation = tags.access(3, 'eval')._replace(policy=check(POLICY))
        observe = [dict(name='j', kind='joint', entity=POLICY['robot'], values=['q'])]
        tools, bridge = self.tools()
        for access, gated in ((student, True), (evaluation, False), (student, True)):
            out, failed = await self.call(tools, dict(path='.agent/ctl.py', max_steps=5, observe=observe), access)
            self.assertFalse(failed, out)
            self.assertEqual(bridge.sent[-1]['robots'], [POLICY['robot']])
            self.assertEqual(bridge.sent[-1].get('require_running'), True if gated else None)


if __name__ == '__main__':
    unittest.main()
