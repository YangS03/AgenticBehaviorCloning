"""Agent tiers (docs/specs/agent-tiers.md): what each tier lists, runs and sees, enforced by the editor, not by descriptions."""
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch

from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.session.common import ToolError
from ars.front.agent_terminal.session.config import read_config
from ars.front.agent_terminal.session.mcp import answer
import asyncio

from ars.front.agent_terminal.session.service import AgentTerminalService, Session
from ars.front.agent_terminal.tools.core import RULES, TOOLS, rules

import os

from ars.front.agent_terminal.backend.policy import check, load

from test_agent_tools import FAKE, POLICY, TAG_CALLS, TORQUES, make_tools, peer_service

T2, T3 = tags.access(2), tags.access(3)


def names(access):
    from ars.front.agent_terminal.tools.core import ArsTools
    return {t['name']: t for t in ArsTools.catalogue(access)}


class TierCatalogueTests(unittest.TestCase):
    def test_each_tier_lists_only_its_classes(self):
        peer = {name for name, spec in TOOLS.items() if spec.cls == 'peer'}
        self.assertEqual(peer, {'ars_student_send', 'ars_student_wait', 'ars_student_read', 'ars_student_interrupt', 'ars_student_policy_write'})
        policy = {name for name, spec in TOOLS.items() if spec.policy}
        rollout = {name for name, spec in TOOLS.items() if spec.cls in {'episode-control', 'curate'}}
        self.assertEqual(policy, {'ars_policy_spec', 'ars_robot_state', 'ars_act'})
        # Delegation: only a build session the driver starts with delegation (service.start) gets the delegate class,
        # and only a delegated line worker gets the line-sync class.
        delegate = {name for name, spec in TOOLS.items() if spec.cls == 'delegate'}
        self.assertEqual(delegate, {'ars_delegate', 'ars_delegate_status', 'ars_delegate_result', 'ars_delegate_merge'})
        line_sync = {name for name, spec in TOOLS.items() if spec.cls == 'line-sync'}
        self.assertEqual(line_sync, {'ars_line_sync'})
        self.assertEqual(set(names(tags.FULL)), set(TOOLS) - peer - policy - rollout - delegate - line_sync - {'ars_route_select'})
        self.assertEqual(set(names(tags.access(2, 'teacher'))), set(names(T2)) | peer | rollout)
        self.assertEqual(set(names(tags.access(3, 'student'))), set(names(T3)))
        # Agent-origin scene reloads (which re-grant the lease) come from scene-edit tools: tier 1 only.
        self.assertEqual([t for t, classes in tags.TIERS.items() if 'scene-edit' in classes], [1])
        # User answers 7a/7b: no pause, step or undo/redo below tier 1; starting a paused simulation stays.
        build = {name for name, spec in TOOLS.items()
                 if spec.cls in {'scene-edit', 'asset-build', 'scene-history', 'leak-review', 'route', 'capability-read', 'trial-mark'}}
        self.assertTrue({'ars_scene_add_object', 'ars_scene_revisions', 'ars_scene_diff', 'ars_scene_set_robots',
                         'ars_scene_set_cameras', 'ars_scene_set_rules', 'ars_scene_set_deformables', 'ars_scene_write_evidence'} <= build)
        self.assertEqual(set(TOOLS) - peer - policy - rollout - delegate - line_sync - set(names(T2)), {'ars_pause', 'ars_step', 'ars_robot_motion', 'ars_robot_waypoints', 'ars_undo', 'ars_redo', 'ars_set_state'} | build)
        self.assertIn('ars_scene_object_model', names(T2)); self.assertNotIn('ars_scene_object_model', names(T3))
        # Tier 3 without a policy (a student waiting for its teacher's control spec): no arm-control tools at all.
        self.assertEqual(set(names(T3)), {'ars_robot_model', 'ars_camera_capture', 'ars_lidar_scan', 'ars_play', 'ars_fk', 'ars_ik'})
        for access in (T2, T3):
            for name, tool in names(access).items():
                self.assertIn(TOOLS[name].cls, access.classes)

    def test_time_arguments_are_hidden_without_sim_time(self):
        full, two = names(tags.FULL), names(T2)
        self.assertIn('steps', full['ars_tcp_target']['inputSchema']['properties'])
        self.assertIn('`steps`', full['ars_tcp_target']['description'])
        self.assertIn('speed', full['ars_play']['inputSchema']['properties'])
        self.assertNotIn('steps', two['ars_tcp_target']['inputSchema']['properties'])
        self.assertNotIn('steps', two['ars_tcp_target']['description'])
        self.assertNotIn('speed', two['ars_play']['inputSchema']['properties'])
        self.assertNotIn('`speed`', two['ars_play']['description'])
        self.assertIn('refused while it runs', two['ars_play']['description'])

    def test_rules_follow_the_tier_and_do_not_nudge(self):
        self.assertEqual(rules(), RULES)
        for word in ('ars_undo', 'ars_step', 'ars_view_capture', '`steps`'):
            self.assertIn(word, RULES)
        two, three = rules(T2), rules(T3)
        self.assertIn('privileged tier', two); self.assertIn('policy tier', three)
        # No undo, no stepping, and no prompt to start the simulation (the user does not want that nudge).
        for text in (two, three):
            for word in ('ars_undo', 'ars_step', 'ars_play', '`steps`'):
                self.assertNotIn(word, text)
        self.assertIn('ars_view_capture', two); self.assertNotIn('ars_view_capture', three)
        self.assertNotIn('ars_scene', three)
        # The ARS interpreter line (ARS_AGENT_ARS_CLI) only for sessions with a shell: never tier 3; build-mode lines tier 1.
        self.assertIn('ARS_PYTHON', rules(tags.FULL, 'python')); self.assertIn('ARS_PYTHON', rules(T2, 'python'))
        self.assertNotIn('ARS_PYTHON', rules(T3, 'python')); self.assertNotIn('ARS_PYTHON', rules(tags.FULL))
        self.assertNotIn('ars_scene_add_object', two)

    def test_tier_switch(self):
        with tempfile.TemporaryDirectory() as folder:
            base = {'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder}
            self.assertEqual(read_config(base).tier, 1)
            self.assertEqual(read_config(dict(base, ARS_AGENT_TERMINAL_TIER='3')).tier, 3)
            for bad in ('0', '4', 'two'):
                with self.assertRaises(ValueError):
                    read_config(dict(base, ARS_AGENT_TERMINAL_TIER=bad))
        for bad in (0, 4, '2', True):
            with self.assertRaises(ValueError):
                tags.access(bad)


class TierCallTests(unittest.IsolatedAsyncioTestCase):
    async def test_build_and_privileged_wire_compatibility(self):
        # Canonical UTF-8 catalogue bytes for tier-2/3 tool schemas
        # (ars_cloth_state cloth_faces_penetrating_rigid_hulls, ars_trial_mark restore wording) and rubric v2, which removes
        # the build-tier ars_scene_declare_exception (FULL only), and fisheye cameras in ars_scene_set_cameras; no tool added.
        from ars.front.agent_terminal.tools.core import ArsTools
        fixtures = [(tags.FULL, 'c8c35320faaccacc6d22653cae231a5c698c3178ca36b3af885ba0493ca8a3e0'),
                    (T2, '509a56c7948dda6bcee8ee9e84dd2adf1659ec30205b3fc65fbab28e192fe28c'),
                    (tags.access(2, 'teacher'), '5fb2615a53532b7e4e522c5e02233061a19cbca25e7752b1ac4d79b397d1aaab')]
        student = tags.access(3, 'student')._replace(policy=check(POLICY))
        with patch('ars.front.agent_terminal.tools.core.route_config', return_value=None):
            raw = json.dumps(ArsTools.catalogue(student), sort_keys=True, ensure_ascii=False, separators=(',', ':'))
            # The tier 3 student catalogue is pinned: any change of it changes what a student and an evaluated agent read.
            self.assertEqual(hashlib.sha256(raw.encode()).hexdigest(),
                             'ab4b898acf2ed142ae40de577a89b1ac1e856b22b91fce3d56bca96bf05a891d')
        for access, digest in fixtures:
            with self.subTest(access=access), patch('ars.front.agent_terminal.tools.core.route_config', return_value=None):
                data = json.dumps(ArsTools.catalogue(access), sort_keys=True, ensure_ascii=False, separators=(',', ':'))
                self.assertEqual(hashlib.sha256(data.encode()).hexdigest(), digest)
                tools, lease, _ = make_tools()
                answer, failed = await tools.call('ars_act', {'delta_position': [0, 0, .01]},
                                                  access._replace(policy=check(POLICY)))
                self.assertFalse(failed, answer)
                self.assertEqual(hashlib.sha256(answer.encode()).hexdigest(),
                                 '6f16ba29dd30a7d649a1338ce606869ef23c2a16a5503bb7458c621688d8d899')
                self.assertEqual([cmd['name'] for cmd in lease.sent], ['tcp_target'])

    async def test_robot_model_selection_and_policy_switch(self):
        from ars.front.agent_terminal.backend.policy import check
        tools, _, _ = make_tools()
        name = 'ars_robot_model'
        student = T3._replace(policy=check(POLICY))
        self.assertIn(name, names(student))
        privileged = await tools.call(name, {}, T2)
        self.assertFalse(privileged[1], privileged[0])
        policy, failed = await tools.call(name, {}, student)
        self.assertFalse(failed, policy)
        self.assertNotIn('/packs/', policy)
        self.assertIn('/packs/', privileged[0])
        manifest = tools.bridge.manifest()
        manifest['robots'].append(dict(instance='other'))
        tools.bridge.manifest = lambda: manifest
        message, failed = await tools.call(name, {}, T2)
        self.assertTrue(failed)
        self.assertIn('name a robot instance', message)
        self.assertEqual(await tools.call(name, {'robot': 'arm'}, T2), privileged)
        off = T3._replace(policy=check(dict(POLICY, allow_robot_model=False)))
        self.assertNotIn(name, names(off))
        message, failed = await tools.call(name, {}, off)
        self.assertTrue(failed)
        self.assertIn('not available to this session', message)

    async def test_calls_outside_the_tier_are_refused_before_anything_runs(self):
        tools, lease, asked = make_tools()
        for name, arguments in [('ars_step', {'count': 1}), ('ars_undo', {}), ('ars_pause', {}), ('ars_scene', {}),
                                ('ars_tcp_target', {'instance': 'arm', 'position': [0, 1, .7], 'steps': 3}),
                                ('ars_tcp_target', {'instance': 'arm', 'position': [0, 1, .7], 'observe':['box']}), ('ars_play', {'speed': 2})]:
            with self.subTest(name):
                access = T3 if name == 'ars_scene' else T2
                text, failed = await tools.call(name, arguments, access)
                self.assertTrue(failed)
                self.assertIn("not available to this session's tier", text)
        self.assertEqual((lease.sent, asked), ([], []))
        # The plain target form still runs for tier 2.
        text, failed = await tools.call('ars_tcp_target', {'instance': 'arm', 'position': [0, 1, .7]}, T2)
        self.assertFalse(failed, text)
        self.assertEqual([c['name'] for c in lease.sent], ['tcp_target'])

    async def test_start_only_keeps_the_speed_and_refuses_while_running(self):
        tools, lease, asked = make_tools()
        state = tools.bridge.state

        async def slow():
            value = await state()
            value['playback'] = {'running': False, 'speed': .5}
            return value
        tools.bridge.state = slow
        text, failed = await tools.call('ars_play', {}, T2)
        self.assertFalse(failed, text)
        self.assertEqual(lease.sent[-1]['payload'], {'speed': .5})
        tools.bridge.state = state
        tools.bridge.running = True
        text, failed = await tools.call('ars_play', {}, T3)
        self.assertTrue(failed)
        self.assertIn('already running', text)
        self.assertEqual(len(lease.sent), 1)
        # Tier 1 still sets a speed, also while running.
        self.assertFalse((await tools.call('ars_play', {'speed': 2}))[1])
        self.assertEqual(lease.sent[-1]['payload'], {'speed': 2.})

    async def test_results_and_errors_keep_only_the_tiers_fields(self):
        tools, lease, _ = make_tools()
        plain = tools.bridge.read

        async def read(kind, command=None, payload=None):
            return TORQUES if command and command['name'] == 'joint_torques' else await plain(kind, command, payload)
        tools.bridge.read = read
        # Tier 3 never calls these tools itself (it acts through its policy); its view of their results is still filtered.
        torques = tools.shaped('ars_joint_torques', json.loads((await tools.call('ars_joint_torques', {'instance': 'arm'}, T2))[0]), T3)
        self.assertIn('tau', torques['proprio']['joints']['j1'])
        self.assertFalse({'source', 'sample'} & set(torques))
        target = json.loads((await tools.call('ars_tcp_target', {'instance': 'arm', 'delta_position': [0, 0, .01]}, T2))[0])
        target = tools.shaped('ars_tcp_target', target, T3)
        self.assertNotIn('after', target); self.assertNotIn('history_version', target)
        self.assertIn('status', target['ik']); self.assertNotIn('time_ms', target['ik'])
        # Tier 2 sees every tag.
        target = json.loads((await tools.call('ars_tcp_target', {'instance': 'arm', 'delta_position': [0, 0, .01]}, T2))[0])
        self.assertIn('after', target); self.assertIn('time_ms', target['ik'])
        # An error that names scene entities is structure: tier 3 gets no names.
        text, failed = await tools.call('ars_tcp_target', {'instance': 'nope', 'position': [0, 1, .7]}, T3)
        self.assertTrue(failed); self.assertNotIn('arm', text); self.assertIn('no control spec', text)
        text, failed = await tools.call('ars_tcp_target', {'instance': 'nope', 'position': [0, 1, .7]}, T2)
        self.assertIn("'arm'", text)

    async def test_untagged_fields_count_in_tier_1_and_drop_elsewhere(self):
        tools, _, _ = make_tools()
        value = {'step': 1, 'surprise': {'x': 2}}
        self.assertEqual(tools.shaped('ars_state', value, tags.FULL), value)
        self.assertEqual(tools.untagged, {'ars_state surprise.x': 1})
        self.assertEqual(tools.shaped('ars_state', value, T2), {'step': 1})

    async def test_session_reply_fields_reach_every_tier(self):
        # A scene write reply carries the session's stability failure and ended collision fits (calls.attach,
        # collision_attach) though the tool does not declare them; every tier sees them and tier 1 counts nothing.
        tools, _, _ = make_tools()
        value = {'status': 'COMMITTED', 'commit': 'c', 'stability': 'box falls', 'fitted_collision': {'mug': {'state': 'fitted'}}}
        for access in (tags.FULL, T2, T3):
            self.assertEqual(tools.shaped('ars_scene_set_ground', value, access), value)
        self.assertEqual(tools.untagged, {})

    async def test_every_tool_of_a_lower_tier_shows_no_hidden_tag(self):
        tools, _, _ = make_tools()
        plain = tools.bridge.read

        async def read(kind, command=None, payload=None):
            return TORQUES if command and command['name'] == 'joint_torques' else await plain(kind, command, payload)
        tools.bridge.read = read
        hidden = set(tags.TAGS) - T3.tags
        # ars_camera_capture needs an editor page (TeacherPolicyTests, TagTests); ars_lidar_scan a worker (test_agent_sensor_tools).
        for name in set(names(T3)) - {'ars_camera_capture', 'ars_lidar_scan', 'ars_fk', 'ars_ik'}:
            with self.subTest(name):
                arguments = {k: v for k, v in TAG_CALLS[name].items() if k not in (TOOLS[name].gated or {})}
                text, failed = await tools.call(name, arguments, T3)
                self.assertFalse(failed, text)
                tree = json.loads(text)
                for path in tags.leaves(tree):
                    self.assertNotIn(tags.tag_of(path, TOOLS[name].fields), hidden, (name, path))

    async def test_mcp_lists_and_calls_with_the_sessions_access(self):
        tools, lease, _ = make_tools()
        listed = await answer(tools, {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'}, '', T3)
        self.assertEqual({t['name'] for t in listed['result']['tools']}, set(names(T3)))
        called = await answer(tools, {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/call',
                                      'params': {'name': 'ars_step', 'arguments': {'count': 1}}}, '', T3)
        self.assertTrue(called['result']['isError'])
        self.assertEqual(lease.sent, [])


class TierServiceTests(unittest.IsolatedAsyncioTestCase):
    def service(self, tier=None):
        with tempfile.TemporaryDirectory() as folder:
            environ = {'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder}
            if tier:
                environ['ARS_AGENT_TERMINAL_TIER'] = str(tier)
            config = read_config(environ)
        tools, lease, _ = make_tools()
        service = AgentTerminalService(config, {'ARS_AGENT_TERMINAL_CODEX': str(FAKE)}, tools)
        tools.ask = service.ask
        return service, tools, lease

    async def test_token_names_the_tier_and_preapproval_refuses_outside_it(self):
        service, tools, _ = self.service(tier=2)
        self.assertEqual((service.status()['policy']['tier'], service.access.tier), (2, 2))
        service.backend = type('Running', (), {'name': 'codex', 'turn': None, 'diagnostics': lambda self: {}})()
        service.state, service.token, service.instructions = 'busy', 'secret', rules(T2)
        self.assertIsNone(service.mcp_session('Bearer wrong'))
        access, instructions = service.mcp_session('Bearer secret')
        self.assertEqual((access.tier, instructions), (2, rules(T2)))
        self.assertFalse(await service.preapprove('ars_step', {'count': 1}))
        self.assertFalse(await service.preapprove('ars_tcp_target', {'instance': 'arm', 'position': [0, 1, .7], 'steps': 2}))
        self.assertEqual(service.asks, {})
        self.assertEqual(service.status()['session']['tier'], 2)
        self.assertIn('untagged', service.status()['session']['diagnostics'])

    async def test_start_takes_a_tier_and_rejects_a_bad_one(self):
        service, _, _ = self.service()
        with self.assertRaises(ValueError):
            await service.start('codex', None, 5)
        self.assertIsNone(service.backend)


class Running:
    name = 'codex'
    turn = None
    images = True

    def __init__(self):
        self.closed = False

    def diagnostics(self):
        return {}

    async def close(self):
        self.closed = True


class MultiSessionTests(unittest.IsolatedAsyncioTestCase):
    """Two sessions side by side: own tokens, tiers, dialogs and allowances (docs/specs/agent-tiers.md, "Several sessions, teacher and student")."""
    def service(self):
        with tempfile.TemporaryDirectory() as folder:
            config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder})
        tools, lease, _ = make_tools()
        service = AgentTerminalService(config, {'ARS_AGENT_TERMINAL_CODEX': str(FAKE)}, tools)
        tools.ask = service.ask
        for number, tier in ((1, 1), (2, 2)):
            session = Session(number, tags.access(tier)._replace(session=number))
            session.backend, session.state, session.token, session.instructions = Running(), 'busy', f'token-{number}', rules(session.access)
            service.sessions[number] = session
        service.count = 2
        events = []
        service.log.listeners.add(events.append)
        return service, tools, lease, events

    async def pending(self, service, count):
        for _ in range(200):
            if len(service.asks) >= count:
                return
            await asyncio.sleep(.01)
        self.fail('no approval dialog')

    async def test_each_token_names_its_own_session(self):
        service, _, _, _ = self.service()
        one, two = service.mcp_session('Bearer token-1'), service.mcp_session('Bearer token-2')
        self.assertEqual((one[0].session, one[0].tier, two[0].session, two[0].tier), (1, 1, 2, 2))
        self.assertIsNone(service.mcp_session('Bearer token-3'))
        service.sessions[2].state = 'closed'
        self.assertIsNone(service.mcp_session('Bearer token-2'))
        status = service.status()
        self.assertEqual([(s['number'], s['tier']) for s in status['sessions']], [(1, 1), (2, 2)])

    async def test_dialogs_and_allowances_stay_in_their_session(self):
        service, tools, lease, events = self.service()
        first, second = service.sessions[1].access, service.sessions[2].access
        one = asyncio.create_task(tools.call('ars_actuators', {'instance': 'arm', 'values': {'g': 1}}, first))
        two = asyncio.create_task(tools.call('ars_actuators', {'instance': 'arm', 'values': {'g': 2}}, second))
        await self.pending(service, 2)
        requests = {e['session']: e['id'] for e in events if e['kind'] == 'approval_request'}
        self.assertEqual(set(requests), {1, 2})
        # Session 1 allows the tool for itself; session 2's dialog stays open.
        await service.respond(requests[1], 'accept_tool_session')
        self.assertFalse((await one)[1])
        self.assertFalse(two.done())
        self.assertEqual(list(service.sessions[1].allowed), ['ars_actuators'])
        self.assertEqual(service.sessions[2].allowed, {})
        await service.respond(requests[2], 'decline')
        self.assertTrue((await two)[1])
        # Ending session 1 withdraws only its own dialogs.
        three = asyncio.create_task(tools.call('ars_play', {}, second))
        await self.pending(service, 1)
        service.log.emit('session', session=1, state='closed', backend='codex')
        self.assertFalse(three.done())
        self.assertEqual(service.sessions[1].allowed, {})
        service.log.emit('done', session=2, turn='t', status='interrupted')
        self.assertIn('interrupted', (await three)[0])

    async def test_requests_name_a_session_when_two_run(self):
        service, _, _, _ = self.service()
        with self.assertRaises(ValueError):
            await service.interrupt()
        with self.assertRaises(ValueError):
            await service.stop(5)
        await service.stop(2)
        self.assertTrue(service.sessions[2].backend.closed)
        with self.assertRaises(ValueError):
            await service.start('codex', None)   # two still listed as running (the fake backend emits nothing)


class TeacherStudentTests(unittest.IsolatedAsyncioTestCase):
    """Teacher and student (BRIEF 4.2-4.4): peer tools, message origin, the student holds the arm, no laundering."""
    def setUp(self):
        self.tools, self.lease, _ = make_tools()
        self.service = peer_service(self.tools)
        self.events = []
        self.service.log.listeners.add(self.events.append)
        self.teacher, self.student = self.service.sessions[1].access, self.service.sessions[2].access

    async def call(self, name, arguments, access):
        text, failed = await self.tools.call(name, arguments, access)
        return (text if failed or isinstance(text, list) else json.loads(text)), failed

    async def asked(self):
        for _ in range(100):
            if self.service.asks:
                return
            await asyncio.sleep(.01)
        self.fail('no approval dialog')

    async def test_roles_and_their_tiers(self):
        service = self.service
        service.sessions[2].state = 'closed'
        for tier, role in ((1, 'teacher'), (3, 'teacher'), (1, 'student'), (2, 'student'), (2, 'nobody')):
            with self.assertRaisesRegex(ValueError, 'legacy role.*does not match'):
                await service.start('codex', None, tier, role)
        with self.assertRaises(ValueError):   # one teacher at a time
            await service.start('codex', None, 2, 'teacher')
        self.assertIn('ars_student_send', rules(self.teacher))
        self.assertIn('teacher', rules(self.student)); self.assertNotIn('ars_student', rules(self.student))
        self.assertEqual([(s['number'], s['role']) for s in service.status()['sessions']], [(1, 'teacher'), (2, 'student')])

    async def test_teacher_messages_start_student_turns_marked_teacher(self):
        sent, failed = await self.call('ars_student_send', {'text': 'look at the door'}, self.teacher)
        self.assertFalse(failed, sent)
        self.assertEqual({k: sent[k] for k in ('status', 'session')}, {'status': 'STARTED', 'session': 2}); self.assertIn('policy_needed', sent)
        user = [e for e in self.events if e['kind'] == 'message' and e.get('role') == 'user']
        self.assertEqual([(e['session'], e.get('origin')) for e in user], [(2, 'teacher')])
        waited, _ = await self.call('ars_student_wait', {'timeout_s': 1}, self.teacher)
        self.assertEqual((waited['status'], waited['reply']), ('IDLE', 'done: look at the door'))
        read, _ = await self.call('ars_student_read', {'kinds': ['message']}, self.teacher)
        self.assertEqual([(e['role'], e.get('origin')) for e in read['events']], [('user', 'teacher'), ('assistant', None)])
        self.assertEqual((read['returned'], [i['source'] for i in read['images']]), ([], ['ars_view_capture']))
        # A message from the panel is the user's.
        await self.service.send('and now?', None, 2)
        self.assertEqual([e.get('origin') for e in self.events if e['kind'] == 'message' and e.get('role') == 'user'], ['teacher', None])

    async def test_teacher_selects_the_students_images(self):
        # Tool images and the user's attached screenshots are all kept (outside the event log), newest first.
        jpeg = 'data:image/jpeg;base64,' + 'A' * 400
        await self.service.send('look', jpeg, 2)
        self.service.observe(self.student, 'ars_view_render', [{'type': 'image', 'data': 'BBBB', 'mimeType': 'image/jpeg'},
                                                               {'type': 'text', 'text': '{"step": 12, "width": 640, "height": 360}'}])
        self.assertNotIn('AAAA', json.dumps(self.service.log.events))
        listed, _ = await self.call('ars_student_read', {}, self.teacher)
        self.assertEqual([(i['index'], i['source']) for i in listed['images']], [(0, 'ars_view_render'), (1, 'panel'), (2, 'ars_view_capture')])
        self.assertEqual((listed['images'][0]['width'], listed['images'][0]['step']), (640, 12))
        blocks, _ = await self.call('ars_student_read', {'image_count': 2}, self.teacher)
        self.assertEqual([b['type'] for b in blocks], ['image', 'image', 'text'])
        self.assertEqual(blocks[0]['data'], 'BBBB'); self.assertEqual(blocks[1]['data'], 'A' * 400)
        blocks, _ = await self.call('ars_student_read', {'image_range': [1, 2]}, self.teacher)
        self.assertEqual(json.loads(blocks[-1]['text'])['returned'], [listed['images'][1]['id'], listed['images'][2]['id']])
        blocks, _ = await self.call('ars_student_read', {'image_ids': [listed['images'][2]['id']]}, self.teacher)
        self.assertEqual(blocks[0]['data'], 'AAAA')
        text, _ = await self.call('ars_student_read', {'image_count': 3, 'text_only': True}, self.teacher)
        self.assertEqual(text['returned'], [])
        text, failed = await self.call('ars_student_read', {'image_count': 1, 'image_ids': ['x']}, self.teacher)
        self.assertTrue(failed)
        # Past the byte budget the oldest go, and the result says so.
        with patch('ars.front.agent_terminal.session.service.PEER_IMAGE_BYTES', 400):
            self.service.observe(self.student, 'ars_view_capture', [{'type': 'image', 'data': 'C' * 400, 'mimeType': 'image/jpeg'}])
            budget, _ = await self.call('ars_student_read', {}, self.teacher)
        self.assertGreaterEqual(budget['budget']['evicted_oldest'], 1)
        self.assertEqual(budget['images'][0]['source'], 'ars_view_capture')

    async def test_busy_student_steers_with_teacher_origin_and_keeps_policy_and_approval(self):
        from unittest.mock import AsyncMock
        student = self.service.sessions[2]
        student.state = 'busy'
        student.backend.turn = 'active-turn'
        student.backend.steer = AsyncMock(return_value={'state': 'accepted', 'turn': 'active-turn'})
        student.policy_pending = {'version': 8}
        before = student.access, student.turn_origin, student.policy_pending
        approval = asyncio.get_running_loop().create_future()
        student.asks['pending'] = approval
        sent, failed = await self.call('ars_student_send', {'text': 'x'}, self.teacher)
        self.assertFalse(failed, sent)
        self.assertEqual(sent['status'], 'STEERED')
        student.backend.steer.assert_awaited_once_with('x', None, client_id=next(e['client_id'] for e in self.events if e['kind'] == 'input'))
        self.assertEqual((student.access, student.turn_origin, student.policy_pending), before)
        self.assertFalse(approval.done())
        self.assertEqual(student.backend.sent, [])
        states = [e for e in self.events if e['kind'] == 'input']
        self.assertEqual([e['state'] for e in states], ['requested', 'accepted'])
        self.assertTrue(all(e['origin'] == 'teacher' and e['origin_session'] == 1 and e['session'] == 2 for e in states))
        done, _ = await self.call('ars_student_interrupt', {}, self.teacher)
        self.assertEqual(done['status'], 'INTERRUPTED')
        self.assertEqual(self.service.sessions[2].backend.interrupted, 1)

    async def test_student_has_no_peer_tools_and_holds_the_arm(self):
        for name, arguments in (('ars_student_send', {'text': 'x'}), ('ars_student_read', {})):
            text, failed = await self.call(name, arguments, self.student)
            self.assertTrue(failed); self.assertIn("not available to this session's tier", text)
        text, failed = await self.call('ars_tcp_target', {'instance': 'arm', 'position': [0, 1, .7]}, self.teacher)
        self.assertTrue(failed); self.assertIn('held by the student', text)
        self.assertFalse(await self.service.preapprove('ars_actuators', {'instance': 'arm', 'values': {'g': 1}}, self.service.sessions[1]))
        self.assertEqual(self.lease.sent, [])
        # Without a running student the teacher's write asks the user like any other.
        self.service.sessions[2].state = 'closed'
        call = asyncio.create_task(self.tools.call('ars_actuators', {'instance': 'arm', 'values': {'g': 1}}, self.teacher))
        await self.asked()
        self.assertEqual([e['session'] for e in self.events if e['kind'] == 'approval_request'], [1])
        await self.service.respond(next(iter(self.service.asks)), 'decline')
        self.assertTrue((await call)[1])

    async def test_no_laundering_through_the_teacher(self):
        # The teacher's allowance never covers the student; a student's write asks in the student's session even in a turn
        # the teacher started, and the approval says who started the turn. No tool answers an approval.
        self.service.sessions[1].allowed['ars_play'] = {'tool': 'ars_play', 'since': 0}
        await self.call('ars_student_send', {'text': 'start it'}, self.teacher)
        call = asyncio.create_task(self.tools.call('ars_play', {}, self.student))
        await self.asked()
        request = [e for e in self.events if e['kind'] == 'approval_request'][-1]
        self.assertEqual((request['session'], request['origin']), (2, 'teacher'))
        self.assertFalse(call.done())
        self.assertFalse(any('approv' in name or 'allow' in name for name in names(self.teacher)))
        await self.service.respond(request['id'], 'accept')
        self.assertFalse((await call)[1])
        self.assertEqual([c['name'] for c in self.lease.sent], ['play'])
        # The student's writes stay within its own tier: no stepping for tier 3.
        self.assertTrue((await self.call('ars_step', {'count': 1}, self.student))[1])


class PolicyTests(unittest.IsolatedAsyncioTestCase):
    """Tier 3 policy (BRIEF section 5): checked at start, bound robot, limits refused by name, never advances time."""
    def setUp(self):
        self.tools, self.lease, self.asked = make_tools()
        plain = self.tools.bridge.read

        async def read(kind, command=None, payload=None):
            return TORQUES if command and command['name'] == 'joint_torques' else await plain(kind, command, payload)
        self.tools.bridge.read = read

    def access(self, **changes):
        return tags.access(3, 'student')._replace(policy=check({**POLICY, **changes}))

    async def act(self, access, **action):
        text, failed = await self.tools.call('ars_act', action, access)
        return (text if failed else json.loads(text)), failed

    def test_policy_file_is_checked(self):
        self.assertEqual(check(POLICY)['wait_steps'], 0)
        for bad in ({**POLICY, 'schema': 'x'}, {**POLICY, 'extra': 1}, {**POLICY, 'robot': ''}, {**POLICY, 'action_space': 'torque'},
                    {**POLICY, 'eef': {'mode': 'delta', 'speed': 1}}, {**POLICY, 'controller': {'kp': 10, 'kd': None}},
                    {**POLICY, 'cameras': [42]}, {**POLICY, 'wait_steps': -1},
                    {**POLICY, 'eef': {'workspace': {'min': [0, 0, 1], 'max': [1, 1, 0]}}}):
            with self.assertRaises(ValueError):
                check(bad)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'policy.json')
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(POLICY, f)
            self.assertEqual(load(path)['robot'], 'arm')
            with self.assertRaises(ValueError):
                load('policy.json')

    async def test_policy_session_lists_only_its_tools(self):
        access = self.access()
        self.assertEqual(set(names(access)), {'ars_policy_spec', 'ars_robot_state', 'ars_act', 'ars_robot_model', 'ars_camera_capture', 'ars_lidar_scan', 'ars_play', 'ars_fk', 'ars_ik', 'ars_base_state', 'ars_base_move', 'ars_watch', 'ars_run_controller'})
        self.assertEqual(self.tools.shaped('ars_base_move', dict(status='stalled', odometry={}, contacts=[]), access),
                         dict(status='stalled', pose={}))
        for name, arguments in (('ars_tcp_target', {'instance': 'arm', 'position': [0, 1, .7]}), ('ars_joint_torques', {'instance': 'arm'})):
            text, failed = await self.tools.call(name, arguments, access)
            self.assertTrue(failed); self.assertIn('ars_act', text)
        text, failed = await self.tools.call('ars_act', {'gripper': 1}, T2)
        self.assertTrue(failed); self.assertIn("not available to this session's tier", text)
        spec = json.loads((await self.tools.call('ars_policy_spec', {}, access))[0])
        self.assertEqual((spec['robot']['instance'], spec['robot']['gripper_actuators'], spec['robot']['gripper_range']), ('arm', ['g'], [0, 255]))
        self.assertIn('j1', spec['robot']['joints'])
        state = json.loads((await self.tools.call('ars_robot_state', {}, access))[0])
        self.assertEqual(state['robot'], 'arm'); self.assertIn('tau', state['proprio']['joints']['j1'])

    async def test_actions_beyond_a_limit_are_refused_by_name(self):
        access = self.access()
        for action, limit in ((dict(delta_position=[0, 0, .1]), 'eef.max_translation_m'), (dict(delta_rotation=[0, 0, 1]), 'eef.max_rotation_rad'),
                              (dict(gripper=300), 'gripper.range'), (dict(position=[0, 0, 1]), 'not in this policy'),
                              (dict(actuators={'a1': .1}), 'not in this policy')):
            with self.subTest(limit):
                text, failed = await self.act(access, **action)
                self.assertTrue(failed); self.assertIn(limit, text)
        narrow = self.access(eef={'mode': 'delta', 'max_translation_m': .05, 'workspace': {'min': [-1, -1, 0], 'max': [1, 1.05, .5]}})
        text, failed = await self.act(narrow, delta_position=[0, .04, 0])
        self.assertTrue(failed); self.assertIn('eef.workspace', text)
        self.assertEqual(self.lease.sent, [])

    async def test_action_sets_targets_without_advancing_or_asking(self):
        out, failed = await self.act(self.access(), delta_position=[0, 0, .01], gripper=100)
        self.assertFalse(failed, out)
        # Gripper first (an actuators write clears TCP targets), then the TCP target; never a step, never a dialog.
        self.assertEqual([c['name'] for c in self.lease.sent], ['actuators', 'tcp_target'])
        self.assertEqual(self.lease.sent[0]['payload'], {'instance': 'arm', 'values': {'g': 100.}})
        self.assertEqual(self.asked, [])
        self.assertEqual((out['waited_steps'], out['playback']), (0, {'running': False}))
        self.assertIn('tau', out['robot_state']['proprio']['joints']['j1'])
        joint = self.access(action_space='joint', joint={'mode': 'delta', 'max_delta_rad': .05})
        out, failed = await self.act(joint, actuators={'a1': .03})
        self.assertFalse(failed, out); self.assertEqual(out['target'], {'a1': .13})
        text, failed = await self.act(joint, actuators={'a1': .3})
        self.assertTrue(failed); self.assertIn('joint.max_delta_rad', text)
        text, failed = await self.act(joint, actuators={'g': 1})
        self.assertIn('not an arm actuator', text)

    async def test_tier_3_needs_a_policy_naming_a_scene_robot_and_has_no_shell(self):
        with tempfile.TemporaryDirectory() as folder:
            config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder})
            service = AgentTerminalService(config, {'ARS_AGENT_TERMINAL_CODEX': str(FAKE)}, self.tools)
            path = os.path.join(folder, 'policy.json')
            with open(path, 'w', encoding='utf-8') as f:
                json.dump({**POLICY, 'robot': 'other'}, f)
            for tier, role, policy, text in ((3, None, None, 'needs a policy'), (3, 'student', path, 'not a robot of this scene'),
                                             (2, 'teacher', path, 'only a policy')):
                with self.assertRaises(ValueError) as caught:
                    await service.start('codex', None, tier, role, policy)
                self.assertIn(text, str(caught.exception))
        self.assertFalse(tags.access(3).shell); self.assertTrue(tags.access(2).shell)

    async def test_paired_policy_waits_without_arm_tools(self):
        with tempfile.TemporaryDirectory() as folder:
            service, _ = self.student_service(folder)
            # Without a policy anywhere the student starts tier 3, waiting for its teacher's control spec.
            number = await service.start('codex', tier='policy')
            self.assertEqual((read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder,
                                           'ARS_AGENT_TERMINAL_TIER': 'policy'}).tier,
                              service.sessions[number].access.tier), (3, 3))
            student = service.sessions[number]
            self.assertEqual((student.access.tier, student.access.role, student.access.policy), (3, 'student', None))
            status = service.status()['sessions'][-1]
            self.assertEqual((status['tier'], status['policy']['state'], status['policy']['source']), (3, 'waiting', None))
            self.assertEqual(self.events[-1]['policy']['state'], 'waiting')
            self.assertEqual(set(names(student.access)), {'ars_robot_model', 'ars_camera_capture', 'ars_lidar_scan', 'ars_play', 'ars_fk', 'ars_ik'})
            self.assertIn('no control spec', rules(student.access))
            for name, arguments in (('ars_act', {'gripper': 1}), ('ars_tcp_target', {'instance': 'arm', 'position': [0, 1, .7]}),
                                    ('ars_actuators', {'instance': 'arm', 'values': {'g': 1}}), ('ars_joint_torques', {'instance': 'arm'})):
                text, failed = await self.tools.call(name, arguments, student.access)
                self.assertTrue(failed, name)
            self.assertEqual(self.lease.sent, [])
            self.assertEqual(teacher_tier(service), 2)

    async def test_tier_derives_roles_and_pairing(self):
        with tempfile.TemporaryDirectory() as folder:
            service, _ = self.student_service(folder)
            service.sessions.clear()
            service.count = 0
            with self.assertRaisesRegex(ValueError, 'needs a policy file'):
                await service.start('codex', tier='policy')
            with self.assertRaisesRegex(ValueError, 'legacy role.*does not match privileged'):
                await service.start('codex', tier='privileged', role='user')
            driver = await service.start('codex', tier='privileged')
            access = service.sessions[driver].access
            self.assertIn('ars_student_send', names(access))
            with self.assertRaisesRegex(ToolError, 'no policy session'):
                service._peer_student(access)
            with self.assertRaisesRegex(ValueError, 'privileged session is already running'):
                await service.start('codex', tier=2, role='teacher')
            policy = await service.start('codex', tier='policy')
            self.assertIs(service._peer_student(access), service.sessions[policy])
            self.assertEqual([(s['tier'], s['role']) for s in service.status()['sessions']], [(2, 'teacher'), (3, 'student')])
            self.assertEqual(service.status()['sessions'][-1]['policy']['state'], 'waiting')
            service.sessions.clear()
            path = os.path.join(folder, 'policy.json')
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(POLICY, f)
            standalone = await service.start('codex', tier=3, role='student', policy=path)
            self.assertEqual(service.sessions[standalone].access.role, 'student')
            self.assertEqual(service.status()['sessions'][-1]['policy']['state'], 'applied')
            with self.assertRaisesRegex(ValueError, 'policy session is already running'):
                await service.start('codex', tier=3, policy=path)

    async def test_explicit_policy_then_env_policy_take_precedence(self):
        with tempfile.TemporaryDirectory() as folder:
            explicit, env = os.path.join(folder, 'explicit.json'), os.path.join(folder, 'env.json')
            for path, space in ((explicit, 'joint'), (env, 'eef')):
                with open(path, 'w', encoding='utf-8') as f:
                    json.dump({**POLICY, 'action_space': space}, f)
            for policy, space, source in ((explicit, 'joint', 'start'), (None, 'eef', 'env')):
                service, _ = self.student_service(folder, {'ARS_AGENT_TERMINAL_POLICY': env})
                number = await service.start('codex', tier=3, policy=policy)
                status = service.status()['sessions'][-1]
                self.assertEqual((status['policy']['state'], status['policy']['source'], status['policy']['action_space']),
                                 ('applied', source, space))
                self.assertEqual(status['policy']['effective'], check({**POLICY, 'action_space': space}))
                self.assertEqual(service.sessions[number].access.policy['action_space'], space)
                self.assertEqual(self.events[-1]['policy']['source'], source)

    async def test_policy_is_recorded_in_the_run_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'policy.json')
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(POLICY, f)
            service, written = self.student_service(folder, record=True)
            await service.start('codex', tier=3, policy=path)
            record = service.status()['sessions'][-1]['policy']['record']
            self.assertEqual(record, os.path.join(folder, 'agent-policy-002-v01.json'))
            self.assertEqual((written[0]['source'], written[0]['policy']), ('start', check(POLICY)))

    def student_service(self, folder, environ=None, record=False):
        """A service with a running teacher (session 1) whose next start runs a backend that comes up idle at once."""
        config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder, **(environ or {})})
        service = AgentTerminalService(config, {'ARS_AGENT_TERMINAL_CODEX': str(FAKE)}, self.tools)
        teacher = Session(1, tags.access(2, 'teacher')._replace(session=1))
        teacher.backend, teacher.state = type('Teacher', (), {'name': 'codex', 'diagnostics': lambda self: {}})(), 'idle'
        service.sessions[1], service.count = teacher, 1
        self.events = []
        service.log.listeners.add(self.events.append)
        written = []
        if record:
            from pathlib import Path

            class Context:
                def write(self, name, value):
                    written.append(value)
                    return Path(folder) / name
            self.tools.bridge.startup = type('Startup', (), {'context': Context()})()

        class Idle:
            name, label, images = 'codex', 'Idle', True

            def __init__(self, config, argv, emit, ars=None):
                self.emit = emit

            async def start(self):
                self.emit('session', state='idle', backend='codex')

            def diagnostics(self):
                return {}
        service.classes['codex'] = Idle
        return service, written

    def test_cli_path_has_no_git(self):
        from ars.front.agent_terminal.backend.codex import NO_SHELL, without_git
        with tempfile.TemporaryDirectory() as folder:
            git, other = os.path.join(folder, 'git'), os.path.join(folder, 'tools')
            os.makedirs(git); os.makedirs(other)
            open(os.path.join(git, 'git.exe'), 'w').close()
            env = without_git({'Path': os.pathsep.join([git, other]), 'X': '1'})
            self.assertEqual((env['Path'], env['X']), (other, '1'))
            # ARS commands the agent runs still find that git (repositories outside the workspace: the catalogue).
            self.assertEqual(os.path.dirname(env['ARS_GIT']), git)
            self.assertEqual(without_git({'Path': git, 'ARS_GIT': 'chosen'})['ARS_GIT'], 'chosen')
        self.assertFalse(NO_SHELL['features.shell_tool'])


class TeacherPolicyTests(unittest.IsolatedAsyncioTestCase):
    """The teacher writes the student's control spec (ars_student_policy_write): checked and capped, applied from the
    student's next turn with a notice, on a fresh thread when the tool list changes, versioned, logged and recorded;
    the student's camera is the user view."""
    def setUp(self):
        from test_agent_tools import Page, vision_tools, CAMERA
        self.tools, self.lease, _ = vision_tools()
        plain = self.tools.bridge.read

        async def read(kind, command=None, payload=None):
            return TORQUES if command and command['name'] == 'joint_torques' else await plain(kind, command, payload)
        self.tools.bridge.read = read
        self.written = []
        written = self.written

        class Context:
            def write(self, name, value):
                written.append((name, value))
                return name
        self.tools.bridge.startup = type('Startup', (), {'context': Context()})()
        self.service = peer_service(self.tools)
        self.events = []
        self.service.log.listeners.add(self.events.append)
        self.teacher, self.student = self.service.sessions[1], self.service.sessions[2]
        self.page = Page(self.tools.vision)
        self.tools.vision.report('page', CAMERA)

    async def call(self, name, arguments, session):
        text, failed = await self.tools.call(name, arguments, session.access)
        return (text if failed or isinstance(text, list) else json.loads(text)), failed

    def test_hard_caps(self):
        for section, key, cap in (('eef', 'max_translation_m', .05), ('eef', 'max_rotation_rad', .3), ('joint', 'max_delta_rad', .2)):
            self.assertEqual(check({**POLICY, section: {key: cap}})[section][key], cap)
            with self.assertRaises(ValueError) as caught:
                check({**POLICY, section: {key: cap * 1.01}})
            self.assertIn('hard cap', str(caught.exception))
        with self.assertRaises(ValueError):
            check({**POLICY, 'controller': {'kp': 1, 'kd': None}})

    def test_fresh_thread_only_when_the_tool_list_or_instructions_change(self):
        waiting = self.student.access
        eef = waiting._replace(policy=check(POLICY))
        tighter = waiting._replace(policy=check({**POLICY, 'eef': {'mode': 'delta', 'max_translation_m': .01}, 'wait_steps': 5}))
        absolute = waiting._replace(policy=check({**POLICY, 'eef': {'mode': 'absolute'}}))
        joint = waiting._replace(policy=check({**POLICY, 'action_space': 'joint', 'joint': {'mode': 'delta', 'max_delta_rad': .1}}))
        joint_abs = waiting._replace(policy=check({**POLICY, 'action_space': 'joint'}))
        fresh = self.service.fresh_thread
        self.assertTrue(fresh(waiting, eef))         # the arm tools appear
        self.assertFalse(fresh(eef, tighter))        # limits only
        self.assertTrue(fresh(eef, absolute))        # ars_act takes other fields
        self.assertTrue(fresh(eef, joint))
        self.assertFalse(fresh(joint, joint_abs))    # same fields (actuators, gripper)
        self.assertEqual(set(names(joint)['ars_act']['inputSchema']['properties']), {'actuators', 'gripper', 'end_effector', 'robot'})
        self.assertEqual(set(names(eef)['ars_act']['inputSchema']['properties']), {'delta_position', 'delta_rotation', 'gripper', 'end_effector', 'robot'})

    async def test_the_first_turn_of_a_student_has_the_task_whoever_starts_it(self):
        student, sent, joint = self.student, self.student.backend.sent, {**POLICY, 'action_space': 'joint', 'joint': {'mode': 'delta', 'max_delta_rad': .05}}
        student.task = student.task_text = 'Open the box.'
        # A policy and at once a hint: the notice, the task, the hint.
        await self.call('ars_student_policy_write', {'policy': POLICY}, self.teacher)
        await self.call('ars_student_send', {'text': 'open the gripper'}, self.teacher)
        self.assertEqual(sent[-1].split('\n\n')[1:], ['Task: Open the box.', 'open the gripper'])
        self.assertTrue(sent[-1].startswith('[ARS notice]'))
        await self.service.send('next', session=2)
        self.assertEqual(sent[-1], 'next')
        # A policy alone: the driver's turn is the task; once in it, and not among the earlier messages.
        await self.call('ars_student_policy_write', {'policy': joint}, self.teacher)
        await self.service.send('Open the box.', session=2)
        self.assertEqual(sent[-1].count('Open the box.'), 1)
        self.assertTrue(sent[-1].endswith('\n\nOpen the box.')); self.assertIn('- user: next', sent[-1])
        # A turn that did not start leaves the task due.
        await self.call('ars_student_policy_write', {'policy': POLICY}, self.teacher)
        with patch.object(student.backend, 'send', side_effect=ValueError('refused')), self.assertRaises(ValueError):
            await self.service.send('again', session=2)
        await self.service.send('again', session=2)
        self.assertEqual(sent[-1], 'Task: Open the box.\n\nagain')

    async def test_a_hint_before_the_policy_starts_with_the_task(self):
        self.student.task = 'Open the box.'
        await self.call('ars_student_send', {'text': 'wait for a policy'}, self.teacher)
        self.assertEqual(self.student.backend.sent[-1], 'Task: Open the box.\n\nwait for a policy')

    async def test_teacher_writes_the_policy_and_it_applies_from_the_next_student_turn(self):
        out, _ = await self.call('ars_student_send', {'text': 'hello'}, self.teacher)
        self.assertIn('ars_student_policy_write', out['policy_needed'])
        read, _ = await self.call('ars_student_read', {'kinds': ['done']}, self.teacher)
        from ars.front.agent_terminal.backend.policy import draft
        self.assertEqual((read['policy']['state'], read['policy']['draft']), ('waiting', draft(['arm'])))
        # Waiting: no arm tools at all.
        self.assertEqual(set(names(self.student.access)), {'ars_robot_model', 'ars_camera_capture', 'ars_lidar_scan', 'ars_play', 'ars_fk', 'ars_ik'})
        refused, failed = await self.call('ars_act', {'gripper': 1}, self.student)
        self.assertTrue(failed); self.assertIn('no control spec', refused)
        # A refused policy changes nothing.
        for bad, text in (({**POLICY, 'eef': {'max_translation_m': .1}}, 'hard cap'), ({**POLICY, 'robot': 'other'}, 'not a robot')):
            refused, failed = await self.call('ars_student_policy_write', {'policy': bad}, self.teacher)
            self.assertTrue(failed); self.assertIn(text, refused)
        self.assertEqual((self.student.policy_count, self.written), (0, []))
        # The student cannot write its own policy.
        self.assertTrue((await self.call('ars_student_policy_write', {'policy': POLICY}, self.student))[1])
        wrote, failed = await self.call('ars_student_policy_write', {'policy': POLICY}, self.teacher)
        self.assertFalse(failed, wrote)
        self.assertEqual((wrote['status'], wrote['version'], wrote['thread'], wrote['policy']), ('PENDING', 1, 'new', check(POLICY)))
        self.assertEqual(self.written[0][0], 'agent-policy-002-v01.json')
        self.assertEqual((self.written[0][1]['source'], self.written[0][1]['policy']), ('teacher', check(POLICY)))
        # Pending: the student still waits until its next turn starts.
        self.assertIsNone(self.student.access.policy)
        self.assertEqual(self.service.status()['sessions'][1]['policy']['pending']['version'], 1)
        out, _ = await self.call('ars_student_send', {'text': 'open the gripper'}, self.teacher)
        self.assertNotIn('policy_needed', out)
        # Waiting -> applied: a fresh thread with the policy-aware instructions, the notice, the carried messages.
        backend = self.student.backend
        self.assertEqual(len(backend.threads), 1)
        self.assertNotIn('no control spec', backend.threads[0]); self.assertEqual(self.student.instructions, backend.threads[0])
        sent = backend.sent[-1]
        self.assertTrue(sent.startswith('[ARS notice] The privileged session wrote your control policy (v1)'), sent)
        self.assertIn('0.05 m', sent); self.assertIn('new conversation thread', sent)
        self.assertIn('- privileged session: hello', sent); self.assertTrue(sent.endswith('open the gripper'))
        self.assertEqual(self.student.access.policy, check(POLICY))
        self.assertIn('ars_act', names(self.student.access))
        acted, failed = await self.call('ars_act', {'gripper': 1}, self.student)
        self.assertFalse(failed, acted); self.assertEqual(acted['status'], 'APPLIED')
        # A limits-only update keeps the thread and applies from the following turn.
        tighter = {**POLICY, 'eef': {'mode': 'delta', 'max_translation_m': .01}}
        wrote, _ = await self.call('ars_student_policy_write', {'policy': tighter}, self.teacher)
        self.assertEqual((wrote['version'], wrote['thread']), (2, 'same'))
        self.assertFalse((await self.call('ars_act', {'delta_position': [0, 0, .02]}, self.student))[1])   # still v1 this turn
        await self.service.send('next', session=2)
        self.assertEqual(len(backend.threads), 1)
        self.assertTrue(backend.sent[-1].startswith('[ARS notice] The privileged session updated your control policy (v2)'))
        self.assertNotIn('new conversation thread', backend.sent[-1])
        text, failed = await self.call('ars_act', {'delta_position': [0, 0, .02]}, self.student)
        self.assertTrue(failed); self.assertIn('eef.max_translation_m', text)
        # Another action space: a fresh thread again, carrying the last messages.
        joint = {**POLICY, 'action_space': 'joint', 'joint': {'mode': 'delta', 'max_delta_rad': .05}}
        wrote, _ = await self.call('ars_student_policy_write', {'policy': joint}, self.teacher)
        self.assertEqual((wrote['version'], wrote['thread']), (3, 'new'))
        await self.service.send('move a joint', session=2)
        self.assertEqual(len(backend.threads), 2)
        self.assertIn('- user: next', backend.sent[-1])
        acted, failed = await self.call('ars_act', {'actuators': {'a1': .03}}, self.student)
        self.assertFalse(failed, acted)
        status = self.service.status()['sessions'][1]['policy']
        self.assertEqual((status['state'], status['source'], status['version'], status['pending']), ('applied', 'teacher', 3, None))
        self.assertEqual([(h['version'], h['state'], h.get('thread')) for h in status['history']],
                         [(1, 'applied', 'new'), (2, 'applied', 'same'), (3, 'applied', 'new')])
        self.assertEqual([(e['state'], e['version'], e.get('thread')) for e in self.events if e['kind'] == 'policy'],
                         [('pending', 1, None), ('applied', 1, 'new'), ('pending', 2, None), ('applied', 2, 'same'),
                          ('pending', 3, None), ('applied', 3, 'new')])
        # The turn's own text, sent before as well (the driver re-sends the task), is not listed again as an earlier message.
        await self.call('ars_student_policy_write', {'policy': POLICY}, self.teacher)
        await self.service.send('move a joint', session=2)
        self.assertEqual(len(backend.threads), 3)
        self.assertEqual(backend.sent[-1].count('move a joint'), 1)
        self.assertIn('- user: next', backend.sent[-1])

    async def test_a_long_student_read_is_paged_between_events(self):
        from ars.front.agent_terminal.tools.core import RESULT_LIMIT
        texts = [f'{i} ' + 'long text ' * 150 for i in range(40)]
        for text in texts:
            self.service.log.emit('message', session=2, role='assistant', text=text, final=True)
        seen, since, pages = [], 0, 0
        while True:
            page, failed = await self.call('ars_student_read', {'kinds': ['message'], 'since': since}, self.teacher)
            self.assertFalse(failed, page)
            self.assertLessEqual(len(json.dumps(page, ensure_ascii=False, separators=(',', ':'))), RESULT_LIMIT)
            if not page['events']:
                break
            pages += 1
            seen += [e['text'] for e in page['events']]
            self.assertEqual(page['more'], 40-len(seen))
            since = page['next']
        self.assertGreater(pages, 1)
        self.assertEqual([t.split()[0] for t in seen], [str(i) for i in range(40)])

    async def test_a_wait_that_times_out_gives_a_reply_once_and_the_simulation_step(self):
        self.student.sent_seq = self.service.log.emit('message', session=2, role='user', text='go', final=True)['seq']
        self.service.published_sample = lambda: ('worker', {'generation': 0, 'step': 40, 'time_s': .4})
        wait = lambda: self.call('ars_student_wait', {'timeout_s': 1}, self.teacher)
        self.service.log.emit('message', session=2, role='assistant', text='above the cup', final=True)
        first, second = (await wait())[0], (await wait())[0]
        self.assertEqual((first['status'], first['reply'], first['step'], first['time_s']), ('TIMEOUT', 'above the cup', 40, .4))
        self.assertEqual((second['status'], 'reply' in second), ('TIMEOUT', False))
        self.service.log.emit('done', session=2, status='completed')
        self.assertEqual(((await wait())[0])['reply'], 'above the cup')  # the end of a turn always has its reply

    async def test_a_fresh_thread_lists_the_new_tools_when_it_starts(self):
        """Codex reads the MCP tool list and server instructions once, while it starts a thread: the session must answer
        with the new access by then (the PANDA-01 students' first fresh threads listed the waiting tools)."""
        self.student.token = 'student-token'
        seen, fail = [], []

        async def new_thread(instructions):
            access, served = self.service.mcp_session('Bearer student-token')
            listed = await answer(self.tools, {'id': 1, 'method': 'tools/list'}, served, access)
            seen.append(({t['name'] for t in listed['result']['tools']}, served == instructions))
            if fail:
                raise ConnectionError('thread/start timed out')
        self.student.backend.new_thread = new_thread
        await self.call('ars_student_policy_write', {'policy': POLICY}, self.teacher)
        await self.service.send('open the gripper', session=2)
        self.assertEqual(len(seen), 1)
        self.assertIn('ars_act', seen[0][0]); self.assertTrue(seen[0][1])
        # A thread that cannot start leaves the session's access and instructions as they were, the policy pending.
        fail.append(True)
        joint = {**POLICY, 'action_space': 'joint', 'joint': {'mode': 'delta', 'max_delta_rad': .05}}
        await self.call('ars_student_policy_write', {'policy': joint}, self.teacher)
        before = self.student.access, self.student.instructions
        await self.service.send('move a joint', session=2)
        self.assertEqual(len(seen), 2)
        self.assertEqual((self.student.access, self.student.instructions), before)
        self.assertEqual(self.student.policy_pending['version'], 2)

    async def test_student_camera_is_designated_also_while_waiting(self):
        self.tools.vision.disconnect('page')
        blocks, failed = await self.call('ars_camera_capture', {'max_side': 256}, self.student)
        self.assertFalse(failed, blocks)
        self.assertEqual([b['type'] for b in blocks], ['image', 'text'])
        self.assertEqual(json.loads(blocks[1]['text']), {'camera': {'id': 'fixed'}})
        self.assertIn('ars_camera_capture', names(self.teacher.access))
        self.tools.bridge.manifest = lambda: {'designated_cameras': []}
        text, failed = await self.call('ars_camera_capture', {}, self.student)
        self.assertTrue(failed); self.assertIn('no designated cameras', text)


def teacher_tier(service):
    return next(s.access.tier for s in service.running() if s.access.role == 'teacher')


class PolicyDraftTests(unittest.TestCase):
    """Shipped templates, the scene-prefilled draft (never applied by itself) and `ars agent policy init`."""
    def test_draft_binds_the_only_robot_with_the_default_limits(self):
        from ars.front.agent_terminal.backend.policy import DEFAULTS, PLACEHOLDER, draft, template
        for space in ('eef', 'joint'):
            self.assertEqual(template(space)['robot'], PLACEHOLDER)
            self.assertEqual(check(template(space))['action_space'], space)
        made = draft(['arm'])
        self.assertEqual(made, check({'schema': 'ars.agent-policy.v1', 'robot': 'arm'}))
        self.assertEqual((made['eef'], made['gripper'], made['controller'], made['wait_steps'], made['cameras']),
                         (DEFAULTS['eef'], DEFAULTS['gripper'], DEFAULTS['controller'], 0, []))
        self.assertEqual(draft(['arm'], action_space='joint')['action_space'], 'joint')
        for robots in ([], ['a', 'b']):
            with self.assertRaises(ValueError) as caught:
                draft(robots)
            self.assertIn('policy file path', str(caught.exception))
        self.assertEqual(draft(['a', 'b'], 'b')['robot'], 'b')
        with self.assertRaises(ValueError):
            draft(['a'], 'c')

    def test_cli_init_writes_a_checked_policy(self):
        from pathlib import Path
        from ars.front.cli.main import main
        examples = Path(__file__).resolve().parents[2] / 'examples'
        with tempfile.TemporaryDirectory() as folder:
            out = os.path.join(folder, 'policy.json')
            with patch('sys.stdout'):
                self.assertEqual(main(['agent', 'policy', 'init', '--scene', str(examples / 'soft-goods' / 'panda-ring' / 'scene.json'),
                                       '--action-space', 'joint', '--out', out]), 0)
            written = load(out)
            self.assertEqual((written['robot'], written['action_space']), ('arm', 'joint'))
            with patch('sys.stderr'):
                # Never over an existing file; more than one robot needs --robot.
                self.assertEqual(main(['agent', 'policy', 'init', '--robot', 'arm', '--out', out]), 2)
                four = examples / 'mobile-robots' / 'multi_robots' / 'scene-four-robots.json'
                self.assertEqual(main(['agent', 'policy', 'init', '--scene', str(four), '--out', out + '.2']), 2)
            with patch('sys.stdout'):
                self.assertEqual(main(['agent', 'policy', 'init', '--scene', str(four), '--robot', 'ur5e', '--out', out + '.3']), 0)
            self.assertEqual(load(out + '.3')['robot'], 'ur5e')


if __name__ == '__main__':
    unittest.main()


class TeacherStudentCatalogueTests(unittest.TestCase):
    """Tier 2/3 catalogues outside evaluation omit pause for teachers and students."""

    def test_non_eval_tiers_have_no_pause(self):
        from ars.front.agent_terminal.tools.core import ArsTools
        self.assertEqual(TOOLS['ars_pause'].cls, 'sim-time')
        for tier, role in ((2, 'teacher'), (2, 'user'), (3, 'student'), (3, 'user')):
            self.assertNotIn('ars_pause', names(tags.access(tier, role)))
        student = tags.access(3, 'student')
        self.assertEqual(set(names(student)), {'ars_robot_model', 'ars_camera_capture', 'ars_lidar_scan', 'ars_play', 'ars_fk', 'ars_ik'})

    def test_eval_interface_stays_in_eval_sessions(self):
        from ars.front.agent_terminal.session.headless import TaskTools
        from ars.front.agent_terminal.tools.core import ArsTools
        # The headless endpoint gives every session outside the eval role the plain catalogue: same tools, texts, schemas.
        for access in (tags.FULL, tags.access(2, 'teacher'), T2, tags.access(3, 'student')._replace(policy=check(POLICY))):
            offered = TaskTools.__new__(TaskTools).catalogue(access)
            self.assertEqual([t for t in offered if t['name'] != 'ars_eval_status'], ArsTools.catalogue(access))
            for row in offered:
                self.assertFalse(row['name'] in ('ars_act_for', 'ars_run_command', 'ars_finish', 'ars_give_up'), row['name'])
                self.assertNotIn('ars_run_command', row['description'])
