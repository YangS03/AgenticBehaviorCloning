"""ARS tools for the agent panel: tool semantics on a scripted worker view, the MCP endpoint, and one approval per write."""
import asyncio
import functools
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

from ars.front.agent_terminal.backend import tags as tags_module
from ars.front.agent_terminal.tools import calls as calls_module, core as tools_module
from ars.front.agent_terminal.backend.codex import CodexAppServer, sandbox_hint
from ars.front.agent_terminal.session.config import read_config, tools_enabled
from ars.front.agent_terminal.session.events import EventLog
from ars.front.agent_terminal.session.mcp import answer
from ars.front.agent_terminal.session.service import AgentTerminalService, Session
from ars.front.agent_terminal.tools.core import LEASE_TEXT, TOOLS, ArsTools, ToolSpec, WorkerBridge, obj
from ars.front.agent_terminal.tools import vision as vision_module
from ars.front.agent_terminal.tools.vision import ViewHub, VisionError, check_camera

FAKE = Path(__file__).resolve().parents[1] / 'fixtures' / 'agent_terminal' / 'fake_codex_app_server.py'
S = math.sqrt(.5)


def robot_description(instance):
    """A one-link arm as the worker's robot_model command (ars.world.robots.description.robot_model) describes it."""
    def body(name, parent, geoms):
        return dict(name=name, pos=[0, 0, .1], quat=[1, 0, 0, 0], mass=1., ipos=[0, 0, 0], iquat=[1, 0, 0, 0], inertia=[.01] * 3,
                    parent=parent, collision_geoms=geoms, visual_geoms=[])
    pad = dict(name='pad', size=[.01] * 3, pos=[0, 0, 0], quat=[1, 0, 0, 0], friction=[1, .005, .0001], contype=1, conaffinity=1, type='box')
    joint = dict(name='j1', pos=[0, 0, 0], axis=[0, 0, 1], limited=True, range=[-1, 1], damping=[1.], armature=[.1], frictionloss=[0.],
                 body='link1', type='hinge')
    actuator = dict(name='a1', gainprm=[100.] + [0.] * 9, biasprm=[0., -100., -10.] + [0.] * 7, dynprm=[1.] + [0.] * 9,
                    gear=[1.] + [0.] * 5, ctrllimited=True, ctrlrange=[-1, 1], forcelimited=False, forcerange=[0, 0], transmission='joint',
                    joint='j1', gain_model=dict(gain='fixed', bias='affine', dynamics='none'), kind='position')
    summary = dict(bodies=[body('world', None, []), body('link1', 'world', [pad])], joints=[joint], actuators=[actuator],
                   sites=[dict(name='tcp', pos=[0, 0, .1], quat=[1, 0, 0, 0], body='link1')],
                   tcps={'default': {'site': 'tcp', 'joints': ['j1'], 'actuators': ['a1']}}, cameras=[], base=None, sensors=[])
    return dict(robot=instance, instance=dict(name=instance, pack='/packs/arm/manifest.json', source_root='/packs/arm', initial_joints=None,
                                              base_pose=dict(position=[0, 0, 0], quaternion=[0, 0, 0, 1])),
                manifest=dict(schema_version=2, id='one-link', source='local_robot', entry='one-link/model.xml', overrides=[]), part={},
                bytes=90, truncated=False, mjcf='<mujoco><worldbody><body name="link1"><joint name="j1"/></body></worldbody></mujoco>',
                summary=summary, units=dict(length='m'))


class ScriptedBridge(WorkerBridge):
    """WorkerBridge with the worker reads scripted; the write path (lease check through `control`) is the real one."""
    def __init__(self, startup, control):
        super().__init__(startup, control)
        self.checkpoints = False  # False, True (operation checkpoints) or 'boundaries'
        self.history_version = 7
        self.reads = []
        self.running = False
        self.tcp_goals = {}

    async def state(self):
        return dict(generation=3, step=10, time_s=.1, playback={'running': self.running}, history_version=self.history_version,
                    checkpoints={'enabled': bool(self.checkpoints), 'mode': self.checkpoints if isinstance(self.checkpoints, str) else 'operations' if self.checkpoints else None}, config_sha256='c0', environment_version=0,
                    body_names=['cab/base', 'cab/door', 'cab/drawer', 'arm/link', 'arm/hand', 'crate/box'],
                    body_q=[[1, 0, 0, 0, 0, 0, 1], [1.5, 0, 0, 0, 0, 0, 1], [1, 0, .3, 0, 0, 0, 1], [0, 1, 0, 0, 0, 0, 1], [0, 1, .5, 0, 0, S, S],
                            [.4, .2, .1, 0, 0, 0, 1]],
                    body_qd=[[0] * 6] * 5 + [[.1, 0, -.2, 0, 0, .5]],
                    joint_q=[0., .1, .2], joint_qd=[0., 0., 0.], tcp_goals=self.tcp_goals, static_poses={'table': [2, 0, 0, 0, 0, 0, 1]},
                    model_robots=[{'instance': 'arm', 'base_mode':'fixed', 'base_pose':dict(x=0.,y=0.,yaw_deg=0.),
                                   'base_twist':dict(vx_m_s=0.,vy_m_s=0.,wz_deg_s=0.), 'inputs': {'a1': .1, 'g': 0.}, 'coordinates': {'j1': 2}, 'dofs': {'j1': 2}}])

    def shape_boxes(self):
        # The door: a 0.5 x 0.02 x 0.4 half-extent box on body 1; the arm hand: a sphere of radius 0.05; a static table.
        return [dict(entity='cab', body=1, pose=[0, 0, 0, 0, 0, 0, 1], lo=[-.5, -.02, -.4], hi=[.5, .02, .4]),
                dict(entity='cab', body=0, pose=[0, 0, 0, 0, 0, 0, 1], lo=[-.1, -.1, -.1], hi=[.1, .1, .1]),
                dict(entity='arm', body=4, pose=[0, 0, 0, 0, 0, 0, 1], lo=[-.05] * 3, hi=[.05] * 3),
                dict(entity='table', body=-1, pose=[0, 0, 0, 0, 0, 0, 1], lo=[-.5, -.5, 0], hi=[.5, .5, .7])]

    async def articulation(self):
        hinge = dict(index=0, label='cab/hinge', type='REVOLUTE', parent=0, child=1, X_p=[0, 0, 0, 0, 0, 0, 1], X_c=[-.5, 0, 0, 0, 0, 0, 1],
                     q_start=0, q_count=1, dofs=[dict(index=0, kind='angular', axis=[0, 0, 1], lower=0., upper=1.6)])
        slide = dict(index=1, label='cab/slide', type='PRISMATIC', parent=0, child=2, X_p=[0, 0, .3, 0, 0, 0, 1], X_c=[0, 0, 0, 0, 0, 0, 1],
                     q_start=1, q_count=1, dofs=[dict(index=1, kind='linear', axis=[1, 0, 0], lower=0., upper=.4)])
        fixed = dict(index=2, label='cab/root', type='FREE', parent=-1, child=0, X_p=[0, 0, 0, 0, 0, 0, 1], X_c=[0, 0, 0, 0, 0, 0, 1],
                     q_start=2, q_count=0, dofs=[])
        return {'schema': 'ars.articulation.v1', 'units': {'length': 'm'}, 'drag': {'supported': True, 'reason': ''},
                'entities': [dict(entity_id='cab', kind='object', joints=[hinge, slide, fixed], actuators=[], equalities=[],
                                  bodies=[dict(index=0, label='cab/base', movable=False), dict(index=1, label='cab/door', movable=True),
                                          dict(index=2, label='cab/drawer', movable=True)])]}

    def manifest(self):
        return {'designated_cameras': ['fixed'], 'robots': [dict(instance='arm', tcp='default', mount_pose=[0, 0, 0, 0, 0, 0, 1], joints=['j1'], body_index=4, local_pose=[0, 0, .1, 0, 0, 0, 1], actuators=['a1'],
                                channels={'arm': {'actuators': ['a1']}, 'gripper': {'actuators': ['g']}}, ranges={'a1': [-1, 1], 'g': [0, 255]})],
                'static_entities': ['table'], 'draggable_bodies': [{'name': 'crate/box', 'body_index': 5}], 'capabilities': {'tcp': True}, 'units': {'length': 'm'},
                'control_dt_s': .01}

    async def designated_cameras(self, names):
        import io
        from PIL import Image
        output = io.BytesIO()
        Image.new('RGB', (64, 64), (30, 60, 90)).save(output, format='PNG')
        return [dict(camera=name, raw=output.getvalue(), mime='image/png') for name in names]

    async def read(self, kind, command=None, payload=None):
        self.reads.append(command['name'])
        if command['name'] == 'robot_model':
            return dict(status='APPLIED', data=robot_description(command['payload']['instance']))
        if command['name'] == 'surface_state':return dict(status='APPLIED',data=dict(surfaces=[],soft_contact_reason=None))
        if command['name'] == 'joint_torques':return TORQUES
        if command['name'] == 'hand_ik':
            return dict(status='APPLIED', data=dict(robot='arm', frame='base', within_tolerance=True,
                max_position_error_m=0.0, per_tip={'index_tip': {'site': 'index_tip', 'position_error_m': 0.0,
                'orientation_error_rad': None, 'normal_error_rad': None, 'achieved_position': [0.1, 0., 0.1],
                'achieved_quaternion': [0., 0., 0., 1.]}}, wrist=None, joints={'j1': .1}, actuators={'a1': .1},
                coupled_joints={}, collision_free=True, self_collisions=[], scene_collisions=[], time_ms=1.0))
        if command['name'] == 'grasp_synthesize':
            return {'status': 'APPLIED', 'data': {'robot': 'arm', 'hand_channel': 'hand', 'palm_site': 'palm',
                'object': command['payload']['object'], 'fingers_used': ['thumb', 'index'], 'cache_hit': False,
                'cache_key': 'abc', 'elapsed_ms': 1.0, 'candidates': [], 'note': 'Optional candidate grasps.'}}
        if command['name'] in {'robot_fk', 'robot_ik'}:
            data = dict(robot='arm', tcp='default', frame='base')
            if command['name'] == 'robot_fk':
                data.update(pose=[0, 0, 0, 0, 0, 0, 1], joint_order=['j1'])
            else:
                data.update(q=[.1], joints={'j1': .1}, residual={'position_error_m': 0., 'orientation_error_rad': 0.}, within_tolerance=True)
            return {'status': 'APPLIED', 'data': data}
        return {'status': 'APPLIED', 'data': {'version': self.history_version, 'cursor': 1, 'can_undo': True, 'can_redo': False,
                                              'records': [{'id': 'command-1', 'action': 'body_drag', 'status': 'COMPLETED', 'target': {}}]}}


class Lease:
    """The editor's `control`: None without a lease holder, {} for the lease probe, else the worker's receipt."""
    def __init__(self):
        self.held = True
        self.sent = []
        self.data = {'ok': True, 'inputs': {'a1': .1}}

    async def __call__(self, command):
        if not self.held:
            return None
        if command is None:
            return {}
        self.sent.append(command)
        if command['name']=='base_move':
            return dict(status='APPLIED',data=dict(status='stalled',stall=dict(window_s=3.,best_pos_m=.2,best_yaw_deg=0.,phase='drive'),
                        pose=command['payload']['target'],contacts=[],
                        path_m=0.,duration_s=0.,peak={},error={},sample_range=[0,0]))
        if command['name']=='robot_motion' and 'waypoint' in command['payload']:
            row = dict(reached=True, position_error_m=0., orientation_error_rad=0., collisions=[], solve_ms=1.)
            return dict(status='APPLIED',request_id=command['request_id'],data=dict(reason=None,waypoint=row))
        return {'status': 'APPLIED', 'history_version': 8, 'after': {'generation': 3, 'step': 10}, 'data': self.data}


def make_tools(answer_with=True):
    lease = Lease()
    asked = []

    async def ask(tool, title, detail, arguments):
        asked.append((tool, title, arguments))
        return answer_with
    return ArsTools(ScriptedBridge(None, lease), ask), lease, asked


class BridgeWriteTests(unittest.IsolatedAsyncioTestCase):
    async def test_read_and_write_reask_until_done(self):
        cmd = tools_module.command(0, 'step', dict(count=90))
        final = dict(status='APPLIED')
        for write in (False, True):
            answers = iter([dict(status='not_executed'), dict(status='RUNNING'), final])
            ages = iter([0.1, 0.2])
            seen = []
            async def exchange(kind, command=None, *args, **kwargs):
                if kind == 'bus_stats':return dict(data=dict(progress_age_s=next(ages)))
                seen.append(command)
                return next(answers)
            bridge = WorkerBridge(None, lambda command:exchange('command', command))
            bridge._exchange = exchange
            self.assertEqual(await (bridge.write(cmd) if write else bridge.read('command', cmd)), final)
            self.assertEqual(seen, [cmd]*3)

    async def test_owner_stalled_and_dead_worker(self):
        worker = Mock(ready={'session_id':'worker'})
        worker.process.poll.return_value = None
        startup = Mock(owner=Mock(worker=worker))
        bridge = WorkerBridge(startup, AsyncMock(return_value=dict(status='RUNNING')))
        bridge._exchange = AsyncMock(return_value=dict(data=dict(progress_age_s=1.2)))
        cmd = tools_module.command(0, 'step', dict(count=2))
        with patch.object(tools_module, 'OWNER_STALL_S', 1), self.assertRaisesRegex(tools_module.ToolError,'OWNER_STALLED 1.2'):
            await bridge.write(cmd)
        worker.process.poll.return_value = 1
        with self.assertRaisesRegex(tools_module.ToolError,'CLOSED'):
            await bridge.write(cmd)
        self.assertEqual(bridge.control.await_count, 1)


class DetachTests(unittest.IsolatedAsyncioTestCase):
    async def test_busy_pause_and_join(self):
        tools, _, _ = make_tools()
        stopped = asyncio.Event()
        calls = []
        async def control(cmd, *, interrupt=None):
            if interrupt is not None:
                self.assertEqual(interrupt, calls[0]['request_id'])
                stopped.set()
                return dict(status='ACCEPTED')
            if cmd is None:return {}
            calls.append(cmd)
            await stopped.wait()
            return dict(status='INTERRUPTED', data=dict(reason='pause'))
        tools.bridge.control = control
        tools.active_steps['other'] = 'other-step'
        with patch.object(calls_module, 'DETACH_S', .2):
            async def call(name, args):
                result, failed = await tools.call(name, args)
                self.assertFalse(failed, result)
                return json.loads(result)
            first = await call('ars_step', {'count':3})
            busy = await call('ars_step', {'count':4})
            self.assertEqual(first['status'], 'RUNNING')
            self.assertEqual(busy['status'], 'BUSY')
            self.assertEqual(busy['waiting_for'], dict(tool='ars_step', call_id=first['call_id']))
            await asyncio.wait_for(call('ars_pause', {}), 1.)
            self.assertEqual((await call('ars_step', {'count':3, 'call_id':first['call_id']}))['status'], 'INTERRUPTED')
            self.assertEqual([cmd['payload']['count'] for cmd in calls],[3])

    async def test_identical_call_after_completion_runs_again(self):
        tools, _, _ = make_tools()
        release = asyncio.Event()
        async def step(count):
            await release.wait()
            return dict(status='APPLIED')
        with patch.object(tools, 'ars_step', side_effect=step) as execute, patch.object(calls_module, 'DETACH_S', .02):
            args = {'count':1}
            first, _ = await tools.call('ars_step', args)
            call_id = json.loads(first)['call_id']
            release.set()
            await tools.runs[call_id]['task']
            _, failed = await tools.call('ars_step', args)
            self.assertFalse(failed)
            self.assertEqual(execute.await_count, 2)
            self.assertNotIn(call_id, tools.runs)

    async def test_teardown_cancels_detached_run(self):
        tools, _, _ = make_tools()
        session = tags_module.FULL.session
        config = read_config({'ARS_AGENT_TERMINAL':'1'})
        service = AgentTerminalService(config, {}, tools)
        backend = AsyncMock()
        service.sessions[session] = Mock(number=session, active=True, backend=backend, worker=None)
        service.cancel_tools = tools.cancel_runs
        cancelled = asyncio.Event()
        async def slow(count):
            try:await asyncio.Future()
            finally:cancelled.set()
        with patch.object(tools, 'ars_step', slow), patch.object(calls_module, 'DETACH_S', .2):
            result, _ = await tools.call('ars_step', {'count':1})
            self.assertEqual(json.loads(result)['status'], 'RUNNING')
            await service.stop(session)
        backend.close.assert_awaited_once()
        self.assertTrue(cancelled.is_set())
        self.assertFalse(tools.runs)

    def test_codex_hang_guard(self):
        from ars.app.runtime.session.bus import REPLY_WINDOW_S
        from ars.front.agent_terminal.backend.codex import ARS_TOOL_TIMEOUT
        self.assertLess(calls_module.DETACH_S + REPLY_WINDOW_S + 60, ARS_TOOL_TIMEOUT)


class ConfigTests(unittest.TestCase):
    def test_tools_switch_defaults_on_with_the_panel(self):
        self.assertTrue(tools_enabled({})); self.assertTrue(tools_enabled({'ARS_AGENT_MCP': ' 1 '})); self.assertTrue(tools_enabled({'ARS_AGENT_MCP': ''}))
        self.assertFalse(tools_enabled({'ARS_AGENT_MCP': '0'}))
        for value in ('on', 'true', '2'):
            with self.assertRaises(ValueError):
                tools_enabled({'ARS_AGENT_MCP': value})
        with tempfile.TemporaryDirectory() as folder:
            self.assertTrue(read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder}).tools)
            self.assertFalse(read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder, 'ARS_AGENT_MCP': '0'}).tools)
            with self.assertRaises(ValueError):
                read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder, 'ARS_AGENT_MCP': 'yes'})
            # Panel off: the tools switch is not read at all.
            self.assertIsNone(read_config({'ARS_AGENT_MCP': 'yes'}))

    def test_sandbox_hints(self):
        self.assertIn('UAC', sandbox_hint('windows sandbox: setup refresh failed with status 1223'))
        # The usual cause is a launch environment that lost the proxy; switching to read-only does not help.
        hint = sandbox_hint('sandbox setup required: firewall settings changed')
        self.assertIn('marker', hint); self.assertIn('HTTPS_PROXY', hint); self.assertNotIn('use a new directory', hint)
        self.assertIn('current user', sandbox_hint('write ACE failed (os error 5)'))
        self.assertIn('desktop', sandbox_hint('timed out connecting runner pipe-in'))
        self.assertIsNone(sandbox_hint('exit status 1', None))


class ToolTests(unittest.IsolatedAsyncioTestCase):
    async def call(self, tools, name, arguments=None):
        text, failed = await tools.call(name, arguments or {})
        return (text if failed else json.loads(text)), failed

    async def test_catalogue_marks_reads_and_writes(self):
        catalogue = {t['name']: t for t in ArsTools.catalogue()}
        self.assertEqual({n for n, t in catalogue.items() if t['annotations']['readOnlyHint']},
                         {'ars_interventions', 'ars_plan_read', 'ars_scene', 'ars_state', 'ars_articulations', 'ars_joint_pose', 'ars_frames', 'ars_history',
                          'ars_robot_model', 'ars_base_state', 'ars_fk', 'ars_ik', 'ars_hand_ik', 'ars_grasp_synthesize', 'ars_robot_part_families', 'ars_robot_parts_search', 'ars_cloth_state',
                          'ars_view_capture', 'ars_view_render', 'ars_camera_capture', 'ars_lidar_scan', 'ars_joint_torques', 'ars_surface_state', 'ars_contact_forces', 'ars_watch',
                          'ars_scene_revisions', 'ars_scene_diff', 'ars_asset_check', 'ars_scene_object_model',
                          'ars_knowledge_search', 'ars_knowledge_browse', 'ars_knowledge_get', 'ars_knowledge_applicable',
                          'ars_knowledge_sample', 'ars_capability_search', 'ars_capability_browse', 'ars_capability_get',
                          'ars_capability_sample', 'ars_docs_read', 'ars_checks',
                          'ars_trial_mark'})  # a mark changes no world state: allowed while a physical trial runs
        # Build mode: the staging tool writes only .agent/ (no approval, not read-only); scene edits are auto-approved.
        self.assertFalse(catalogue['ars_asset_stage']['annotations']['readOnlyHint'])
        self.assertFalse(ArsTools.is_write('ars_asset_stage'))
        self.assertTrue(all(ArsTools.is_write(n) for n in ('ars_scene_add_object', 'ars_scene_move_object',
                                                             'ars_scene_remove_object', 'ars_scene_set_params')))
        # Scene-repository writes are auto-approved, without a session allowance.
        self.assertEqual({n for n, spec in tools_module.TOOLS.items() if spec.write and not spec.session_allowable},
                         {'ars_scene_add_object', 'ars_scene_drop', 'ars_scene_move_object', 'ars_scene_remove_object', 'ars_scene_set_params',
                         'ars_scene_set_robots', 'ars_scene_set_cameras', 'ars_scene_set_lighting', 'ars_scene_set_look', 'ars_scene_set_rules', 'ars_scene_set_contamination', 'ars_scene_set_liquids', 'ars_scene_set_films', 'ars_scene_set_ground', 'ars_scene_set_deformables',
                         'ars_scene_write_evidence', 'ars_scene_write_records', 'ars_robot_bind_sensor', 'ars_robot_unbind_sensor'})
        self.assertNotIn('ars_joint_positions', catalogue)
        for tool in catalogue.values():
            self.assertEqual(tool['inputSchema']['type'], 'object')

    def test_catalogue_exposes_worker_and_preflight_limits(self):
        args = {t['name']: t['inputSchema']['properties'] for t in ArsTools.catalogue()}
        controller = args['ars_run_controller']
        self.assertEqual([controller[k]['maximum'] for k in ('max_steps', 'every', 'step_timeout_s', 'wall_s')],
                         [100000, 1000, 30, 540])
        self.assertEqual(controller['path']['maxLength'], 512)
        for specs in (controller['observe'], args['ars_watch']['watchers']):
            self.assertEqual((specs['maxItems'], specs['items']['properties']['name']['maxLength']), (16, 64))
        add = args['ars_scene_add_object']
        for name in (args['ars_asset_check']['name'], add['name'], add['objects']['items']['properties']['name']):
            self.assertEqual(name['maxLength'], 40)
        params = args['ars_scene_set_params']['params']
        self.assertEqual((params['maxProperties'], params['additionalProperties']['maxLength']), (64, 200))

    def test_registry_session_allowable_flag(self):
        # Every entry is a ToolSpec; a plain (write, description, schema) entry defaults to session-allowable.
        self.assertTrue(all(isinstance(spec, ToolSpec) for spec in TOOLS.values()))
        self.assertEqual(ToolSpec(*(True, 'x', obj())).session_allowable, True)
        # Every write except the auto-approved scene-repository commits.
        scene_writes = {'ars_scene_add_object', 'ars_scene_drop', 'ars_scene_move_object', 'ars_scene_remove_object', 'ars_scene_set_params',
                         'ars_scene_set_robots', 'ars_scene_set_cameras', 'ars_scene_set_lighting', 'ars_scene_set_look', 'ars_scene_set_rules', 'ars_scene_set_contamination', 'ars_scene_set_liquids', 'ars_scene_set_films', 'ars_scene_set_ground', 'ars_scene_set_deformables',
                         'ars_scene_write_evidence', 'ars_scene_write_records', 'ars_robot_bind_sensor', 'ars_robot_unbind_sensor'}
        self.assertEqual(([ArsTools.auto_approved(n, {}) for n in sorted(scene_writes)],
                          ArsTools.auto_approved('ars_tcp_target', {'instance': 'arm', 'position': [0, 0, 0]})),
                         ([True] * len(scene_writes), False))
        self.assertEqual({n for n in TOOLS if ArsTools.session_allowable(n)},
                         {n for n, spec in TOOLS.items() if spec.write} - scene_writes)
        # Reads never ask, so they are never session-allowable; unknown names are not either.
        self.assertFalse(ArsTools.session_allowable('ars_scene')); self.assertFalse(ArsTools.session_allowable('ars_nope'))
        with patch.dict(tools_module.TOOLS, {'ars_commit': ToolSpec(True, 'commits', obj(), session_allowable=False, cls='scene-edit',
                                                                             fields=dict(tags_module.WRITE_FIELDS))}):
            self.assertFalse(ArsTools.session_allowable('ars_commit'))
            self.assertTrue(ArsTools.is_write('ars_commit'))
            self.assertIn('ars_commit', {t['name'] for t in ArsTools.catalogue()})

    async def test_reads_never_ask(self):
        tools, lease, asked = make_tools()
        scene, failed = await self.call(tools, 'ars_scene')
        self.assertFalse(failed)
        # The rules are the session instructions, not part of the scene payload.
        self.assertNotIn('rules', scene)
        self.assertEqual((scene['control_dt_s'], scene['control']), (.01, {'held': True, 'by': 'editor page'}))
        self.assertRegex(scene['scene_version'], r'^[0-9a-f]{12}$')
        # Placement: root body world pose and world AABB of every entity with shapes, from the current body poses.
        self.assertEqual(scene['placement']['cab'], {'root_body': 'cab/base', 'root_pose': [1, 0, 0, 0, 0, 0, 1],
                                                     'aabb': {'min': [.9, -.1, -.4], 'max': [2, .1, .4]}})
        arm = scene['placement']['arm']
        self.assertEqual((arm['root_body'], arm['aabb']), ('arm/link', {'min': [-.05, .95, .45], 'max': [.05, 1.05, .55]}))
        self.assertEqual(scene['placement']['table'], {'root_body': None, 'root_pose': [2, 0, 0, 0, 0, 0, 1],
                                                       'aabb': {'min': [1.5, -.5, 0], 'max': [2.5, .5, .7]}})
        entity = scene['articulated_entities'][0]
        self.assertEqual([(j['label'], j['type'], j['child']) for j in entity['movable_joints']],
                         [('cab/hinge', 'REVOLUTE', 'cab/door'), ('cab/slide', 'PRISMATIC', 'cab/drawer')])
        self.assertEqual(scene['robots'][0]['gripper_actuators'], ['g'])
        state, _ = await self.call(tools, 'ars_state', {'entity': 'cab'})
        self.assertEqual(state['joints'], {'cab': {'cab/hinge': 0.0, 'cab/slide': .1}})
        self.assertEqual(state['robots'][0]['pose'][:3], [0, 1, .6])
        self.assertEqual(state['bodies']['cab/door'][:3], [1.5, 0, 0])
        self.assertEqual((state['control_dt_s'], state['scene_version'], state['control']['held']), (.01, scene['scene_version'], True))
        # A robot instance name is an entity too: its measured joints and its bodies.
        arm, failed = await self.call(tools, 'ars_state', {'entity': 'arm'})
        self.assertFalse(failed)
        self.assertEqual((arm['joints'], sorted(arm['bodies'])), ({'arm': {'j1': .2}}, ['arm/hand', 'arm/link']))
        # A free object (or one free body by name): world pose and world-frame velocity of its bodies.
        for name in ('crate', 'crate/box'):
            crate, failed = await self.call(tools, 'ars_state', {'entity': name})
            self.assertFalse(failed, crate)
            self.assertEqual(crate['free_bodies'], {'crate/box': {'pose': [.4, .2, .1, 0, 0, 0, 1], 'linear_velocity': [.1, 0, -.2],
                                                                  'angular_velocity': [0, 0, .5]}})
            self.assertEqual(crate['joints'], {name: {}})
        unknown = (await self.call(tools, 'ars_state', {'entity': 'nope'}))[0]
        self.assertIn("free bodies (ars_scene draggable_free_bodies): ['crate/box']", unknown)
        self.assertIn("unknown entity 'nope'", unknown); self.assertIn("robot instances (ars_scene robots): ['arm']", unknown)
        lease = tools.bridge.control
        lease.held = False
        self.assertEqual((await self.call(tools, 'ars_scene'))[0]['control'], {'held': False, 'by': None})
        lease.held = True
        history, _ = await self.call(tools, 'ars_history')
        self.assertEqual((history['can_undo'], history['records'][0]['action']), (True, 'body_drag'))
        self.assertEqual((asked, lease.sent), ([], []))

    async def test_joint_pose_revolute_prismatic_and_limits(self):
        tools, _, _ = make_tools()
        door, _ = await self.call(tools, 'ars_joint_pose', {'entity': 'cab', 'joint': 'cab/hinge', 'q': math.pi / 2})
        # Hinge at the base origin (1, 0, 0), axis +Z: the door centre swings from (1.5, 0, 0) to (1, 0.5, 0); q is clamped to 1.6.
        self.assertFalse(door['clamped'])
        for got, want in zip(door['position'], [1, .5, 0]):
            self.assertAlmostEqual(got, want, places=4)
        for got, want in zip(door['quaternion'], [0, 0, S, S]):
            self.assertAlmostEqual(got, want, places=5)
        self.assertEqual((door['body'], door['hinge_point']), ('cab/door', [1, 0, 0]))
        clamped, _ = await self.call(tools, 'ars_joint_pose', {'entity': 'cab', 'joint': 'cab/hinge', 'q': 3})
        self.assertTrue(clamped['clamped']); self.assertEqual(clamped['q_target'], 1.6)
        drawer, _ = await self.call(tools, 'ars_joint_pose', {'entity': 'cab', 'joint': 'cab/slide', 'q': .3})
        for got, want in zip(drawer['position'], [1.2, 0, .3]):
            self.assertAlmostEqual(got, want, places=5)
        self.assertIn('only one-dof', (await self.call(tools, 'ars_joint_pose', {'entity': 'cab', 'joint': 'cab/root', 'q': 0}))[0])
        self.assertIn('unknown joint', (await self.call(tools, 'ars_joint_pose', {'entity': 'cab', 'joint': 'x', 'q': 0}))[0])

    async def test_writes_ask_once_and_send_generic_commands(self):
        tools, lease, asked = make_tools()
        result, failed = await self.call(tools, 'ars_tcp_target', {'instance': 'arm', 'position': [0, 1, .7]})
        self.assertFalse(failed); self.assertEqual(result['status'], 'APPLIED')
        await self.call(tools, 'ars_actuators', {'instance': 'arm', 'values': {'g': 255}})
        await self.call(tools, 'ars_undo')
        await self.call(tools, 'ars_play', {'speed': 2})
        await self.call(tools, 'ars_step', {'count': 5})
        self.assertEqual([c['name'] for c in lease.sent], ['tcp_target', 'actuators', 'undo', 'play', 'step'])
        self.assertEqual([a[0] for a in asked], ['ars_tcp_target', 'ars_actuators', 'ars_undo', 'ars_play', 'ars_step'])
        tcp, actuators, undo = (c['payload'] for c in lease.sent[:3])
        # Orientation defaults to the current TCP frame's (hand pose * local pose).
        for got, want in zip(tcp['quaternion'], [0, 0, S, S]):
            self.assertAlmostEqual(got, want)
        self.assertEqual((actuators, undo), ({'instance': 'arm', 'values': {'g': 255.}}, {'expected_version': 7}))
        for command in lease.sent:
            self.assertEqual((command['schema'], command['generation']), ('ars.command.v1', 3))
            self.assertRegex(command['request_id'], r'^agent-[0-9a-f]{32}$')
        # The approval is keyed by the raw tool arguments.
        self.assertEqual(asked[0][2], {'instance': 'arm', 'position': [0, 1, .7]})
        # The agent toolset has no body drag; the editor keeps its body_drag command.
        self.assertTrue(set(ArsTools.names()).isdisjoint({'ars_body_drag', 'ars_release_body_drag'}))

    async def test_write_result_keeps_every_field(self):
        # Regression: write results were cut to their first 12 data keys, dropping status, warnings and time_ms.
        tools, lease, _ = make_tools()
        lease.data = {**{f'k{i:02d}': i + .1234567891 for i in range(14)}, 'inputs': {f'joint{i}': .1 for i in range(80)},
                      'status': 'warning', 'warnings': [{'code': 'residual', 'message': 'x' * 900}], 'time_ms': 41.23456}
        result, failed = await self.call(tools, 'ars_actuators', {'instance': 'arm', 'values': {'g': 1}})
        self.assertFalse(failed)
        data = result['data']
        self.assertEqual(set(data), set(lease.data))
        self.assertEqual((data['status'], data['time_ms'], data['warnings'][0]['code'], data['k13']), ('warning', 41.23456, 'residual', 13.123457))
        self.assertEqual(set(data['inputs']), {'omitted'})

    async def test_tcp_target_relative_verdict_and_steps(self):
        tools, lease, asked = make_tools()
        pair = {'link': 'arm/upper_arm_link', 'body': 'robot_stand/base', 'depth_m': .0123}
        lease.data = {'status': 'warning', 'position_error_m': .022, 'orientation_error_rad': .001, 'collision_free': True,
                      'iterations': 300, 'restarts': 12, 'inputs': {'a1': .4}, 'ik_pose': [0, 1, .6, 0, 0, S, S], 'time_ms': 12.5,
                      'scene_collisions': [pair], 'path_scene_collision': {'samples': 4, 'first_at': .75, 'pairs': [pair]},
                      'warnings': [{'code': 'residual', 'message': 'position residual'}, {'code': 'budget_exhausted', 'message': 'b'},
                                   {'code': 'scene_collision', 'max_depth_m': .0123, 'pairs': [pair], 'message': 's'}]}
        # Relative to the current TCP (no commanded target yet), tcp frame: the hand is turned 90 deg about Z, so +x is world +y.
        result, failed = await self.call(tools, 'ars_tcp_target', {'instance': 'arm', 'delta_position': [.1, 0, 0], 'frame': 'tcp'})
        self.assertFalse(failed)
        self.assertEqual(result['relative_to'], 'current_tcp')
        for got, want in zip(lease.sent[-1]['payload']['position'], [0, 1.1, .6]):
            self.assertAlmostEqual(got, want)
        self.assertEqual(result['ik'] | {'warnings': None}, {
            'status': 'warning', 'within_tolerance': False, 'budget_exhausted': True, 'self_collision_free': True, 'position_error_m': .022,
            'orientation_error_rad': .001, 'iterations': 300, 'restarts': 12, 'warnings': None, 'time_ms': 12.5,
            'scene_collision_free': False, 'scene_collisions': [pair], 'path_scene_collision': {'samples': 4, 'first_at': .75, 'pairs': [pair]}})
        # The scene pairs are world data: a policy tier keeps the warning code and depth, not the names.
        policy = tools.shaped('ars_tcp_target', result, tags_module.access(3))['ik']
        self.assertEqual(policy['warnings'][2], {'code': 'scene_collision', 'max_depth_m': .0123, 'message': 's'})
        self.assertFalse({'scene_collision_free', 'scene_collisions', 'path_scene_collision'} & set(policy))
        self.assertEqual(result['commanded_change_rad'], .3)
        # Relative to the commanded target when it has one (current generation), world frame rotation about world Z.
        tools.bridge.tcp_goals = {'arm': {'generation': 3, 'pose': [.5, .5, .5, 0, 0, 0, 1], 'frames': {}}}
        result, _ = await self.call(tools, 'ars_tcp_target', {'instance': 'arm', 'delta_rotation': [0, 0, math.pi / 2], 'max_residual_m': .005})
        self.assertEqual(result['relative_to'], 'commanded_target')
        payload = lease.sent[-1]['payload']
        self.assertEqual((payload['position'], payload['ik']), ([.5, .5, .5], {'max_residual_m': .005}))
        for got, want in zip(payload['quaternion'], [0, 0, S, S]):
            self.assertAlmostEqual(got, want)
        self.assertEqual(len(asked), 2)
        # With steps: target then N steps, no approval dialog, the reached pose reported.
        result, failed = await self.call(tools, 'ars_tcp_target', {'instance': 'arm', 'position': [0, 1, .6], 'steps': 20})
        self.assertFalse(failed)
        self.assertEqual(len(asked), 2)
        self.assertEqual([c['name'] for c in lease.sent[-2:]], ['tcp_target', 'step'])
        self.assertEqual(lease.sent[-1]['payload'], {'count': 20})
        self.assertEqual((result['steps']['count'], result['steps']['status']), (20, 'APPLIED'))
        # The post-step outcome is ars_step's shared summary (ArsTools.action_summary), measured from before the target.
        summary = result['steps']['result']
        self.assertEqual((summary['step'], summary['steps_advanced']), (10, 0))
        self.assertEqual(summary['proprio']['arm']['tcp'][0]['achieved'][:3], [0, 1, .6])
        self.assertTrue(ArsTools.auto_approved('ars_tcp_target', {'instance': 'arm', 'position': [0, 0, 0], 'steps': 1}))
        self.assertFalse(ArsTools.auto_approved('ars_tcp_target', {'instance': 'arm', 'position': [0, 0, 0]}))
        self.assertFalse(ArsTools.auto_approved('ars_step', {'count': 1}))
        # Refusals change nothing.
        sent = len(lease.sent)
        tools.bridge.running = True
        self.assertIn('paused playback', (await self.call(tools, 'ars_tcp_target', {'instance': 'arm', 'position': [0, 1, .6], 'steps': 5}))[0])
        tools.bridge.running = False
        for arguments in [{'instance': 'arm', 'position': [0, 1, .6], 'delta_position': [0, 0, .1]}, {'instance': 'arm'},
                          {'instance': 'arm', 'position': [0, 1, .6], 'frame': 'tcp'}, {'instance': 'arm', 'delta_position': [0, 0, 1], 'frame': 'base'},
                          {'instance': 'arm', 'position': [0, 1, .6], 'steps': 0}, {'instance': 'arm', 'position': [0, 1, .6], 'max_residual_m': 0}]:
            self.assertTrue((await tools.call('ars_tcp_target', arguments))[1], arguments)
        self.assertEqual(len(lease.sent), sent)

    async def test_undo_reports_what_changed(self):
        tools, lease, _ = make_tools()
        goal = {'pose': [0, 1, .6, 0, 0, 0, 1], 'tcp': 'default', 'inputs': {f'j{i}': .1 for i in range(7)}, 'generation': 3}
        lease.data = {'version': 8, 'cursor': 1, 'can_undo': True, 'can_redo': True, 'path': ['command-1', 'command-2'],
                      'records': [{'id': 'command-1', 'action': 'tcp_target', 'target': {'instance': 'arm'}, 'before': {}, 'after': {}},
                                  {'id': 'command-2', 'action': 'tcp_target', 'target': {'instance': 'arm'}, 'status': 'COMPLETED',
                                   'before': {'tcp_goal': goal}, 'after': {'tcp_goal': None}, 'label': 'x' * 2000}]}
        undo, _ = await self.call(tools, 'ars_undo')
        self.assertEqual(undo, {'status': 'APPLIED', 'history_version': 8, 'after': {'generation': 3, 'step': 10},
                                'undone': {'id': 'command-2', 'action': 'tcp_target', 'target': {'instance': 'arm'},
                                           'restored': {'tcp_goal': {'pose': [0, 1, .6, 0, 0, 0, 1], 'tcp': 'default'}}},
                                'cursor': 1, 'can_undo': True, 'can_redo': True})
        lease.data = {**lease.data, 'cursor': 2}
        redo, _ = await self.call(tools, 'ars_redo')
        self.assertEqual((redo['redone']['id'], redo['redone']['restored']), ('command-2', {'tcp_goal': None}))

    async def test_lease_decline_checkpoints_and_bad_arguments(self):
        tools, lease, asked = make_tools()
        lease.held = False
        text, failed = await self.call(tools, 'ars_pause')
        self.assertTrue(failed); self.assertEqual(text, LEASE_TEXT); self.assertEqual(asked, [])
        lease.held = True
        tools.bridge.checkpoints = True
        self.assertIn('checkpoints', (await self.call(tools, 'ars_pause'))[0]); self.assertEqual(asked, [])
        tools.bridge.checkpoints = 'boundaries'  # ars.command.v1 unchanged: the write goes through
        text, failed = await self.call(tools, 'ars_pause')
        self.assertFalse(failed, text); self.assertEqual(len(lease.sent), 1); lease.sent.clear()
        tools.bridge.checkpoints = False
        declined, _, asked = make_tools(answer_with=False)
        text, failed = await self.call(declined, 'ars_pause')
        self.assertTrue(failed); self.assertIn('declined', text); self.assertEqual(declined.bridge.control.sent, [])
        for name, arguments in [('ars_step', {'count': 1.5}), ('ars_step', {}), ('ars_pause', {'x': 1}), ('ars_nope', {}),
                                ('ars_body_drag', {'body': 'cab/door', 'position': [0, 0, 0]}), ('ars_tcp_target', {'instance': 'nope', 'position': [0, 0, 0]})]:
            self.assertTrue((await tools.call(name, arguments))[1], name)
        self.assertEqual(lease.sent, [])

    async def test_mcp_messages(self):
        tools, _, _ = make_tools()
        hello = await answer(tools, {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2025-03-26'}}, 'rules')
        self.assertEqual((hello['result']['protocolVersion'], hello['result']['instructions']), ('2025-03-26', 'rules'))
        self.assertEqual((await answer(tools, {'jsonrpc': '2.0', 'id': 2, 'method': 'initialize', 'params': {'protocolVersion': '1999'}}, ''))['result']['protocolVersion'], '2025-06-18')
        self.assertIsNone(await answer(tools, {'jsonrpc': '2.0', 'method': 'notifications/initialized'}, ''))
        self.assertEqual((await answer(tools, {'jsonrpc': '2.0', 'id': 3, 'method': 'resources/list'}, ''))['result'], {'resources': []})
        self.assertEqual((await answer(tools, {'jsonrpc': '2.0', 'id': 4, 'method': 'sampling/createMessage'}, ''))['error']['code'], -32601)
        called = await answer(tools, {'jsonrpc': '2.0', 'id': 5, 'method': 'tools/call', 'params': {'name': 'ars_pause', 'arguments': {'x': 1}}}, '')
        self.assertTrue(called['result']['isError'])


JPEG_URL = 'data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBD'
CAMERA = dict(perspective=True, position=[1.6, -2, 1.4], target=[.25, 0, .4], up=[0, 0, 1], fov=45, width=1280, height=640)


class Clock:
    def __init__(self):
        self.t = 100.

    def __call__(self):
        return self.t


class Page:
    """An editor page on /agent/ws: records capture requests and answers them like ui/agent.mjs answerCapture."""
    def __init__(self, hub, key='page', answer=True, step=10):
        self.hub, self.key, self.answer, self.step, self.asked = hub, key, answer, step, []
        hub.connect(key, self.send)

    async def send(self, value):
        self.asked.append(value)
        if self.answer:
            camera = value.get('camera') or dict(CAMERA)
            reply = dict(type='capture_result', capture=value['capture'], image=JPEG_URL, step=self.step, time_s=.1,
                         renderer='raster', camera={k: camera[k] for k in ('perspective', 'position', 'target', 'up', 'fov') if k in camera},
                         width=camera.get('width', 1024), height=camera.get('height', 512))
            asyncio.get_running_loop().call_soon(self.hub.resolve, self.key, reply)


def vision_tools(clock=None, timeout=1.):
    tools, lease, asked = make_tools()
    tools.vision = ViewHub(clock=clock or Clock(), timeout=timeout)
    return tools, lease, asked


class VisionTests(unittest.IsolatedAsyncioTestCase):
    def test_camera_sync_picks_the_visible_newest_page(self):
        clock = Clock()
        hub = ViewHub(clock=clock)
        with self.assertRaises(VisionError):
            hub.camera()
        hub.connect('a', None)
        hub.connect('b', None)
        hub.report('a', CAMERA)
        clock.t += 1
        hub.report('b', dict(CAMERA, position=[0, 0, 2]), visible=False)
        self.assertEqual(hub.camera()['position'], [1.6, -2., 1.4])   # a visible page wins over a newer hidden one
        clock.t += 1
        hub.report('b', dict(CAMERA, position=[0, 0, 2]))
        self.assertEqual(hub.camera()['position'], [0., 0., 2.])      # then the newest report
        hub.disconnect('b')
        self.assertEqual(hub.camera()['position'], [1.6, -2., 1.4])
        self.assertEqual((check_camera(dict(CAMERA, width=0, fov='x'))['width'], check_camera(dict(CAMERA, fov='x'))['fov']), (None, None))
        for bad in (None, dict(CAMERA, position=[1, 2]), dict(CAMERA, target=[0, float('nan'), 0])):
            with self.assertRaises(VisionError):
                check_camera(bad)
        with self.assertRaises(VisionError):
            hub.report('nope', CAMERA)

    async def test_no_page_capture_uses_designated_cameras(self):
        tools, lease, asked = vision_tools()
        for hub in (tools.vision, None):
            tools.vision = hub
            content, failed = await tools.call('ars_view_capture', {})
            self.assertFalse(failed)
            self.assertEqual(content[0]['mimeType'], 'image/png')
            self.assertEqual(json.loads(content[1]['text']), {'camera': {'id': 'fixed'}})
        self.assertEqual((asked, lease.sent), ([], []))

    async def test_capture_returns_image_content_of_the_user_view(self):
        tools, lease, asked = vision_tools()
        page = Page(tools.vision)
        tools.vision.report('page', CAMERA)
        content, failed = await tools.call('ars_view_capture', {})
        self.assertFalse(failed)
        self.assertEqual(page.asked[0], {'type': 'capture', 'capture': 'view-1', 'mode': 'view', 'max_side': 1024, 'quality': 70, 'min_step': 10})
        self.assertEqual(content[0], {'type': 'image', 'data': JPEG_URL.split(',', 1)[1], 'mimeType': 'image/jpeg'})
        text = json.loads(content[1]['text'])
        self.assertEqual((text['view'], text['step'], text['camera']['target'], text['camera']['fov']), ('user', 10, [.25, 0, .4], 45))
        self.assertNotIn('note', text)
        page.step = 9
        text = json.loads((await tools.call('ars_view_capture', {'max_side': 256, 'quality': 40}))[0][1]['text'])
        self.assertIn('still showed step 9', text['note'])
        self.assertEqual((page.asked[1]['max_side'], page.asked[1]['quality']), (256, 40))
        for bad in ({'max_side': 10}, {'quality': 99}, {'max_side': 512.5}, {'zoom': 2}):
            self.assertTrue((await tools.call('ars_view_capture', bad))[1], bad)
        self.assertEqual((asked, lease.sent), ([], []))
        # Through MCP the content blocks are passed as they are.
        called = await answer(tools, {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call', 'params': {'name': 'ars_view_capture', 'arguments': {}}}, '')
        self.assertFalse(called['result']['isError'])
        self.assertEqual([c['type'] for c in called['result']['content']], ['image', 'text'])

    async def test_render_uses_the_agent_camera_and_user_defaults(self):
        tools, _, _ = vision_tools()
        page = Page(tools.vision)
        tools.vision.report('page', CAMERA)
        content, failed = await tools.call('ars_view_render', {'position': [0, -1, 1], 'target': [0, 0, .5]})
        self.assertFalse(failed)
        request = page.asked[0]
        self.assertEqual((request['mode'], request['camera']), ('render', dict(position=[0., -1., 1.], target=[0., 0., .5], up=[0., 0., 1.],
                                                                                  fov=45., width=1024, height=512)))
        self.assertEqual(json.loads(content[1]['text'])['view'], 'agent')
        await tools.call('ars_view_render', {'position': [0, -1, 1], 'target': [0, 0, .5], 'fov': 70, 'width': 320, 'height': 240})
        self.assertEqual((page.asked[1]['camera']['fov'], page.asked[1]['camera']['width'], page.asked[1]['camera']['height']), (70., 320, 240))
        tools.vision.report('page', dict(CAMERA, width=400, height=800))
        await tools.call('ars_view_render', {'position': [0, -1, 1], 'target': [0, 0, .5], 'max_side': 512})
        self.assertEqual((page.asked[2]['camera']['width'], page.asked[2]['camera']['height']), (256, 512))
        for bad in ({'position': [0, 0, 1], 'target': [0, 0, 1]}, {'position': [0, 0, 1], 'target': [0, 0, 0], 'fov': 1},
                    {'position': [0, 0, 1], 'target': [0, 0, 0], 'width': 320}, {'position': [0, 0], 'target': [0, 0, 0]},
                    {'position': [0, 0, 1], 'target': [0, 0, 0], 'width': 4000, 'height': 100}, {'target': [0, 0, 0]}):
            self.assertTrue((await tools.call('ars_view_render', bad))[1], bad)
        self.assertEqual(len(page.asked), 3)

    async def test_burst_guard_and_timeout(self):
        clock = Clock()
        tools, _, _ = vision_tools(clock, timeout=.05)
        page = Page(tools.vision)
        tools.vision.report('page', CAMERA)
        count, window = vision_module.BURST
        for _ in range(count):
            self.assertFalse((await tools.call('ars_view_capture', {}))[1])
        text, failed = await tools.call('ars_view_capture', {})
        self.assertTrue(failed)
        self.assertIn('burst guard', text)
        clock.t += window
        self.assertFalse((await tools.call('ars_view_capture', {}))[1])
        self.assertEqual((tools.vision.stats['captures'], tools.vision.stats['refused']), (count + 1, 1))
        page.answer = False
        clock.t += window
        text, failed = await tools.call('ars_view_capture', {})
        self.assertTrue(failed)
        self.assertIn('did not answer', text)
        self.assertEqual(tools.vision.pending, {})

    async def test_page_errors_and_disconnect(self):
        hub = ViewHub(timeout=2.)
        sent = []

        async def send(value):
            sent.append(value)
        hub.connect('page', send)
        hub.report('page', CAMERA)
        hub.connect('other', send)
        task = asyncio.create_task(hub.request('view', {}))
        while not sent:
            await asyncio.sleep(0)
        with self.assertRaises(ValueError):
            hub.resolve('other', {'capture': sent[0]['capture'], 'image': JPEG_URL})   # only the asked page answers
        hub.resolve('page', {'capture': sent[0]['capture'], 'error': 'WebGL context lost'})
        with self.assertRaisesRegex(VisionError, 'WebGL context lost'):
            await task
        task = asyncio.create_task(hub.request('view', {}))
        while len(sent) < 2:
            await asyncio.sleep(0)
        hub.disconnect('page')
        with self.assertRaisesRegex(VisionError, 'closed'):
            await task
        with self.assertRaises(VisionError):
            await hub.request('view', {})

    def test_codex_events_keep_image_data_out(self):
        from ars.front.agent_terminal.backend.codex_items import without_images
        from ars.front.agent_terminal.session.events import image_digest
        result = {'content': [{'type': 'image', 'data': 'A' * 400, 'mimeType': 'image/jpeg'}, {'type': 'text', 'text': '{}'}]}
        self.assertEqual(without_images(result), {'content': [{'type': 'image', 'mimeType': 'image/jpeg', 'data_bytes': 300,
                                                               'digest': image_digest('A' * 400)},
                                                              {'type': 'text', 'text': '{}'}]})
        self.assertEqual(without_images('plain'), 'plain')


# One successful call per tool (on the scripted worker view, a granted lease and one editor page). A new tool must be
# added here, so its result fields are checked against its tags.
TAG_CALLS = {'ars_grasp_synthesize': {'object': 'box'}, 'ars_robot_model': {}, 'ars_explore_snapshot': {'action': 'list'}, 'ars_set_state': {'instance': 'arm', 'joints': {'j1': .1}}, 'ars_base_move':{'robot':'arm','stall_window_s':3.,'target':{'x':0.,'y':0.,'yaw_deg':0.}}, 'ars_base_state': {'robot':'arm'}, 'ars_robot_waypoints': {'instance':'arm','waypoints':[{'pose':[0,0,0,0,0,0,1]}]}, 'ars_robot_motion': {'instance':'arm','targets':{'j1':.2},'steps':10,'max_step_delta':{'j1':.02}}, 'ars_surface_state': {}, 'ars_contact_forces': {}, 'ars_fk': {'q': [.1]}, 'ars_ik': {'target_pose_in_base': [0, 0, 0, 0, 0, 0, 1]}, 'ars_hand_ik': {'targets': {'index_tip': [0.1, 0, 0.1]}},
    'ars_scene': {}, 'ars_state': {'entity': 'cab'}, 'ars_articulations': {}, 'ars_history': {}, 'ars_joint_torques': {'instance': 'arm'},
    'ars_joint_pose': {'entity': 'cab', 'joint': 'cab/hinge', 'q': .5},
    'ars_tcp_target': {'instance': 'arm', 'position': [0, 1, .7]}, 'ars_actuators': {'instance': 'arm', 'values': {'g': 255}},
    'ars_play': {'speed': 2}, 'ars_pause': {}, 'ars_step': {'count': 5}, 'ars_undo': {}, 'ars_redo': {},
    'ars_view_capture': {}, 'ars_view_render': {'position': [0, -1, 1], 'target': [0, 0, .5]},
    # Peer tools, called by the teacher of peer_service().
    'ars_student_send': {'text': 'open the door'}, 'ars_student_wait': {'timeout_s': 1}, 'ars_student_read': {},
    'ars_student_interrupt': {}, 'ars_student_policy_write': {'policy': {'schema': 'ars.agent-policy.v1', 'robot': 'arm'}},
    # Tier 3 policy tools, called by a session with POLICY.
    'ars_policy_spec': {}, 'ars_robot_state': {}, 'ars_act': {'delta_position': [0, 0, .01], 'gripper': 100}, 'ars_camera_capture': {},
}
# A tier 3 policy for the scripted scene (robot 'arm', gripper actuator 'g').
POLICY = {'schema': 'ars.agent-policy.v1', 'robot': 'arm', 'action_space': 'eef',
          'eef': {'mode': 'delta', 'max_translation_m': .05, 'max_rotation_rad': .2, 'workspace': {'min': [-1, -1, 0], 'max': [1, 2, 1.5]}}}
# Further call forms whose results have fields of their own.
MORE_TAG_CALLS = [('ars_state', {'entity': 'arm'}), ('ars_tcp_target', {'instance': 'arm', 'delta_position': [0, 0, .01]}),
                  ('ars_tcp_target', {'instance': 'arm', 'position': [0, 1, .7], 'steps': 3}), ('ars_student_read', {'image_count': 1}),
                  ('ars_robot_model', {'section': 'geoms', 'name': 'link1'}), ('ars_robot_model', {'section': 'mjcf', 'name': 'j1'})]


class FakeTurns:
    """A backend whose every turn answers at once: user message, assistant reply, done."""
    name, label, images = 'codex', 'Fake', True

    def __init__(self, service, number):
        self.service, self.number, self.turn, self.sent, self.interrupted = service, number, None, [], 0
        self.threads = []

    async def new_thread(self, instructions):
        self.threads.append(instructions)

    def diagnostics(self):
        return {}

    async def send(self, text, image=None):
        self.sent.append(text)
        emit = functools.partial(self.service._emit, self.number, self.service.sessions[self.number].access.tier)
        emit('message', id=f'u{len(self.sent)}', role='user', text=text, final=True)
        emit('message', id=f'a{len(self.sent)}', role='assistant', text='done: ' + text, final=True)
        emit('done', turn=f't{len(self.sent)}', status='completed')

    async def interrupt(self):
        # As CodexBackend.interrupt: an idle session has no turn to interrupt.
        if self.turn is None:
            raise RuntimeError('no turn is running')
        self.interrupted += 1

    async def close(self):
        self.service.log.emit('session', session=self.number, state='closed', backend='codex')


def peer_service(tools, student_tier=3):
    """An agent service over `tools` with a running teacher (session 1, tier 2) and student (session 2) of FakeTurns."""
    with tempfile.TemporaryDirectory() as folder:
        config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder})
    service = AgentTerminalService(config, {'ARS_AGENT_TERMINAL_CODEX': str(FAKE)}, tools)
    tools.ask = service.ask
    for number, tier, role in ((1, 2, 'teacher'), (2, student_tier, 'student')):
        session = Session(number, tags_module.access(tier, role)._replace(session=number))
        session.backend, session.state = FakeTurns(service, number), 'idle'
        service.sessions[number] = session
    service.count = 2
    service.observe(service.sessions[2].access, 'ars_view_capture', [{'type': 'image', 'data': 'AAAA', 'mimeType': 'image/jpeg'}])
    service.log.emit('tool_call', session=2, id='t1', tool='ars/ars_joint_torques', title='ars_joint_torques', status='completed',
                     output='{"proprio": {}}', final=True)
    return service
# The worker's `joint_torques` readout for TagTests (shape of ars.joint-torques.v1).
TORQUES = {'status': 'APPLIED', 'recording': 'NOT_RECORDED', 'data': {
    'schema': 'ars.joint-torques.v1', 'available': True, 'generation': 3, 'step': 10, 'time_s': .1, 'source': 'mujoco',
    'sample': 'last physics substep', 'units': {'tau': 'N*m (hinge) / N (slide)'}, 'current': 'not modelled',
    'robots': {'arm': {'joints': {'j1': dict(q=.1, qd=0., tau=-3., unit='N*m', limits=[-1., 1.])},
                       'actuators': {'a1': dict(ctrl=.1, force=-3., length=.1, joints=['j1'], forcerange=[-87., 87.], force_saturated=False,
                                                ctrlrange=[-1., 1.], ctrl_at_limit=False, setpoint=.1, error=0.)}}}}}


class TagTests(unittest.IsolatedAsyncioTestCase):
    """Every tool carries a capability class and every field of its result a detail tag (docs/specs/agent-tiers.md)."""

    def test_every_tool_has_a_class_and_field_tags(self):
        for name, spec in TOOLS.items():
            with self.subTest(name):
                tags_module.check_spec(name, spec)
        # Tier 1 is every class but the teacher's; tier 3 only reaches its own robot and designated cameras.
        self.assertEqual(tags_module.TIERS[1], frozenset(tags_module.CLASSES) - {'peer', 'episode-control', 'curate', 'delegate', 'delegate-roles', 'line-sync'})
        self.assertTrue(tags_module.TIERS[3] <= tags_module.TIERS[2] <= tags_module.TIERS[1])
        self.assertEqual(tags_module.TIER_TAGS[3], {'meta', 'proprio', 'robot-spec', 'image-designated'})
        self.assertTrue(all(classes <= set(tags_module.CLASSES) for classes in tags_module.TIERS.values()))
        self.assertTrue(all(found <= set(tags_module.TAGS) for found in tags_module.TIER_TAGS.values()))

    def test_untagged_tool_or_bad_tag_is_refused(self):
        for spec in (ToolSpec(True, 'x', obj()), ToolSpec(True, 'x', obj(), cls='robot-write'),
                     ToolSpec(True, 'x', obj(), cls='everything', fields={'status': 'meta'}),
                     ToolSpec(True, 'x', obj(), cls='robot-write', fields={'status': 'secret'}),
                     ToolSpec(True, 'x', obj(), cls='robot-write', fields={'a..b': 'meta'})):
            with self.assertRaises(ValueError):
                tags_module.check_spec('ars_x', spec)

    async def test_joint_action_from_tcp_without_channels(self):
        from ars.front.agent_terminal.backend.policy import check
        tools, lease, _ = make_tools()
        manifest = tools.bridge.manifest()
        del manifest['robots'][0]['channels']
        tools.bridge.manifest = lambda: manifest
        original = tools.bridge.state
        async def state():
            value = await original()
            value['model_robots'][0]['control_semantics'] = {}
            return value
        tools.bridge.state = state
        access = tags_module.access(3, 'student')._replace(policy=check(dict(POLICY, action_space='joint')))
        text, failed = await tools.call('ars_act', dict(actuators={'a1': .12}), access)
        self.assertFalse(failed, text)
        self.assertEqual(lease.sent[-1]['payload']['values'], {'a1': .12})

    async def test_end_effector_vectors_and_limits(self):
        from ars.front.agent_terminal.backend.policy import check
        tools, lease, _ = make_tools()
        manifest = tools.bridge.manifest()
        manifest['robots'][0]['channels'].update(
            fingers=dict(kind='hand', actuators=['finger1', 'finger2']),
            waist=dict(kind='torso', actuators=['waist']))
        manifest['robots'][0]['ranges'].update(finger1=[0, 1], finger2=[-1, 0], waist=[-1, 1])
        wrist = dict(id='wrist', model='fisheye', width=320, height=240, intrinsics=dict(fx=90., fy=90., cx=159.5, cy=119.5),
                     lens=dict(k=[.01, 0., 0., 0.], fov_deg=170.))
        manifest['cameras'] = [dict(wrist, mount=dict(kind='world')), dict(wrist, id='other')]
        tools.bridge.manifest = lambda: manifest
        raw = dict(POLICY, action_space='joint', cameras=['wrist'])
        access = tags_module.access(3, 'student')._replace(policy=check(raw))
        text, failed = await tools.call('ars_policy_spec', {}, access)
        self.assertFalse(failed, text)
        self.assertEqual(json.loads(text)['cameras'], [wrist])  # the calibration of its cameras, not their pose
        spec = json.loads(text)['robot']
        self.assertEqual(set(spec['arm_actuators']), {'a1'})
        self.assertEqual(set(spec['channels']), {'arm', 'gripper', 'hand', 'torso'})
        for arguments in (dict(gripper=.2), dict(end_effector={'fingers': .2}),
                          dict(end_effector={'fingers': [.2, .1]})):
            text, failed = await tools.call('ars_act', arguments, access)
            self.assertTrue(failed, text)
            self.assertIn('end_effector', text)
            self.assertFalse(lease.sent)
        text, failed = await tools.call('ars_act', dict(end_effector={'fingers': [.2, -.5], 'gripper': 100}), access)
        self.assertFalse(failed, text)
        self.assertEqual(lease.sent[-1]['payload']['values'], dict(finger1=.2, finger2=-.5, g=100.))
        self.assertEqual(tags_module.untagged(json.loads(text), TOOLS['ars_act'].fields), [])
        del manifest['robots'][0]['channels']['gripper']
        access = access._replace(policy=check(dict(raw, gripper=dict(actuators='from-robot', range='from-robot'))))
        text, failed = await tools.call('ars_act', dict(end_effector={'fingers': [.2, -.5]}), access)
        self.assertFalse(failed, text)

    async def test_route_select_enum_single_use_and_tags(self):
        from ars.agent_workflows_verified.driver.stage import write, read
        from ars.agent_workflows_verified.profiles import pin
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as directory:
            root = Path(directory)
            workspace = root/'workspace.json'
            write(workspace, {})
            result = dict(prompt=dict(template='recon-scene', text='Build this scene.'),
                          stages=['recon', 'seal'], end_artifact='.arsscene', pre_trial=None)
            choices = {name: dict(pin=pin(name), result=result) for name in ('video-scene', 'scan-scene')}
            config = root/'route-config.json'
            write(config, dict(choices=choices, route_path=str(root/'route.json'), workspace_path=str(workspace)))
            tools, _, _ = make_tools()
            with patch.dict(os.environ, ARS_AGENT_ROUTE_CONFIG=str(config)):
                catalogue = {t['name']: t for t in tools.catalogue()}
                self.assertEqual(catalogue['ars_route_select']['inputSchema']['properties']['profile']['enum'], list(choices))
                for tier in (2, 3):
                    self.assertNotIn('ars_route_select', {t['name'] for t in tools.catalogue(tags_module.access(tier))})
                    _, failed = await tools.call('ars_route_select', dict(profile='scan-scene', reason='scan'), tags_module.access(tier))
                    self.assertTrue(failed)
                for arguments in (dict(profile='scan-task', reason='reserved'), dict(profile='scan-scene', reason='x'*301)):
                    _, failed = await tools.call('ars_route_select', arguments)
                    self.assertTrue(failed)
                    self.assertFalse((root/'route.json').exists())
                text, failed = await tools.call('ars_route_select', dict(profile='scan-scene', reason='Use calibrated scan.'))
                self.assertFalse(failed, text)
                self.assertEqual(tags_module.untagged(json.loads(text), TOOLS['ars_route_select'].fields), [])
                self.assertEqual(read(workspace)['profile'], pin('scan-scene'))
                selected = read(root/'route.json')
                self.assertEqual(selected['profile'], 'scan-scene')
                self.assertEqual(selected['route_source'], 'agent')
                _, failed = await tools.call('ars_route_select', dict(profile='video-scene', reason='change'))
                self.assertTrue(failed)
                self.assertEqual(read(root/'route.json'), selected)

    async def test_every_result_field_is_tagged(self):
        # The build-mode scene tools need a scene repository and a reloader: their result fields are checked in
        # test_agent_scene_tools (SceneToolTests.test_every_scene_result_field_is_tagged).
        # Rollout-port results are covered by test_policy_rollout, the knowledge tools by test_knowledge_tools, ars_frames by
        # test_agent_frames, ars_watch by test_step_watch, ars_run_controller by test_worker_controller, ars_docs_read by test_agent_docs_read, ars_checks by test_agent_scene_tools (SceneToolTests.checks), ars_lidar_scan by test_agent_sensor_tools, the delegate tools by test_agent_delegate, ars_line_sync by test_delegation_lines.
        self.assertEqual(set(TAG_CALLS) | set(tools_module.SCENE_TOOLS) | set(tools_module.ROBOT_TOOLS) | set(tools_module.POLICY_TOOLS)
                         | set(tools_module.KNOWLEDGE_TOOLS) | set(tools_module.CAPABILITY_TOOLS) | set(tools_module.TRIAL_TOOLS) | set(tools_module.FRAME_TOOLS) | set(tools_module.DOCS_TOOLS) | set(tools_module.WATCH_TOOLS) | set(tools_module.CONTROLLER_TOOLS) | set(tools_module.DELEGATE_TOOLS) | set(tools_module.LINE_SYNC_TOOLS) | {'ars_plan_read', 'ars_route_select',
                         'ars_interventions', 'ars_flag_intervention', 'ars_checks', 'ars_lidar_scan'}, set(TOOLS))
        tools, _, _ = vision_tools()
        Page(tools.vision)
        tools.vision.report('page', CAMERA)
        plain = tools.bridge.read

        async def read(kind, command=None, payload=None):
            if command and command['name'] == 'contact_forces':
                from test_contact_force_tools import SAMPLE
                return dict(status='APPLIED', data=SAMPLE)
            return TORQUES if command and command['name'] == 'joint_torques' else await plain(kind, command, payload)
        tools.bridge.read = read
        ask = tools.ask
        teacher = peer_service(tools).sessions[1].access
        tools.ask = ask   # writes are answered by make_tools' ask, as before
        from ars.front.agent_terminal.backend.policy import check
        policy = tags_module.access(3, 'student')._replace(policy=check(POLICY))
        self.assertNotIn('ars_surface_state', {tool['name'] for tool in tools.catalogue(policy)})
        for name, arguments in [*TAG_CALLS.items(), *MORE_TAG_CALLS]:
            with self.subTest(name, **arguments):
                access = teacher if TOOLS[name].cls == 'peer' else policy if TOOLS[name].policy else tags_module.FULL
                result, failed = await tools.call(name, dict(arguments), access)
                self.assertFalse(failed, result)
                tree = tags_module.content_tree(result) if isinstance(result, list) else json.loads(result)
                self.assertEqual(tags_module.untagged(tree, TOOLS[name].fields), [])
                if name in {'ars_joint_torques', 'ars_step'}:
                    # The robot's proprioception survives the tier-3 filter.
                    kept = tags_module.filtered(tree, TOOLS[name].fields, tags_module.TIER_TAGS[3])
                    proprio = kept['proprio'] if name == 'ars_joint_torques' else kept['result']['proprio']['arm']
                    self.assertIn('tau', proprio if name == 'ars_step' else proprio['joints']['j1'])
                if name == 'ars_tcp_target':
                    # Tier 3 keeps the IK verdict but not the solver diagnostics or the worker receipt.
                    kept = tags_module.filtered(tree, TOOLS[name].fields, tags_module.TIER_TAGS[3])
                    self.assertIn('status', kept['ik']); self.assertNotIn('time_ms', kept['ik']); self.assertNotIn('after', kept)
        # A field the tags do not cover is reported, so adding one without a tag fails the check above.
        self.assertEqual(tags_module.untagged({'step': 1, 'secret': {'x': [1]}}, {'step': 'meta'}), ['secret.x[]'])

    def test_field_patterns_and_tier_filter(self):
        fields = {'step': 'meta', 'robots': 'world', 'robots[].pose': 'proprio', 'joints.*': 'world', tags_module.IMAGE: 'image-any'}
        self.assertEqual(tags_module.tag_of(('robots', '[]', 'pose', '[]'), fields), 'proprio')   # longest pattern wins
        self.assertEqual(tags_module.tag_of(('robots', '[]', 'instance'), fields), 'world')       # covered by the prefix
        self.assertIsNone(tags_module.tag_of(('joints',), fields))                                # '*' needs a key below
        self.assertEqual(tags_module.parse('a[][].b'), ('a', '[]', '[]', 'b'))
        value = {'step': 3, 'robots': [{'pose': [1, 2], 'instance': 'arm'}], 'joints': {'cab': {'h': 1}},
                 tags_module.IMAGE: 'image/jpeg', 'extra': 1}
        proprio = tags_module.TIER_TAGS[3]
        # Tier 3 keeps meta and proprio; world, images and untagged fields are removed (fail closed).
        self.assertEqual(tags_module.filtered(value, fields, proprio), {'step': 3, 'robots': [{'pose': [1, 2]}]})
        self.assertEqual(tags_module.filtered(value, fields, tags_module.TIER_TAGS[1]),
                         {k: v for k, v in value.items() if k != 'extra'})
        self.assertEqual(tags_module.filtered({'joints': {'cab': 1}}, fields, proprio), {})

    async def test_errors_that_list_scene_names_are_structure(self):
        tools, _, _ = make_tools()
        with self.assertRaises(tools_module.ToolError) as caught:
            await tools.ars_state('nope')
        self.assertEqual(caught.exception.tag, 'structure')
        with self.assertRaises(tools_module.ToolError) as caught:
            await tools.ars_joint_pose('cab', 'nope', 0)
        self.assertEqual(caught.exception.tag, 'structure')
        tools.bridge.read = lambda kind, command=None, payload=None: asyncio.sleep(0, TORQUES)
        with self.assertRaises(tools_module.ToolError) as caught:
            await tools.ars_joint_torques('nope')
        self.assertEqual(caught.exception.tag, 'structure')
        self.assertEqual(tools_module.ToolError('x').tag, 'meta')


class ServiceApprovalTests(unittest.IsolatedAsyncioTestCase):
    def service(self, approval='untrusted'):
        with tempfile.TemporaryDirectory() as folder:
            config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder, 'ARS_AGENT_TERMINAL_APPROVAL': approval})
        tools, lease, _ = make_tools()
        service = AgentTerminalService(config, {'ARS_AGENT_TERMINAL_CODEX': str(FAKE)}, tools)
        tools.ask = service.ask
        service.backend = type('Running', (), {'name': 'codex', 'turn': None, 'diagnostics': lambda self: {}})()
        service.state = 'busy'
        events = []
        service.log.listeners.add(events.append)
        return service, tools, lease, events

    async def test_one_dialog_per_write_and_turn_end_withdraws(self):
        service, tools, lease, events = self.service()
        call = asyncio.create_task(tools.call('ars_pause', {}))
        while not service.asks:
            await asyncio.sleep(.01)
        request = next(e for e in events if e['kind'] == 'approval_request')
        self.assertEqual((request['action'], request['tool'], request['options']),
                         ('ars_tool', 'ars_pause', ['accept', 'accept_tool_session', 'decline', 'cancel']))
        with self.assertRaises(ValueError):
            await service.respond(request['id'], 'accept_session')
        await service.respond(request['id'], 'accept')
        self.assertFalse((await call)[1]); self.assertEqual(len(lease.sent), 1)
        # A CLI-side approval of the same call is merged: one dialog, then the call runs without another.
        merged = asyncio.create_task(service.preapprove('ars_play', {'speed': 1}))
        while not service.asks:
            await asyncio.sleep(.01)
        await service.respond(next(iter(service.asks)), 'accept')
        self.assertTrue(await merged)
        self.assertFalse((await tools.call('ars_play', {'speed': 1}))[1])
        self.assertEqual(len([e for e in events if e['kind'] == 'approval_request']), 2)
        self.assertTrue(await service.preapprove('ars_scene', {}))
        # The auto-approved move-and-advance form passes without a dialog.
        self.assertTrue(await service.preapprove('ars_tcp_target', {'instance': 'arm', 'position': [0, 1, .6], 'steps': 3}))
        self.assertEqual(len([e for e in events if e['kind'] == 'approval_request']), 2)
        self.assertFalse(await service.preapprove('shell', {}))
        # A pending dialog is withdrawn when the turn ends.
        pending = asyncio.create_task(tools.call('ars_pause', {}))
        while not service.asks:
            await asyncio.sleep(.01)
        service.log.emit('done', turn='t', status='interrupted')
        text, failed = await pending
        self.assertTrue(failed); self.assertEqual(text, tools_module.REFUSED['interrupted'])
        self.assertEqual([(e['by'], e['reason']) for e in events if e['kind'] == 'approval_resolved' and e['by'] == 'backend'], [('backend', 'turn ended')])
        self.assertEqual(len(lease.sent), 2)

    async def pending(self, service, count=1):
        while len(service.asks) < count:
            await asyncio.sleep(.01)
        return list(service.asks)

    async def test_tool_session_allowance_covers_other_arguments_until_revoked_or_session_end(self):
        service, tools, lease, events = self.service()
        call = asyncio.create_task(tools.call('ars_step', {'count': 60}))
        first, = await self.pending(service)
        request = next(e for e in events if e['kind'] == 'approval_request')
        self.assertEqual(request['options'], ['accept', 'accept_tool_session', 'decline', 'cancel'])
        await service.respond(first, 'accept_tool_session')
        self.assertFalse((await call)[1])
        self.assertEqual([(e['tool'], e['state'], e['by']) for e in events if e['kind'] == 'allowance'], [('ars_step', 'granted', 'user')])
        self.assertEqual([a['tool'] for a in service.status()['allowances']], ['ars_step'])
        # Other arguments of the same tool, also when announced by the CLI first (preapprove), run without a dialog.
        self.assertFalse((await tools.call('ars_step', {'count': 30}))[1])
        self.assertTrue(await service.preapprove('ars_step', {'count': 5}))
        self.assertFalse((await tools.call('ars_step', {'count': 5}))[1])
        self.assertEqual(len([e for e in events if e['kind'] == 'approval_request']), 1)
        self.assertEqual([c['payload'] for c in lease.sent], [{'count': 60}, {'count': 30}, {'count': 5}])
        # The allowance is per tool name: another write still asks.
        other = asyncio.create_task(tools.call('ars_pause', {}))
        await self.pending(service)
        await service.respond(next(iter(service.asks)), 'decline')
        self.assertTrue((await other)[1])
        # A turn end keeps it; revoking ends it, and the next call asks again.
        service.log.emit('done', turn='t', status='completed')
        self.assertFalse((await tools.call('ars_step', {'count': 1}))[1])
        with self.assertRaises(ValueError):
            service.revoke('ars_pause')
        service.revoke('ars_step')
        self.assertEqual(service.status()['allowances'], [])
        again = asyncio.create_task(tools.call('ars_step', {'count': 2}))
        await self.pending(service)
        await service.respond(next(iter(service.asks)), 'accept_tool_session')
        self.assertFalse((await again)[1])
        # The session end clears every allowance.
        service.state = 'idle'
        service.log.emit('session', state='closed', backend='codex')
        self.assertEqual((service.allowed, service.status()['allowances']), ({}, []))
        self.assertEqual([(e['tool'], e['state'], e['by']) for e in events if e['kind'] == 'allowance'],
                         [('ars_step', 'granted', 'user'), ('ars_step', 'revoked', 'user'), ('ars_step', 'granted', 'user'),
                          ('ars_step', 'revoked', 'session_end')])
        service.state = 'busy'
        late = asyncio.create_task(tools.call('ars_step', {'count': 3}))
        await self.pending(service)
        await service.respond(next(iter(service.asks)), 'decline')
        self.assertTrue((await late)[1])

    async def test_allowance_accepts_open_dialogs_of_the_same_tool(self):
        service, tools, lease, events = self.service()
        calls = [asyncio.create_task(tools.call('ars_step', {'count': n})) for n in (1, 2)]
        pause = asyncio.create_task(tools.call('ars_pause', {}))
        await self.pending(service, 3)
        first = next(e['id'] for e in events if e['kind'] == 'approval_request' and e['tool'] == 'ars_step')
        await service.respond(first, 'accept_tool_session')
        self.assertEqual([(await c)[1] for c in calls], [False, False])
        resolved = [(e['decision'], e['by']) for e in events if e['kind'] == 'approval_resolved']
        self.assertEqual(resolved, [('accept_tool_session', 'user'), ('accept', 'allowance')])
        self.assertEqual(len(service.asks), 1)
        await service.respond(next(iter(service.asks)), 'decline')
        self.assertTrue((await pause)[1])

    async def test_non_session_allowable_tool_asks_every_call(self):
        service, tools, lease, events = self.service()
        spec = ToolSpec(True, 'Pause with per-call approval.', obj(), session_allowable=False,
                        cls='sim-time', fields=dict(tags_module.WRITE_FIELDS))
        with patch.dict(tools_module.TOOLS, {'ars_pause': spec}):
            for _ in range(2):
                call = asyncio.create_task(tools.call('ars_pause', {}))
                approval, = await self.pending(service)
                request = [e for e in events if e['kind'] == 'approval_request'][-1]
                self.assertEqual(request['options'], ['accept', 'decline', 'cancel'])
                with self.assertRaises(ValueError):
                    await service.respond(approval, 'accept_tool_session')
                await service.respond(approval, 'accept')
                self.assertFalse((await call)[1])
            # Even a stale allowance entry (e.g. the flag changed) is ignored for such a tool.
            service.allowed['ars_pause'] = {'tool': 'ars_pause', 'since': 0}
            call = asyncio.create_task(tools.call('ars_pause', {}))
            await self.pending(service)
            await service.respond(next(iter(service.asks)), 'accept')
            self.assertFalse((await call)[1])
        self.assertEqual(len([e for e in events if e['kind'] == 'approval_request']), 3)
        self.assertEqual([e for e in events if e['kind'] == 'allowance'], [])

    async def test_interrupt_withdraw_and_timeout_are_not_declines(self):
        service, tools, lease, events = self.service()
        outcomes = []
        # Decline and stop the turn (cancel) interrupts the turn: the call reports an interruption, not a refusal.
        call = asyncio.create_task(tools.call('ars_step', {'count': 1}))
        await self.pending(service)
        await service.respond(next(iter(service.asks)), 'cancel')
        outcomes.append(await call)
        # A turn that ends normally while the dialog is open withdraws it.
        call = asyncio.create_task(tools.call('ars_step', {'count': 2}))
        await self.pending(service)
        service.log.emit('done', turn='t', status='completed')
        outcomes.append(await call)
        # An unanswered dialog times out.
        with patch('ars.front.agent_terminal.session.service.ASK_TIMEOUT', .05):
            outcomes.append(await tools.call('ars_step', {'count': 3}))
        # A real decline stays final.
        call = asyncio.create_task(tools.call('ars_step', {'count': 4}))
        await self.pending(service)
        await service.respond(next(iter(service.asks)), 'decline')
        outcomes.append(await call)
        refused = tools_module.REFUSED
        self.assertEqual(outcomes, [(refused['interrupted'], True), (refused['withdrawn'], True), (refused['timeout'], True),
                                    (refused['declined'], True)])
        self.assertEqual([t for t, _ in outcomes[:3] if 'declined' in t], [])
        self.assertEqual(lease.sent, [])
        self.assertEqual([e['by'] for e in events if e['kind'] == 'approval_resolved'], ['user', 'backend', 'timeout', 'user'])

    async def test_policy_never_does_not_ask(self):
        service, tools, lease, events = self.service('never')
        self.assertFalse((await tools.call('ars_pause', {}))[1])
        self.assertEqual(([e for e in events if e['kind'] == 'approval_request'], len(lease.sent)), ([], 1))


class McpRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_codex_session_with_ars_tools(self):
        from aiohttp import web
        from aiohttp.test_utils import TestServer, TestClient
        from ars.front.agent_terminal import attach
        with tempfile.TemporaryDirectory() as folder:
            log_path = Path(folder) / 'client.jsonl'
            environ = {'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder, 'ARS_AGENT_TERMINAL_CODEX': str(FAKE)}
            lease = Lease()
            app = web.Application()
            with patch.object(tools_module, 'WorkerBridge', ScriptedBridge), \
                    patch.object(CodexAppServer, 'locate', classmethod(lambda cls, env: ([sys.executable, str(FAKE)], None))):
                service = attach(app, environ, startup=object(), control=lease)
            async with TestClient(TestServer(app, host='127.0.0.1')) as client:
                self.assertEqual((await client.post('/agent/mcp', json={'jsonrpc': '2.0', 'id': 1, 'method': 'ping'})).status, 401)
                status = await (await client.get('/agent/status')).json()
                self.assertTrue(status['policy']['ars_tools'])
                ws = await client.ws_connect('/agent/ws')
                events = []

                async def receive_until(predicate):
                    while True:
                        message = await asyncio.wait_for(ws.receive_json(), 30)
                        if message['type'] == 'event':
                            events.append(message['event'])
                        if predicate(message):
                            return message
                try:
                    await ws.receive_json()
                    with patch.dict(os.environ, {'FAKE_CODEX_LOG': str(log_path), 'FAKE_CODEX_ARS': '1'}):
                        await ws.send_json({'type': 'start', 'backend': 'codex', 'id': 1})
                        reply = await receive_until(lambda m: m['type'] == 'reply' and m['id'] == 1)
                        self.assertTrue(reply['ok'], (reply, service.backend.diagnostics()))
                    token = service.token
                    self.assertEqual((await client.post('/agent/mcp', json={'jsonrpc': '2.0', 'id': 1, 'method': 'ping'},
                                                        headers={'Authorization': 'Bearer ' + token})).status, 200)
                    self.assertEqual((await client.get('/agent/mcp', headers={'Authorization': 'Bearer ' + token})).status, 405)
                    await ws.send_json({'type': 'send', 'text': 'open the door', 'id': 2})
                    decisions = iter(['accept', 'decline'])
                    while True:
                        message = await receive_until(lambda m: m['type'] == 'event' and m['event']['kind'] in {'approval_request', 'done'})
                        if message['event']['kind'] == 'done':
                            break
                        await ws.send_json({'type': 'approval', 'approval': message['event']['id'], 'decision': next(decisions), 'id': 3})
                    await ws.send_json({'type': 'revoke', 'tool': 'ars_play', 'id': 5})
                    revoked = await receive_until(lambda m: m['type'] == 'reply' and m['id'] == 5)
                    self.assertEqual((revoked['ok'], revoked['error']), (False, 'ars_play is not allowed for this session'))
                    await ws.send_json({'type': 'revoke', 'tool': 3, 'id': 6})
                    self.assertFalse((await receive_until(lambda m: m['type'] == 'reply' and m['id'] == 6))['ok'])
                    await ws.send_json({'type': 'stop', 'id': 4})
                    await receive_until(lambda m: m['type'] == 'event' and m['event']['kind'] == 'session' and m['event']['state'] == 'closed')
                finally:
                    await ws.close()
                # After the session the token is no longer accepted.
                self.assertEqual((await client.post('/agent/mcp', json={'jsonrpc': '2.0', 'id': 1, 'method': 'ping'},
                                                    headers={'Authorization': 'Bearer ' + token})).status, 401)
            texts = {e['id']: e['text'] for e in events if e['kind'] == 'message' and e.get('final')}
            self.assertEqual(texts['m0'], 'unauthorized=401')
            self.assertEqual(json.loads(texts['m1'])['server'], 'ars')
            self.assertIn('ars_tcp_target', json.loads(texts['m1'])['tools'])
            self.assertNotIn('ars_body_drag', json.loads(texts['m1'])['tools'])
            requests = [e for e in events if e['kind'] == 'approval_request']
            # Two writes, two dialogs: the elicitation-announced ars_play is asked once, ars_pause once.
            self.assertEqual([(r['action'], r['tool']) for r in requests], [('ars_tool', 'ars_play'), ('ars_tool', 'ars_pause')])
            calls = {e['id']: e for e in events if e['kind'] == 'tool_call' and e.get('final')}
            self.assertEqual({k: (v['tool'], v['status']) for k, v in calls.items()},
                             {'t1': ('ars/ars_scene', 'completed'), 't2': ('ars/ars_play', 'completed'), 't3': ('ars/ars_pause', 'failed')})
            self.assertIn('declined', calls['t3']['output'])
            self.assertEqual([c['name'] for c in lease.sent], ['play'])
            client_lines = [json.loads(line) for line in log_path.read_text(encoding='utf-8').splitlines()]
            self.assertEqual([m.get('method') for m in client_lines if 'method' in m][:4], ['initialize', 'initialized', 'config/read', 'thread/start'])
            start = next(m for m in client_lines if m.get('method') == 'thread/start')['params']
            overrides = start['config']
            self.assertTrue(overrides['mcp_servers.ars.url'].endswith('/agent/mcp'))
            self.assertEqual((overrides['mcp_servers.ars.bearer_token_env_var'], overrides['mcp_servers.ars.default_tools_approval_mode'],
                              overrides['features.apps'], overrides['mcp_servers.node_repl.enabled'], overrides['plugins.browser@openai-bundled.enabled']),
                             ('ARS_AGENT_MCP_TOKEN', 'approve', False, False, False))
            self.assertIn('ARS editor', start['developerInstructions'])
            self.assertEqual((start['sandbox'], start['approvalPolicy']), ('workspace-write', 'untrusted'))
            # The token travels only in the CLI's environment, never over the protocol or into events.
            self.assertNotIn(token, log_path.read_text(encoding='utf-8')); self.assertNotIn(token, json.dumps(events))
            elicitation = next(m for m in client_lines if m.get('id') == 103 and 'result' in m)
            self.assertEqual(elicitation['result']['action'], 'accept')


class TrackingFeedbackTests(unittest.IsolatedAsyncioTestCase):
    """Motion results name a joint left far from its command (tracking error) in one plain sentence, first."""
    BLOCKED = 'joint5 is 0.284 rad (16.3 deg) away from its command. ars_contact_forces shows what the arm is touching.'

    def test_robot_motion_reports_a_joint_far_from_its_command(self):
        data = dict(completed=True, reason=None, final_target={'joint1': .1, 'joint5': -2.66667}, final_q={'joint1': .1, 'joint5': -2.38276},
                    tracking_error={'joint1': 0., 'joint5': -.28391}, units={'joint1': 'rad', 'joint5': 'rad'},
                    joint_velocity={'joint1': 0., 'joint5': -.6}, settled=False)
        out = ArsTools.motion_receipt({'status': 'APPLIED', 'data': data})
        self.assertEqual(list(out)[:2], ['status', 'deviation'])
        self.assertEqual(out['deviation'], self.BLOCKED)
        self.assertEqual(out['data']['tracking_error'], data['tracking_error'])
        self.assertNotIn('deviation', ArsTools.motion_receipt({'status': 'APPLIED', 'data': dict(data, tracking_error={'joint5': .01})}))

    def test_contact_hint_only_for_sessions_offered_ars_contact_forces(self):
        data = dict(final_q={'joint5': -2.38276}, tracking_error={'joint5': -.28391}, units={'joint5': 'rad'})
        for tier, line in (('build', self.BLOCKED), ('policy', 'joint5 is 0.284 rad (16.3 deg) away from its command.')):
            token = tools_module.CALL_ACCESS.set(tags_module.access(tier))
            try:
                self.assertEqual(ArsTools.motion_receipt({'status': 'APPLIED', 'data': data})['deviation'], line)
            finally:
                tools_module.CALL_ACCESS.reset(token)

    def test_deviation_limit_comes_from_the_config_file(self):
        from pathlib import Path
        from ars.base.contracts.robots import tracking
        from ars.world.robots import joint_profile
        config = json.loads(Path(tracking.__file__).with_name('tracking.json').read_text(encoding='utf-8'))
        self.assertIs(joint_profile.DEVIATION_LIMIT, tracking.DEVIATION_LIMIT)
        self.assertEqual(tracking.DEVIATION_LIMIT, config['deviation_limit'])
        self.assertEqual(joint_profile.deviation({'slide': .02}, {'slide': 'm'}), 'slide is 0.020 m away from its command.')

    async def test_step_reports_a_far_arm_joint_but_not_the_gripper(self):
        tools = ArsTools.__new__(ArsTools)
        state = {'step': 10, 'time_s': .1, 'joint_q': [.1, -2.38276, .0], 'generation': 1,
                 'model_robots': [{'instance': 'arm', 'coordinates': {'joint1': 0, 'joint5': 1, 'finger': 2},
                                   'inputs': {'a1': .1, 'a5': -2.66667, 'g': .04}}]}
        joints = {'joint1': dict(q=.1, qd=0., tau=1., unit='N*m'), 'joint5': dict(q=-2.38276, qd=0., tau=-40., unit='N*m'),
                  'finger': dict(q=0., qd=0., tau=-20., unit='N')}
        actuators = {'a1': dict(setpoint=.1, error=0.), 'a5': dict(setpoint=-2.66667, error=-.28391), 'g': dict(setpoint=.04, error=.04)}
        tools.bridge = type('Bridge', (), {})()
        tools.bridge.state = lambda: asyncio.sleep(0, state)
        tools.bridge.manifest = lambda: {'robots': [{'instance': 'arm', 'tcp': 'default', 'joints': ['joint1', 'joint5'], 'actuators': ['a1', 'a5']}]}
        tools._torques = lambda _state: asyncio.sleep(0, (None, {'robots': {'arm': {'joints': joints, 'actuators': actuators}}}))
        tools.tcp_feedback = lambda _state, _name: []
        tools._write = lambda *_args: asyncio.sleep(0, {'status': 'APPLIED', 'history_version': 2})
        out = await tools.ars_step(5)
        self.assertEqual(list(out)[:2], ['status', 'deviation'])
        self.assertEqual(out['deviation'], self.BLOCKED)
        self.assertEqual(out['result']['proprio']['arm']['tracking_error']['a5'], -.28391)
        self.assertNotIn('deviation', out['result'])


class RobotToolRobustnessTests(unittest.IsolatedAsyncioTestCase):

    def tools(self, frames):
        """The scripted scene with robot 'arm' offering the TCP frames `frames`; worker commands are recorded."""
        tools, lease, _ = make_tools()
        manifest = tools.bridge.manifest()
        manifest['robots'] = [dict(manifest['robots'][0], tcp=frame) for frame in frames]
        tools.bridge.manifest = lambda: manifest
        sent, read = [], tools.bridge.read

        async def recording(kind, command=None, payload=None):
            sent.append(command)
            return await read(kind, command, payload)
        tools.bridge.read = recording
        return tools, lease, sent

    async def test_kinematics_take_the_only_frame_or_a_named_one(self):
        # A composed carrier's only frame is "arm"; fk/ik used to ask for "default" ("TCP is not supported").
        tools, _, sent = self.tools(['arm'])
        for name, arguments in (('ars_fk', {'q': [.1]}), ('ars_ik', {'target_pose_in_base': [0, 0, 0, 0, 0, 0, 1]})):
            text, failed = await tools.call(name, arguments)
            self.assertFalse(failed, text)
        self.assertEqual([c['payload']['tcp'] for c in sent if c['name'] in {'robot_fk', 'robot_ik'}], ['arm', 'arm'])
        # Aloha's left/right: no default, so the call names one; an unnamed or unknown frame lists them.
        tools, lease, sent = self.tools(['left', 'right'])
        for name, arguments in (('ars_fk', {'q': [.1]}), ('ars_ik', {'target_pose_in_base': [0, 0, 0, 0, 0, 0, 1], 'tcp': 'hand'}),
                                ('ars_robot_motion', {'instance': 'arm', 'targets': {'j1': .2}, 'steps': 10, 'max_step_delta': {'j1': .02}}),
                                ('ars_robot_waypoints', {'instance': 'arm', 'waypoints': [{'pose': [0, 0, 0, 0, 0, 0, 1]}]})):
            text, failed = await tools.call(name, arguments)
            self.assertTrue(failed, name)
            self.assertIn("has TCP frames ['left', 'right']", text)
        text, failed = await tools.call('ars_ik', {'target_pose_in_base': [0, 0, 0, 0, 0, 0, 1], 'tcp': 'right'})
        self.assertFalse(failed, text)
        self.assertEqual(sent[-1]['payload']['tcp'], 'right')
        text, failed = await tools.call('ars_robot_motion', {'instance': 'arm', 'targets': {'j1': .2}, 'steps': 10,
                                                             'max_step_delta': {'j1': .02}, 'tcp': 'left'})
        self.assertFalse(failed, text)
        self.assertEqual(lease.sent[-1]['payload']['tcp'], 'left')

    async def test_policy_robot_reads_and_errors(self):
        from ars.front.agent_terminal.backend.policy import check
        access = tags_module.access(3, 'eval')._replace(policy=check(POLICY))
        tools, _, _ = make_tools()
        for args, key in (({}, 'instance'), ({'section': 'instance'}, 'data')):
            text, failed = await tools.call('ars_robot_model', args, access)
            self.assertFalse(failed, text)
            self.assertNotIn('/packs/', text)
            self.assertEqual(json.loads(text)[key]['pack'], 'one-link')
        for name in ('ars_robot_model', 'ars_robot_state', 'ars_policy_spec', 'ars_fk', 'ars_ik', 'ars_act'):
            text, failed = await tools.call(name, dict(TAG_CALLS[name], robot='other'), access)
            self.assertTrue(failed, name)
            self.assertEqual(text, "robot must be 'arm', your policy robot; leave it out")
        for exc in (OSError('/restricted/marker'), RuntimeError('/restricted/marker')):
            with patch.object(tools, 'ars_robot_model', AsyncMock(side_effect=exc)):
                self.assertEqual(await tools.call('ars_robot_model', {}, access), ('Tool failed (tool_error)', True))
        ik = tools.shaped('ars_ik', {'scene_collisions': [{'depth_m': .01}]}, access)
        self.assertEqual(ik, {})
        self.assertEqual(tools.shaped('ars_ik', {'path_scene_collision': {'pairs': []}}, access),
                         {})
        description = next(t['description'] for t in tools.catalogue(access) if t['name'] == 'ars_ik')
        self.assertNotIn('scene collisions of the solution', description)

    async def test_os_errors_are_tool_errors_that_name_the_path(self):
        tools, _, _ = make_tools()

        async def missing(**_):
            raise FileNotFoundError(2, 'No such file or directory', '/w/session-1/observation-3.png')
        tools.ars_history = missing
        text, failed = await tools.call('ars_history', {})
        self.assertTrue(failed)
        self.assertIn('FileNotFoundError', text)
        self.assertIn('/w/session-1/observation-3.png', text)

    async def test_any_tool_exception_is_a_tool_error(self):
        """No exception a tool raises aborts the agent's MCP request (HTTP 500): it is answered as a tool error."""
        tools, _, _ = make_tools()

        async def broken(**_):
            raise RuntimeError('worker pipe closed')
        tools.ars_history = broken
        text, failed = await tools.call('ars_history', {})
        self.assertTrue(failed)
        self.assertEqual(text, 'ars_history: RuntimeError: worker pipe closed')
        called = await answer(tools, {'jsonrpc': '2.0', 'id': 9, 'method': 'tools/call', 'params': {'name': 'ars_history', 'arguments': {}}}, '')
        self.assertTrue(called['result']['isError'])
        with patch.object(tools, 'call', AsyncMock(side_effect=AssertionError('recorder bug'))):
            called = await answer(tools, {'jsonrpc': '2.0', 'id': 10, 'method': 'tools/call', 'params': {'name': 'ars_history', 'arguments': {}}}, '')
        self.assertEqual(called['result'], {'content': [{'type': 'text', 'text': 'ars_history: AssertionError: recorder bug'}], 'isError': True})

    async def test_render_reads_the_folder_of_the_worker_that_answered(self):
        """A scene reload while the worker renders: the image is in the answering worker's folder, not the new one's."""
        import base64
        import hashlib
        import types
        png = b'PNG agent view'
        with tempfile.TemporaryDirectory() as folder:
            def owner(name):
                (Path(folder) / name).mkdir()
                return types.SimpleNamespace(access=str(Path(folder) / name / 'access.json'),
                                             worker=types.SimpleNamespace(ready={'session_id': name}))
            startup = types.SimpleNamespace(status='READY', owner=owner('old'))
            reloaded = owner('new')

            class Client:
                def __init__(self, access, timeout):
                    self.folder, self.session_id = Path(access).parent, Path(access).parent.name

                def exchange(self, kind, command, payload, *, request_id):
                    (self.folder / 'rgb.png').write_bytes(png)
                    startup.owner = reloaded
                    rgb = {'file': 'rgb.png', 'sha256': hashlib.sha256(png).hexdigest()}
                    return {'status': 'APPLIED', 'data': {'step': 1, 'time_s': .01, 'cameras': {'agent': {'files': {'rgb': rgb}}}}}

                def close(self):
                    pass
            with patch('ars.app.runtime.session.worker_client.WorkerClient', Client):
                view = await WorkerBridge(startup, None).render_camera(
                    dict(position=[1, 0, 1], target=[0, 0, 0], up=[0, 0, 1], width=8, height=6, fov=60), {'generation': 0})
        self.assertEqual(base64.b64decode(view['image'].split(',', 1)[1]), png)

    async def test_robot_model_before_any_robot(self):
        tools, _, _ = make_tools()
        state = await tools.bridge.state()
        tools.bridge.state = lambda: asyncio.sleep(0, dict(state, model_robots=[]))
        tools.bridge.manifest = lambda: {'robots': []}
        text, failed = await tools.call('ars_robot_model', {})
        self.assertFalse(failed, text)
        self.assertEqual(json.loads(text), {'robot': None, 'note': 'no robots in this scene yet'})


    async def test_reads_after_a_render_only_republication(self):
        """packaging-clamshells-hand-r1: after ars_scene_set_cameras republished the manifest, every manifest read failed
        with MANIFEST_PAGE_CORRUPT (the reader opened the first publication's pages, not the manifest-named ones)."""
        import types
        from ars.base.records.artifacts import RunContext
        from ars.app.runtime.session.visual_resources import VisualPublication
        tools, _, _ = make_tools()
        scene = {key: value for key, value in tools.bridge.manifest().items()}
        scene.update(shapes=[], assets={})
        with tempfile.TemporaryDirectory() as folder:
            context = RunContext.create(task_id='republish', candidate_commit='0' * 40, root=Path(folder) / 'data', cache=Path(folder) / 'cache')
            VisualPublication(context, 'worker').publish(scene)
            root = VisualPublication(context, 'worker').publish(dict(scene, designated_cameras=['fixed', 'top'], republication=1))
            self.assertTrue((context.path / 'visual-page-00000.json').is_file())  # the stale first page stays on disk
            owner = types.SimpleNamespace(access=str(context.path / 'worker-access.json'), worker=types.SimpleNamespace(ready={'session_id': 'worker'}))
            tools.bridge.startup = types.SimpleNamespace(status='READY', owner=owner, manifest=root)
            tools.bridge.manifest = functools.partial(WorkerBridge.manifest, tools.bridge)
            tools.bridge.shape_boxes = functools.partial(WorkerBridge.shape_boxes, tools.bridge)
            for name in ('ars_state', 'ars_scene'):
                text, failed = await tools.call(name, {})
                self.assertFalse(failed, text)
            self.assertEqual(tools.bridge.manifest()['designated_cameras'], ['fixed', 'top'])

if __name__ == '__main__':
    unittest.main()
