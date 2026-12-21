"""Waypoint motion on the Franka with a movable static obstacle."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import threading
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np
import warp as wp

from ars.front.agent_terminal.tools.core import ArsTools
from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.geometry import StaticShape
from ars.app.runtime.session.bus import SimBus
from ars.base.project.loading import load_project
from ars.world.robots.tcp import TcpSolver, pose
from ars.app.runtime.session.commands import CommandService
from ars.app.runtime.session.worker import _Connection, _Controller, _OwnerLoop
from ars.world.scene.compiler import compile_scene


def session(test, cfg, device='cpu', instance='arm', **compile_options):
    """(execution, TCP solver, command service, run folder, tools of the agent) of a compiled scene with one robot."""
    ctx = RunContext.create(task_id='waypoint-ik', candidate_commit='0'*40, repository=Path(__file__).resolve().parents[2])
    e = compile_scene(cfg,device=device,use_cuda_graph=False,cache=ctx.cache,**compile_options)
    test.addCleanup(e.close)
    solver = TcpSolver(e,instance)
    service = CommandService(e,ctx,realtime=True,recording_policy='operations')
    test.addCleanup(service.close)
    bus = SimBus()
    test.addCleanup(bus.close)
    controller = _Controller(service,bus,'test')
    connection = _Connection()
    controller.dispatch(connection,{'kind':'acquire'})
    class Stream:
        def mark_dirty(self):pass
        def service(self):pass
    _OwnerLoop(bus,controller,service,Stream(),threading.Event(),pacing=False)
    bridge = AsyncMock()
    bridge.state.return_value = {'generation':e.generation}
    bridge.write.side_effect = lambda cmd: controller.dispatch(connection,dict(kind='command',command=cmd))
    bridge.manifest = lambda: {'robots': [{'instance': instance, 'tcp': solver.description['tcp']}]}  # the published TCP frames
    tools = ArsTools.__new__(ArsTools)
    tools.bridge, tools.active_steps = bridge, {}
    return e, solver, service, ctx.path, tools


class Waypoints(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[2]
        device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
        if device == 'cpu':wp.config.enable_cuda = False
        cfg = load_project(root/'tests/fixtures/franka-panda.json')[0]
        robot = replace(cfg.model_robots[0], ik={'backend':'mink'})
        cfg = replace(cfg, model_robots=(robot,), statics=(StaticShape(name='box', kind='box',
                      position=(-.6,.6,.05), half_extents=(.04,.04,.04)),))
        self.e, self.solver, self.service, self.run_dir, self.tools = session(self, cfg, device)
        self.home = pose(self.e,self.solver.description)

    def execute(self, points):
        return asyncio.run(self.tools.ars_robot_waypoints('arm',[dict(pose=p) for p in points]))

    def test_gripper_cap_interrupted_release_and_undo(self):
        from unittest.mock import patch
        from ars.world.physics.probes.joint_torques import limited_actuator
        name = self.solver.description['channels']['gripper']['actuators'][0]
        rigid,index = limited_actuator(self.e,'arm',name)
        limits = rigid.mj_model.actuator_forcerange[index]
        original = limits.tolist()
        def command(rid,kind,payload):
            return self.service.execute(dict(schema='ars.command.v1',request_id=rid,generation=self.e.generation,
                                             name=kind,payload=payload))
        def grip(rid,value,**options):
            return command(rid,'actuators',dict(instance='arm',values={name:value},**options))
        self.assertEqual(grip('clamp',0.,target_force=1e6)['data']['effort_limits'][name],original)
        self.assertEqual(grip('close',0.,target_force=2.)['data']['effort_limits'][name],[-2.,2.])
        def interrupt(steps,before_step):
            before_step(0)
            self.service.advance_steps(1)
            return 'controller disconnected'
        with patch.object(self.service,'motion_runner',interrupt):
            result=grip('release',255.,release_steps=10)
        self.assertEqual(result['status'],'STOPPED',result)
        self.assertEqual(result['data']['steps_advanced'],1)
        self.assertEqual(result['data']['effort_limits'][name],[-2.,2.])
        self.assertEqual(grip('ordinary',255.)['status'],'APPLIED')
        self.assertEqual(limits.tolist(),original)
        undo=command('undo-grip','undo',dict(expected_version=self.service.history.version))
        self.assertEqual(undo['status'],'APPLIED',undo)
        self.assertEqual(limits.tolist(),[-2.,2.])

    def test_waypoint_allows_only_the_named_grasp_pair(self):
        from ars.world.robots.ik.overlap import SceneOverlap
        allowed = dict(link='arm/finger', body='cup/root', depth_m=.00081)
        wall = dict(link='arm/finger', body='wall', depth_m=.001)
        point = dict(pose=self.home, allow_contacts=[[allowed['link'], allowed['body']]])
        for contacts, expected in (([allowed, wall], [wall]), ([allowed], [])):
            with patch.object(SceneOverlap, 'check_curve', return_value=contacts):
                reply = asyncio.run(self.tools.ars_robot_waypoints('arm', [point], scene_avoidance=False))
            self.assertEqual(reply['waypoints'][0]['collisions'], expected)
            self.assertEqual(reply['reason'] == 'segment intersects scene geometry', bool(expected))

    def test_obstructed_segment(self):
        target = self.home.copy()
        target[:3] = np.add(target[:3],[-.1,.3,-.2]).tolist()
        solved = self.solver.solve(target)
        start = list(solved['diagnostics']['measured_q'].values())
        middle = (np.array(start)+list(solved['inputs'].values()))/2
        center,_ = self.solver.local.backend.kin.pose(middle)
        import mujoco
        from ars.world.robots.ik.mink_backend import SceneLimit
        backend = self.solver.local.backend
        limit = SceneLimit(self.solver.local.scene,backend.kin,backend.mink)
        self.e.set_static_position('box',(center+[.15,0,0]).tolist())
        limit.sync()
        q = backend.configuration.q.copy()
        q[backend.kin.qidx] = middle
        backend.configuration.update(q)
        bound = limit.compute_qp_inequalities(backend.configuration,1.).h
        np.testing.assert_allclose(bound,limit.compute_qp_inequalities(backend.configuration,.01).h)
        active = np.flatnonzero(np.isfinite(bound) & (bound>0))
        self.assertGreater(len(active),0)
        for i in active:
            a,b = limit.limit.geom_id_pairs[i]
            gap = mujoco.mj_geomDistance(limit.configuration.model,limit.configuration.data,a,b,.05,None)
            self.assertAlmostEqual(bound[i],.5*(gap-limit.limit.minimum_distance_from_collisions))
        self.e.set_static_position('box',center.tolist())
        self.assertTrue(self.solver.solve(target)['path_scene_collision']['pairs'])
        result = self.execute([target,self.home])
        if result['reason']:
            self.assertIn(result['reason'],('segment intersects scene geometry','IK outside waypoint tolerance'))
            self.assertEqual(self.e.step_count,0)
        else:
            self.assertTrue(all(row['reached'] and not row['collisions'] for row in result['waypoints']))

    def test_continuous_three_waypoints(self):
        from ars.world.robots.joint_profile import limits
        hz = self.e.config.control_hz
        self.e.step(hz)
        kin = self.solver.local
        start = np.array(kin.problem.home)
        points = []
        for offset in (.06,.12,.18):
            q = start.copy()
            q[0] += offset
            points.append(kin.read_kinematics('robot_fk',dict(q=q.tolist()))['pose'])

        q_rows, ctrl_rows = [], []
        index = self.solver.binding.actuators[self.solver.description['actuators'][0]]
        def record():
            q_rows.append(next(iter(kin.measured_joints().values())))
            ctrl_rows.append(float(self.e.control.mujoco.ctrl.numpy()[index]))
        record()
        for point in points:
            solved = self.solver.solve(point)
            self.e.robots.set_actuator_controls('arm', solved['inputs'])
            for _ in range(60):
                self.e.step()
                record()
        old = np.abs(np.diff(q_rows))*hz
        self.e.reset()
        self.e.step(hz)
        q_rows.clear()
        ctrl_rows.clear()
        record()
        self.tools.bridge.state.return_value = {'generation':self.e.generation}
        self.service.step_sample = record
        speed = .00065
        result = asyncio.run(self.tools.ars_robot_waypoints('arm',[dict(pose=p,speed=speed) for p in points]))
        self.assertIsNone(result['reason'],result)
        self.assertTrue(all(row['reached'] for row in result['waypoints']),result)
        new = np.abs(np.diff(q_rows))*hz
        def uninterrupted(v):
            active = np.flatnonzero(v >= .1*v.max())
            return v[active[0]:active[-1]+1].min() >= .1*v.max()
        self.assertFalse(uninterrupted(old))
        self.assertTrue(uninterrupted(new))
        _, acceleration = limits(hz,self.solver.binding,kin.problem.actuators,[speed]*len(start))
        actual = np.diff(ctrl_rows,2)*hz**2
        self.assertLessEqual(abs(actual).max(),acceleration[0]*hz**2 + 1e-3)
        self.assertLessEqual(abs(np.diff(new)).max()*hz,acceleration[0]*hz**2 + 1e-3)
        profile = ['fraction,before_rad_s,after_rad_s']
        for f in np.linspace(0,1,21):
            profile.append(f'{f:.2f},{old[round(f*(len(old)-1))]:.6f},{new[round(f*(len(new)-1))]:.6f}')
        (self.run_dir/'waypoint-speed.csv').write_text('\n'.join(profile)+'\n',encoding='utf8')

    def test_five_waypoint_summary(self):
        result = self.execute([self.home]*5)
        self.assertIsNone(result['reason'], result)
        self.assertEqual(len(result['waypoints']),5)
        self.assertTrue(all(row['reached'] for row in result['waypoints']))
        self.assertLess(len(json.dumps(result).encode()), 2048)
