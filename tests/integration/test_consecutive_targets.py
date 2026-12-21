import asyncio
import unittest
from unittest.mock import AsyncMock, Mock

import numpy as np

from ars.front.agent_terminal.tools.core import ArsTools
from ars.world.robots.tcp import TcpSolver, pose
import test_guarded_motion


class ConsecutiveTargets(unittest.TestCase):
    fixture = test_guarded_motion.GuardedMotion.fixture

    def test_short_targets(self):
        rail = """<mujoco model="neutral"><option gravity="0 0 0"/><worldbody><body name="base">
          <geom name="base_geom" type="sphere" size=".01" mass="2"/><body name="slider" pos="0 0 .5">
          <joint name="j" type="slide" axis="1 0 0" range="-2 .2" damping="2"/>
          <geom name="pad" type="sphere" size=".01" mass=".1"/><site name="tool"/></body></body></worldbody>
          <actuator><position name="a" joint="j" kp="2000" kv="26" ctrlrange="-2 .2"/></actuator>
          <keyframe><key name="home" qpos="0" ctrl="0"/></keyframe></mujoco>"""
        e, service, controller, connection, _ = self.fixture(slide_xml=rail)
        solver = TcpSolver(e, 'arm')
        start = pose(e, solver.description)
        bridge = AsyncMock()
        bridge.state.side_effect = e.snapshot
        bridge.manifest = Mock(return_value=dict(robots=[solver.description]))
        bridge.write.side_effect = lambda cmd: controller.dispatch(connection, dict(kind='command', command=cmd))
        bridge.read.side_effect = lambda kind, cmd: controller.dispatch(connection, dict(kind=kind, command=cmd))
        tools = ArsTools.__new__(ArsTools)
        tools.bridge, tools.active_steps, tools.ask = bridge, {}, AsyncMock(return_value=True)
        samples = [start[0]]
        service.step_sample = lambda: samples.append(pose(e, solver.description)[0])
        for i in range(1, 162):
            target = [start[0] - .012*i, *start[1:3]]
            receipt = asyncio.run(tools.ars_tcp_target('arm', target, start[3:], steps=22))
            self.assertEqual(receipt['steps']['status'], 'APPLIED')
        speed = np.diff(samples) * e.config.control_hz
        moving = False
        cycles = 0
        for v in abs(speed):
            if v > .05:moving = True
            elif moving and v < .005:
                cycles += 1
                moving = False
        peak_accel = max(abs(np.diff(speed))) * e.config.control_hz
        print(f'cycles={cycles} rest={np.mean(abs(speed)<.005):.4f} '
              f'p50/p90/max mm/s={np.percentile(abs(speed)*1000,[50,90,100])} accel={peak_accel:.3f}')
        self.assertGreater(max(abs(speed)), .05)
        self.assertEqual(cycles, 0)
        self.assertLessEqual(peak_accel, 1/.05)
        self.assertFalse(receipt['settled'])
        self.assertAlmostEqual(receipt['joint_velocity']['j'], e.snapshot()['joint_qd'][solver.binding.dofs['j']])
        boundary = len(samples)
        self.assertEqual(e.step_count,161*22)
        service.advance_steps(100)
        self.assertGreaterEqual(min(samples[boundary:]),target[0]-.001)
        self.assertLessEqual(max(abs(np.diff(samples,2)))*e.config.control_hz**2,1/.05)
        self.assertAlmostEqual(samples[-1], target[0], delta=.001)
        self.assertLess(abs(samples[-1]-samples[-2])*e.config.control_hz, .005)
