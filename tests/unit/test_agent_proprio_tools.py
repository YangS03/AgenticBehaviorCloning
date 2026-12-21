"""Robot proprioception tools on a scripted worker: ars_joint_torques, the post-action summary attached to ars_step,
and the `joint_torques` read command contract."""
import json
import unittest

from ars.front.agent_terminal.tools.core import ArsTools, WorkerBridge
from ars.base.contracts.protocol.commands import Command
from ars.app.runtime.session.commands import INTERVAL_KEEPING, UNRECORDED_READS


def readout(available=True):
    if not available:
        return {'schema': 'ars.joint-torques.v1', 'available': False, 'reason': "joint torques need the MuJoCo solver; this scene uses 'xpbd'"}
    joints = {'joint2': dict(q=.45, qd=0., tau=-87., unit='N*m', limits=[-1.76, 1.76]),
              'finger': dict(q=.04, qd=0., tau=1.5, unit='N', limits=[0., .04])}
    actuators = {'a2': dict(ctrl=.6, force=-87., length=.45, joints=['joint2'], forcerange=[-87., 87.], force_saturated=True,
                            ctrlrange=[-1.76, 1.76], ctrl_at_limit=False, setpoint=.6, error=.15),
                 'grip': dict(ctrl=255., force=1.5, length=.04, joints=['finger'], ctrlrange=[0., 255.], ctrl_at_limit=True,
                              setpoint=.04, error=0.)}
    return {'schema': 'ars.joint-torques.v1', 'available': True, 'generation': 3, 'step': 16, 'time_s': .16, 'source': 'mujoco',
            'sample': 'last physics substep (before its integration)', 'units': {'tau': 'N*m (hinge) / N (slide)'},
            'current': 'not modelled', 'robots': {'arm': dict(joints=joints, actuators=actuators)}}


class ProprioBridge(WorkerBridge):
    """Scripted worker: the published state, the `joint_torques` read and one scripted step write."""
    def __init__(self, goal=None, available=True):
        super().__init__(None, self.page)
        self.goal, self.available, self.reads, self.writes = goal, available, [], []
        self.step, self.joint_q = 11, [.5, .04, .2]

    async def state(self):
        return dict(generation=3, step=self.step, time_s=self.step / 100, body_names=['arm/link0/hand'],
                    body_q=[[0, 1, .5, 0, 0, 0, 1]], tcp_goals={'arm': self.goal} if self.goal else {}, joint_q=list(self.joint_q),
                    model_robots=[dict(instance='arm', coordinates={'joint2': 0, 'finger': 1}, inputs={'a2': .6, 'grip': 255.})])

    def manifest(self):
        return {'robots': [dict(instance='arm', tcp='default', mount_pose=[0, 0, 0, 0, 0, 0, 1], body_index=0, local_pose=[0, 0, .1, 0, 0, 0, 1])]}

    async def read(self, kind, command=None, payload=None):
        self.reads.append((kind, command['name'], command['payload'], command['generation']))
        return {'status': 'APPLIED', 'recording': 'NOT_RECORDED', 'data': readout(self.available)}

    async def page(self, cmd):
        # The lease holder's page (the write itself is scripted in `write`).
        return {'status': 'APPLIED'}

    async def write(self, cmd):
        # A scripted step: joint2 moves, the finger and the third coordinate (another entity) move less than eps or not at all.
        self.writes.append(cmd['name'])
        self.step += cmd['payload']['count']
        self.joint_q = [.45, .0401, .3]
        return {'status': 'APPLIED', 'data': {'step': self.step}}


class ProprioToolTests(unittest.IsolatedAsyncioTestCase):
    async def call(self, tools, name, arguments=None):
        text, failed = await tools.call(name, arguments or {})
        return (text if failed else json.loads(text)), failed

    def tools(self, **kwargs):
        asked = []

        async def ask(*args):
            asked.append(args)
            return True
        bridge = ProprioBridge(**kwargs)
        return ArsTools(bridge, ask), bridge, asked

    async def test_joint_torques_is_a_read_with_tcp_feedback(self):
        self.assertFalse(ArsTools.is_write('ars_joint_torques'))
        goal = dict(pose=[0, 1, .5, 0, 0, 0, 1], status='ok', position_error_m=1e-6, orientation_error_rad=0., inputs={'a2': .6})
        tools, bridge, asked = self.tools(goal=goal)
        out, failed = await self.call(tools, 'ars_joint_torques', {'instance': 'arm'})
        self.assertFalse(failed, out)
        self.assertEqual((asked, bridge.reads), ([], [('command', 'joint_torques', {}, 3)]))
        self.assertEqual((out['step'], out['source'], out['current']), (16, 'mujoco', 'not modelled'))
        proprio = out['proprio']
        self.assertEqual(set(proprio), {'joints', 'actuators', 'tcp'})
        self.assertEqual(proprio['joints']['joint2']['tau'], -87.)
        self.assertTrue(proprio['actuators']['a2']['force_saturated'])
        (tcp,) = proprio['tcp']
        # Achieved = hand pose (0, 1, .5) composed with the local (0, 0, .1): 0.1 m above the goal, same orientation.
        self.assertEqual(tcp['achieved'][:3], [0, 1, .6])
        self.assertAlmostEqual(tcp['position_error_m'], .1, places=6)
        self.assertAlmostEqual(tcp['orientation_error_rad'], 0., places=6)
        self.assertEqual(tcp['ik']['status'], 'ok')

    async def test_unknown_instance_and_unavailable_solver(self):
        tools, _, _ = self.tools()
        text, failed = await self.call(tools, 'ars_joint_torques', {'instance': 'cab'})
        self.assertTrue(failed)
        self.assertIn('unknown robot instance', text)
        out, _ = await self.call(tools, 'ars_joint_torques', {'instance': 'arm'})
        self.assertIsNone(out['proprio']['tcp'][0]['goal'])
        tools, _, _ = self.tools(available=False)
        text, failed = await self.call(tools, 'ars_joint_torques', {'instance': 'arm'})
        self.assertTrue(failed)
        self.assertIn('need the MuJoCo solver', text)

    async def test_step_reports_its_result(self):
        tools, bridge, asked = self.tools(goal=dict(pose=[0, 1, .5, 0, 0, 0, 1], status='ok'))
        out, failed = await self.call(tools, 'ars_step', {'count': 5})
        self.assertFalse(failed, out)
        self.assertEqual((bridge.writes, len(asked), out['status']), (['step'], 1, 'APPLIED'))
        result = out['result']
        self.assertEqual(set(result), {'step', 'time_s', 'steps_advanced', 'proprio'})
        self.assertEqual((result['step'], result['steps_advanced']), (16, 5))
        arm = result['proprio']['arm']
        # Measured q next to the commanded ctrl and servo setpoints; only joint2 moved by more than eps (before, after).
        self.assertEqual((arm['q'], arm['ctrl']), ({'joint2': .45, 'finger': .0401}, {'a2': .6, 'grip': 255.}))
        self.assertEqual(arm['changed'], {'joint2': [.5, .45]})
        self.assertEqual((arm['q_target'], arm['tracking_error']), ({'a2': .6, 'grip': .04}, {'a2': .15, 'grip': 0.}))
        # Torque at its limit only (a gripper commanded to its ctrl limit is not saturated).
        self.assertEqual((arm['saturated'], arm['tau']), (['a2'], {'joint2': -87., 'finger': 1.5}))
        self.assertAlmostEqual(arm['tcp'][0]['position_error_m'], .1, places=6)

    async def test_step_result_without_torque_readout(self):
        tools, _, _ = self.tools(available=False)
        out, failed = await self.call(tools, 'ars_step', {'count': 1})
        self.assertFalse(failed, out)
        result = out['result']
        self.assertIn('need the MuJoCo solver', result['torques_unavailable'])
        arm = result['proprio']['arm']
        self.assertEqual((arm['q']['joint2'], arm['changed']), (.45, {'joint2': [.5, .45]}))
        self.assertFalse({'q_target', 'tracking_error', 'tau'} & set(arm))

    def test_joint_torques_command_contract(self):
        value = dict(schema='ars.command.v1', request_id='r1', generation=0, name='joint_torques', payload={})
        self.assertEqual(Command.from_dict(value).payload, {})
        with self.assertRaises(ValueError):
            Command.from_dict(dict(value, payload={'instance': 'arm'}))
        # Not recorded, and a read during playback never closes the playback interval.
        self.assertIn('joint_torques', UNRECORDED_READS)
        self.assertIn('joint_torques', INTERVAL_KEEPING)


if __name__ == '__main__':
    unittest.main()
