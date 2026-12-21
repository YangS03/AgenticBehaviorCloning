# SPDX-License-Identifier: Apache-2.0
"""Fleet physics operations used by the shared OmniReset families."""
import numpy as np

from ars.app.learning.init_state.omnireset import _pose


class FleetResetWorld:
    def step(self, steps):
        self.e.step(steps)

    def joint_positions(self):
        return self.e.snapshot()['joint_q']

    def command_gripper(self, controls):
        self.e.robots.set_actuator_controls(self.tcp['instance'], controls)

    def body_geometry(self, body):
        from ars.world.physics.probes.inspection import body_geometry
        return body_geometry(self.e, [body])[body]

    def gripper_facts(self):
        """Open aperture (m), TCP-frame closing axis and open finger coordinates, measured with the gripper commanded open."""
        cached = getattr(self, '_omnireset_gripper', None)
        if cached is not None:
            return cached
        if self.board is not None:
            self.board.nominal_pose()
        self.e.reset()
        self.e.robots.set_actuator_controls(self.tcp['instance'], self.open)
        self.e.step(100)
        poses = self.body_q()
        tips = (self.tcp.get('tips') or {}).get('gripper')
        if tips:
            points = [_pose(poses[t['body_index']])[1].apply(t['local_pose'][:3]) + poses[t['body_index']][:3] for t in tips.values()]
        else:
            points = [_pose(poses[f['body_index']])[1].apply(f['point']) + poses[f['body_index']][:3]
                      for f in self.tcp['gripper']['fingers']]
        a, b = max(((a, b) for a in points for b in points), key=lambda ab: np.linalg.norm(ab[0] - ab[1]))
        tcp_position, tcp_rotation = _pose(self.tcp_pose())
        closing = tcp_rotation.inv().apply(b - a)
        closing -= self.approach * np.dot(closing, self.approach)
        finger_q = sorted(set(self.binding.coordinates.values()) - set(self.arm_q))
        open_q = np.asarray(self.e.snapshot()['joint_q'], float)[finger_q]
        self._omnireset_gripper = facts = dict(aperture=float(np.linalg.norm(b - a)), closing=closing / np.linalg.norm(closing),
                                                  finger_q=finger_q, open_q=open_q)
        return facts
