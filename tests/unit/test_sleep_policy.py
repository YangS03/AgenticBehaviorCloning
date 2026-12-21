from types import SimpleNamespace as NS
import unittest

import newton
from newton.solvers import SolverMuJoCo
import warp as wp

from ars.world.physics.backends.mujoco.sleep import policies
from ars.world.physics.core.assembly import sleep_driven


class SleepPolicyTest(unittest.TestCase):
    def test_support_and_driven_roots(self):
        labels = ['arm/base', 'arm/link', 'pad', 'falling', 'motor', 'host', 'cup']
        def ints(values):
            return wp.array(values, dtype=wp.int32, device='cpu')
        joint = newton.JointType
        model = NS(body_count=len(labels), body_label=labels, device='cpu', mujoco=NS(),
                   joint_child=ints(list(range(7))), joint_parent=ints([-1, 0] + [-1]*5),
                   joint_type=ints([joint.FIXED, joint.REVOLUTE] + [joint.FREE]*5))
        boxes = [NS(name=name, quaternion=(0., 0., 0., 1.), half_extents=(1., 1., 1.),
                    position=(0., 0., 2. if name == 'falling' else 1.)) for name in labels[2:]]
        config = NS(robots=[NS(name='arm')], model_robots=[], bodies=boxes, statics=[],
                    implicit_ground=True, ground_height=0., fba_coupling=None, host=None,
                    behavior=NS(drives=[NS(joint='motor/slide')], constraints=[], mechanisms=[]),
                    cloth_uipc=NS(colliders=[], films=[NS(host_body='host')]),
                    particles=[NS(fill=NS(container='cup'))], particle_options=NS(containers=[]))
        driven = sleep_driven(model, config)   # the composition root names the driven roots
        self.assertEqual(driven, {'arm', 'motor', 'host', 'cup'})
        policies(model, config, driven)
        p = SolverMuJoCo.SleepPolicy
        self.assertEqual(model.mujoco.sleep_policy.numpy().tolist(),
                         [p.AUTO, p.NEVER, p.INIT, p.AUTO, p.NEVER, p.NEVER, p.NEVER])
