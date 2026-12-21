"""RK4 with ball and free joints is fourth-order accurate since MuJoCo 4.0 (earlier releases integrated their
orientations at lower order). A body spinning near its major axis with no gravity: halving the step must divide the
orientation error after 1 s by ~16 (2^4), where a second-order orientation update gives 4.

Engine: MuJoCo C (float64) and MuJoCo-Warp, free and ball joints, steps 40, 20 and 10 ms.
ARS: a free box in a mujoco_integrator='rk4' scene on cpu and cuda:0, steps 40 and 20 ms; ARS's float32 state limits
the error floor to ~1e-5, which the 20 ms error (~5e-5) stays above."""
from pathlib import Path
import os
import tempfile
import unittest

import mujoco
import numpy as np
import warp as wp

from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.geometry import Box
from ars.world.scene.compiler import compile_scene

SPIN = np.array([1., 20., .5])   # rad/s, close to the box's major axis (y: the shortest side)
BODIES = """<mujoco><option gravity="0 0 0" integrator="RK4" timestep="{dt}"/><worldbody>
<body pos="0 0 1"><freejoint/><geom type="box" size=".15 .025 .075" mass="1"/></body>
<body pos="1 0 1"><joint type="ball"/><geom type="box" size=".15 .025 .075" pos=".1 .02 0" mass="1"/></body>
</worldbody></mujoco>"""
FREE, BALL = slice(3, 7), slice(7, 11)


def angle_error(a, b):
    return min(np.abs(a - b).max(), np.abs(a + b).max())   # q and -q are one orientation


def engine(dt, device=None):
    model = mujoco.MjModel.from_xml_string(BODIES.format(dt=dt))
    data = mujoco.MjData(model)
    data.qvel[3:6] = data.qvel[6:9] = SPIN
    steps = round(1 / dt)
    if device is None:
        for _ in range(steps):
            mujoco.mj_step(model, data)
        return data.qpos.copy()
    import mujoco_warp
    with wp.ScopedDevice(device):
        m, d = mujoco_warp.put_model(model), mujoco_warp.put_data(model, data)
        for _ in range(steps):
            mujoco_warp.step(m, d)
        return d.qpos.numpy()[0].astype(np.float64)


def ars(control_hz, device):
    config = SceneConfig(bodies=(Box('box', (0, 0, 1), (.3, .05, .15)),), solver='mujoco', gravity=0.,
                         control_hz=control_hz, substeps=2, mujoco_integrator='rk4')
    with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
        execution = compile_scene(config, device=device, use_cuda_graph=False, cache=Path(tmp))
        try:
            assert execution.solver.mj_model.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4
            qd = execution.state_0.joint_qd.numpy()
            qd[3:6] = SPIN   # Newton free joint: linear, then angular velocity
            execution.state_0.joint_qd.assign(qd)
            for _ in range(round(control_hz)):
                execution.step()
            return execution.state_0.joint_q.numpy()[3:7].astype(np.float64)
        finally:
            execution.close()


class RK4Rotation(unittest.TestCase):
    def order(self, errors):
        ratios = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]
        for ratio in ratios:
            self.assertGreater(ratio, 12, f'errors {errors}: not fourth order')
        return ratios

    def check_engine(self, device):
        reference = engine(.000625)
        for joint in (FREE, BALL):
            with self.subTest(joint=joint, device=device):
                self.order([angle_error(engine(dt, device)[joint], reference[joint]) for dt in (.04, .02, .01)])

    def check_ars(self, device):
        reference = ars(400, device)   # 1.25 ms steps
        errors = [angle_error(ars(hz, device), reference) for hz in (12.5, 25)]   # 40 and 20 ms steps
        self.order(errors)
        self.assertLess(errors[1], 1e-4)

    def test_cpu(self):
        self.check_engine(None)
        self.check_ars('cpu')

    @unittest.skipUnless(wp.get_cuda_device_count(), 'CUDA unavailable')
    def test_cuda(self):
        self.check_engine('cuda:0')
        self.check_ars('cuda:0')


if __name__ == '__main__':
    unittest.main()
