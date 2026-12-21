"""KUKA iiwa 14 joint-7 drive with a light hand: the servo settles and stays within the data-sheet speed.

Plain MuJoCo on CPU at 60 Hz control and 4 substeps. The arm carries 0.9 kg; almost no inertia is about the joint-7
axis, so the motor inertia in the pack is what the joint-7 servo works against.
"""
from pathlib import Path
import unittest

import mujoco
import numpy as np
from ars.base.records.artifacts import RunContext
from ars.world.robots.joint_profile import limits, transit_profile, transit_sample
from ars.world.robots.manager import actuator_limits
from ars.world.robots.parts.compose import prepare_pack

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / 'content/robots/arms/kuka-iiwa-14'
HZ, SUBSTEPS, J7 = 60, 4, 6


class IiwaDrive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ctx = RunContext.create(task_id='kuka-iiwa-drive', candidate_commit='0' * 40)
        bundle = prepare_pack(PACK, source_root=ROOT / 'third_party/mujoco_menagerie', cache_root=ctx.cache, reference_assets=True)
        spec = mujoco.MjSpec.from_file(str(bundle.xml))
        spec.option.timestep = 1 / HZ / SUBSTEPS
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.gravity = [0, 0, 0]
        hand = spec.body('link7').add_body(name='light_hand', pos=spec.site('attachment_site').pos)
        hand.explicitinertial, hand.mass, hand.ipos, hand.inertia = True, .9, [0, 0, .08], [.0025, .0025, .0014]
        cls.model, cls.binding = spec.compile(), bundle.ir
        cls.rated = np.array([actuator_limits(PACK / 'manifest.json')[f'actuator{i + 1}']['max_speed']['value'] for i in range(7)])

    def follow(self, offsets):
        """command joint 7 = home + offset, one per control tick; joint-7 speed per substep and the final error."""
        m = self.model; d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0)
        home = d.qpos.copy(); d.ctrl[:] = home[:7]; speed = []
        for offset in offsets:
            d.ctrl[J7] = home[J7] + offset
            for _ in range(SUBSTEPS): mujoco.mj_step(m, d); speed.append(abs(d.qvel[J7]))
        return np.array(speed), abs(d.qpos[J7] - home[J7] - offsets[-1])

    def test_step(self):
        for step in (.02, .1, .3):
            with self.subTest(step_rad=step):
                speed, error = self.follow([step] * 2 * HZ)
                self.assertLess(speed.max(), self.rated[J7])
                self.assertLess(speed[-SUBSTEPS * HZ // 2:].max(), 1e-3)
                self.assertLess(error, 1e-4)

    def test_ramp(self):
        for rate in (.5, 1., 2.):
            with self.subTest(rate_rad_s=rate):
                speed, error = self.follow([min(1., rate * (t + 1) / HZ) for t in range(4 * HZ)])
                self.assertLess(speed.max(), rate * 1.05)
                self.assertLess(error, 1e-4)

    def test_full_speed_move(self):
        """The setpoint profile cruises exactly at the declared limit; the servo may pass it by 2 %."""
        (speed,), (accel,) = limits(HZ, self.binding, ['actuator7'])
        profile = transit_profile(0., 1., 0., speed, accel, 0)
        measured, error = self.follow([transit_sample(profile, 1., t + 1) for t in range(3 * HZ)])
        self.assertGreater(measured.max(), .98 * self.rated[J7])
        self.assertLess(measured.max(), 1.02 * self.rated[J7])
        self.assertLess(error, 1e-4)


if __name__ == '__main__':
    unittest.main()
