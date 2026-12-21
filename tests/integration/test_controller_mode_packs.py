"""Every control mode a pack of the library offers besides its default one runs at the step of most scenes (5 ms, MuJoCo C):
the model takes the gains of controller.json, and the robot follows a small target step and comes to rest."""
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from ars.base.contracts.robots import controller
from ars.world.robots.actuators.mode import driven
from ars.world.robots.library.catalog import pack_source_root
from ars.world.robots.manager import RobotManager

ROOT = Path(__file__).resolve().parents[2]
PACKS = ROOT / 'content/robots'


class LibraryModes(unittest.TestCase):
    def test_every_mode_holds_and_steps(self):
        checked = []
        with tempfile.TemporaryDirectory() as cache:
            for path in sorted(PACKS.glob('*/*/controller.json')):
                record, manifest = controller.load(path.parent), path.parent / 'manifest.json'
                if 'parts' in record or not any('kp' in mode for name, mode in record['modes'].items() if name != record['default_mode']):
                    continue        # a composed robot takes the modes of its parts
                manager = RobotManager(pack_source_root(manifest, menagerie=ROOT / 'third_party/mujoco_menagerie'), cache)
                joints = list(driven(mujoco.MjModel.from_xml_path(str(manager.prepare(manifest).xml))))
                for name in controller.selectable_modes(record, joints):
                    mode = controller.chosen_mode(record, joints, name)
                    if mode is None:
                        continue
                    with self.subTest(pack=path.parent.name, mode=name):
                        model = mujoco.MjModel.from_xml_path(str(manager.prepare(manifest, controller_mode=name).xml))
                        self.run_mode(model, mode['joints'])
                        checked.append((path.parent.name, name))
        self.assertIn(('franka-panda', 'policy_impedance'), checked)
        self.assertIn(('kuka-iiwa-14', 'position'), checked)

    def run_mode(self, model, rows):
        actuators = [driven(model)[j] for j in rows]
        gear = model.actuator_gear[actuators, 0]
        np.testing.assert_allclose(-model.actuator_biasprm[actuators, 1] * gear ** 2, [r['kp'] for r in rows.values()], rtol=1e-6)
        np.testing.assert_allclose(-model.actuator_biasprm[actuators, 2] * gear ** 2, [r['kd'] for r in rows.values()], rtol=1e-6)
        model.opt.timestep, model.opt.integrator = .005, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        data = mujoco.MjData(model)
        if model.nkey:
            mujoco.mj_resetDataKeyframe(model, data, 0)
        q, v = ([int(getattr(model.joint(j), f)[0]) for j in rows] for f in ('qposadr', 'dofadr'))
        target = data.qpos[q] + .01
        data.ctrl[actuators] = target * gear
        mujoco.mj_step(model, data, 2000)
        self.assertEqual(int(data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number), 0)
        self.assertLess(np.abs(data.qvel[v]).max(), .01)
        if all(r.get('holds_weight') for r in rows.values()):  # what is left is dry friction, or less than 1 mrad of a stiff servo
            error = np.abs(target - data.qpos[q])
            left = np.array([r['kp'] for r in rows.values()]) * error
            self.assertTrue(((left <= model.dof_frictionloss[v] * 1.05 + .1) | (error < 1e-3)).all(), left)


if __name__ == '__main__':
    unittest.main()
