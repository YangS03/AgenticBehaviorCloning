"""CPU sweep, hold and contact-only grasp through the generic playtest."""
import os
from pathlib import Path
import unittest

import mujoco
import numpy as np

from ars.base.records.artifacts import RunContext
from ars.app.evaluation.robots.playtest import Rig, run
from ars.base.contracts.robots.playtest_config import read_config
from ars.world.robots.parts.playtest.scenarios import grasp_one

ROOT = Path(__file__).resolve().parents[2]


class RobotPlaytest(unittest.TestCase):
    def test_dex1_thin_plate(self):
        pack = ROOT / 'content/robots/assemblies/unitree-z1-dex1'
        config = read_config(pack / 'playtest.json')
        config['table_height'] = .09
        config['table_half_width_m'] = .06
        plate = dict(shape='box', size_m=[.04, .008, .006], mass_kg=.01)
        context = RunContext.create(task_id='dex1-plate', candidate_commit='0' * 40)
        with Rig(pack / 'manifest.json', config, context.temporary / 'plate',
                 os.environ.get('ARS_TEST_DEVICE', 'cpu'), obj=plate, render=False) as rig:
            jaws = {i for i, name in enumerate(rig.names) if 'Dex1_finger_link' in name}
            normals = {}

            def sample(data, _force):
                if rig.phase != 'close':
                    return
                normals.update(dict.fromkeys(jaws, 0.))
                for i, contact in enumerate(data.contact):
                    pair = rig.m.geom_bodyid[contact.geom]
                    if rig.body in pair:
                        for jaw in jaws.intersection(pair):
                            wrench = np.zeros(6)
                            mujoco.mj_contactForce(rig.m, data, i, wrench)
                            normals[jaw] += wrench[0]

            rig.sample_callback = sample
            grasp_one(rig)
            self.assertEqual(len(normals), 2)
            self.assertGreater(min(normals.values()), 0., normals)

    def test_cpu_physics(self):
        context = RunContext.create(task_id='test-robot-playtest', candidate_commit='0' * 40)
        result = run(ROOT / 'content/robots/assemblies/franka-panda-robotiq-2f85/manifest.json',
                     context.temporary / 'playtest', device='cpu', scenarios=['sweep', 'hold', 'grasp'], render=False)
        self.assertEqual(set(result['scenarios']), {'sweep', 'hold', 'grasp'})
        self.assertTrue(result['passed'], {name: metric['passed'] for name, metric in result['scenarios'].items()})


if __name__ == '__main__':
    unittest.main()
