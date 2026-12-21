import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

from ars.world.assets.collision import convex, fidelity
from ars.world.assets.build import pack


def cup():
    """One closed surface: a 5 mm wall of radius 40 mm, 90 mm tall, on a 6 mm floor."""
    profile = np.array([[0, -0.045], [0.04, -0.045], [0.04, 0.045], [0.035, 0.045], [0.035, -0.039], [0, -0.039]])
    return trimesh.creation.revolve(profile, sections=64)


class VesselFidelity(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))

    def tearDown(self):
        shutil.rmtree(self.temp, ignore_errors=True)

    def test_cup_collision_follows_its_walls(self):
        import mujoco
        staged = self.temp / 'staged'
        staged.mkdir()
        (staged / 'cup.obj').write_text(convex.obj_text(cup()), encoding='ascii')
        with patch.dict(os.environ, {'ARS_CACHE_ROOT': str(self.temp / 'cache')}):
            report = pack.build(self.temp / 'out', 'cup', {'kind': 'mesh', 'dir': str(staged)})
        record = json.loads((self.temp / 'out/cup.collision-fidelity.json').read_text(encoding='utf-8'))
        first = record['attempts'][0]
        self.assertEqual(first['strategy'], 'hulls')
        self.assertGreater(first['deviation_m'], record['target_m'])  # one hull fills the cavity
        self.assertLessEqual(record['deviation_m'], record['target_m'], record['attempts'])
        self.assertLessEqual(record['seconds'], fidelity.TIME_CAP_S + 60)
        self.assertEqual(report['collision']['pieces'], record['pieces'])
        model = mujoco.MjModel.from_xml_path(str(self.temp / 'out' / report['entry']))
        self.assertEqual(int((model.geom_group == 3).sum()), record['pieces'])


if __name__ == '__main__':
    unittest.main()
