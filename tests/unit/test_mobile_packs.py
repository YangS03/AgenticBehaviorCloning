from pathlib import Path
import unittest

import mujoco
import numpy as np


PACKS = Path(__file__).resolve().parents[2]/'content/robots/mobile_bases'


class MobileGeometryTests(unittest.TestCase):
    def test_kobuki_shell_sits_above_wheels(self):
        for slug in ("kobuki-small-battery", "interbotix-locobot-kobuki"):
            with self.subTest(pack=slug):
                model = mujoco.MjModel.from_xml_path(str(PACKS/slug/slug/'model.xml'))
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)
                mesh = model.mesh("main_body").id
                geom = next(i for i in range(model.ngeom) if model.geom_dataid[i] == mesh and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH)
                start = model.mesh_vertadr[mesh]
                points = model.mesh_vert[start:start + model.mesh_vertnum[mesh]] @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
                self.assertGreater(points[:, 2].min(), 0)
                self.assertLess(points[:, 2].max(), .13)
                np.testing.assert_allclose(np.ptp(points[:, :2], axis=0), [.35, .35], atol=.005)
