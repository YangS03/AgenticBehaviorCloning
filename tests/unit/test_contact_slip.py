"""Contact slip velocities (probes.contact_slip) against MuJoCo's own contact sensor (linvel / angvel).

The MuJoCo-Warp case uploads the MuJoCo C state (put_data carries contacts, cvel and subtree_com) and runs only the
slip kernel: no MuJoCo-Warp pipeline is compiled, so the test stays short on a cold kernel cache."""
import unittest
from types import SimpleNamespace

import mujoco
import numpy as np
import warp as wp

from ars.world.physics.probes.contact_slip import UnsupportedSlip, relative_velocities

BOXES = '''<mujoco><worldbody><geom name="floor" type="plane" size="1 1 .1"/>
<body name="box" pos="0 0 .049" euler="0 0 20"><freejoint/><geom name="box" type="box" size=".05 .04 .05"/></body>
<body name="top" pos=".01 0 .127"><freejoint/><geom name="top" type="box" size=".03 .03 .03"/></body></worldbody>
<sensor><contact geom1="floor" geom2="box" data="linvel angvel" num="1"/>
<contact geom1="box" geom2="top" data="linvel angvel" num="1"/></sensor></mujoco>'''
FLEX = '''<mujoco><worldbody><geom name="floor" type="plane" size="1 1 .1"/>
<flexcomp name="sheet" type="grid" count="3 3 1" spacing=".05 .05 .05" pos="0 0 .002" dim="2" mass=".1">
<contact condim="3" selfcollide="none"/></flexcomp></worldbody></mujoco>'''


def _moving(xml):
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.qvel[:] = np.random.default_rng(0).uniform(-1, 1, m.nv)
    mujoco.mj_forward(m, d)
    return m, d


class ContactSlip(unittest.TestCase):
    def check(self, d, linear, angular):
        # The sensor reports one contact of each pair (num=1): match it against every contact of that pair.
        frames = np.asarray(d.contact.frame[:d.ncon]).reshape(-1, 3, 3)
        for sensor, pair in enumerate(((0, 1), (1, 2))):
            expected = np.asarray(d.sensordata[6 * sensor:6 * sensor + 6])
            errors = [np.abs(np.concatenate([f @ linear[i], f @ angular[i]]) - expected).max()
                      for i, f in enumerate(frames) if tuple(d.contact.geom[i]) == pair]
            self.assertTrue(errors)
            self.assertLess(min(errors), 1e-4, (pair, errors))

    def test_cpu(self):
        m, d = _moving(BOXES)
        self.assertGreaterEqual(d.ncon, 2)
        linear, angular = relative_velocities(SimpleNamespace(use_mujoco_cpu=True, mj_model=m, mj_data=d), d.ncon)
        self.assertEqual(linear.shape, (d.ncon, 3))
        self.check(d, linear, angular)
        fm, fd = _moving(FLEX)
        self.assertGreater(fd.ncon, 0)
        with self.assertRaises(UnsupportedSlip):
            relative_velocities(SimpleNamespace(use_mujoco_cpu=True, mj_model=fm, mj_data=fd), fd.ncon)

    @unittest.skipUnless(wp.get_cuda_device_count() > 0, 'CUDA unavailable')
    def test_cuda(self):
        import mujoco_warp as mjw
        m, d = _moving(BOXES)
        device = wp.get_device('cuda:0')
        with wp.ScopedDevice(device):
            mm, md = mjw.put_model(m), mjw.put_data(m, d, nconmax=64, njmax=256)
        rigid = SimpleNamespace(use_mujoco_cpu=False, mjw_model=mm, mjw_data=md, model=SimpleNamespace(device=device))
        self.assertEqual(int(md.nacon.numpy()[0]), d.ncon)
        linear, angular = relative_velocities(rigid, d.ncon)
        self.check(d, linear, angular)
        # A flex contact (geom -1) in a model with flexes is refused before the kernel runs.
        geom = md.contact.geom.numpy()
        geom[0] = (-1, 0)
        md.contact.geom.assign(geom)
        rigid.mjw_model = SimpleNamespace(nflex=1, geom_bodyid=mm.geom_bodyid, body_rootid=mm.body_rootid)
        with self.assertRaises(UnsupportedSlip):
            relative_velocities(rigid, d.ncon)


if __name__ == '__main__':
    unittest.main()
