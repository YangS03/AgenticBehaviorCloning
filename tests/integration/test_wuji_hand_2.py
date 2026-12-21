"""Check the library packs against the vendor's independent URDF representation."""
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from ars.world.robots.parts.compose import prepare_pack

ROOT = Path(__file__).resolve().parents[2]


class WujiHand2(unittest.TestCase):
    def test_models(self):
        for glove, side in ((g, s) for g in (False, True) for s in ('left', 'right')):
            with self.subTest(side=side, glove=glove), tempfile.TemporaryDirectory() as cache:
                pack = ROOT / 'content/robots/hands' / f'wuji-hand-2-{"glove-" * glove}{side}'
                part = json.loads((pack / 'part.json').read_text(encoding='utf-8'))
                properties = part['properties']
                self.assertEqual(properties['verified_timestep_s']['value'], .0025)
                source = pack / 'meshes/hand2/hand2_3/body/urdf' / f'{side}{"_with_glove" * glove}.urdf'
                vendor = ET.parse(source)
                prepared = prepare_pack(pack, cache_root=Path(cache), reference_assets=True)
                model = mujoco.MjModel.from_xml_path(str(prepared.xml))
                self.assertEqual((model.nq, model.nu, model.ntendon), (20, 20, 0))
                for joint in vendor.findall("joint[@type='revolute']"):
                    limits = joint.find('limit')
                    actual = model.joint(joint.get('name'))
                    np.testing.assert_allclose(actual.range, [float(limits.get(k)) for k in ('lower', 'upper')], atol=.001)
                    np.testing.assert_allclose(actual.axis, np.fromstring(joint.find('axis').get('xyz'), sep=' '))
                # The servo and the joint both carry the firmware torque ceiling, not the vendor MJCF forcerange.
                self.assertEqual(len(part['actuator_limits']), model.nu)
                for name, row in part['actuator_limits'].items():
                    ceiling = row['max_effort']['value']
                    np.testing.assert_allclose(model.actuator(name).forcerange, [-ceiling, ceiling])
                    np.testing.assert_allclose(model.jnt_actfrcrange[model.joint(row['joint']).id], [-ceiling, ceiling])
                    if name.endswith(('FFJ0', 'MFJ0', 'RFJ0')):
                        self.assertEqual(ceiling, .8272)
                        # The vendor's basic MIT_V2 scheme; the hand has no default gains and the MJCF's are softer.
                        self.assertAlmostEqual(model.actuator(name).gainprm[0], 4.103175, places=5)
                        self.assertAlmostEqual(-model.actuator(name).biasprm[2], .082063, places=5)
                self.assertAlmostEqual(model.body_mass.sum(), sum(float(m.get('value')) for m in vendor.findall('link/inertial/mass')), places=5)
                inertia = np.sort(model.body_inertia[model.body_mass > 0], axis=1)
                self.assertTrue(np.all(inertia[:, 0] > 0))
                self.assertTrue(np.all(inertia[:, 0] + inertia[:, 1] >= inertia[:, 2]))
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)
                self.assertFalse(any(c.dist < 0 for c in data.contact))
