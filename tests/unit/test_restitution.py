"""Restitution field: contract, fingerprint, registry refusal and the MuJoCo solref mapping."""
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

from ars.base.contracts import solvers
from ars.base.contracts.scene.config import SceneConfig
from ars.world.physics.core.assembly import default_contact_solref, restitution_solref

BOX = {'name': 'ball', 'position': [0., 0., .1], 'half_extents': [.05, .05, .05]}
PACKS = Path(Path.cwd().anchor, 'ars-fixture-packs')  # resolved pack paths are absolute; never read here
OBJECT = {'name': 'mug', 'pack': str(PACKS / 'mug' / 'manifest.json'), 'pack_sha256': '1' * 64, 'source_root': str(PACKS)}


def scene(**fields):
    return {'schema_version': 1, 'solver': 'mujoco', 'bodies': [BOX], **fields}


class RestitutionContract(unittest.TestCase):
    def test_absent_field_keeps_the_fingerprint(self):
        plain = SceneConfig.from_dict(scene(objects=[OBJECT]))
        self.assertEqual(plain.restitution, ())
        self.assertNotIn('restitution', plain.to_dict()['bodies'][0])
        self.assertNotIn('restitution', plain.to_dict()['objects'][0])
        bouncy = SceneConfig.from_dict(scene(bodies=[{**BOX, 'restitution': .7}], objects=[{**OBJECT, 'restitution': 1}]))
        self.assertEqual(bouncy.restitution, ('ball', 'mug'))
        self.assertEqual((bouncy.bodies[0].restitution, bouncy.objects[0].restitution), (.7, 1.))
        self.assertNotEqual(plain.sha256, bouncy.sha256)

    def test_range_owner_and_solver_are_checked(self):
        for value in (-.1, 1.5, True, 'high'):
            with self.assertRaises(ValueError):
                SceneConfig.from_dict(scene(bodies=[{**BOX, 'restitution': value}]))
        with self.assertRaisesRegex(ValueError, 'not to model robots'):
            SceneConfig.from_dict(scene(model_robots=[{**OBJECT, 'name': 'arm', 'restitution': .5}]))
        with self.assertRaisesRegex(ValueError, 'restitution: solver xpbd'):
            SceneConfig.from_dict(scene(solver='xpbd', bodies=[{**BOX, 'restitution': .5}]))
        self.assertIn('restitution', solvers.MUJOCO.features)


class RestitutionSolref(unittest.TestCase):
    CONFIG = SimpleNamespace(control_hz=50., substeps=4)

    def test_zero_is_the_default_contact_and_damping_gives_the_cor(self):
        timeconst, dampratio = default_contact_solref(self.CONFIG)
        stiffness, damping = (-v for v in restitution_solref(0., self.CONFIG))
        omega = 1. / (timeconst * dampratio)  # MuJoCo (timeconst, dampratio): natural frequency 1 / (timeconst dampratio)
        self.assertAlmostEqual(stiffness, omega * omega)
        self.assertAlmostEqual(damping, 2. * dampratio * omega)
        for e in (.1, .5, .9, 1.):
            k, b = (-v for v in restitution_solref(e, self.CONFIG))
            zeta = b / (2. * math.sqrt(k))
            self.assertAlmostEqual(math.sqrt(k), omega)  # restitution changes the damping only
            self.assertAlmostEqual(math.exp(-math.pi * zeta / math.sqrt(1. - zeta * zeta)), e)


if __name__ == '__main__':
    unittest.main()
