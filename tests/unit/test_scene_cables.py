"""Scene cables: parsing, the MuJoCo row rules (base.contracts.solvers) and the preflight refusals."""
import json
import unittest
from types import SimpleNamespace

from ars.base.contracts import solvers

from ars.base.contracts.scene.config import SceneConfig

CABLE = dict(name='cable', start=[0., 0., 1.], direction=[2., 0., 0.], length=.6, segments=30, radius=.005,
             mass=.05, young=2e7)

BOX = dict(bodies=[dict(name='box', position=[0, 0, 1], half_extents=[.1, .1, .1])])


def scene(cable=None, **fields):
    return {**dict(schema_version=1, bodies=[], solver='mujoco', mujoco_integrator='discrete',
                   cables=[{**CABLE, **(cable or {})}]), **fields}


class Cables(unittest.TestCase):
    def test_parse_and_rest_points(self):
        config = SceneConfig.from_dict(scene(dict(anchors=['start'])))
        cable, = config.cables
        points = cable.points()
        self.assertEqual(len(points), 31)
        self.assertAlmostEqual(points[-1][0], .6)
        self.assertEqual(cable.anchors, ('start',))
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))), config)

    def test_invalid_cables(self):
        for change, message in ((dict(segments=1), 'at least 2'), (dict(segments=2.), 'at least 2'),
                                (dict(direction=[0, 0, 0]), 'nonzero'), (dict(radius=.02), 'diameter'),
                                (dict(young=0), 'young'), (dict(anchors=['middle']), 'anchors'),
                                (dict(anchors=['end', 'end']), 'anchors'), (dict(twist=1.), 'twist')):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                SceneConfig.from_dict(scene(change))

    def test_mujoco_row_rules(self):
        for fields, message in ((dict(solver='xpbd'), 'cables require solver mujoco'),
                                (dict(mujoco_integrator='implicitfast'), "require mujoco_integrator 'discrete'"),
                                ({**BOX, 'cables': []}, "'discrete' is qualified for scenes with cables only")):
            with self.subTest(fields=list(fields)), self.assertRaisesRegex(ValueError, message):
                SceneConfig.from_dict(scene(**fields))
        with self.assertRaisesRegex(ValueError, 'combine only with MuJoCo rigid'):
            solvers.check_cables(SimpleNamespace(cables=(1,), rods=(1,), mujoco_integrator='discrete'))
        solvers.check_cables(SceneConfig.from_dict(scene(**BOX)))

    def test_scene_without_cables_keeps_its_dict(self):
        self.assertNotIn('cables', SceneConfig.from_dict(dict(schema_version=1, solver='mujoco', **BOX)).to_dict())

    def test_preflight_admits_checkpoints(self):
        # Cable vertex state is native particle state (world.physics.effects.mujoco.cables, pinned in
        # solvers.mujoco.checkpoint) and the cut history has its own provider (world.physics.effects.common.cutting.cables): the
        # preflight raises no issue, cut or uncut, and leaves the decision to the built ledger
        # (tests/integration/test_cable_cutting.py restores across a cut bit-identically).
        from ars.base.contracts.checkpoint import assess_configuration
        for cable in (None, dict(cut_force_n=2., cutters=[['blade_a', 'blade_b']])):
            config = SceneConfig.from_dict(scene(cable))
            result = assess_configuration(config, device='cpu', use_cuda_graph=False, num_worlds=None)
            self.assertEqual(result['issues'], [], cable)
            self.assertEqual(result['state'], 'REQUIRES_BUILT_LEDGER', cable)

    def test_preflight_blocks_worlds(self):
        from ars.base.contracts.checkpoint import CheckpointMode
        from ars.world.physics.core.registry import check_combination
        config = SceneConfig.from_dict(scene())
        with self.assertRaisesRegex(ValueError, 'deformable Fleet not validated'):
            check_combination(config, 2, CheckpointMode.parse(False), False, device='cpu')


if __name__ == '__main__':
    unittest.main()
