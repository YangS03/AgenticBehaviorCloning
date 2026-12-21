"""SceneConfig.cloth_uipc: parsing, round trip and the combinations it refuses (no libuipc needed)."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ars.base.contracts.scene.cloth_uipc import ClothUipcConfig
from ars.base.contracts.scene.config import SceneConfig

CLOTH = dict(name='towel', position=[0, 0, .8], size=[.4, .4], cells=[8, 8])


def scene(**extra):
    return {**dict(schema_version=1, bodies=[], solver='mujoco',
                   cloth_uipc=dict(cloths=[CLOTH], colliders=[dict(body='table/table', friction=.4)])), **extra}


class ClothUipcConfigTest(unittest.TestCase):
    def test_proxy_noise_requires_clearance(self):
        import numpy as np
        from ars.world.physics.backends.uipc.readout import outside_bounds
        pose, extent = np.eye(4), np.full(3, .1)
        def outside(z):
            point = np.array([0., 0., z])
            return outside_bounds(pose, extent, point, point, .003)
        self.assertTrue(outside(.2))
        self.assertFalse(outside(.102))
        limit = extent[2] + .003
        for z in (-limit, limit):
            self.assertFalse(outside(z))
            self.assertTrue(outside(np.nextafter(z, np.copysign(np.inf, z))))

    def test_round_trip(self):
        config = SceneConfig.from_dict(scene())
        self.assertIsInstance(config.cloth_uipc, ClothUipcConfig)
        self.assertEqual(config.cloth_uipc.tolerance, 'tight')
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))), config)
        self.assertEqual(config.to_dict()['cloth_uipc']['colliders'][0]['friction'], .4)

    def test_every_cloth_kind_has_a_render_shell(self):
        # A hooped disk has a radius and no size: rendering its scene raised a TypeError.
        from ars.world.physics.backends.uipc.cloth import cloth_local
        from ars.world.physics.core.render_export import _cloth_shells
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'sheet.npz'
            np.savez(path, vertices=np.array([[0., 0., 0.], [.1, 0., 0.], [.1, .1, 0.], [0., .1, 0.]]),
                     faces=np.array([[0, 1, 2], [0, 2, 3]]))
            surface = dict(root=str(path.parent.resolve()), path=path.name, license='CC0-1.0',
                           sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            config = SceneConfig.from_dict({**scene(), 'cloth_uipc': dict(cloths=[
                CLOTH, dict(name='disk', position=[0, 0, .8], radius=.04, edge=.003, hoop='world', pierce_force=.3),
                dict(name='mesh', position=[0, 0, .9], surface=surface),
                dict(kind='bag', name='bag', position=[.5, 0., .1])])})
            shells = _cloth_shells(SimpleNamespace(config=config))
            counts = [len(cloth_local(cloth)[0]) for cloth in config.cloth_uipc.cloths[:3]]
        self.assertEqual([name for name, _, _ in shells], ['towel', 'disk', 'mesh', 'bag'])
        self.assertEqual([len(rest) for _, rest, _ in shells[:3]], counts)

    def test_refusals(self):
        bad = [
            (scene(solver='vbd'), 'mujoco solver'),
            ({**scene(), 'cloth_uipc': dict(cloths=[], colliders=[])}, 'at least one cloth'),
            ({**scene(), 'cloth_uipc': dict(cloths=[CLOTH], tolerance='loose')}, 'tolerance'),
            ({**scene(), 'cloth_uipc': dict(cloths=[{**CLOTH, 'cells': [8, 0]}])}, 'cells'),
            ({**scene(), 'cloth_uipc': dict(cloths=[CLOTH, CLOTH])}, 'duplicate cloth'),
            ({**scene(), 'cloth_uipc': dict(cloths=[{**CLOTH, 'pinned': [0]}])}, 'pinned'),
        ]
        for data, message in bad:
            with self.subTest(message):
                with self.assertRaisesRegex(ValueError, message):
                    SceneConfig.from_dict(data)


    def test_sets_fixed_sets_and_auto_colliders(self):
        cloth = {**CLOTH, 'sets': [{'name': 'hem', 'indices': [0, 1, 2]},
                                   {'name': 'strip', 'axis': 0, 'lower': 0., 'upper': .05}],
                 'fixed_sets': ['hem']}
        raw = {**scene(), 'cloth_uipc': dict(cloths=[cloth], auto_colliders=True, collider_friction=.6)}
        config = SceneConfig.from_dict(raw)
        self.assertTrue(config.cloth_uipc.auto_colliders)
        default_cfg = SceneConfig.from_dict({**scene(), 'cloth_uipc': dict(cloths=[CLOTH])})
        self.assertTrue(default_cfg.cloth_uipc.auto_colliders)
        opt_out = SceneConfig.from_dict({**scene(), 'cloth_uipc': dict(cloths=[CLOTH], auto_colliders=False)})
        self.assertFalse(opt_out.cloth_uipc.auto_colliders)
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(opt_out.to_dict()))), opt_out)
        self.assertAlmostEqual(config.cloth_uipc.collider_friction, .6)
        self.assertEqual([s.name for s in config.cloth_uipc.cloths[0].sets], ['hem', 'strip'])
        self.assertEqual(config.cloth_uipc.cloths[0].fixed_sets, ('hem',))
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))), config)
        for bad_data, msg in [
            ({**scene(), 'cloth_uipc': dict(cloths=[{**CLOTH, 'fixed_sets': ['missing']}])}, 'fixed_sets'),
            ({**scene(), 'cloth_uipc': dict(cloths=[{**CLOTH, 'sets': [{'name': 'a', 'indices': [0]},
                                                                       {'name': 'a', 'indices': [1]}]}])}, 'duplicate'),
            ({**scene(), 'cloth_uipc': dict(cloths=[CLOTH], auto_colliders='yes')}, 'auto_colliders'),
            ({**scene(), 'cloth_uipc': dict(cloths=[CLOTH], collider_friction=-.1)}, 'collider_friction'),
        ]:
            with self.subTest(msg=msg):
                with self.assertRaisesRegex(ValueError, msg):
                    SceneConfig.from_dict(bad_data)


    def test_particles_coexistence_and_liquid_shell(self):
        milk = dict(name='milk', material='milk', fill=dict(volume_ml=80., region=[[0., 0., .1], [.1, .1, .2]]))
        water = dict(name='water', material='water', fill=dict(volume_ml=80., region=[[0., 0., .1], [.1, .1, .2]]))
        sand = dict(name='sand', material='sand', fill=dict(volume_ml=50., region=[[.2, 0., .1], [.3, .1, .2]]))
        bag = dict(kind='bag', name='bag', position=[.5, 0., .1], handles='drawstring')
        cargo = dict(name='box', position=[.5, 0., .15], half_extents=[.03, .03, .03], radius=.005, mass=.1, color=[.8, .4, .2])
        film = dict(name='lid', host_body='world', position=[.5, 0., .2], size=[.1, .1])
        rind = dict(name='orange', position=[.5, 0., .1], radius=.04, height=.08)

        # General coexistence (no implicit LiquidShell): milk + surface_fluid + drawstring bag + cargo
        cfg = SceneConfig.from_dict(scene(
            particles=[milk],
            particle_options=dict(
                coupling='two_way',
                surface_fluids=[dict(name='latte', container='cup', initial_ml=40.)],
            ),
            cloth_uipc=dict(cloths=[bag], cargo=[cargo], tolerance='tight'),
        ))
        self.assertIsNone(cfg.cloth_uipc.liquid_shell)
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))), cfg)

        # MPM granular + cloth_uipc bag/film/rind, and composite PBF + MPM + cloth_uipc
        for extra_uipc, parts in [
            (dict(cloths=[bag], cargo=[cargo]), [sand]),
            (dict(films=[film]), [sand]),
            (dict(rind=rind), [milk, sand]),
            (dict(cloths=[CLOTH, bag], liquid_shell='bag'), [water]),
            (dict(cloths=[CLOTH, bag], liquid_shell='bag'), [milk, sand]),
        ]:
            c = SceneConfig.from_dict(scene(particles=parts, cloth_uipc=extra_uipc))
            self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(c.to_dict()))), c)

        # Physically meaningless combinations must still be rejected
        filled = dict(name='beanbag', material='filled_shell', fill=dict(size=[.3, .3, .2], position=[0., 0., .1]))
        needle = dict(name='needle', position=[0., 0., .9])
        bad = [
            (scene(particles=[water], cloth_uipc=dict(cloths=[CLOTH], liquid_shell='missing')), 'unknown cloth'),
            (scene(cloth_uipc=dict(cloths=[CLOTH], liquid_shell='towel')), 'PBF liquid'),
            (scene(particles=[sand], cloth_uipc=dict(cloths=[CLOTH], liquid_shell='towel')), 'PBF liquid'),
            (scene(particles=[water], cloth_uipc=dict(cloths=[CLOTH], needles=[needle], liquid_shell='towel')), 'needles'),
            (scene(particles=[filled], particle_options=dict(coupling='two_way'), cloth_uipc=dict(cloths=[CLOTH])), 'filled_shell'),
            (scene(particles=[milk], cloth_uipc=dict(cloths=[CLOTH]), fba={}), 'fba'),
            (scene(bodies=[dict(name='b', half_extents=[.05, .05, .05], density=1000., position=[0, 0, .05])], cloth_uipc=dict(cloths=[CLOTH]), one_way={}, cloths=[dict(name='c', position=[0, 0, .5], size=[.1, .1], cells=[4, 4], areal_density=.2, particle_radius=.002, tri_ke=100., tri_ka=100., tri_kd=.1, edge_ke=1., edge_kd=.01)]), 'Newton cloth'),
        ]
        for data, message in bad:
            with self.subTest(message):
                with self.assertRaisesRegex(ValueError, message):
                    SceneConfig.from_dict(data)


if __name__ == '__main__':
    unittest.main()
