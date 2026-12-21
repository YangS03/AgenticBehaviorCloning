"""Unit tests for stains/wiping coexistence with cloth_uipc and PBF liquids (contract, color map, rendering)."""
import unittest
from types import SimpleNamespace

import numpy as np

from ars.base.contracts.render.scene import RenderShape
from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.surfaces import LIQUID_DEFAULTS, resolve_surfaces
from ars.world.assets.geometry.tessellate import tessellate
from ars.world.physics.effects.common.wiping.contamination import SurfaceField
from ars.world.render.stains import StainTexture, carried_stains


class SurfaceLiquidsContractTests(unittest.TestCase):
    def _base_surface(self, **extra):
        return {"name": "counter", "shape": "board", "tools": [], **extra}

    def test_omitted_or_empty_liquids_leaves_surface_byte_identical(self):
        plain = resolve_surfaces([self._base_surface()])[0]
        empty = resolve_surfaces([self._base_surface(liquids=[])])[0]
        self.assertNotIn("liquids", plain)
        self.assertEqual(plain, empty)

    def test_deposit_and_rinse_defaults(self):
        surf = resolve_surfaces([self._base_surface(liquids=[
            {"particle": "milk", "mode": "deposit"},
            {"particle": "water", "mode": "rinse"},
        ])])[0]
        dep, rin = surf["liquids"]
        self.assertEqual(dep["mode"], "deposit")
        self.assertEqual(dep["rate"], LIQUID_DEFAULTS["deposit"]["rate"])
        self.assertEqual(dep["radius"], LIQUID_DEFAULTS["deposit"]["radius"])
        self.assertEqual(dep["max_level"], 1.0)
        self.assertNotIn("color", dep)  # material colour resolved at compile time unless overridden
        self.assertEqual(rin["mode"], "rinse")
        self.assertEqual(rin["min_speed"], LIQUID_DEFAULTS["rinse"]["min_speed"])
        self.assertNotIn("max_level", rin)

    def test_validation_rejects_invalid_liquid_specs(self):
        with self.assertRaises(ValueError):
            resolve_surfaces([self._base_surface(liquids=[{"particle": "water", "mode": "soak"}])])
        with self.assertRaises(ValueError):
            resolve_surfaces([self._base_surface(liquids=[{"particle": "water", "mode": "rinse", "max_level": 0.5}])])
        with self.assertRaises(ValueError):
            resolve_surfaces([self._base_surface(liquids=[{"particle": "milk", "mode": "deposit", "max_level": 1.5}])])
        with self.assertRaises(ValueError):
            resolve_surfaces([self._base_surface(liquids=[{"particle": "milk", "mode": "deposit", "color": [1.2, 0.0, 0.0]}])])
        with self.assertRaises(ValueError):
            resolve_surfaces([self._base_surface(
                polish={"roughness": [0.8, 0.2]},
                liquids=[{"particle": "water", "mode": "rinse"}],
            )])

    def test_scene_config_checks_liquid_particle_reference(self):
        raw = {
            "schema_version": 1, "solver": "mujoco", "bodies": [],
            "statics": [{"name": "board", "kind": "box", "position": [0, 0, 0.01], "half_extents": [0.2, 0.2, 0.01]}],
            "particles": [{"name": "milk", "material": "milk",
                           "fill": {"region": [[-0.02, -0.02, 0.03], [0.02, 0.02, 0.06]], "volume_ml": 10.0}}],
            "contaminated_surfaces": [{
                "name": "counter", "shape": "board", "mask": 0.0, "tools": [],
                "liquids": [{"particle": "coffee", "mode": "deposit"}],
            }],
        }
        with self.assertRaises(ValueError):
            SceneConfig.from_dict(raw)


class DepositColorMapAndRenderTests(unittest.TestCase):
    def _quad_field(self, **spec):
        verts = np.array([[0., 0., 0.], [.2, 0., 0.], [.2, .2, 0.], [0., .2, 0.]])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        uv = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
        return SurfaceField(spec, verts, faces, uv)

    def test_clean_depositable_field_tracks_remaining_and_color_map(self):
        plain = self._quad_field(name="plain", mask=0.0)
        self.assertFalse(plain.has_color_map)
        self.assertIsNone(plain.color_map)
        self.assertEqual(plain.remaining(), 0.0)

        dep = self._quad_field(name="dep", mask=0.0, liquids=[{"particle": "milk", "mode": "deposit"}])
        self.assertTrue(dep.has_color_map)
        self.assertGreater(len(dep.wipe_atlas.indices), 0)
        self.assertEqual(dep.remaining(), 0.0)

        mask = np.zeros_like(dep.initial)
        color = dep.color_map.copy()
        n = mask.shape[0]
        mask[:n // 2, :] = 1.0
        color[:n // 2, :] = np.array([0.945, 0.910, 0.845], dtype=np.float32)
        dep.restore(mask, color=color)
        self.assertAlmostEqual(dep.remaining(), 0.5, places=2)
        self.assertGreater(dep.stained_area(), 0.015)

        albedo = np.full((*mask.shape, 3), 0.3, dtype=np.float64)
        tex = StainTexture(dep, albedo)
        self.assertTrue(tex.bake())
        # Top of image is highest v (clean, albedo 0.3); bottom of image is low v (stained milk).
        stained_px = tex.image[-2, 2].astype(float) / 255.0
        clean_px = tex.image[2, 2].astype(float) / 255.0
        self.assertGreater(stained_px.mean(), clean_px.mean() + 0.25)

        # Updating color without changing mask must re-bake.
        color[:n // 2, :] = np.array([0.12, 0.05, 0.02], dtype=np.float32)
        dep.restore(mask, color=color)
        self.assertTrue(tex.bake())
        coffee_px = tex.image[-2, 2].astype(float) / 255.0
        self.assertLess(coffee_px.mean(), clean_px.mean() - 0.15)

        dep.reset_color()
        np.testing.assert_allclose(dep.color_map[0, 0], np.array([0.16, 0.06, 0.02], dtype=np.float32), atol=1e-5)

    def test_carried_stain_propagates_deposited_color_map(self):
        half = (.2, .1, .02)
        vertices, faces = tessellate('BOX', half)
        top = [[-half[0], -half[1], half[2] - .001], [half[0], half[1], half[2] + .001]]
        collider = SurfaceField(
            dict(name='top', region=top, mask=0.0, color=[.16, .06, .02],
                 liquids=[{'particle': 'milk', 'mode': 'deposit'}]),
            vertices, faces,
        )
        mask = np.where((collider.area > 0) & (collider.xyz[..., 2] > half[2] - 1e-4), 1.0, 0.0).astype(np.float32)
        color = np.broadcast_to(np.array([0.945, 0.910, 0.845], dtype=np.float32), (*mask.shape, 3)).copy()
        collider.restore(mask, color=color)
        identity = [0., 0., 0., 0., 0., 0., 1.]
        shapes = (
            RenderShape(0, 'BOX', 0, identity, list(half), [.6, .6, .6], True, True, False, False, 'top/visual'),
            RenderShape(1, 'BOX', 0, identity, list(half), [.6, .6, .6], False, False, False, True, 'top/collider'),
        )
        carried, lost = carried_stains(SimpleNamespace(shapes=shapes, meshes={}), {1: collider}, [shapes[0]])
        self.assertEqual((sorted(carried), lost), ([0], []))
        cm = carried[0].color_map
        self.assertIsNotNone(cm)
        top_vis = (carried[0].area > 0) & (carried[0].xyz[..., 2] > half[2] - 1e-4)
        np.testing.assert_allclose(cm[top_vis].mean(axis=0), [0.945, 0.910, 0.845], atol=1e-2)

    def test_particle_lifecycle_contracts_and_byte_identical_defaults(self):
        from ars.base.contracts.scene.config import SceneConfig
        from ars.base.contracts.scene.particles import ParticleSink
        from ars.base.contracts.scene.surfaces import resolve_surfaces
        base_raw = {
            'schema_version': 1, 'solver': 'mujoco', 'bodies': [],
            'statics': [{'name': 'board', 'kind': 'box', 'position': [0, 0, .01], 'half_extents': [.2, .2, .01]}],
            'particles': [{'name': 'water', 'material': 'water', 'fill': {'volume_ml': 2.0, 'region': [[-.02, -.02, .03], [.02, .02, .06]]}}],
        }
        cfg_plain = SceneConfig.from_dict(base_raw)
        d_plain = cfg_plain.to_dict()
        self.assertNotIn('max_age_s', d_plain['particles'][0])
        self.assertNotIn('particle_options', d_plain)

        # With sinks and max_age_s
        lc_raw = {
            **base_raw,
            'particles': [{**base_raw['particles'][0], 'max_age_s': 2.5}],
            'particle_options': {
                'sinks': [
                    {'name': 'drain', 'kind': 'drain', 'region': [[-.05, -.05, 0.0], [.05, .05, .02]]},
                    {'name': 'towel_sink', 'kind': 'absorb', 'body': 'towel', 'capacity_ml': 3.5, 'rate': 6.0},
                ],
            },
        }
        cfg_lc = SceneConfig.from_dict(lc_raw)
        self.assertEqual(cfg_lc.particles[0].max_age_s, 2.5)
        self.assertEqual(len(cfg_lc.particle_options.sinks), 2)
        self.assertEqual(cfg_lc.particle_options.sinks[1].capacity_ml, 3.5)

        # Invalid sinks rejected
        with self.assertRaises(ValueError):
            ParticleSink(name='bad', kind='invalid', region=((0, 0, 0), (1, 1, 1)))
        with self.assertRaises(ValueError):
            ParticleSink(name='empty', kind='drain')
        with self.assertRaises(ValueError):
            SceneConfig.from_dict({
                **base_raw,
                'particle_options': {'sinks': [
                    {'name': 'dup', 'kind': 'drain', 'region': [[0, 0, 0], [.1, .1, .1]]},
                    {'name': 'dup', 'kind': 'drain', 'region': [[0, 0, 0], [.1, .1, .1]]},
                ]},
            })

        # Surface absorbency defaults and polish rejection
        plain_surf = resolve_surfaces([{'name': 's', 'shape': 'board/s', 'tools': []}])[0]
        self.assertNotIn('absorbency', plain_surf)
        self.assertNotIn('liquids', plain_surf)
        wood_surf = resolve_surfaces([{
            'name': 'wood', 'shape': 'board/s', 'tools': [], 'absorbency': 0.8,
            'liquids': [{'particle': 'water', 'mode': 'deposit'}],
        }])[0]
        self.assertTrue(wood_surf['liquids'][0]['consume'])
        self.assertAlmostEqual(wood_surf['liquids'][0]['absorbency'], 0.8)
        with self.assertRaises(ValueError):
            resolve_surfaces([{'name': 'p', 'shape': 'board/s', 'tools': [], 'polish': {'roughness': [.6, .1]}, 'absorbency': .2}])

    def test_liquid_volume_lifecycle_goals_and_inactive_particle_filtering(self):
        from ars.base.contracts.scene.config import SceneConfig
        from ars.base.tasks.definition import Goal, liquid_containers
        from ars.base.tasks.goals import GoalEvaluator
        from ars.base.tasks.particle_goals import particle_points

        scene = SceneConfig.from_dict({
            'schema_version': 1, 'solver': 'mujoco', 'bodies': [],
            'statics': [{'name': 'board', 'kind': 'box', 'position': [0, 0, .01], 'half_extents': [.2, .2, .01]}],
            'particles': [{'name': 'coffee', 'material': 'milk', 'max_age_s': 5.0,
                           'fill': {'volume_ml': 3.0, 'region': [[-.02, -.02, .03], [.02, .02, .06]]}}],
            'particle_options': {'sinks': [{'name': 'towel_sink', 'kind': 'absorb', 'body': 'towel', 'capacity_ml': 2.0}]},
        })
        ctrs = liquid_containers(scene, 'coffee')
        for expected in ('@active', '@emitted', '@absorbed', '@absorbed_stain', '@evaporated', '@drained',
                         'towel_sink', '@absorbed:towel_sink', '@absorbed:towel'):
            self.assertIn(expected, ctrs)

        g_towel = Goal.parse({'kind': 'liquid_volume', 'subject': 'coffee', 'container': '@absorbed:towel', 'lower': 1.0, 'upper': 5.0})
        g_stain = Goal.parse({'kind': 'liquid_volume', 'subject': 'coffee', 'container': '@absorbed_stain', 'lower': 0.5, 'upper': 5.0})
        sample = {
            'particle_regions': {
                'coffee': {
                    'active': 2,
                    'volumes_ml': {'@absorbed:towel': 1.4, '@absorbed_stain': 0.8, '@active': 0.8},
                },
            },
            'particle_spans': [{'name': 'coffee', 'start': 0, 'end': 3}],
            'particle_q': [[0.1, 0.2, 0.05], [0.0, 0.0, -50.0], [0.2, 0.2, 0.05]],
            'particle_flags': [1, 0, 1],
        }
        self.assertTrue(GoalEvaluator(g_towel)(sample).success)
        self.assertTrue(GoalEvaluator(g_stain)(sample).success)
        pts = particle_points(sample, 'coffee')
        self.assertEqual(len(pts), 2)
        self.assertTrue(all(pt[2] > 0.0 for pt in pts))


if __name__ == '__main__':
    unittest.main()
