"""ars.render-appearance.v2 / scene-recon.look.v2 contracts and the Nyx material adapter (stub SDK, no GPU)."""
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from ars.base.contracts.render.look import LOOK_SCHEMA, appearance_rules, normalize_look, scene_path, texture_paths
from ars.base.contracts.render.appearance import (DEFAULTS, TEXTURE_SLOTS, effective_material, material_for,
                                             uv_transform, validate_appearance)
from ars.world.render.nyx import materials as runtime_materials

REPO = Path(__file__).resolve().parents[2]
COPY = REPO / 'src/ars/agent_workflows_verified/scene_tools/rendering/nyx_material.py'


class _Names:
    def __getattr__(self, name):
        return name


class _Asset:
    def __init__(self):
        self.__dict__['props'] = []

    def set_properties(self, prop):
        self.props.append(prop)

    def state(self):
        return {k: v for k, v in self.__dict__.items()}


def stub_sdk():
    """Just enough of gs_nyx.nyx_py_sdk for nyx_material: enums as names, vectors as tuples."""
    return SimpleNamespace(MaterialAsset=_Asset, EMaterialProperty=_Names(), EMaterialSidedness=_Names(),
                           EMaterialClipping=_Names(), EMaterialOpacity=_Names(), float3=lambda *v: tuple(v),
                           float4=lambda *v: tuple(v))


def nyx(material, mode='FastPathTracer', exposure_ev=0., module=runtime_materials):
    asset, notes = module.nyx_material(stub_sdk(), {**DEFAULTS, 'base_color': (.5, .5, .5), **material}, mode=mode,
                                       exposure_ev=exposure_ev)
    return asset.state(), notes


class AppearanceV2(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        for name in ('wood.png', 'orm.png', 'n.png', 'sky.hdr'):
            (self.dir / name).write_bytes(b'x')

    def test_glob_warns_when_it_reaches_into_an_instance(self):
        rule = {"shapes": "sink_*", "metallic": 1.}
        profile = {"materials": [rule]}
        self.assertIs(material_for(profile, "sink_basin"), rule)
        with self.assertWarnsRegex(UserWarning, "sink_.*sink_arm"):
            self.assertIs(material_for(profile, "sink_arm/wrist/mesh"), rule)

    def test_nyx_factory_uses_registry_environment(self):
        from unittest.mock import patch
        from ars.world.render.registry import renderers
        path = self.dir / "appearance.json"
        path.write_text(json.dumps({"schema": "ars.render-appearance.v2", "view": {"exposure_ev": -3}}))
        registry = renderers({"ARS_RENDER_APPEARANCE": str(path), "ARS_RENDER_OVRTX": "0"})
        with patch("ars.world.render.nyx.renderer.NyxStreamRenderer") as renderer:
            for name in ("nyx_fast", "nyx_reference"):
                registry[name].create(SimpleNamespace(), self.dir)
                self.assertEqual(renderer.call_args.kwargs["appearance"]["view"]["exposure_ev"], -3)

    def test_v2_rule_fields_and_view(self):
        p = validate_appearance({'schema': 'ars.render-appearance.v2', 'view': {'tone_mapper': 'Neutral', 'exposure_ev': -2},
                                 'lights': [{'type': 'point', 'position': [0, 0, 2], 'range': 5, 'color': [1, 1, 1], 'intensity_cd': 40}],
                                 'materials': [{'shapes': 'a/*', 'base_color': [.2, .3, .4], 'alpha': .5, 'alpha_mode': 'mask',
                                                'alpha_cutoff': .4, 'emission_color': [1, .5, 0], 'emission_strength': 2,
                                                'transmission': 1, 'ior': 1.45, 'clearcoat': .3, 'extensions': {'X_y': {'k': [1, 2]}},
                                                'base_color_texture': {'path': 'wood.png', 'transform': {'scale': [2, 2]}},
                                                'orm_texture': {'path': 'orm.png', 'transform': {'scale': [2, 2]}},
                                                'normal_texture': {'path': 'n.png', 'projection': 'mesh', 'texcoord': 0,
                                                                   'transform': {'scale': [2, 2]}}}]}, self.dir)
        self.assertEqual(p['view'], {'tone_mapper': 'Neutral', 'exposure_ev': -2.})
        self.assertEqual(p['lights'][0]['type'], 'point')
        rule = p['materials'][0]
        self.assertEqual(rule['base_color_texture'], {'path': str((self.dir / 'wood.png').resolve()), 'projection': 'mesh', 'texcoord': 0,
                                                      'transform': {'offset': (0., 0.), 'scale': (2., 2.), 'rotation_deg': 0.}})
        self.assertEqual((rule['alpha_mode'], rule['alpha_cutoff'], rule['ior']), ('mask', .4, 1.45))
        self.assertEqual(rule['extensions'], {'X_y': {'k': [1, 2]}})
        self.assertIs(material_for(p, 'a/b'), rule)

    def test_v2_rejections(self):
        base = {'schema': 'ars.render-appearance.v2'}
        cases = [{'environment': {'hdr': 'sky.hdr', 'tone_mapper': 'ACES_1_3'}},  # v2 keeps the tone mapper in view
                 {'view': {'exposure': 1}}, {'view': {'tone_mapper': 'Filmic'}},
                 {'materials': [{'shapes': '*', 'color': [1, 1, 1]}]},  # not a field (base_color)
                 {'materials': [{'shapes': '*', 'alpha_mode': 'cutout'}]},
                 {'materials': [{'shapes': '*', 'ior': .9}]},
                 {'materials': [{'shapes': '*', 'emission_strength': -1}]},
                 {'materials': [{'shapes': '*', 'base_color_texture': {'path': 'wood.png', 'texcoord': -1}}]},
                 {'materials': [{'shapes': '*', 'base_color_texture': {'path': 'wood.png', 'uv_set': 1}}]},
                 {'materials': [{'shapes': '*', 'extensions': {'x': float('nan')}}]},
                 # all slots of one material share one mapping
                 {'materials': [{'shapes': '*', 'base_color_texture': {'path': 'wood.png'},
                                 'orm_texture': {'path': 'orm.png', 'projection': 'planar_xy', 'size': [1, 1]}}]},
                 {'lights': [{'type': 'area'}]}]
        for change in cases:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_appearance({**base, **change}, self.dir)

    def test_v1_is_not_read(self):
        with self.assertRaisesRegex(ValueError, 'v1 is no longer read: write ars.render-appearance.v2'):
            validate_appearance({'schema': 'ars.render-appearance.v1', 'materials': [{'shapes': '*', 'color': [1, 1, 1]}]})

    def test_effective_material_order(self):
        mesh = {'base_color_texture': {'path': '/m.png', 'projection': 'mesh', 'texcoord': 0}}
        plain = effective_material(None, (.1, .2, .3, 1.))
        self.assertEqual({k: v for k, v in plain.items() if k != 'base_color'}, DEFAULTS)
        self.assertEqual(plain['base_color'], (.1, .2, .3))
        own = effective_material(None, (.1, .2, .3), mesh)
        self.assertEqual((own['base_color'], own['base_color_texture']), ((1., 1., 1.), mesh['base_color_texture']))
        ruled = effective_material({'shapes': '*', 'roughness': .2}, (.1, .2, .3), mesh)
        self.assertEqual((ruled['roughness'], ruled['base_color_texture']['path']), (.2, '/m.png'))
        planar = {'path': '/r.png', 'projection': 'planar_xy', 'size': (1., 1.), 'offset': (.5, .5)}
        replaced = effective_material({'shapes': '*', 'orm_texture': planar}, (.1, .2, .3), mesh)
        self.assertNotIn('base_color_texture', replaced)  # one mapping per material: the rule's textures win
        self.assertEqual(replaced['base_color'], (.1, .2, .3))
        self.assertNotIn('shapes', replaced)

    def test_uv_transform_matches_khr_texture_transform(self):
        t = {'offset': (.25, .5), 'scale': (2., 3.), 'rotation_deg': 30.}
        m = uv_transform(t)
        r = math.radians(30.)
        for u, v in ((0., 0.), (.3, .7), (1., 1.)):
            # glTF reference (v down): uv' = T * R * S * uv with R = [[c, s], [-s, c]]
            ug, vg = u, 1. - v
            c, s = math.cos(r), math.sin(r)
            ref = (c * 2. * ug + s * 3. * vg + .25, -s * 2. * ug + c * 3. * vg + .5)
            got = (m[0][0] * u + m[0][1] * v + m[0][2], m[1][0] * u + m[1][1] * v + m[1][2])
            self.assertAlmostEqual(got[0], ref[0])
            self.assertAlmostEqual(got[1], 1. - ref[1])
        self.assertEqual(uv_transform({}), ((1., -0., 0.), (-0., 1., 0.)))


class LookV2(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        (self.root / 'chair/textures').mkdir(parents=True)
        (self.root / 'chair/textures/wood_base_color.png').write_bytes(b'x')

    def look(self, **changes):
        value = {'schema': LOOK_SCHEMA, 'object': 'chair',
                 'materials': {'wood': {'source': 'glTF material 0', 'roughness': .7,
                                        'base_color_texture': {'path': 'chair/textures/wood_base_color.png', 'projection': 'mesh'}},
                               'steel': {'source': 'test', 'metallic': 1., 'base_color': [.6, .6, .6]}},
                 'assign': [{'geoms': 'chair_0_wood', 'material': 'wood'}, {'geoms': '*', 'material': 'steel'}]}
        value.update(changes)
        return value

    def test_normalize_and_rules(self):
        look = normalize_look(self.look(), 'chair', scene_root=self.root)
        wood = look['materials']['wood']
        self.assertEqual(wood['base_color_texture']['path'], 'chair/textures/wood_base_color.png')
        self.assertEqual(wood['base_color_texture']['file'], str((self.root / 'chair/textures/wood_base_color.png').resolve()))
        self.assertEqual(texture_paths(self.look()), ['chair/textures/wood_base_color.png'])
        rules = appearance_rules(look, 'chair/m[1]/worldbody/chair/', self.root)
        self.assertEqual([r['shapes'] for r in rules], ['chair/m[[]1]/worldbody/chair/chair_0_wood', 'chair/m[[]1]/worldbody/chair/*'])
        self.assertEqual(rules[0]['base_color_texture'], {'path': wood['base_color_texture']['file'], 'projection': 'mesh', 'texcoord': 0})
        self.assertNotIn('source', rules[0])
        profile = validate_appearance(json.loads(json.dumps({'schema': 'ars.render-appearance.v2', 'materials': rules})))
        self.assertEqual(material_for(profile, 'chair/m[1]/worldbody/chair/chair_0_wood')['roughness'], .7)
        self.assertEqual(material_for(profile, 'chair/m[1]/worldbody/chair/other')['metallic'], 1.)

    def test_scene_paths(self):
        self.assertEqual(scene_path('a/./b/../c.png', 'x'), 'a/c.png')
        for bad in ('a\\b.png', '/abs.png', 'C:/x.png', '../out.png', 'a/../../b.png', 'tex.tga', '', 'chair/textures/none.png'):
            with self.subTest(path=bad), self.assertRaises(ValueError):
                scene_path(bad, 'x', self.root)

    def test_rejections(self):
        cases = [dict(schema='scene-recon.look.v1'), dict(object='table'), dict(extra=1), dict(materials={}),
                 dict(materials={'m': {'roughness': .5}}),  # no source
                 dict(materials={'m': {'source': 's'}}, assign=[{'geoms': '*', 'material': 'm'}]),  # no field
                 dict(assign=[{'geoms': '*', 'material': 'wood'}]),  # steel unused
                 dict(assign=[{'geoms': '*', 'material': 'paint'}])]
        for change in cases:
            with self.subTest(change=change), self.assertRaises(ValueError):
                normalize_look(self.look(**change), 'chair', scene_root=self.root)


class NyxMaterial(unittest.TestCase):
    def test_factors_textures_and_always_set_emission(self):
        state, notes = nyx({'roughness': .3, 'metallic': 1., 'double_sided': True,
                            'base_color_texture': {'path': 'C:\\t\\a.png'}, 'orm_texture': {'path': '/t/orm.png'},
                            'normal_texture': {'path': '/t/n.png'}})
        self.assertEqual(notes, {})
        self.assertEqual(state['albedoColor'], (.5, .5, .5, 1.))
        self.assertEqual((state['perceptualRoughness'], state['metalness']), (.3, 1.))
        self.assertEqual(state['emission'], (0., 0., 0.))  # Nyx's unset emission factor is 1
        self.assertEqual((state['albedoTexture'], state['armTexture'], state['normalTexture']), ('C:/t/a.png', '/t/orm.png', '/t/n.png'))
        self.assertEqual(state['sidedness'], 'Double')
        self.assertNotIn('clipping', state)

    def test_emission_is_nit_and_bright_emitters_are_reported(self):
        state, notes = nyx({'emission_color': (1., .5, 0.), 'emission_strength': .001})
        self.assertEqual([round(c, 9) for c in state['emission']], [.683, .3415, 0.])
        self.assertEqual(notes, {})
        state, notes = nyx({'emission_color': (1., 1., 1.), 'emission_strength': 1.})
        self.assertEqual(state['emission'], (683., 683., 683.))
        self.assertIn('474x display white', notes['emission_strength'])
        self.assertEqual(nyx({'emission_color': (1., 1., 1.), 'emission_strength': 1.}, exposure_ev=None)[1], {})

    def test_mask_blend_glass_and_ignored_fields(self):
        state, notes = nyx({'alpha_mode': 'mask', 'alpha': .3, 'alpha_cutoff': .4})
        self.assertEqual((state['clipping'], state['cutOff'], state['albedoColor'][3]), ('On', .4, .3))
        self.assertEqual(notes, {})
        self.assertIn('alpha_mode', nyx({'alpha_mode': 'mask'}, mode='RefPathTracer')[1])
        state, notes = nyx({'alpha_mode': 'blend', 'alpha': .3})
        self.assertEqual(state['albedoColor'][3], 1.)
        self.assertIn('opaque', notes['alpha_mode'])
        state, notes = nyx({'transmission': 1., 'ior': 1.45, 'thickness': .01})
        self.assertEqual((state['opacity'], state['ior'], state['transmission'], state['thickness']), ('Transmissive', 1.45, 1., .01))
        self.assertEqual(set(notes), {'transmission', 'ior', 'thickness'})
        _, notes = nyx({'clearcoat': .5, 'sheen_color': (1., 0., 0.), 'specular': .5, 'occlusion_strength': .5,
                        'normal_texture': {'path': 'n.png'}, 'normal_scale': .5, 'extensions': {'X': {}}})
        self.assertEqual(set(notes), {'clearcoat', 'sheen_color', 'specular', 'occlusion_texture', 'normal_scale', 'extensions'})
        _, notes = nyx({'specular': 1., 'specular_color': (1., 1., 1.), 'clearcoat': 0., 'extensions': {}})
        self.assertEqual(notes, {})

    def test_anisotropy_sign(self):
        self.assertEqual(nyx({'anisotropy': .5})[0]['anisotropy'], .5)
        self.assertEqual(nyx({'anisotropy': .5, 'anisotropy_rotation_deg': 90.})[0]['anisotropy'], -.5)
        state, notes = nyx({'anisotropy': .5, 'anisotropy_rotation_deg': 30.})
        self.assertEqual(state['anisotropy'], .5)
        self.assertIn('anisotropy_rotation_deg', notes)

    def test_real2sim_copy_matches_runtime_adapter(self):
        spec = importlib.util.spec_from_file_location('r2s_nyx_material', COPY)
        copy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(copy)
        strip = lambda text: text.split('"""', 2)[2]  # the module docstrings differ on purpose
        self.assertEqual(strip(COPY.read_text(encoding='utf-8')),
                         strip(Path(runtime_materials.__file__).read_text(encoding='utf-8')))
        cases = [{}, {'alpha_mode': 'mask'}, {'transmission': .5, 'attenuation_color': (1., .5, .5)}, {'clearcoat': 1.},
                 {'emission_color': (1., 1., 1.), 'emission_strength': 5.}, {'anisotropy': 1., 'anisotropy_rotation_deg': 45.},
                 {slot: {'path': f'/{slot}.png'} for slot in TEXTURE_SLOTS}]
        for material in cases:
            for mode in ('FastPathTracer', 'RefPathTracer'):
                with self.subTest(material=material, mode=mode):
                    self.assertEqual(nyx(material, mode, None, copy), nyx(material, mode, None))


class ImplicitGroundLookTests(unittest.TestCase):
    def test_implicit_ground_look_loads_and_replaces_default_stage(self):
        import json
        import os
        import tempfile
        from types import SimpleNamespace
        from ars.base.contracts.render.appearance import compose_appearance, load_appearance, material_for
        from ars.base.contracts.render.look import scene_rules
        from ars.base.project.loading import load_project
        from ars.world.render.registry import DEFAULT_STAGE, stage_shapes

        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            root = Path(tmp)
            scene_json = root / 'scene.json'
            scene_json.write_text(json.dumps({'schema_version': 1, 'solver': 'mujoco', 'bodies': [{'name': 'b', 'position': [0., 0., 1.], 'half_extents': [.1, .1, .1]}]}), encoding='utf-8')
            base_cfg, _ = load_project(scene_json)
            self.assertTrue(base_cfg.implicit_ground)
            self.assertIsNone(base_cfg.looks)

            tex = root / 'evidence' / 'look' / 'tex' / 'ground' / 'oak.png'
            tex.parent.mkdir(parents=True)
            tex.write_bytes(b'\x89PNG\r\n\x1a\n')
            look_path = root / 'evidence' / 'look' / 'ground.json'
            look_path.write_text(json.dumps({
                'schema': 'scene-recon.look.v2', 'object': 'ground',
                'materials': {'floor': {
                    'base_color': [0.6, 0.5, 0.4], 'roughness': 0.7, 'source': 'frame 1',
                    'base_color_texture': {'path': 'evidence/look/tex/ground/oak.png', 'projection': 'planar_xy', 'size': [1.5, 1.5]}}},
                'assign': [{'geoms': '*', 'material': 'floor'}],
            }), encoding='utf-8')

            cfg, _ = load_project(scene_json)
            self.assertEqual(cfg.physics_sha256, base_cfg.physics_sha256)
            self.assertEqual(cfg.sha256, base_cfg.sha256)
            self.assertIn('ground', cfg.looks)

            rules = scene_rules(cfg.looks, ['ground', 'box/box/worldbody/box/g'])
            self.assertEqual(len(rules), 1)
            self.assertEqual(rules[0]['shapes'], 'ground')
            self.assertEqual(Path(rules[0]['base_color_texture']['path']), tex.resolve())

            stage = load_appearance(DEFAULT_STAGE)
            scene_stub = SimpleNamespace(visual_shapes=lambda: [SimpleNamespace(index=0, label='ground')])
            default_profile = compose_appearance(stage)
            self.assertIn(0, stage_shapes(scene_stub, default_profile))
            self.assertTrue(material_for(default_profile, 'ground')['base_color_texture']['path'].endswith('checker.png'))

            custom_profile = compose_appearance(stage, looks=rules)
            self.assertEqual(stage_shapes(scene_stub, custom_profile), frozenset())
            matched = material_for(custom_profile, 'ground')
            self.assertEqual(Path(matched['base_color_texture']['path']), tex.resolve())
            self.assertEqual(matched['roughness'], 0.7)

            # When implicit_ground is false, evidence/look/ground.json is not loaded.
            scene_json.write_text(json.dumps({'schema_version': 1, 'solver': 'mujoco', 'bodies': [{'name': 'b', 'position': [0., 0., 1.], 'half_extents': [.1, .1, .1]}], 'implicit_ground': False}),
                                  encoding='utf-8')
            off_cfg, _ = load_project(scene_json)
            self.assertFalse(off_cfg.implicit_ground)
            self.assertIsNone(off_cfg.looks)


class BareLabelRules(unittest.TestCase):
    def test_only_the_implicit_ground_label_takes_a_look_without_a_prefix(self):
        from ars.base.contracts.render.look import scene_rules
        look = {'object': 'table', 'file': 'x', 'materials': {'wood': {'base_color': [.5, .3, .1]}},
                'assign': [{'geoms': '*', 'material': 'wood'}]}
        self.assertEqual(scene_rules({'table': look}, ['table', 'table/body/top']),
                         [{'shapes': 'table/*', 'base_color': [.5, .3, .1]}])
        self.assertEqual(scene_rules({'ground': dict(look, object='ground')}, ['ground']),
                         [{'shapes': 'ground', 'base_color': [.5, .3, .1]}])



class LightContractFields(unittest.TestCase):
    def test_directional_angular_diameter_and_area_camera_visible(self):
        from ars.base.contracts.render.appearance import validate_lighting
        sun = {'type': 'directional', 'direction': [0, 0, -1], 'color': [1, 1, 1], 'intensity_lux': 4}
        panel = {'type': 'area', 'position': [0, 2, 1.5], 'size': 2.0, 'color': [1, 1, 1], 'intensity_lm': 200}
        # Defaults match today's behaviour: hard sun (0 deg) and camera-visible area panel (True).
        default_lit = validate_lighting({'lights': [sun, panel]})
        self.assertEqual(default_lit['lights'][0]['angular_diameter_deg'], 0.)
        self.assertIs(default_lit['lights'][1]['camera_visible'], True)
        # Explicit valid values round-trip cleanly.
        soft_portal = validate_lighting({'lights': [
            {**sun, 'angular_diameter_deg': 1.5},
            {**panel, 'size_y': 1.2, 'camera_visible': False},
        ]})
        self.assertAlmostEqual(soft_portal['lights'][0]['angular_diameter_deg'], 1.5)
        self.assertIs(soft_portal['lights'][1]['camera_visible'], False)
        # Invalid values rejected by schema validation.
        for bad in (
            {**sun, 'angular_diameter_deg': -0.1},
            {**sun, 'angular_diameter_deg': 180.},
            {**sun, 'angular_diameter_deg': 200.},
            {**sun, 'angular_diameter_deg': True},
            {**panel, 'camera_visible': 0},
            {**panel, 'camera_visible': 'false'},
            {**panel, 'camera_visible': None},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_lighting({'lights': [bad]})

    def test_nyx_light_notes_warns_once_without_failing(self):
        from ars.base.contracts.render.appearance import validate_lighting
        from ars.world.render.nyx.materials import nyx_light_notes
        sun = {'type': 'directional', 'direction': [0, 0, -1], 'color': [1, 1, 1], 'intensity_lux': 4}
        panel = {'type': 'area', 'position': [0, 2, 1.5], 'size': 2.0, 'color': [1, 1, 1], 'intensity_lm': 200}
        # Defaults produce zero warnings.
        self.assertEqual(nyx_light_notes(validate_lighting({'lights': [sun, panel]})['lights']), [])
        # Unsupported fields warn cleanly with distinct field keys and never fail.
        lights = validate_lighting({'lights': [
            {**sun, 'angular_diameter_deg': 2.0},
            {**panel, 'camera_visible': False},
            {**panel, 'camera_visible': False},
        ]})['lights']
        notes = nyx_light_notes(lights)
        grouped = {}
        for label, field, reason in notes:
            grouped.setdefault((field, reason), []).append(label)
        fields = {field for field, _ in grouped}
        # area.camera_visible=False is supported in Nyx; only directional.angular_diameter_deg warns.
        self.assertEqual(fields, {'directional.angular_diameter_deg'})
        self.assertEqual(len(grouped), 1)  # reported once per field


class NyxHiddenAreaLights(unittest.TestCase):
    def test_partition_routes_hidden_area_to_analytic_spots(self):
        from ars.base.contracts.render.appearance import quaternion_matrix, validate_lighting
        from ars.world.render.nyx.lights import (HIDDEN_AREA_CONES, MAX_HIDDEN_AREA_SPOTS, _spot_solid_angle,
                                                 area_light_spots, partition_nyx_lights)

        vis = {'type': 'area', 'position': [0, 0, 2], 'size': 1.0, 'color': [1, 1, 1], 'intensity_lm': 200}
        hid_rect = {'type': 'area', 'position': [1.2, 2.16, 1.12], 'size': 2.65, 'size_y': 1.55,
                    'quaternion': [0.7071068, 0.0, 0.0, 0.7071068], 'color': [0.9, 0.95, 1.0],
                    'intensity_lm': 430.0, 'camera_visible': False}
        hid_ellipse = {'type': 'area', 'position': [0, 0, 2.5], 'size': 1.4, 'size_y': 0.8,
                       'shape': 'ellipse', 'color': [1, 0.9, 0.8], 'intensity_lm': 150.0, 'camera_visible': False}
        hid_zero = {**vis, 'intensity_lm': 0.0, 'camera_visible': False}
        sun = {'type': 'directional', 'direction': [0, 0, -1], 'color': [1, 1, 1], 'intensity_lux': 5}
        lit = validate_lighting({'key_light': False, 'lights': [sun, vis, hid_rect, hid_ellipse, hid_zero]})
        emitters, analytic = partition_nyx_lights(lit, (0.0, 0.0, -1.0))

        # Only the camera_visible=True panel becomes an emissive mesh.
        self.assertEqual(len(emitters), 1)
        self.assertIs(emitters[0]['camera_visible'], True)
        # Non-area directional light passes through, followed by expanded analytic spots for hidden panels.
        self.assertEqual(analytic[0]['type'], 'directional')
        spots = analytic[1:]
        self.assertGreater(len(spots), 0)
        self.assertTrue(all(s['type'] == 'spot' for s in spots))

        # Verify exact hemisphere flux conservation and geometry bounds for both rectangle and ellipse.
        for panel in (lit['lights'][2], lit['lights'][3]):
            expanded = area_light_spots(panel)
            self.assertEqual(len(expanded) % len(HIDDEN_AREA_CONES), 0)
            total_flux = sum(s['intensity_cd'] * _spot_solid_angle(s['inner_deg'], s['outer_deg']) for s in expanded)
            self.assertAlmostEqual(total_flux, panel['intensity_lm'], places=6)
            rot = quaternion_matrix(panel['quaternion'])
            expected_dir = (-rot[0][2], -rot[1][2], -rot[2][2])
            for s in expanded:
                for a, b in zip(s['direction'], expected_dir):
                    self.assertAlmostEqual(a, b, places=6)
                rel = [s['position'][d] - panel['position'][d] for d in range(3)]
                u = sum(rel[d] * rot[d][0] for d in range(3))
                v = sum(rel[d] * rot[d][1] for d in range(3))
                w = sum(rel[d] * rot[d][2] for d in range(3))
                self.assertAlmostEqual(w, 0.0, places=6)
                if panel['shape'] == 'ellipse':
                    self.assertLess((u / (panel['size'] / 2)) ** 2 + (v / (panel['size_y'] / 2)) ** 2, 1.0)
                else:
                    self.assertLess(abs(u), panel['size'] / 2)
                    self.assertLess(abs(v), panel['size_y'] / 2)

        # Zero-flux hidden panel emits no spots.
        self.assertEqual(area_light_spots(lit['lights'][4]), [])

        # Many hidden panels stay within MAX_HIDDEN_AREA_SPOTS while conserving total flux.
        many = validate_lighting({'key_light': False, 'lights': [hid_rect] * 20})
        vis_many, spots_many = partition_nyx_lights(many, (0.0, 0.0, -1.0))
        self.assertEqual(vis_many, [])
        self.assertLessEqual(len(spots_many), MAX_HIDDEN_AREA_SPOTS)
        flux_many = sum(s['intensity_cd'] * _spot_solid_angle(s['inner_deg'], s['outer_deg']) for s in spots_many)
        self.assertAlmostEqual(flux_many, 20 * 430.0, places=5)


if __name__ == '__main__':
    unittest.main()
