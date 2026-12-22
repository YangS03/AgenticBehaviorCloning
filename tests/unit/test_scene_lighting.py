"""Scene lighting (SceneConfig.lighting) and look files composed into the one appearance every renderer of a scene
uses (base.contracts.render.appearance.compose_appearance, world.render.registry.appearance)."""
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock
import warnings

import numpy as np

from ars.base.contracts.render.appearance import (APPEARANCE_ENV, LIGHTING_FIELDS, area_light_mesh, compose_appearance,
                                             load_appearance, validate_lighting)
from ars.base.contracts.render.look import LOOK_SCHEMA, read_scene_looks, scene_rules
from ars.world.render import registry

LIGHTS = [{'type': 'point', 'position': [0, 0, 2], 'range': 10, 'color': [1, .9, .8], 'intensity_cd': 30},
          {'type': 'spot', 'position': [0, 1, 2], 'direction': [0, 0, -1], 'inner_deg': 20, 'outer_deg': 30,
           'range': 5, 'color': [1, 1, 1], 'intensity_cd': 100}]
LOOK = {'schema': LOOK_SCHEMA, 'object': 'cup',
        'materials': {'metal': {'source': 'test', 'base_color': [.56, .57, .58], 'metallic': 1, 'roughness': .2},
                      'glaze': {'source': 'test', 'base_color': [.8, .2, .1], 'base_color_texture': {'path': 'cup/glaze.png'}}},
        'assign': [{'geoms': 'handle*', 'material': 'metal'}, {'geoms': '*', 'material': 'glaze'}]}


def shapes(*labels):
    return [types.SimpleNamespace(index=i, label=label) for i, label in enumerate(labels)]


class SceneLightingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='ars-scene-lighting-'))
        self.addCleanup(shutil.rmtree, self.root, True)
        (self.root / 'room.hdr').write_bytes(b'#?RADIANCE\n')
        (self.root / 'cup').mkdir()
        (self.root / 'cup' / 'glaze.png').write_bytes(b'\x89PNG')
        (self.root / 'evidence' / 'look').mkdir(parents=True)
        (self.root / 'evidence' / 'look' / 'cup.json').write_text(json.dumps(LOOK), encoding='utf-8')
        self.stage = load_appearance(registry.DEFAULT_STAGE)

    def test_default_stage_without_scene_lighting(self):
        profile = compose_appearance(self.stage)
        self.assertEqual({k: profile[k] for k in LIGHTING_FIELDS}, {k: self.stage[k] for k in LIGHTING_FIELDS})
        self.assertEqual(profile['materials'], self.stage['materials'])
        self.assertEqual(profile, registry.appearance(None, environ={}))
        self.assertEqual(profile, registry.appearance(types.SimpleNamespace(config=types.SimpleNamespace(lighting=None, looks={})), environ={}))

    def test_validate_lighting(self):
        lighting = validate_lighting({'lights': LIGHTS, 'environment': {'hdr': 'room.hdr'}, 'view': {'exposure_ev': 1}}, self.root)
        self.assertEqual(set(lighting), {'lights', 'environment', 'view'})
        self.assertEqual(lighting['environment'], {'hdr': str((self.root / 'room.hdr').resolve()), 'multiplier': 1., 'rotation_deg': 0.})
        self.assertEqual(lighting['view'], {'tone_mapper': None, 'exposure_ev': 1.})
        self.assertEqual(lighting['lights'][1]['outer_deg'], 30.)  # half angles: axis to cone edge
        for bad in ({'materials': []}, {'lights': [dict(LIGHTS[1], inner_deg=40)]}, {'key_light': 1},
                    {'environment': {'hdr': 'missing.hdr'}}, {'lights': {}}):
            with self.subTest(bad), self.assertRaises(ValueError):
                validate_lighting(bad, self.root)

    def test_light_count_is_not_capped(self):
        self.assertEqual(len(validate_lighting({'lights': LIGHTS * 8}, self.root)['lights']), 16)

    def test_scene_lighting_and_looks_compose(self):
        lighting = validate_lighting({'key_light': True, 'lights': LIGHTS, 'view': {'exposure_ev': .5}}, self.root)
        looks = read_scene_looks(self.root, ['cup', 'plate'])
        self.assertEqual(list(looks), ['cup'])  # no file for plate
        rules = scene_rules(looks, ['cup/cup/worldbody/cup/handle', 'cup/cup/worldbody/cup/body', 'ground'])
        self.assertEqual([r['shapes'] for r in rules], ['cup/cup/worldbody/cup/handle', 'cup/cup/worldbody/cup/body'])
        self.assertEqual(rules[0]['metallic'], 1.)
        self.assertEqual(rules[1]['base_color_texture']['path'], str((self.root / 'cup/glaze.png').resolve()))
        self.assertNotIn('source', rules[0])
        profile = compose_appearance(self.stage, lighting=lighting, looks=rules)
        self.assertEqual((profile['key_light'], profile['lights']), (True, lighting['lights']))
        self.assertEqual(profile['environment'], self.stage['environment'])
        self.assertEqual(profile['view'], {'tone_mapper': self.stage['view']['tone_mapper'], 'exposure_ev': .5})
        self.assertEqual(profile['materials'], [*rules, *self.stage['materials']])
        # One material for every shape of an object: one '<object>/*' rule.
        self.assertEqual([r['shapes'] for r in scene_rules(looks, ['cup/cup/worldbody/cup/body'])], ['cup/*'])
        # A selected profile (experiments) goes first; it replaces only the lighting fields it writes itself.
        selected = {'schema': 'ars.render-appearance.v2', 'key_light': False,
                    'materials': [{'shapes': 'cup/*', 'base_color': [0, 0, 1]}]}
        path = self.root / 'profile.json'
        path.write_text(json.dumps(selected), encoding='utf-8')
        execution = types.SimpleNamespace(config=types.SimpleNamespace(lighting=lighting, looks=looks))
        scene = types.SimpleNamespace(visual_shapes=lambda: shapes('ground', 'cup/cup/worldbody/cup/handle', 'cup/cup/worldbody/cup/body'))
        with mock.patch.object(registry, 'render_scene', lambda execution: scene):
            plain = registry.appearance(execution, environ={})
            experiment = registry.appearance(execution, environ={APPEARANCE_ENV: str(path)})
            self.assertEqual(registry.stage_shapes(scene, plain), frozenset({0}))
            self.assertEqual(registry.stage_shapes(scene, experiment), frozenset({0}))
        self.assertEqual(plain, profile)
        self.assertEqual(experiment['materials'], [*load_appearance(path)['materials'], *rules, *self.stage['materials']])
        self.assertEqual((experiment['key_light'], experiment['lights'], experiment['view']),
                         (False, lighting['lights'], profile['view']))
        # A profile that styles the floor itself leaves no stage shape.
        floor = self.root / 'floor.json'
        floor.write_text(json.dumps({'schema': 'ars.render-appearance.v2', 'materials': [{'shapes': '*', 'base_color': [.5, .5, .5]}]}), encoding='utf-8')
        with mock.patch.object(registry, 'render_scene', lambda execution: scene):
            self.assertEqual(registry.stage_shapes(scene, registry.appearance(execution, environ={APPEARANCE_ENV: str(floor)})), frozenset())

    def test_invalid_and_v1_looks_never_block_loading(self):
        look = self.root / 'evidence' / 'look'
        (look / 'old.json').write_text(json.dumps({'schema': 'scene-recon.look.v1', 'object': 'old'}), encoding='utf-8')
        (look / 'bad.json').write_text('{"schema": "scene-recon.look.v2"', encoding='utf-8')
        with self.assertWarns(UserWarning):
            self.assertEqual(list(read_scene_looks(self.root, ['old', 'bad', 'cup'])), ['cup'])

    def test_an_ignored_look_file_is_named_with_its_fault(self):
        look = json.loads(json.dumps(LOOK))
        look['object'] = 'plate'
        look['materials']['glaze']['base_color_texture'] = {'path': 'cup/glaze.png', 'projection': 'triplanar', 'size': [1, 1]}
        (self.root / 'evidence' / 'look' / 'plate.json').write_text(json.dumps(look), encoding='utf-8')
        with self.assertWarnsRegex(UserWarning, r'plate\.json ignored.*projection must be one of'):
            self.assertEqual(read_scene_looks(self.root, ['plate']), {})
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            self.assertEqual(list(read_scene_looks(self.root, ['cup', 'no_look_file'])), ['cup'])

    def test_every_renderer_gets_the_composed_profile(self):
        """The Nyx and OVRTX factories (viewport stream, designated cameras, recording render) all draw with
        registry.appearance(execution)."""
        made = {}

        class Fake:
            def __init__(self, execution, workdir, **options):
                made[options['id']] = options['appearance']
        modules = {'ars.world.render.nyx.renderer': types.SimpleNamespace(NyxStreamRenderer=Fake),
                   'ars.world.render.ovrtx.renderer': types.SimpleNamespace(OvrtxStreamRenderer=Fake)}
        execution = types.SimpleNamespace(config=types.SimpleNamespace(
            lighting=validate_lighting({'lights': LIGHTS}, self.root), looks=read_scene_looks(self.root, ['cup'])))
        scene = types.SimpleNamespace(visual_shapes=lambda: shapes('cup/cup/worldbody/cup/body'))
        with mock.patch.dict(sys.modules, modules), mock.patch.object(registry, 'render_scene', lambda e: scene), \
                mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(APPEARANCE_ENV, None)
            expected = registry.appearance(execution)
            specs = [s for s in registry.renderers({'ARS_RENDER_OVRTX': '1'}).values() if s.id != 'newton_warp']
            for spec in specs:
                spec.create(execution, str(self.root))
        self.assertEqual(set(made), {'nyx_fast', 'nyx_reference', 'ovrtx_fast', 'ovrtx_reference'})
        for renderer, profile in made.items():
            self.assertEqual(profile, expected, renderer)
        self.assertEqual(expected['lights'], validate_lighting({'lights': LIGHTS}, self.root)['lights'])
        self.assertEqual(expected['materials'][0]['shapes'], 'cup/*')

    def test_scene_file_lighting(self):
        from ars.base.project.loading import load_project
        path = self.root / 'scene.json'
        base = {'schema_version': 1, 'bodies': [{'name': 'box', 'position': [0, 0, 1], 'half_extents': [.1, .1, .1]}]}
        path.write_text(json.dumps(base), encoding='utf-8')
        plain, _ = load_project(path)
        self.assertIsNone(plain.lighting)
        self.assertIsNone(plain.looks)  # no look files: same as an unloaded scene, so the to_dict round trip holds
        self.assertNotIn('lighting', plain.to_dict())  # scenes without lighting keep their fingerprint
        self.assertNotIn('looks', plain.to_dict())
        path.write_text(json.dumps(dict(base, lighting={'environment': {'hdr': 'room.hdr', 'multiplier': .5}})), encoding='utf-8')
        lit, _ = load_project(path)
        self.assertEqual(lit.lighting['environment']['hdr'], str((self.root / 'room.hdr').resolve()))
        self.assertNotEqual(lit.sha256, plain.sha256)
        again = self.root / 'again.json'  # the scene tools' candidate: to_dict written and loaded again
        again.write_text(json.dumps(lit.to_dict()), encoding='utf-8')
        self.assertEqual(load_project(again)[0].lighting, lit.lighting)
        path.write_text(json.dumps(dict(base, looks={})), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'evidence/look'):
            load_project(path)
        from ars.base.contracts.scene.repo import scene_references
        self.assertEqual([r[:3] for r in scene_references({'lighting': {'environment': {'hdr': 'room.hdr'}}})],
                         [('lighting.environment.hdr', 'room.hdr', 'file')])

    def test_written_definition_keeps_the_identity(self):
        """The worker loads the written definition (base.project.revisions) and must reach the prepared config_sha256.
        These directions (from h2s runs) normalise to floats that a second normalisation moves by an ulp."""
        from ars.base.project.loading import load_project
        lights = [{'type': 'directional', 'direction': [-.18, -.68, -1], 'color': [1, 1, 1], 'intensity_lux': 7.7},
                  dict(LIGHTS[1], direction=[.45, -.22, -.8])]
        path, again = self.root / 'scene.json', self.root / 'again.json'
        for lighting in ({'lights': lights, 'view': {'tone_mapper': 'ACES_1_3', 'exposure_ev': 0}},
                         {'lights': lights, 'environment': {'hdr': 'room.hdr', 'multiplier': .35}}):
            with self.subTest(environment='environment' in lighting):
                path.write_text(json.dumps({'schema_version': 1, 'lighting': lighting, 'bodies': [
                    {'name': 'box', 'position': [0, 0, 1], 'half_extents': [.1, .1, .1]}]}), encoding='utf-8')
                client, _ = load_project(path)
                again.write_text(json.dumps(client.to_dict()), encoding='utf-8')
                self.assertEqual(load_project(again)[0].sha256, client.sha256)


    def test_worker_definition_keeps_the_scene_looks(self):
        """The worker loads the run's revision definition (base.project.revisions), not the scene file: it reads the looks
        from the source scene, so its renderers (the designated cameras a student sees) compose the same appearance
        as the client and the recording render, and the config identity stays the same."""
        from ars.base.records.artifacts import RunContext
        from ars.base.project.bundle import canonical, sha
        from ars.base.project.loading import load_project
        from ars.base.project.revisions import prepare_position_revision, prepare_revision
        model = self.root / 'cup-model'
        model.mkdir()
        (model / 'model.xml').write_text('<mujoco model="cup"><worldbody><body name="cup" pos="0 0 .2"><freejoint/>'
                                         '<geom name="handle" type="box" size=".02 .02 .02"/><geom name="body" type="box" '
                                         'size=".05 .05 .05"/></body></worldbody></mujoco>', encoding='utf-8')
        pack = self.root / 'packs' / 'cup'
        pack.mkdir(parents=True)
        semantics = canonical({})
        (pack / 'semantics.json').write_bytes(semantics)
        manifest = canonical(dict(schema_version=2, id='cup', source='fixture', entry='cup-model/model.xml',
                                  semantics='semantics.json', semantics_sha256=sha(semantics)))
        (pack / 'manifest.json').write_bytes(manifest)
        scene = self.root / 'scene.json'
        scene.write_text(json.dumps({'schema_version': 1, 'solver': 'mujoco', 'bodies': [],
                                     'statics': [{'name': 'table', 'kind': 'box', 'position': [0, 0, -.1], 'half_extents': [.5, .5, .05]}],
                                     'objects': [{'name': 'cup', 'pack': 'packs/cup/manifest.json', 'pack_sha256': sha(manifest),
                                                  'source_root': '.', 'position': [0, 0, 0], 'quaternion': [0, 0, 0, 1]}]}),
                         encoding='utf-8')
        client, _ = load_project(scene)
        self.assertEqual(list(client.looks), ['cup'])
        context = RunContext.create(task_id='worker-looks', candidate_commit='a' * 40, root=self.root / 'data', cache=self.root / 'cache')
        revisions = [prepare_revision(scene, context, 0)]
        revisions.append(prepare_position_revision(revisions[0], {'entity': 'table', 'position': [0, 0, -.2],
                                                                  'base_revision': revisions[0]['config_sha256'], 'generation': 0}, context, 1))
        labels = ['cup/cup/worldbody/cup/handle', 'cup/cup/worldbody/cup/body']
        drawn = types.SimpleNamespace(visual_shapes=lambda: shapes(*labels))
        with mock.patch.object(registry, 'render_scene', lambda execution: drawn):
            expected = registry.appearance(types.SimpleNamespace(config=client), environ={})
            for revision in revisions:
                worker, _ = load_project(revision['definition'])
                with self.subTest(revision=revision['index']):
                    self.assertEqual(worker.looks, client.looks)
                    self.assertEqual(worker.sha256, revision['config_sha256'])
                    self.assertEqual(registry.appearance(types.SimpleNamespace(config=worker), environ={}), expected)
        self.assertEqual(revisions[0]['config_sha256'], client.sha256)  # looks never enter the config identity
        self.assertEqual([r['shapes'] for r in expected['materials'][:2]], labels)
        # A copy of the definition outside the run directory (no source record) reads the looks beside it, as before.
        copy = self.root / 'data' / 'copy.json'
        copy.write_text(Path(revisions[0]['definition']).read_text(encoding='utf-8'), encoding='utf-8')
        self.assertIsNone(load_project(copy)[0].looks)


class AreaLightTests(unittest.TestCase):
    def test_area_light_fields(self):
        light = {'type': 'area', 'position': [0, 0, 2], 'size': .6, 'color': [1, 1, 1], 'intensity_lm': 100}
        lighting = validate_lighting({'lights': [light]}, Path('.'))
        self.assertEqual(lighting['lights'][0], dict(light, position=(0., 0., 2.), size=.6, size_y=.6, shape='rectangle',
                                                     quaternion=(0., 0., 0., 1.), color=(1., 1., 1.), intensity_lm=100.,
                                                     camera_visible=True))
        turned = validate_lighting({'lights': [dict(light, shape='ellipse', size_y=1.2, quaternion=[0, 0, 0, 2])]},
                                   Path('.'))['lights'][0]
        self.assertEqual((turned['shape'], turned['size_y'], turned['quaternion']), ('ellipse', 1.2, (0., 0., 0., 1.)))
        for bad in (dict(light, shape='disc'), dict(light, size=0), dict(light, size_y=-1), dict(light, quaternion=[0, 0, 0, 0]),
                    dict(light, intensity_cd=3), {k: v for k, v in light.items() if k != 'size'}):
            with self.subTest(bad), self.assertRaises(ValueError):
                validate_lighting({'lights': [bad]}, Path('.'))

    def test_area_light_mesh(self):
        light = validate_lighting({'lights': [{'type': 'area', 'position': [1, 2, 3], 'size': .6, 'size_y': 1.2,
                                               'color': [1, 1, 1], 'intensity_lm': 100}]}, Path('.'))['lights'][0]
        vertices, triangles, area, nit = area_light_mesh(light)
        v = np.asarray(vertices)
        self.assertAlmostEqual(area, .72)
        self.assertAlmostEqual(nit, 100 / (math.pi * .72))
        np.testing.assert_allclose(v[0], (1, 2, 3))
        np.testing.assert_allclose(v.min(0), (.7, 1.4, 3), atol=1e-12)
        np.testing.assert_allclose(v.max(0), (1.3, 2.6, 3), atol=1e-12)
        for a, b, c in triangles:  # every triangle's front (counter-clockwise) normal faces down: it emits along -Z
            normal = np.cross(v[b] - v[a], v[c] - v[a])
            self.assertLess(normal[2], 0)
            self.assertAlmostEqual(np.linalg.norm(normal) / 2 * len(triangles), area)
        # A quarter turn about X faces the panel along +Y; an ellipse keeps its analytic area.
        q = (math.sin(math.pi / 4), 0., 0., math.cos(math.pi / 4))
        v, t, area, _ = area_light_mesh(dict(light, shape='ellipse', quaternion=q))
        v = np.asarray(v)
        self.assertAlmostEqual(area, math.pi * .6 * 1.2 / 4)
        normal = np.cross(v[t[0][1]] - v[t[0][0]], v[t[0][2]] - v[t[0][0]])
        np.testing.assert_allclose(normal / np.linalg.norm(normal), (0, 1, 0), atol=1e-12)
        np.testing.assert_allclose(np.ptp(v, 0), (.6, 0, 1.2), atol=1e-3)

    def test_area_light_cannot_follow_a_state(self):
        from ars.base.contracts.scene.behavior import Look
        light = {'type': 'area', 'position': [0, 0, 2], 'size': .6, 'color': [1, 1, 1], 'intensity_lm': 100}
        with self.assertRaisesRegex(ValueError, 'area light cannot follow a state'):
            Look(state='power', levels=(.5,), light=light, intensity=(0., 1.))


if __name__ == '__main__':
    unittest.main()
