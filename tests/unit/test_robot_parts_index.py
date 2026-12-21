"""Catalogue queries over a temporary checkout with committed sidecars only."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import shutil
import tempfile
import unittest

from ars.base.contracts.robots.parts import validate_relations, validate_taxonomy
from ars.world.robots.parts.index import build, query, composite_tags
from ars.world.robots.parts.registry import validate_all

ROOT = Path(__file__).resolve().parents[2]
Q = lambda v: {'value': v, 'source': 'https://example.org/datasheet', 'level': 'datasheet'}


class PartIndexTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.repo = Path(folder.name)
        self.reg = self.repo / 'content/robots'
        self.reg.mkdir(parents=True)
        for name in ('facets', 'standards', 'taxonomy', 'relations'):
            shutil.copyfile(ROOT / 'content/robots' / (name + '.json'), self.reg / (name + '.json'))
        self.facets = self.read('facets')
        self.facets['facets']['ars:fov_deg.diagonal'] = {'type': 'number', 'since': 3}
        self.write('facets', self.facets)
        standards = self.read('standards')
        for name in ('unc-1/4-20', 'test:base'):
            standards['standards'][name] = {'family': 'test', 'source': 'https://example.org/drawing', 'level': 'datasheet'}
        self.write('standards', standards)
        self.tree = self.read('taxonomy')
        self.relations = self.read('relations')
        for name, klass, standard, direction, fov in (
                ('fisheye', 'sensor.camera.rgb.fisheye', 'unc-1/4-20', 'accepts', 185),
                ('unknown', 'sensor.camera.rgb.fisheye', 'unc-1/4-20', 'accepts', None),
                ('fixture', 'support.fixture.column', '*', 'provides', None),
                ('plate', 'adapter.plate', 'test:base', 'accepts', None)):
            port = {'id': 'mount', 'direction': direction, 'kind': 'mech.fixture_top' if direction == 'provides' else 'mech.sensor_mount',
                    'standard': Q(standard), 'frame': {'body': 'base'} if direction == 'provides' else {}}
            part = {'schema': 'ars.robot-part.v1', 'pack': 'content/robots/' + name, 'roles': ['test'],
                    'ports': [port], 'properties': {}, 'tags': {'ars:class': {**Q(klass), 'level': 'model'}}}
            if fov is not None:
                part['tags']['ars:fov_deg.diagonal'] = Q(fov)
            if name == 'plate':
                part['ports'].append({**port, 'id': 'top', 'direction': 'provides', 'frame': {'body': 'top'}, 'standard': Q('unc-1/4-20')})
            path = self.reg / name / 'part.json'
            path.parent.mkdir()
            path.write_text(json.dumps(part), encoding='utf-8')
        self.relations['edges'] = [{'type': 'used_by', 'from': 'pack:content/robots/fisheye', 'to': 'dataset:droid',
                                    'source': 'https://droid-dataset.github.io/', 'level': 'datasheet'}]
        self.write('relations', self.relations)

    def read(self, name):
        return json.loads((self.reg / (name + '.json')).read_text(encoding='utf-8'))

    def write(self, name, value):
        (self.reg / (name + '.json')).write_text(json.dumps(value), encoding='utf-8')

    def test_additive_registries_and_example_queries(self):
        self.facets['facets']['ars:test.facet'] = {'type': 'string', 'since': 3}
        self.write('facets', self.facets)
        self.tree['kind'].append({'id': 'sensor.test', 'parent': 'sensor', 'label': 'Test', 'since': 1})
        self.write('taxonomy', self.tree)
        self.assertEqual(validate_all(self.repo)['contract'], 'PASS')
        index = build(self.repo, self.repo / 'cache')
        self.assertEqual(index, build(self.repo, self.repo / 'cache'))
        result = query(index, {'class': 'sensor.camera.rgb.fisheye',
                              'where': [{'facet': 'ars:fov_deg.diagonal', 'op': '>', 'value': 180}],
                              'mounts_on': 'standard:unc-1/4-20', 'related': [{'type': 'used_by', 'to': 'dataset:droid'}],
                              'levels': ['datasheet', 'measured', 'derived'], 'fields': ['pack', 'ars:class']})
        self.assertEqual([p['pack'] for p in result['parts']], ['content/robots/fisheye'])
        result = query(index, {'class': 'sensor', 'related': [{'type': 'used_by', 'to': 'dataset:droid'}]})
        self.assertEqual(len(result['parts']), 1)
        result = query(index, {'related': [{'type': 'successor_of', 'to': 'intel.realsense-t200.t265', 'direction': 'in'}]})
        self.assertEqual(result['parts'], [])
        self.assertEqual(result['edges_considered'], [])
        result = query(index, {'class': 'sensor', 'where': [{'facet': 'ars:fov_deg.diagonal', 'op': '>', 'value': 180}], 'include_unknown': True})
        self.assertEqual([p['pack'] for p in result['unknown']], ['content/robots/unknown'])

    def test_uncited_renamed_and_alias_nodes(self):
        bad = deepcopy(self.relations)
        bad['edges'][0]['source'] = ''
        with self.assertRaisesRegex(ValueError, 'source'):
            validate_relations(bad, self.tree)
        node = next(n for n in self.tree['kind'] if n['id'] == 'sensor.camera.rgb.fisheye')
        node['id'] = 'sensor.camera.rgb.wide'
        self.write('taxonomy', self.tree)
        self.assertEqual(validate_all(self.repo)['contract'], 'FAIL')
        self.tree['kind'].append({'id': 'sensor.camera.rgb.fisheye', 'parent': 'sensor.camera.rgb', 'label': 'Old',
                                  'since': 1, 'deprecated': True, 'alias_of': node['id']})
        validate_taxonomy(self.tree)
        self.write('taxonomy', self.tree)
        self.assertEqual(validate_all(self.repo)['contract'], 'PASS')
        self.assertEqual(query(build(self.repo), {'class': node['id']})['total'], 2)

    def test_mounting_uses_standards_and_one_adapter(self):
        index = build(self.repo)
        result = query(index, {'class': 'sensor', 'mounts_on': 'pack:content/robots/fixture'})
        self.assertEqual(result['total'], 2)
        result = query(index, {'class': 'sensor', 'mounts_on': 'standard:test:base'})
        self.assertEqual(result['total'], 2)
        self.assertTrue(all(e['via'] == 'pack:content/robots/plate' for e in result['edges_considered'] if e['from'].endswith(('fisheye', 'unknown'))))

    def test_library_paths_and_real_catalogue_identities(self):
        library = self.repo / 'content/robots'
        (library / 'gripper').mkdir(parents=True)
        part = json.loads((self.reg / 'unknown/part.json').read_text())
        part['pack'] = 'content/robots/gripper'
        (library / 'gripper/part.json').write_text(json.dumps(part))
        (library / 'README.md').write_text('```json robot-index\n' + json.dumps([
            {'entry': 'pair', 'arm': 'content/robots/fisheye', 'gripper_pack': 'gripper'}]) + '\n```')
        index = build(self.repo)
        result = query(index, {'related': [{'type': 'used_by', 'to': 'library:pair'}]})
        self.assertEqual({p['pack'] for p in result['parts']}, {'content/robots/fisheye', part['pack']})
        self.assertTrue(all(e['from'].removeprefix('pack:') in index['parts'] for e in index['edges'] if e['type'] == 'used_by'))
        index = build(ROOT)
        arms = query(index, {'class': 'arm'})
        self.assertGreater(arms['total'], 0)
        self.assertEqual(query(index, {'class': 'arm', 'levels': ['datasheet', 'measured', 'derived']})['total'], arms['total'])
        result = query(index, {'related': [{'type': 'used_by', 'to': 'library:franka-panda-robotiq-2f85'}]})
        self.assertEqual({p['pack'] for p in result['parts']}, {'content/robots/arms/franka-panda-nohand', 'content/robots/grippers/robotiq-2f85'})
        for edge in index['edges']:
            if edge['type'] == 'used_by' and edge['source'] == 'content/robots/README.md':
                self.assertTrue((ROOT / edge['from'].removeprefix('pack:')).is_dir(), edge)
        self.assertEqual(index['parts']['content/robots/arms/franka-panda']['tags']['ars:product']['value'],
                         index['parts']['content/robots/arms/franka-panda-nohand']['tags']['ars:product']['value'])
        self.assertEqual([(e['from'], e['to']) for e in index['edges'] if e['type'] == 'variant_of'], [('franka.fr3.v2', 'franka.fr3'), ('franka.fr3.duo', 'franka.fr3'),
                          ('intel.realsense.d435.d435i', 'intel.realsense.d435'),
                          ('stereolabs.zed.2.2i', 'stereolabs.zed.2'), ('orbbec.gemini.335.336', 'orbbec.gemini.335'),
                          ('kinova.gen3.gen3-6dof', 'kinova.gen3')])
        self.assertGreater(query(index, {'where': [{'facet': 'ars:payload_kg', 'op': '>=', 'value': 2}]})['total'], 0)

    def test_sensor_rows_list_their_stream_modes(self):
        rows = {p['pack']: p for p in query(build(ROOT), {'product': 'intel.realsense.d435'})['parts']}
        camera = rows['content/robots/sensors/intel-realsense-d435']
        self.assertEqual(camera['default_stream'], 'color')
        self.assertEqual(camera['streams']['color'], {'kind': 'rgb', 'modes': [[1920, 1080]]})
        self.assertEqual(camera['streams']['depth'], {'kind': 'depth', 'modes': [[1280, 720], [848, 480]]})
        (arm,) = query(build(ROOT), {'class': 'arm', 'limit': 1})['parts']
        self.assertNotIn('streams', arm)

    def test_hands_mount_on_iso_flanges_through_reviewed_adapters(self):
        index = build(ROOT)
        result = query(index, {'mounts_on': 'pack:content/robots/arms/ur5e', 'limit': 100})
        via = {e['from']: e.get('via') for e in result['edges_considered']}
        self.assertEqual(via['pack:content/robots/hands/leap-hand-right'], 'adapter:leap-hand-right-iso9409-50')
        self.assertIn('content/robots/hands/leap-hand-right', {p['pack'] for p in result['parts']})

    def test_query_forms_agents_write(self):
        index = build(ROOT)
        panda = query(index, {'product': 'panda', 'fields': ['id', 'product']})
        packs = {p['pack'] for p in panda['parts']}
        self.assertLessEqual({'content/robots/arms/franka-panda', 'content/robots/arms/franka-panda-nohand',
                              'content/robots/assemblies/franka-panda-robotiq-2f85'}, packs)  # the ready pair by its arm
        self.assertTrue(all(set(p) == {'pack', 'ars:product'} for p in panda['parts']), panda['parts'])
        self.assertEqual(panda['total'], query(index, {'product': 'franka.panda'})['total'])
        many = query(index, {'limit': 120})
        self.assertEqual(len(many['parts']), min(100, many['total']))
        for bad, error in (({'limit': -1}, 'non-negative'), ({'product': 'pnda'}, r"product 'pnda' names no taxonomy id; close: .*franka.panda"),
                           ({'fields': ['colour']}, r"fields: unknown 'colour'; rows have \[.*'pack'")):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, error):
                query(index, bad)

    def test_composite_partial_scalars_stay_with_their_instance(self):
        part = {'tags': {'ars:reach_m': Q(1.3), 'ars:morphology': 'serial-6r'}}
        other = {'tags': {}}
        tags = composite_tags({'base': (part, ''), 'tip': (other, 'tip__')}, SimpleNamespace(bodies=[{'mass': 5}]), self.facets)
        self.assertEqual(tags['ars:reach_m'], {'base': Q(1.3)})
        self.assertEqual(tags['ars:morphology'], {'base': 'serial-6r'})
