import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from ars.world.robots.parts.compose import compose_tree
from ars.world.robots.parts.registry import part_files


def mobile_report(test, root, child):
    """Compose the child pack on the chassis (top_plate/base, no params): (verification report, pack).
    A refused pack keeps its provenance; a refusal before the verification fails the test with its reason."""
    repo = Path(__file__).resolve().parents[2]
    tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
    test.addCleanup(tmp.cleanup)
    out = Path(tmp.name) / f'{root}-{child}'
    packs = {p.parent.name: str(p.parent.relative_to(repo)) for p in part_files(repo)}
    spec = dict(schema='ars.robot-composition.v1', name=out.name,
                root=dict(instance='chassis', part=dict(pack=packs[root])),
                edges=[dict(parent='chassis', port='top_plate', child_port='base',
                            child=dict(instance='arm', part=dict(pack=packs[child])))])
    try:
        compose_tree(spec, out, repo=repo, source_root=repo / 'third_party/mujoco_menagerie', cache_root=Path(tmp.name) / 'cache')
    except ValueError as error:
        test.assertNotIn('sinks', str(error))
    report = json.loads((out / 'provenance.json').read_bytes()).get('physics_verification')
    test.assertIsNotNone(report, 'refused before the physics verification')
    return report, out


def assert_stretched_edges(test, report):
    checks = {row['check']: row for row in report['checks']}
    test.assertFalse([name for name in checks if name.startswith('tipping.') and name.endswith('.pose')], report.get('failure'))
    for i in range(4):
        test.assertIn('stretched_qpos', checks.get(f'tipping.edge_{i}', {}), report.get('failure'))


class ChassisCompositionPhysicsTests(unittest.TestCase):
    def test_arm_load_and_edge_tipping(self):
        repo = Path(__file__).resolve().parents[2]
        pilot = repo / 'content/robots/mobile_bases/robotnik-rb-fiqus'
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            work = Path(tmp)
            root = work / pilot.name
            shutil.copytree(pilot, root)
            sidecar = root / 'part.json'
            part = json.loads(sidecar.read_bytes())
            spec = dict(schema='ars.robot-composition.v1', name='pilot-arm',
                        root=dict(instance='root', part=dict(pack=str(root))),
                        edges=[dict(parent='root', port='top_plate', child_port='base',
                                    child=dict(instance='arm', part=dict(pack='content/robots/arms/ur10e')))])
            def compose(name):
                return compose_tree(spec, work/name, repo=repo, source_root=repo/'third_party/mujoco_menagerie',
                                    cache_root=work/'cache')
            result = compose('rated')
            verification = result['physics_verification']
            self.assertTrue(verification['passed'])
            # Neither part declares impratio: both were validated with the ARS scene default.
            self.assertEqual(verification['options']['impratio'], 10.)
            self.assertEqual(result['edges'][-1]['physics_option_sources']['impratio'], dict(root='default', arm='default'))
            self.assertIn('arm.hold', {row['check'] for row in verification['checks']})
            self.assertTrue(all(row['margin'] >= 0 for row in result['tree_load']))
            edges = result['support_checks']
            polygon = part['properties']['support_polygon_m']
            self.assertEqual(len(edges), len(polygon['value']))
            self.assertTrue(all(row['margin'] >= 0 for row in edges))
            import xml.etree.ElementTree as ET
            from ars.world.robots.parts.support_checks import tipping
            assembly = work/'rated'
            entry = assembly/json.loads((assembly/'manifest.json').read_bytes())['entry']
            xml = ET.parse(entry)
            chassis = xml.find('worldbody/body')
            x, y, z = map(float, chassis.get('pos','0 0 0').split())
            chassis.set('pos',f'{x+2} {y-3} {z}')
            key = xml.find("keyframe/key[@name='assembly_home']")
            q = list(map(float, key.get('qpos').split()))
            q[0] += 2
            q[1] -= 3
            key.set('qpos', ' '.join(map(str, q)))
            xml.write(entry,encoding='utf8')
            # The checks read the pack through its file hashes: seal the moved model.
            from ars.world.assets.sources import inventory
            provenance = json.loads((assembly/'provenance.json').read_bytes())
            provenance['files'] = inventory(assembly, entry.relative_to(assembly).parts[0])
            (assembly/'provenance.json').write_text(json.dumps(provenance),encoding='utf8')
            displaced = tipping(assembly,provenance)
            for first, second in zip(edges, displaced, strict=True):
                self.assertAlmostEqual(first['margin'], second['margin'], places=3)
            polygon['value'] = [[x+1, y] for x, y in polygon['value']]
            sidecar.write_text(json.dumps(part), encoding='utf8')
            outside = compose('outside')
            self.assertTrue(outside['physics_verification']['passed'])
            tipped = [row for row in outside['support_checks'] if not row['passed']]
            self.assertTrue(tipped)
            self.assertTrue(all(row['severity'] == 'warning' and row['margin'] < 0 for row in tipped))
            warned = [line for line in outside['warnings'] if line.startswith('tipping.')]
            self.assertEqual([line.split(':')[0] for line in warned], [row['check'] for row in tipped])
            self.assertTrue((work/'outside/manifest.json').exists())
            part['properties']['payload_kg']['value'] = .01
            sidecar.write_text(json.dumps(part), encoding='utf8')
            overload = compose('overload')
            (row,) = [row for row in overload['tree_load'] if row['passed'] is False]
            self.assertTrue(row['check'].startswith('payload.root') and row['margin'] < 0)
            self.assertIn(f"tree load: {row['check']}: ", '\n'.join(overload['warnings']))
            self.assertTrue((work/'overload/manifest.json').exists())

    def test_horizontal_tcp_stretches_toward_every_edge(self):
        report, _ = mobile_report(self, 'adept-powerbot', 'agilex-piper')
        assert_stretched_edges(self, report)

    def test_sinking_mount_is_seated_and_reported(self):
        from unittest import mock
        import ars.world.robots.parts.compose as compose
        from ars.world.robots.parts.checks import _model
        from ars.world.robots.parts.faces import FACE_TOL_M, seat_interference
        _, out = mobile_report(self, 'agilex-ranger', 'agilex-piper')
        provenance = json.loads((out / 'provenance.json').read_bytes())
        edge, = provenance['edges']
        self.assertGreater(edge['seat']['sink_m'], FACE_TOL_M)
        self.assertGreaterEqual(edge['seat']['lift_m'], edge['seat']['sink_m'])
        self.assertTrue(edge['seat']['feature'])
        self.assertEqual([line for line in provenance['composer_warnings'] if ': seat: ' in line].__len__(), 1)
        model, _ = _model(out / ('manifest.json' if (out / 'manifest.json').exists() else 'manifest.refused.json'))
        self.assertLessEqual(seat_interference(model, edge['ports']['parent_frame']['frame'], edge['ports']['adapter_body']), FACE_TOL_M)
        # A mount the lifts cannot seat still refuses.
        repo = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp, mock.patch.object(compose, 'SEAT_LIFTS', -1):
            spec = dict(provenance['composition'])
            spec.pop('composer', None)
            with self.assertRaisesRegex(ValueError, 'cannot be seated: it still sinks'):
                compose_tree(spec, Path(tmp) / 'unseated', repo=repo, source_root=repo / 'third_party/mujoco_menagerie',
                             cache_root=Path(tmp) / 'cache')
