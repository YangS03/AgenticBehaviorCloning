"""Measured support options and the fixed-arm compatibility boundary."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from ars.world.robots.parts.compose import compose_tree, prepare_pack
from ars.world.robots.parts.fixtures import design


REPO = Path(__file__).resolve().parents[2]
MODELS = REPO / 'third_party/mujoco_menagerie'


def part(name, pack):
    return dict(instance=name, part=dict(pack=str(pack)))


class CompositionOptionsTests(unittest.TestCase):
    def test_wheel_and_planar_hold(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            pedestal = work / 'pedestal'
            design('pedestal', dict(material='steel', height_m=.2, width_m=.15), pedestal, name='pedestal')
            arm = part('arm', 'content/robots/arms/ur10e')
            for root in ('robotnik-rb-fiqus', 'agilex-bunker-pro-2'):
                with self.subTest(root=root):
                    edges = [dict(parent='base', port='top_plate', child_port='base', child=arm)]
                    if root == 'agilex-bunker-pro-2':
                        seat = dict(value=[-.049, 0, .016], level='designed',
                                    source='Seat on CAD rail crowns above the deck, centered over the tread patches.')
                        edges = [dict(parent='base', port='top_plate', child_port='foot', child=part('post', pedestal),
                                      params=dict(offset_m=seat)),
                                 dict(parent='post', port='top', child_port='base', child=arm)]
                    spec = dict(schema='ars.robot-composition.v1', name=root+'-arm',
                                root=part('base', 'content/robots/mobile_bases/'+root), edges=edges)
                    hz = 60 if root == 'agilex-bunker-pro-2' else 100
                    if hz == 100:
                        from unittest.mock import patch
                        with patch('ars.world.robots.parts.verification.scenario_rows', side_effect=ImportError('missing worker dependency')):
                            with self.assertRaisesRegex(ValueError, 'arm.hold.*missing worker dependency'):
                                compose_tree(spec, work/'unavailable', repo=REPO, source_root=MODELS, cache_root=work/'cache')
                        transient = json.loads((work/'unavailable/provenance.json').read_bytes())['physics_verification']
                        self.assertTrue(transient['transient'])
                    result = compose_tree(spec, work/root, repo=REPO, source_root=MODELS, cache_root=work/'cache', control_hz=hz)
                    report = json.loads((work/root/'provenance.json').read_bytes())['physics_verification']
                    self.assertEqual(result['physics_verification'], report)
                    self.assertTrue(report['passed'])
                    checks = {r['check']: r for r in report['checks']}
                    self.assertTrue(checks['arm.hold']['passed'])
                    self.assertFalse(any('grasp' in key for key in checks))
                    self.assertTrue(checks['drive.turn.yaw']['passed'])
                    self.assertTrue(all(r['passed'] for r in result['support_checks']))
                    import mujoco
                    import numpy as np
                    from ars.world.robots.parts.checks import _model
                    from ars.world.robots.adapters.verified import scene_options
                    model, data = _model(work/root/'manifest.json')
                    for row in result['support_checks']:
                        data.qpos[:] = row['stretched_qpos']
                        mujoco.mj_forward(model, data)
                        tip = data.site('arm__attachment_site').xpos[:2]
                        pivot = data.xanchor[model.joint('arm__shoulder_pan_joint').id, :2]
                        self.assertGreater((tip - pivot) @ np.array(row['outward']), 0.)
                    self.assertEqual(scene_options(report['options'], hz)['substeps'] % 2, 0)
                    if hz == 60:
                        self.assertFalse(any(model.joint(i).name == 'ars_base_x' for i in range(model.njnt)))
                        mobile = prepare_pack(work/root, source_root=MODELS, cache_root=work/'cache',
                                              reference_assets=True, base_mode='dynamic_planar')
                        self.assertEqual(mobile.ir.semantics['base']['kind'], 'dynamic_planar')
                        self.assertEqual(sum(j['name'] == 'ars_base_x' for j in mobile.ir.joints), 1)

                    from ars.world.assets.sources import digest
                    from ars.base.contracts.scene.config import SceneConfig
                    from ars.world.robots.adapters.verified import scene_with_verified_options
                    from ars.world.scene.compiler import compile_scene
                    manifest = work/root/'manifest.json'
                    robot = dict(name='mobile', pack=str(manifest), source_root=str(manifest.parent),
                                 pack_sha256=digest(manifest))
                    document = dict(schema_version=1, bodies=[], solver='mujoco', model_robots=[robot], control_hz=hz)
                    conflicting = SceneConfig.from_dict(dict(document, solver_options=dict(tolerance=.01)))
                    with self.assertRaisesRegex(ValueError, 'solver_options.tolerance'):
                        scene_with_verified_options(conflicting, work/'cache')
                    if hz == 60:
                        sidecar = manifest.parent/'part.json'
                        metadata = (json.loads(sidecar.read_bytes()) if sidecar.exists() else
                                    dict(schema='ars.robot-part.v1', pack=root, roles=['whole_robot'], ports=[]))
                        metadata['properties'] = {}
                        sidecar.write_text(json.dumps(metadata))
                        execution = compile_scene(SceneConfig.from_dict(document), device='cpu', use_cuda_graph=False,
                                                  cache=work/'cache')
                        try:
                            self.assertEqual(execution.model_bindings[0].support['class'], 'support.mobile_base')
                            self.assertAlmostEqual(execution.solver.mj_model.opt.timestep, report['options']['timestep'])
                        finally:
                            execution.close()

    def test_contact_impedance_changes_wheel_load(self):
        import xml.etree.ElementTree as ET
        from ars.world.assets.sources import inventory
        keys = []
        for ratio in (1, 1, 1000):
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                if os.name == 'posix':
                    (work/'real').mkdir()
                    (work/'linked').symlink_to(work/'real', target_is_directory=True)
                    work = work/'linked'
                arm = work/'arm'
                shutil.copytree(REPO/'content/robots/arms/ur10e', arm)
                manifest = json.loads((arm/'manifest.json').read_bytes())
                directory = Path(manifest['entry']).parts[0]
                shutil.copytree(MODELS/directory, arm/directory)
                manifest['source'] = 'local_robot'
                (arm/'manifest.json').write_text(json.dumps(manifest))
                xml = ET.parse(arm/manifest['entry'])
                spec = dict(schema='ars.robot-composition.v1', name='impedance', root=part('base', 'content/robots/mobile_bases/robotnik-rb-fiqus'),
                            edges=[dict(parent='base', port='top_plate', child_port='base', child=part('arm', arm))])
                xml.find('option').set('impratio', str(ratio))
                xml.write(arm/manifest['entry'])
                (arm/'provenance.json').write_text(json.dumps(dict(schema='ars.robot-provenance.v1', files=inventory(arm, directory))))
                out = work/str(ratio)
                if ratio == 1:
                    report = compose_tree(spec, out, repo=REPO, source_root=MODELS, cache_root=work/'cache')
                    self.assertTrue(report['physics_verification']['passed'])
                    keys.append(report['physics_verification']['sha256'])
                else:
                    report = compose_tree(spec, out, repo=REPO, source_root=MODELS, cache_root=work/'cache')
                    failed = json.loads((out/'provenance.json').read_bytes())['physics_verification']
                    self.assertEqual(report['physics_verification'], failed)
                    load = next(r for r in failed['checks'] if r['check'] == 'drive.turn.wheel_load')
                    self.assertFalse(load['passed'])
                    self.assertEqual(load['severity'], 'warning')
                    self.assertTrue(any(line.startswith('drive.turn.wheel_load:') for line in report['warnings']))
                    self.assertNotEqual(failed['sha256'], keys[0])
        self.assertEqual(keys[0], keys[1])

    def test_cached_measurement_inputs_and_transient_worker(self):
        from unittest.mock import patch
        from ars.base.contracts.robots import acceptance
        from ars.world.robots.parts.verification import cached, checklist_inputs
        calls = []
        def measure():
            calls.append(1)
            return dict(passed=True)
        with tempfile.TemporaryDirectory() as cache:
            inputs = checklist_inputs()
            first = cached(cache, inputs, measure)
            self.assertEqual(cached(cache, inputs, measure), first)
            with patch.object(acceptance, 'SLIP_M', acceptance.SLIP_M / 2):
                self.assertNotEqual(cached(cache, checklist_inputs(), measure)['sha256'], first['sha256'])
            from ars.world.assets.sources import digest
            with patch('ars.world.assets.sources.digest', side_effect=lambda p: 'changed' if p.name == 'checks.py' else digest(p)):
                changed = checklist_inputs()
                self.assertNotEqual(cached(cache, changed, measure)['sha256'], first['sha256'])
            self.assertEqual(len(calls), 3)
    def test_inboard_load(self):
        from ars.world.robots.parts.support_checks import rated_edge_moments
        unloaded = rated_edge_moments([[1,0]], [1], [0,0], [1,0], 1)
        self.assertEqual(rated_edge_moments([[1,0],[2,0]], [1,10], [0,0], [1,0], 1), unloaded)
    def test_fixed_arm_bytes_and_options(self):
        from hashlib import sha256
        import xml.etree.ElementTree as ET
        from ars.world.robots.parts.compose import assemble_parts
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            models = work/'third_party/mujoco_menagerie'
            subprocess.run(['git', 'clone', '--quiet', '--shared', '--no-checkout', str(MODELS), str(models)], check=True)
            subprocess.run(['git', '-C', str(models), 'sparse-checkout', 'set', 'universal_robots_ur5e', 'robotiq_2f85'], check=True)
            subprocess.run(['git', '-C', str(models), 'checkout', '--quiet', 'HEAD'], check=True)
            tool = work/'content/robots/grippers/robotiq-2f85'
            shutil.copytree(REPO/'content/robots/grippers/robotiq-2f85', tool)
            out = work/'fixed'
            assemble_parts(REPO/'content/robots/arms/ur5e', tool, out, name='fixed-test', repo=REPO,
                           source_root=models, cache_root=work/'cache', reference_assets=True)
            provenance = json.loads((out/'provenance.json').read_bytes())
            # Published IR fingerprints use source-relative paths.
            self.assertEqual([(c['source']['pack_id'], c['ir_sha256']) for c in provenance['components']], [
                ('ur5e', 'c0a39a5e8e7b56ba2b517ab97874ac481877ac670462a259441ac0344b00d58a'),
                ('robotiq-2f85', '6a7ce35996ce86f76b353b255d8724851de0b2f31989d72ae1d1f24a1f66a9fb')
            ])
            from ars.world.robots.library.references import resolve_references
            self.assertTrue(resolve_references(out, provenance['references']))
            files = {p.relative_to(out).as_posix(): sha256(p.read_bytes()).hexdigest()
                     for p in out.rglob('*') if p.is_file() and p.name not in ('provenance.json', 'controller.json')}  # the control modes of the parts have test_controller_mode
            # part.json carries the packs' actuator_limits (UR5e speed/effort) and the 2F-85 stroke that the control
            # stack reads; model.xml and manifest.json are unchanged by them.
            self.assertEqual(files, {'fixed-test/model.xml': '7e02ceb0544e21983e4150c2577482162dcb766092691189857da77207c44f9f', 'manifest.json': 'e6a767c4eb691269231a9e26fe694e05a57140148073b6ba50a51ed588a9931a', 'mount.json': '128a80caab421dabca937c62e18b946bef54c0d83d334f1152c5dfd5e8126d75', 'part.json': '924ff8c2fca94f9b757b937556cb1b2822e0bf599c010d234116baedfc7302b4', 'playtest.json': 'aa63799a26fbcea5ccd16c78b994060f2b0c30913630ff94916e7ae7ac5d116a', 'semantics.json': 'bc82b836f89f30ea6390207a9edcd1351ca6ff0aca4b07b88d1b44369877f0f3'})
            self.assertEqual(ET.parse(out/'fixed-test/model.xml').find('option').attrib,
                             dict(integrator='implicitfast', cone='elliptic', impratio='10'))
