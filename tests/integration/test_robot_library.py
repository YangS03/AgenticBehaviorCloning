"""Parallel library entry, CPU loading and flange kinematics."""
import hashlib
import json
import os
import re
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import mujoco
import newton
import warp as wp
import numpy as np
from ars.world.assets.sources import digest
from ars.world.robots.manager import RobotManager
from ars.world.robots.library.catalog import library_pack
from ars.world.robots.library.provision import resolve
from ars.world.robots.parts.provision import provision
from ars.world.robots.parts.compose import assemble
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]


class RobotLibraryTests(unittest.TestCase):
    def test_ready_menagerie_cli_checks(self):
        import subprocess
        import sys
        for name in ('franka-panda', 'agilex-piper', 'ur5e', 'franka-panda-nohand'):
            with self.subTest(pack=name):
                manifest = library_pack(name) / 'manifest.json'
                result = subprocess.run([sys.executable, '-m', 'ars', 'robots', 'check', str(manifest),
                                         '--repo', str(ROOT)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
                report = json.loads(result.stdout)
                self.assertEqual(report['pack_sha256'], digest(manifest))
                checks = {row['check'] for row in report['checks']}
                self.assertIn('reach.default', checks)
                self.assertTrue(any(check.startswith('torque.') for check in checks))

    def test_composed_packs_seat_on_flange_faces(self):
        """No mounted part sinks into the link it is bolted to (faces.seat_interference) in any composed library pack."""
        from ars.world.robots.parts.compose import compiled, prepare_pack
        from ars.world.robots.parts.faces import FACE_TOL_M, resolve as resolve_face, seat_interference
        library = ROOT/'content/robots/assemblies'
        with tempfile.TemporaryDirectory() as folder:
            prepare = lambda pack: prepare_pack(pack, source_root=ROOT/'third_party/mujoco_menagerie',
                                                cache_root=Path(folder), reference_assets=True)
            for path in sorted(library.rglob('provenance.json')):
                provenance = json.loads(path.read_text(encoding='utf-8'))
                if 'mount' not in provenance:
                    continue
                with self.subTest(pack=path.parent.name):
                    prepared = prepare(path.parent)
                    model = compiled(prepared)
                    if 'edges' in provenance:
                        faces = [(e['ports']['parent_frame']['frame'], e['ports']['adapter_body']) for e in provenance['edges']]
                    else:
                        flange = provenance['mount']['flange']
                        _, basis = resolve_face(model, prepared.ir,
                            dict(id='flange', direction='provides', kind='mech.flange', frame=flange['value'],
                                 provenance={'source': flange['source'], 'level': flange.get('level', 'inferred')}))
                        faces = [(basis['frame'], 'assembly_adapter')]
                    for frame, adapter in faces:
                        self.assertLessEqual(seat_interference(model, frame, adapter), FACE_TOL_M)

    def test_reference_line_endings_and_resolution_by_path(self):
        from types import SimpleNamespace
        from ars.world.robots.library.references import resolve_references, source_references
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            source, pack = root/'source', root/'pack'
            source.mkdir(); pack.mkdir()
            text = b'first\nsecond\n'
            binary = b'\x00first\r\nsecond\n'
            files = {}
            for name in ('model.xml', 'data.json', 'model.urdf', 'notes.txt', 'README.md', 'mesh.obj', 'material.mtl', 'script.py', 'LICENSE',
                         'binary-nul.txt', 'mesh.stl', 'texture.png'):
                path = source/name
                path.write_bytes(binary if name in {'binary-nul.txt', 'mesh.stl', 'texture.png'} else text.replace(b'\n', b'\r\n'))
                files[name] = hashlib.sha256(binary if name in {'binary-nul.txt', 'mesh.stl', 'texture.png'} else text).hexdigest()
            prepared = SimpleNamespace(ir=SimpleNamespace(source=dict(revision='a'*40, files=files)))
            rows = source_references(pack, [(root/'component'/'manifest.json', prepared)], source)
            self.assertEqual(rows[0]['files'], files)
            self.assertNotIn('commit', rows[0])
            self.assertEqual(resolve_references(pack, rows), {str(source/n): digest(source/n) for n in files})
            # Content drift is not an error: each file resolves by path to what it holds now.
            for name in files:
                path = source/name
                path.write_bytes(path.read_bytes().replace(b'first', b'other'))
            self.assertEqual(resolve_references(pack, rows), {str(source/n): digest(source/n) for n in files})
            (source/'mesh.stl').unlink()
            with self.assertRaisesRegex(FileNotFoundError, 'robot reference missing: mesh.stl'):
                resolve_references(pack, rows)

    def test_prepared_resources_resolve(self):
        """Every pack's IR mesh and texture files resolve beside the prepared XML to the bytes the IR hashed."""
        from ars.world.robots.library.catalog import pack_source_root
        manifests = sorted(p.with_name('manifest.json') for p in (ROOT / 'content/robots').rglob('part.json') if p.with_name('manifest.json').is_file())
        with tempfile.TemporaryDirectory() as folder:
            for manifest in manifests:
                configuration = json.loads(manifest.read_text(encoding='utf-8'))
                if 'entry' not in configuration:continue
                source = pack_source_root(manifest, configuration['source'], repo=ROOT)
                prepared = RobotManager(source, folder).prepare(manifest)
                for kind in ('meshes', 'textures'):
                    for resource in prepared.ir.resources.get(kind, []):
                        if resource['file']:
                            path = Path(prepared.xml).parent/resource['file']
                            self.assertEqual(digest(path) if path.is_file() else None, resource['sha256'], f'{manifest.parent.name} {kind} {path}')

    def test_panda_gripper_references_cpu_and_flange(self):
        pack = ROOT / 'content/robots/assemblies/franka-panda-robotiq-2f85'
        manifest = pack / 'manifest.json'
        provenance = json.loads((pack / 'provenance.json').read_text())
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / 'cache'
            manager = RobotManager(pack, cache)
            prepared = manager.prepare(manifest)
            self.assertTrue(prepared.ir.source['references'])
            # A recorded digest that no longer matches the file is not an error; a missing file is.
            stale = json.loads(json.dumps(provenance))
            first = stale['references'][0]['files']
            first[next(iter(first))] = '0' * 64
            missing = json.loads(json.dumps(provenance))
            missing['references'][0]['files']['no-such-model/missing.obj'] = '0' * 64
            from ars.world.robots.manager import read_json
            for edited in (stale, missing):
                def read(path):
                    return edited if Path(path) == pack / 'provenance.json' else read_json(path)
                with patch('ars.world.robots.manager.read_json', side_effect=read):
                    if edited is stale:
                        self.assertEqual(manager.prepare(manifest).ir.sha256, prepared.ir.sha256)
                    else:
                        with self.assertRaisesRegex(FileNotFoundError, 'robot reference missing: no-such-model/missing.obj'):
                            manager.prepare(manifest)
            built = Path(folder) / 'assembled'
            assemble(ROOT / 'content/robots/arms/franka-panda-nohand',
                     ROOT / 'content/robots/grippers/robotiq-2f85', pack / 'mount.json', built,
                     name='franka-panda-robotiq-2f85', source_root=ROOT / 'third_party/mujoco_menagerie',
                     cache_root=cache, reference_assets=True)
            rebuilt_manifest = built / 'manifest.json'
            configuration = json.loads(rebuilt_manifest.read_text())
            configuration['overrides'] = json.loads(manifest.read_text())['overrides']
            rebuilt_manifest.write_text(json.dumps(configuration))
            rebuilt = RobotManager(built, cache).prepare(rebuilt_manifest)
            # The bare arm compensates its gravity, and the gripper on it with it; the recorded assembly keeps its own model.
            plain = lambda bodies: json.loads(re.sub(r'"gravcomp": 1.0', '"gravcomp": 0.0', json.dumps(bodies)))
            self.assertEqual(plain(rebuilt.ir.bodies), plain(prepared.ir.bodies))
            self.assertFalse(list(built.rglob('*.stl')) + list(built.rglob('*.obj')))
            scene = Path(folder) / 'scene.json'
            scene.write_text(json.dumps(dict(schema_version=1, solver='mujoco', bodies=[],
                robots=[dict(name='arm', pack=str(manifest),
                             source_root=str(pack), position=[0, 0, 0])], ground_height=-10)))
            execution = compile_scene(load_project(scene)[0], device='cpu', use_cuda_graph=False, cache=cache)
            self.addCleanup(execution.close)
            model = mujoco.MjModel.from_xml_path(str(prepared.xml))
            reference = mujoco.MjModel.from_xml_path(str(ROOT / 'third_party/mujoco_menagerie/franka_emika_panda/panda_nohand.xml'))
            data, expected = mujoco.MjData(model), mujoco.MjData(reference)
            for q in ([0, 0, 0, -1.57079, 0, 1.57079, -0.7853], [.2, -.4, .3, -1.8, .4, 1.2, -.5]):
                for i, value in enumerate(q, 1):
                    data.joint('joint' + str(i)).qpos[0] = value
                    expected.joint('joint' + str(i)).qpos[0] = value
                mujoco.mj_forward(model, data)
                mujoco.mj_forward(reference, expected)
                error = np.linalg.norm(data.site('attachment_site').xpos - expected.site('attachment_site').xpos)
                self.assertLessEqual(error, 1e-6)
                joints = execution.model.joint_q.numpy().copy()
                labels = execution.model.joint_label
                starts = execution.model.joint_q_start.numpy()
                for i, value in enumerate(q, 1):
                    index = next(j for j, label in enumerate(labels) if label.endswith('/joint' + str(i)))
                    joints[starts[index]] = value
                state = execution.model.state()
                newton.eval_fk(execution.model, wp.array(joints, dtype=wp.float32, device='cpu'), execution.model.joint_qd, state)
                body = next(j for j, label in enumerate(execution.model.body_label) if label.endswith('/attachment'))
                ars_error = np.linalg.norm(state.body_q.numpy()[body, :3] - expected.site('attachment_site').xpos)
                self.assertLessEqual(ars_error, 1e-6)
                print('flange FK error (m), assembled / ARS CPU:', error, ars_error)
            self.assertEqual(model.actuator('gripper__fingers_actuator').ctrlrange.tolist(), [0, 255])

    def test_rizon_gripper_load_flange_and_rest(self):
        device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
        pack = ROOT/'content/robots/assemblies/flexiv-rizon4-robotiq-2f85'
        manifest = pack/'manifest.json'
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)/'cache'
            prepared = RobotManager(pack, cache).prepare(manifest)
            reference = RobotManager(ROOT/'third_party/mujoco_menagerie', cache).prepare(
                ROOT/'content/robots/arms/flexiv-rizon4/manifest.json')
            self.assertFalse(list(pack.rglob('*.stl')) + list(pack.rglob('*.obj')))
            scene = Path(folder)/'scene.json'
            scene.write_text(json.dumps(dict(schema_version=1, solver='mujoco', control_hz=100,
                substeps=2, solver_iterations=100, bodies=[], ground_height=-10,
                robots=[dict(name='arm', pack=str(manifest),
                             source_root=str(pack), position=[0, 0, 0])])) )
            execution = compile_scene(load_project(scene)[0], device=device, use_cuda_graph=False, cache=cache)
            self.addCleanup(execution.close)
            model = mujoco.MjModel.from_xml_path(str(prepared.xml))
            original = mujoco.MjModel.from_xml_path(str(reference.xml))
            data, expected = mujoco.MjData(model), mujoco.MjData(original)
            errors = []
            for q in ([0]*7, [.2, -.4, .3, -.8, .4, 1.2, -.5]):
                joints = execution.model.joint_q.numpy().copy()
                starts = execution.model.joint_q_start.numpy()
                for i, value in enumerate(q, 1):
                    name = 'joint'+str(i)
                    data.joint(name).qpos[0] = expected.joint(name).qpos[0] = value
                    index = next(j for j, label in enumerate(execution.model.joint_label) if label.endswith('/'+name))
                    joints[starts[index]] = value
                mujoco.mj_forward(model, data)
                mujoco.mj_forward(original, expected)
                error = float(np.linalg.norm(data.body('link7').xpos - expected.body('link7').xpos))
                state = execution.model.state()
                newton.eval_fk(execution.model, wp.array(joints, dtype=wp.float32, device=device), execution.model.joint_qd, state)
                body = next(j for j, label in enumerate(execution.model.body_label) if label.endswith('/link7'))
                ars_error = float(np.linalg.norm(state.body_q.numpy()[body, :3] - expected.body('link7').xpos))
                errors.append([error, ars_error])
                self.assertLessEqual(max(error, ars_error), 1e-6)
            m = execution.solver.mj_model
            rest_data = mujoco.MjData(m)
            def poses():
                if device.startswith('cuda'):
                    import mujoco_warp
                    mujoco_warp.get_data_into(rest_data, m, execution.solver.mjw_data)
                    d = rest_data
                else:d = execution.solver.mj_data
                return d.xpos.copy(), d.xquat.copy()
            initial, rotation = poses()
            execution.step(200)
            self.assertIsNone(execution.fault)
            final, final_rotation = poses()
            distance = float(np.linalg.norm(final-initial, axis=1).max())
            angle = float(np.degrees(2*np.arccos(np.clip(np.abs(np.sum(rotation*final_rotation, axis=1)), 0, 1))).max())
            print('Rizon validation:', json.dumps(dict(device=device, flange_errors_m=errors,
                  rest_m=distance, rest_deg=angle, steps=200)))
            self.assertLess(distance, .001)
            self.assertLess(angle, .5)

    def test_vx300s_instances_hold_gripper_and_ik(self):
        from ars.world.robots.tcp import TcpSolver
        manifest = ROOT/'content/robots/arms/trossen-vx300s/manifest.json'
        source = manifest.parent
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)/'cache'
            prepared = RobotManager(source, cache).prepare(manifest)
            self.assertTrue(prepared.ir.source['references'])
            model = mujoco.MjModel.from_xml_path(str(prepared.xml))
            data = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model, data, 0)
            mujoco.mj_forward(model, data)
            self.assertEqual(data.ncon, 0)
            limits = np.array([[-3.14158, 3.14158], [-1.85005, 1.25664], [-1.76278, 1.6057],
                               [-3.14158, 3.14158], [-1.8675, 2.23402], [-3.14158, 3.14158], [.021, .057]])
            np.testing.assert_allclose(model.actuator_ctrlrange, limits, atol=1e-8)
            for ctrl in np.linspace(.057, .021, 9):
                data.ctrl[-1] = ctrl
                for _ in range(1000): mujoco.mj_step(model, data)
                self.assertLess(abs(data.joint('left_finger').qpos[0] - ctrl), 1e-5)
                self.assertLess(abs(data.joint('right_finger').qpos[0] + ctrl), 1e-5)
                self.assertTrue(np.isfinite(data.qpos).all())
                self.assertEqual(data.ncon, 0)
            scene = Path(folder)/'scene.json'
            scene.write_text(json.dumps(dict(schema_version=1, solver='mujoco', control_hz=100,
                substeps=2, solver_iterations=100, bodies=[], ground_height=-1,
                robots=[dict(name=name, pack=str(manifest),
                    source_root=str(source), position=position, quaternion=quaternion)
                    for name, position, quaternion in [('left', [-.469, .5, 0], [0, 0, 0, 1]),
                                                       ('right', [.469, .5, 0], [0, 0, 1, 0])]])))
            execution = compile_scene(load_project(scene)[0], device='cpu', use_cuda_graph=False, cache=cache)
            self.addCleanup(execution.close)
            data = execution.solver.mj_data
            initial, rotation = data.xpos.copy(), data.xquat.copy()
            self.assertEqual(data.ncon, 0)
            execution.step(200)
            distance = float(np.linalg.norm(data.xpos-initial, axis=1).max())
            angle = float(np.degrees(2*np.arccos(np.clip(np.abs(np.sum(rotation*data.xquat, axis=1)), 0, 1))).max())
            self.assertLess(distance, .001)
            self.assertLess(angle, .5)
            self.assertIsNone(execution.fault)
            errors = []
            for name in ('left', 'right'):
                local = TcpSolver(execution, name).local
                for q in ([.15, -.9, 1.1, .1, -.3, .1], [-.15, -.8, 1., -.1, -.25, -.1], [.1, -1.1, 1.3, .15, -.4, .1]):
                    target = local.read_kinematics('robot_fk', {'q': q})['pose']
                    solved = local.read_kinematics('robot_ik', dict(seed=None, target_pose_in_base=target))
                    self.assertTrue(solved['within_tolerance'])
                    self.assertTrue(solved['diagnostics']['collision_free'])
                    errors.append(solved['residual'])
            print('ALOHA_ARM_ACCEPTANCE', json.dumps(dict(rest_m=distance, rest_deg=angle, ik=errors)))

    def test_wrapper_rebuilds_committed_entries(self):
        """assemble() (now a wrapper over parts.compose.attach) still writes the committed model, semantics and mount."""
        import re
        import xml.etree.ElementTree as ET
        # Mesh paths are relative to the output folder and the committed files were serialised by an older ElementTree:
        # compare the canonical document with basename asset paths.
        normalise = lambda text: ET.canonicalize(re.sub(r'file="[^"]*/([^/"]+)"', lambda m: 'file="%s"' % m.group(1), text), strip_text=True)
        # Gen3 6-DoF: its arm TCP site sits on end_effector_link, welded below the flange link.
        for entry, arm, gripper in (('franka-panda-robotiq-2f85', 'franka-panda-nohand', 'robotiq-2f85'),
                                    ('flexiv-rizon4-robotiq-2f85', 'flexiv-rizon4', 'robotiq-2f85'),
                                    ('kinova-gen3-robotiq-2f85', 'kinova-gen3', 'robotiq-2f85'),
                                    ('kinova-gen3-6dof-robotiq-2f85', 'kinova-gen3-6dof', 'robotiq-2f85'),
                                    ('universal-robots-ur10e-robotiq-2f140', 'ur10e', 'robotiq-2f140')):
            pack = ROOT/'content/robots/assemblies'/entry
            with tempfile.TemporaryDirectory() as folder:
                built = Path(folder)/entry
                assemble(ROOT/'content/robots/arms'/arm, ROOT/'content/robots/grippers'/gripper, pack/'mount.json', built, name=entry,
                         source_root=ROOT/'third_party/mujoco_menagerie', cache_root=Path(folder)/'cache', reference_assets=True)
                # The bare Panda compensates its gravity, and the gripper on it with it; the recorded assembly keeps its own model.
                fresh_model = (built/entry/'model.xml').read_text(encoding='utf-8')
                if entry == 'franka-panda-robotiq-2f85':
                    fresh_model = re.sub(r' gravcomp="1(\.0)?"', '', fresh_model)
                self.assertEqual(normalise(fresh_model),
                                 normalise((pack/entry/'model.xml').read_text(encoding='utf-8')), entry)
                self.assertEqual(json.loads((built/'semantics.json').read_text()), json.loads((pack/'semantics.json').read_text()), entry)
                fresh, recorded = [json.loads((p/'provenance.json').read_text()) for p in (built, pack)]
                if entry == 'franka-panda-robotiq-2f85':
                    fresh, recorded = [json.loads(re.sub(r'"(ir|manifest)_sha256": "\w+"', '"digest": ""', json.dumps(r)))
                                       for r in (fresh, recorded)]
                for key in ('mount', 'mount_sha256', 'components'):
                    self.assertEqual(fresh[key], recorded[key], f'{entry}/{key}')

    def test_port_assembly_matrix_cpu(self):
        """Any gripper on any arm from part.json ports: direct mating, a registered mating pattern and a generated adapter."""
        from ars.world.robots.parts.compose import assemble_parts
        gripper = ROOT/'content/robots/grippers/robotiq-2f85'
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)/'cache'
            report = {}
            for arm, direct in (('ur5e', True), ('ufactory-xarm7-nohand', True), ('kinova-gen3', True), ('sawyer', False)):
                result = assemble_parts(ROOT/'content/robots/arms'/arm, gripper, Path(folder)/arm, name=arm+'-robotiq-2f85', repo=ROOT,
                                        source_root=ROOT/'third_party/mujoco_menagerie', cache_root=cache, reference_assets=True)
                self.assertEqual(result['ports']['direct'], direct, arm)
                self.assertEqual(result['ports']['adapter'], None if direct else 'generated', arm)
                self.assertEqual(result['checks'][0]['check'], 'payload')
                self.assertNotEqual(result['checks'][0]['passed'], False, arm)
                prepared = RobotManager(Path(folder)/arm, cache).prepare(result['manifest'])
                semantics = prepared.ir.semantics
                self.assertEqual(semantics['channels']['gripper']['actuators'], ['gripper__fingers_actuator'])
                self.assertEqual(semantics['tcp'], {'site': 'assembly_tcp'})
                model = mujoco.MjModel.from_xml_path(str(prepared.xml)); data = mujoco.MjData(model); mujoco.mj_forward(model, data)
                flange = result['ports']['parent_frame']['frame']
                anchor = data.site(flange['site']) if 'site' in flange else data.body(flange['body'])
                root = data.body('assembly_adapter')
                face = anchor.xpos + anchor.xmat.reshape(3, 3) @ np.array(flange.get('position', [0, 0, 0]))
                gap = float(np.linalg.norm(root.xpos - face))
                self.assertAlmostEqual(gap, 0. if direct else .01, places=6, msg=arm)
                report[arm] = dict(direct=direct, yaw_deg=result['ports']['yaw_deg'], yaw_level=result['ports']['yaw_level'],
                                   payload=result['checks'][0], playtest=bool(result.get('playtest')))
            print('port assembly matrix:', json.dumps(report))
            scene = Path(folder)/'scene.json'
            manifest = Path(folder)/'ur5e/manifest.json'
            scene.write_text(json.dumps(dict(schema_version=1, solver='mujoco', bodies=[], ground_height=-10,
                robots=[dict(name='arm', pack=str(manifest), source_root=str(manifest.parent), position=[0, 0, 0])])))
            execution = compile_scene(load_project(scene)[0], device='cpu', use_cuda_graph=False, cache=cache)
            self.addCleanup(execution.close)
            execution.step(100)
            self.assertIsNone(execution.fault)

    def test_whole_pack_provision_cpu(self):
        pack = ROOT/'content/robots/arms/trossen-wx250s'
        manifest = pack/'manifest.json'
        row = dict(entry='trossen-wx250s', names=['WX250S'], gripper=['Parallel Gripper'],
                   arm_count=1, pack=pack.relative_to(ROOT).as_posix())
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            library = run/'library'
            library.mkdir()
            (library/'README.md').write_text('```json robot-index\n'+json.dumps([row])+'\n```', encoding='utf-8')
            with patch('ars.world.robots.parts.provision.resolve', side_effect=lambda text, _: resolve(text, library)):
                result = provision('Robots: 1 WX250S with Parallel Gripper', ROOT, run)
            self.assertEqual(result['status'], 'resolved')
            robot = result['robots'][0]
            self.assertEqual(robot['scene']['pack'], str(manifest))
            self.assertNotIn("pack_sha256", robot["scene"])  # the scene row names the pack; no hash
            self.assertEqual(robot['scene']['source_root'], str(ROOT/'third_party/mujoco_menagerie'))
            self.assertFalse((run/'robots').exists())
            prepared = RobotManager(robot['scene']['source_root'], run/'robot-cache').prepare(manifest)
            self.assertEqual(robot['tcp'], prepared.ir.semantics['tcp'])
            self.assertEqual(robot['arm_joints'], ['waist', 'shoulder', 'elbow', 'forearm_roll', 'wrist_angle', 'wrist_rotate'])
            self.assertEqual(robot['joints'], prepared.ir.semantics['channels']['arm']['actuators'])
            actuator = next(a for a in prepared.ir.actuators if a['name'] == 'gripper')
            self.assertEqual(robot['gripper'], dict(actuator='gripper', map=[[0, actuator['ctrlrange'][0]], [1, actuator['ctrlrange'][1]]]))
            scene = run/'scene.json'
            scene.write_text(json.dumps(dict(schema_version=1, solver='mujoco', bodies=[],
                                             robots=[robot['scene']], ground_height=-10)))
            execution = compile_scene(load_project(scene)[0], device='cpu', use_cuda_graph=False, cache=run/'cache')
            self.addCleanup(execution.close)
            self.assertEqual(str(execution.model.device), 'cpu')

    def test_replay_bindings_within_actuator_ranges(self):
        """Every pack's replay map anchors lie in its actuator ranges; the 007 fixture replays without clipping."""
        from ars.world.robots.library.catalog import pack_source_root
        from ars.base.contracts.recording.replay_mapping import clip_targets, targets, validate_bindings
        fixture = json.loads((ROOT/'tests/fixtures/replay/aloha-coffee-2s.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as folder:
            for path in sorted((ROOT / 'content/robots').rglob('replay_bindings.json')):
                manifest = path.with_name('manifest.json')
                source = pack_source_root(manifest, repo=ROOT)
                prepared = RobotManager(source, folder).prepare(manifest)
                ranges = {a['name']: a['ctrlrange'] if a['ctrllimited'] else None for a in prepared.ir.actuators}
                for dataset, entry in json.loads(path.read_text(encoding='utf-8')).items():
                    with self.subTest(pack=path.parent.name, dataset=dataset):
                        if dataset == fixture['source']['dataset']:
                            recording = fixture
                        else:
                            entry = dict(bindings=[b for b in entry['bindings'] if 'ik' not in b])
                            recording = dict(schema='ars.recording.v2', streams={
                                b['stream']: dict(kind='joint_position', role='action', names=b['actuators']) for b in entry['bindings']})
                        validate_bindings(entry, recording, {b['instance']: ranges for b in entry['bindings']})
                        if recording is fixture:
                            for binding in entry['bindings']:
                                stream = fixture['streams'][binding['stream']]
                                self.assertEqual(clip_targets(targets(stream, binding, None), binding, ranges)[1], [])
