"""Task robot lines resolve by the parallel library index."""
import json
from pathlib import Path
import tempfile
import unittest
from ars.world.robots.library.provision import load_index, resolve, support_index


class RobotProvisionTests(unittest.TestCase):
    def test_task_robot_lines(self):
        library = Path(__file__).resolve().parents[2]/'content/robots'
        for text, entry, count in [
            ('Robots: xArm7.', 'ufactory-xarm7', 1),
            ('Robots: WidowX 250 6-DoF.', 'trossen-wx250s', 1),
            ('Robots: 1 Franka Panda with Robotiq 2F-85 (DROID).', 'franka-panda-robotiq-2f85', 1),
            ('机器人：2 台 Flexiv Rizon 4 机械臂，各装一个 Robotiq 2F-85 夹爪（双臂）', 'flexiv-rizon4-robotiq-2f85', 2)]:
            result = resolve(text, library)
            self.assertEqual(result['entry']['entry'], entry)
            self.assertEqual(len(result['instances']), count)
            self.assertEqual(len(set(result['instances'])), count)
        result = resolve('Robots: unknown robot.', library)
        self.assertEqual(result['status'], 'agent')
        self.assertEqual(result['instances'], [])
        self.assertIn('No unique library entry', result['reason'])

    def test_a_new_robot_takes_the_recommended_control_mode(self):
        from ars.world.robots.library.provision import with_mode
        library = Path(__file__).resolve().parents[2]/'content/robots'
        row = dict(name='arm')
        self.assertEqual(with_mode(row, library/'arms/ur10e'), dict(row, controller_mode='servoj'))
        self.assertEqual(with_mode(row, library/'arms/so101'), dict(row, controller_mode='position (mode 0)'))
        self.assertEqual(with_mode(dict(row, controller_mode='model_pd'), library/'arms/ur10e')['controller_mode'], 'model_pd')
        self.assertEqual(with_mode(row, library/'assemblies/franka-fr3-duo')['controller_mode'],
                         dict(left_='joint_impedance', right_='joint_impedance'))
        self.assertEqual(with_mode(row, library/'arms/pollen-reachy2-left'), row)   # its groups run their modes by themselves
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(with_mode(row, Path(folder)), row)                      # a pack without a record

    def test_the_recommended_mode_of_every_pack_is_one_it_accepts(self):
        import mujoco
        from ars.base.contracts.robots import controller
        from ars.world.robots.actuators.mode import driven
        from ars.world.robots.library.catalog import pack_source_root
        from ars.world.robots.library.provision import with_mode
        from ars.world.robots.manager import RobotManager
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as cache:
            for path in sorted((root/'content/robots').glob('*/*/controller.json')):
                mode = with_mode({}, path.parent).get('controller_mode')
                if mode is None:
                    continue
                with self.subTest(pack=path.parent.name, mode=mode):
                    manifest = path.with_name('manifest.json')
                    manager = RobotManager(pack_source_root(manifest, menagerie=root/'third_party/mujoco_menagerie'), cache)
                    joints = list(driven(mujoco.MjModel.from_xml_path(str(manager.prepare(manifest).xml))))
                    controller.chosen_mode(controller.load(path.parent), joints, mode)

    def test_support_bases_prevent_arm_only_resolution(self):
        # Support/mobile-base packs (e.g. agilex-tracer-2, franka-tmr-v02) are not standalone whole robots in
        # robot-index; naming an arm on a base must return status='agent' so the run composes them instead of
        # silently provisioning the arm alone.
        library = Path(__file__).resolve().parents[2]/'content/robots'
        supports = {row['entry']: row for row in support_index(library)}
        self.assertIn('agilex-tracer-2', supports)
        self.assertIn('franka-tmr-v02', supports)
        self.assertIn('clearpath-ridgeback', supports)
        for text, expected in [
            ('Robots: ARX L5 on Tracer 2.', ('arx-l5', 'agilex-tracer-2')),
            ('Robots: 2 ARX L5 on AgileX Tracer 2.0.', ('arx-l5', 'agilex-tracer-2')),
            ('Robots: Franka Panda with Robotiq 2F-85 on Franka TMR v0.2.', ('franka-panda-robotiq-2f85', 'franka-tmr-v02')),
            ('Robots: UR10e with Robotiq 2F-140 on Clearpath Ridgeback.', ('universal-robots-ur10e-robotiq-2f140', 'clearpath-ridgeback')),
            ('Robots: AgileX Tracer 2.', ('agilex-tracer-2',)),
        ]:
            result = resolve(text, library)
            self.assertEqual(result['status'], 'agent', text)
            self.assertEqual(result['instances'], [], text)
            for name in expected:
                self.assertIn(name, result['reason'], text)
        # Standalone indexed robots remain unaffected (no false match on support bases).
        for text, entry in [
            ('Robots: ARX L5.', 'arx-l5'),
            ('Robots: Unitree G1 with Dex3.', 'unitree-g1-dex3'),
            ('Robots: 1 Franka Panda with Robotiq 2F-85 (DROID).', 'franka-panda-robotiq-2f85'),
        ]:
            result = resolve(text, library)
            self.assertEqual(result['status'], 'resolved', text)
            self.assertEqual(result['entry']['entry'], entry, text)
        # A pre-composed library entry that already includes the named support base still resolves cleanly.
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            base = repo/'content/robots/demo-tracer-2'
            base.mkdir(parents=True)
            (base/'manifest.json').write_text('{}', encoding='utf-8')
            (base/'part.json').write_text(json.dumps({'roles': ['support']}), encoding='utf-8')
            (base/'README.md').write_text('# Demo Tracer 2.0\n', encoding='utf-8')
            lib = repo/'content/robots'
            (lib/'combo').mkdir(parents=True)
            (lib/'combo/composition.json').write_text(json.dumps({
                'root': {'part': {'pack': 'content/robots/demo-tracer-2'}},
                'edges': [{'child': {'part': {'pack': 'content/robots/demo-arm'}}}]}), encoding='utf-8')
            rows = [dict(entry='demo-arm-on-tracer', names=['Demo Arm on Demo Tracer 2'],
                         composition='combo/composition.json')]
            (lib/'README.md').write_text('```json robot-index\n'+json.dumps(rows)+'\n```', encoding='utf-8')
            resolved = resolve('Robots: Demo Arm on Demo Tracer 2', lib)
            self.assertEqual(resolved['status'], 'resolved')
            self.assertEqual(resolved['entry']['entry'], 'demo-arm-on-tracer')

    def test_index_rows_select_themselves(self):
        load_index(Path(__file__).resolve().parents[2]/'content/robots')
        row = dict(entry='arm', names=['Arm'], pack='content/robots/arm')
        for rows, message in [([row, row], 'repeated entries arm'),
                              ([row, dict(row, entry='arm-b')], "entry arm: 'Arm' selects \\['arm', 'arm-b'\\]")]:
            with tempfile.TemporaryDirectory() as folder:
                (Path(folder)/'README.md').write_text('```json robot-index\n'+json.dumps(rows)+'\n```', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, message):
                    resolve('Robots: Arm', folder)

    def test_whole_pack_index(self):
        row = dict(entry='integrated-arm', names=['Integrated Arm'], gripper=['Parallel Gripper'],
                   arm_count=1, pack='content/robots/integrated-arm')
        with tempfile.TemporaryDirectory() as folder:
            library = Path(folder)
            (library/'README.md').write_text('```json robot-index\n'+json.dumps([row])+'\n```', encoding='utf-8')
            result = resolve('Robots: 2 Integrated Arm with Parallel Gripper', library)
            self.assertEqual(result['status'], 'resolved')
            self.assertEqual(result['entry'], row)
            self.assertEqual(result['instances'], ['robot_1', 'robot_2'])
            self.assertEqual(resolve('Robots: Integrated Arm', library)['status'], 'agent')

    def test_mixed_index_row_rejected(self):
        row = dict(entry='integrated-arm', names=['Integrated Arm'], gripper=['Parallel Gripper'],
                   arm_count=1, pack='content/robots/integrated-arm', arm='content/robots/arm')
        with tempfile.TemporaryDirectory() as folder:
            library = Path(folder)
            (library/'README.md').write_text('```json robot-index\n'+json.dumps([row])+'\n```', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'integrated-arm.*either pack or arm, gripper_pack, mount'):
                resolve('Robots: Integrated Arm with Parallel Gripper', library)

    def test_provision_repo_local_sources(self):
        import os
        import xml.etree.ElementTree as ET
        from ars.world.assets.sources import digest
        from ars.world.robots.library.authoring import publish
        from ars.world.robots.manager import RobotManager
        from ars.world.robots.parts.provision import provision
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            repo = root/'repo'
            (repo/'.git').mkdir(parents=True)
            library = repo/'content/robots'
            upstream = library/'vendor-model/upstream'
            upstream.mkdir(parents=True)
            mesh = upstream/'shape.obj'
            mesh.write_text('v 0 0 0\nv .1 0 0\nv 0 .1 0\nv 0 0 .1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n')
            arm, gripper = repo/'content/robots/arm', library/'gripper'
            semantics = dict(home='home', joint_groups={'arm':['axis']},
                             channels={'arm':{'actuators':['drive'], 'meaning':'joint effort'}})
            for pack in (arm, gripper):
                relative = Path(os.path.relpath(mesh, pack/pack.name)).as_posix()
                xml = ET.fromstring(f'<mujoco><asset><mesh name="shape" file="{relative}"/></asset>'
                    '<worldbody><body name="tip"><joint name="axis"/><geom name="shape" type="mesh" mesh="shape"/></body></worldbody>'
                    '<actuator><motor name="drive" joint="axis" ctrlrange="-1 1"/></actuator>'
                    '<keyframe><key name="home" qpos="0" ctrl="0"/></keyframe></mujoco>')
                if pack == arm:
                    # XML traversal sees the child first; MuJoCo numbers the parent geoms first.
                    tip = xml.find('.//body')
                    child = ET.SubElement(tip, 'body', name='housing')
                    ET.SubElement(child, 'geom', name='child_visual', size='.01', pos='0 .03 0')
                    ET.SubElement(tip, 'geom', name='parent_visual', size='.01', pos='0 .05 0')
                references = [{'path':Path(os.path.relpath(repo, pack)).as_posix(),
                               'files':{mesh.relative_to(repo).as_posix():digest(mesh)}}]
                publish(pack, pack.name, xml, semantics, {'references':references})
            cited = lambda value: {'value':value, 'source':'synthetic test fixture'}
            mount = {key:cited(value) for key,value in dict(flange={'body':'tip'}, position=[0,0,.2],
                     quaternion=[0,0,0,1], tcp_body='tip', tcp_position=[0,0,.1]).items()}
            (library/'mount.json').write_text(json.dumps(mount))
            combo = library/'combined'
            combo.mkdir()
            (combo/'manifest.json').write_text(json.dumps({'overrides':[]}))
            row = dict(entry='combined', names=['Example Arm'], gripper=['Example Gripper'], arm_count=1,
                       arm='content/robots/arm', gripper_pack='gripper', mount='mount.json')
            (library/'README.md').write_text('```json robot-index\n'+json.dumps([row])+'\n```')
            result = provision('Robots: Example Arm with Example Gripper', repo, root/'run')
            scene = result['robots'][0]['scene']
            manager = RobotManager(scene['source_root'], root/'reader-cache')
            from ars.world.robots.library import references as refs
            from unittest.mock import patch
            write_json = refs.atomic_json
            def inspect_then_write(path, value):
                if path.name == 'bundle.json':
                    self.assertFalse(any(not (entry/'bundle.json').is_file() for entry in manager.cache.iterdir()
                                         if not entry.name.startswith('.')))
                write_json(path, value)
            with patch.object(refs, 'atomic_json', side_effect=inspect_then_write) as writer:
                prepared = manager.prepare(scene['pack'])
            self.assertTrue(any(call.args[0].name == 'bundle.json' for call in writer.call_args_list))
            self.assertTrue((prepared.directory/'bundle.json').is_file())
            self.assertEqual(result['robots'][0]['arm_joints'], ['axis'])
            self.assertIn(str(mesh), prepared.ir.source['references'])
            self.assertIn(str(arm/'arm/model.xml'), prepared.ir.source['references'])
            self.assertFalse(list(Path(scene['source_root']).rglob('*.obj')))
            sensor = Path(__file__).resolve().parents[2]/'content/robots/sensors/intel-realsense-d405'
            from ars.world.robots.parts.sensors.binding import check_request
            request = dict(robot=scene, sensor=dict(pack=str(sensor/'manifest.json'),
                           pack_sha256=digest(sensor/'manifest.json'), source_root=str(sensor)),
                           id='wrist', mode='end_effector', pose=dict(position=[0,0,.2], quaternion=[0,0,0,1]))
            bound = check_request(request, root/'run/robot-cache')
            self.assertTrue(bound['passed'], bound['rows'])
            self.assertEqual(bound['stream'], 'color')
            # A referenced file resolves by path: changed content loads as it is now.
            mesh.write_text(mesh.read_text()+'# changed\n')
            self.assertEqual(manager.prepare(scene['pack']).ir.source['references'][str(mesh)], digest(mesh))
            mesh.unlink()
            with self.assertRaisesRegex(FileNotFoundError, 'robot reference missing'):
                manager.prepare(scene['pack'])


class ReplayBindingTests(unittest.TestCase):
    def setUp(self):
        from ars.base.contracts.recording.replay_mapping import validate_bindings
        self.validate = validate_bindings
        root = Path(__file__).resolve().parents[2]
        self.recording = json.loads((root/'tests/fixtures/replay/aloha-coffee-2s.json').read_text())
        self.entry = json.loads((root/'content/robots/assemblies/aloha/replay_bindings.json').read_text())['lerobot/aloha_static_coffee']
        self.actuators = {0: [a for b in self.entry['bindings'] for a in b['actuators']]}

    def test_good_bindings(self):
        self.validate(self.entry, self.recording, self.actuators)

    def test_unbound_dimension(self):
        self.entry['bindings'].pop()
        with self.assertRaisesRegex(ValueError, 'unbound stream dimensions'):
            self.validate(self.entry, self.recording, self.actuators)

    def test_double_bound_actuator(self):
        self.entry['bindings'][3]['actuators'] = self.entry['bindings'][1]['actuators']
        with self.assertRaisesRegex(ValueError, 'actuator bound twice'):
            self.validate(self.entry, self.recording, self.actuators)

    def test_anchors_checked_and_samples_clipped(self):
        from ars.base.contracts.recording.replay_mapping import clip_targets, targets
        ranges = {0: dict.fromkeys(self.actuators[0])}
        ranges[0]['right/gripper'] = [.002, .037]
        self.validate(self.entry, self.recording, ranges)
        ranges[0]['right/gripper'] = [.004, .037]
        with self.assertRaisesRegex(ValueError, r'right_gripper -> 0\.right/gripper: map anchor maps to 0\.002, outside the actuator range \[0\.004, 0\.037\]'):
            self.validate(self.entry, self.recording, ranges)
        binding = self.entry['bindings'][3]
        binding['map'] = [[0, .004], [1, .037]]
        stream = self.recording['streams']['right_gripper']
        stream['values'][5] = stream['values'][7] = [-.1]
        self.validate(self.entry, self.recording, ranges)
        rows, records = clip_targets(targets(stream, binding, None), binding, ranges[0])
        self.assertEqual(rows[5], [.004])
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual((record['stream'], record['actuator'], record['count'], record['first']['sample'], record['first']['applied']),
                         ('right_gripper', 'right/gripper', 2, 5, .004))
        self.assertAlmostEqual(record['max_excess'], .0033)
        self.assertEqual(record['fraction'], 2/len(rows))

    def test_positional_binding_must_follow_recorded_names(self):
        # A by-position binding that pairs recorded joints with differently named actuators is refused (here two
        # finger pairs listed in the other order); the message names the pairs and the fix.
        names = ['kLeftHandThumb0', 'kLeftHandThumb1', 'kLeftHandMiddle0', 'kLeftHandMiddle1', 'kLeftHandIndex0', 'kLeftHandIndex1']
        actuators = [f'left_hand_{n}_joint_motor' for n in ('thumb_0', 'thumb_1', 'index_0', 'index_1', 'middle_0', 'middle_1')]
        recording = dict(schema='ars.recording.v2', streams=dict(hand=dict(role='action', names=names)))
        entry = dict(bindings=[dict(instance='robot', stream='hand', actuators=actuators, map=None)])
        with self.assertRaisesRegex(ValueError, r"hand: actuators are bound by position, but the recorded names decide another "
                                    r"order \(kLeftHandMiddle0 -> left_hand_index_0_joint_motor, .*\); list the actuators as "
                                    r"\['left_hand_thumb_0_joint_motor', 'left_hand_thumb_1_joint_motor', 'left_hand_middle_0_joint_motor'"):
            self.validate(entry, recording, {'robot': actuators})
        entry['bindings'][0]['actuators'] = [actuators[i] for i in (0, 1, 4, 5, 2, 3)]
        self.validate(entry, recording, {'robot': actuators})
        # The same for any named stream: an arm with two joints swapped.
        binding = self.entry['bindings'][0]
        binding['actuators'][1], binding['actuators'][2] = binding['actuators'][2], binding['actuators'][1]
        with self.assertRaisesRegex(ValueError, r'left_arm: .*left_shoulder -> left/elbow, left_elbow -> left/shoulder'):
            self.validate(self.entry, self.recording, self.actuators)
        # Names that decide nothing, and v1 placeholder names, keep the positional binding.
        from ars.base.contracts.recording.replay_mapping import name_order
        self.assertIsNone(name_order(['shoulder_pan', 'shoulder_lift', 'elbow'], ['joint1', 'joint2', 'joint3']))
        self.assertIsNone(name_order([f'joint_{i}' for i in range(7)], [f'actuator{i}' for i in range(1, 8)]))
        self.assertEqual(name_order([f'panda_joint{i}' for i in range(1, 8)], [f'actuator{i}' for i in range(1, 8)]), list(range(7)))
        v1 = dict(schema='ars.droid-recording.v1', actions=dict(joint_position=[[0.]*3], gripper_position=[0.]))
        self.validate(dict(bindings=[dict(instance='r', stream='joint_position', actuators=['j3', 'j2', 'j1']),
                                     dict(instance='r', stream='gripper', actuators=['g'])]), v1, {'r': ['j1', 'j2', 'j3', 'g']})

    def test_replay_preflight_reports_mapping_problem(self):
        from ars.agent_workflows_verified.driver.replay import mapping_problem
        robots = [dict(scene=dict(name=0), channels=dict(arm=dict(ranges=dict.fromkeys(self.actuators[0]))))]
        mapping = dict(self.entry, schema='ars.replay-mapping.v2')
        self.assertIsNone(mapping_problem(mapping, self.recording, robots))
        mapping['bindings'][0]['actuators'] = mapping['bindings'][0]['actuators'][::-1]
        self.assertIn('recorded names decide another order', mapping_problem(mapping, self.recording, robots))
        self.assertIsNone(mapping_problem(dict(instance='arm', joints=[], gripper={}), self.recording, robots))

    def test_mapping_v2_per_actuator_affine(self):
        from ars.base.contracts.recording.replay_mapping import affine
        mapping = dict(schema='ars.replay-mapping.v2', bindings=[
            dict(instance='robot_1', stream='hand', actuators=['a', 'b'],
                 map=[[[0, 1], [1, -1]], [[0, .1], [2, .5]]]),
            dict(instance='robot_2', stream='hand', actuators=['a', 'b'], map=None)])
        recording = dict(schema='ars.recording.v2', streams={'hand': dict(role='action', names=['one', 'two'])})
        self.validate(mapping, recording, {'robot_1': ['a', 'b'], 'robot_2': ['a', 'b']})
        self.assertEqual(affine([.25, .5], mapping['bindings'][0]['map']), [.5, .2])
        self.assertEqual(affine([.25, .5], mapping['bindings'][1]['map']), [.25, .5])
