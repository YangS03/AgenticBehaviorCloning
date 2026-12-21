import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ars.agent_workflows_verified.checks import seal
from ars.agent_workflows_verified.scene_tools.lib import sha256_file

MOUNT = dict(position=dict(value=[0, 0, .01]), quaternion=dict(value=[0, 0, -.38, .92]),
             tcp_body=dict(value='base_mount'), tcp_position=dict(value=[0, 0, .134]))
ARM = dict(channels=dict(arm=dict(actuators=['a1', 'a2'])))
ENTRY = dict(entry='arm-gripper', arm='content/robots/arm', gripper_pack='gripper', mount='arm-gripper-mount.json')


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')
    return path


class PublishRobots(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='robot-evidence-'))
        self.repo, self.scene = self.root/'repo', self.root/'scene'
        write(self.repo/'content/robots'/ENTRY['mount'], MOUNT)
        write(self.repo/ENTRY['arm']/'semantics.json', ARM)
        pack = write(self.scene/'dependencies/d/packs/p/manifest.json', dict(id='arm-gripper'))
        write(pack.parent/'provenance.json', dict(mount=MOUNT, mount_sha256='m'))
        write(pack.parent/'semantics.json', ARM)
        self.ir = write(self.root/'cache/ir.json', {})
        robots = [dict(name='robot_1', pack='dependencies/d/packs/p/manifest.json', source_root='dependencies/d'),
                  dict(name='robot_2', pack='dependencies/d/packs/p/manifest.json', source_root='x')]
        write(self.scene/'scene.json', dict(robots=robots))
        write(self.scene/'.recon/workspace.json', dict(output_root=str(self.root/'checks'), ars=dict(candidate='c'*40), env={}))
        self.check = self.root/'checks/runs/scene/head'
        write(self.check/'inputs/task.json', dict(attempts=[]))
        self.calls = []

    def run_ars(self, ws, args, run_dir):
        self.calls.append(args[:2])
        return True, dict(status='PREPARED', ir=str(self.ir), sha256='irsha'), '', ''

    def self_contacts(self, ir, robot):
        self.calls.append(['self_contacts', robot['name']])
        if robot['name'] != 'robot_1':
            return {}, []
        return {('robot_1/link1', 'robot_1/link7'): 3.25e-05}, [('robot_1/link6', 'robot_1/link7')]

    def test_rows_of_every_scene_robot(self):
        spec = dict(entry=ENTRY, robots=[dict(scene=dict(name='robot_1')), dict(scene=dict(name='robot_2'))])
        other = write(self.scene/'dependencies/d/packs/q/manifest.json', dict(id='agent-pack'))  # robot_2 swapped its pack
        scene = json.loads((self.scene/'scene.json').read_text())
        scene['robots'][1]['pack'] = other.relative_to(self.scene).as_posix()
        write(self.scene/'scene.json', scene)
        with patch.object(seal, 'run_ars', self.run_ars), patch.object(seal, '_self_contacts', self.self_contacts):
            seal.publish_robots(self.check, self.scene, spec, self.repo)
        data = json.loads((self.check/'inputs/task.json').read_text())
        self.assertEqual(data['attempts'], [])  # the driver's other evidence stays
        self.assertEqual(list(data['robots']), ['robot_1', 'robot_2'])
        self.assertEqual(self.calls, [['robots', 'prepare'], ['self_contacts', 'robot_1'],
                                      ['robots', 'prepare'], ['self_contacts', 'robot_2']])  # no scene build
        # robot_2's pack is not the one the driver provisioned and no library row names it: no assembly record
        self.assertEqual(set(data['robots']['robot_2']), {'prepare', 'ir', 'initial_contacts'})
        row = data['robots']['robot_1']
        for name, ref in row.items():
            self.assertEqual(sha256_file(ref['path']), ref['sha256'], name)
        self.assertEqual(row['ir']['path'], str(self.ir))
        assembly = json.loads(Path(row['assembly']['path']).read_text())
        self.assertNotIn('pack_sha256', assembly)  # computed from the scene pack now: no revision to bind
        self.assertEqual(assembly['reference'], assembly['assembled'])
        self.assertEqual(assembly['reference']['mount_transform'], [0, 0, .01, 0, 0, -.38, .92])
        contacts = json.loads(Path(row['initial_contacts']['path']).read_text())
        self.assertEqual((contacts['robots'], contacts['complete'], contacts['penetration_m']),
                         (['robot_1', 'robot_2'], True, [3.25e-05]))
        self.assertEqual(contacts['exclusions'], ['robot_1/link6 / robot_1/link7'])
        self.assertEqual(contacts['scene_sha256'], sha256_file(self.scene/'scene.json'))

    def test_a_library_pack_the_agent_picked_is_compared_with_its_index_row(self):
        (self.repo/'content/robots/README.md').write_text(
            '```json robot-index\n' + json.dumps([ENTRY]) + '\n```\n', encoding='utf-8')
        with patch.object(seal, 'run_ars', self.run_ars), patch.object(seal, '_self_contacts', self.self_contacts):
            seal.publish_robots(self.check, self.scene, None, self.repo)
        rows = json.loads((self.check/'inputs/task.json').read_text())['robots']
        for name in ('robot_1', 'robot_2'):
            assembly = json.loads(Path(rows[name]['assembly']['path']).read_text())
            self.assertEqual(assembly['reference'], assembly['assembled'], name)
            self.assertEqual(assembly['arm'], dict(local_id=ENTRY['arm']))

    def test_a_composed_pack_is_compared_with_its_composition(self):
        for name, actuators in (('arm', ['a1', 'a2']), ('jaws', ['fingers'])):
            write(self.repo/'content/robots'/name/'manifest.json', dict(id=name))
            write(self.repo/'content/robots'/name/'semantics.json', dict(channels=dict(main=dict(actuators=actuators))))
        composition = dict(schema='ars.robot-composition.v1', name='arm-jaws',
                           root=dict(instance='arm', part=dict(pack='content/robots/arm')),
                           edges=[dict(parent='arm', port='flange', child=dict(instance='jaws', part=dict(pack='content/robots/jaws')))])
        pack = write(self.scene/'.agent/robots/c/manifest.json', dict(id='arm-jaws'))
        write(pack.parent/'provenance.json', dict(
            composition=composition, composer='ars-compose-tree-1', assembly_id='abc',
            instances=dict(arm=dict(pack='content/robots/arm', prefix='arm__'), jaws=dict(pack='content/robots/jaws', prefix='jaws__')),
            edges=[dict(edge=0, ports=dict(parent='arm', parent_port='flange', child='jaws', child_port='base'))]))
        tcp = dict(site='jaws__tcp')
        write(pack.parent/'semantics.json', dict(tcp=tcp, channels=dict(
            arm=dict(actuators=['arm__a1', 'arm__a2']), jaws=dict(actuators=['jaws__fingers']))))
        write(self.scene/'scene.json', dict(robots=[dict(name='robot_1', pack='.agent/robots/c/manifest.json',
                                                         source_root='.agent/robots/c')]))
        write(self.ir, dict(model=dict(semantics=dict(tcp=tcp), sites=[dict(name='jaws__tcp')], bodies=[dict(name='arm__link1')],
                                       actuators=[dict(name=n) for n in ('arm__a1', 'arm__a2', 'jaws__fingers')])))
        with patch.object(seal, 'run_ars', self.run_ars), patch.object(seal, '_self_contacts', self.self_contacts):
            seal.publish_robots(self.check, self.scene, None, self.repo)
        row = json.loads((self.check/'inputs/task.json').read_text())['robots']['robot_1']
        self.assertEqual(set(row), {'prepare', 'ir', 'assembly', 'initial_contacts'})
        assembly = json.loads(Path(row['assembly']['path']).read_text())
        self.assertEqual(assembly['pack'], dict(local_id='.agent/robots/c/manifest.json'))
        self.assertEqual(assembly['reference'], assembly['assembled'])
        self.assertEqual(assembly['reference'], dict(mount_transform=[['arm', 'flange', 'jaws', None]], tcp=tcp,
                                                     joint_mapping=['arm__a1', 'arm__a2', 'jaws__fingers']))
        write(self.ir, dict(model=dict(semantics={}, sites=[], bodies=[], actuators=[dict(name='arm__a1')])))  # parts lost in the composite
        with patch.object(seal, 'run_ars', self.run_ars), patch.object(seal, '_self_contacts', self.self_contacts):
            seal.publish_robots(self.check, self.scene, None, self.repo)
        row = json.loads((self.check/'inputs/task.json').read_text())['robots']['robot_1']
        assembly = json.loads(Path(row['assembly']['path']).read_text())
        self.assertEqual(assembly['assembled']['joint_mapping'], ['arm__a1'])
        self.assertEqual(assembly['assembled']['tcp'], {})

    def test_failed_steps_and_other_entries_leave_fields_out(self):
        spec = dict(entry=dict(entry='whole', pack='content/robots/whole'),
                    robots=[dict(scene=dict(name='robot_1'))])
        with patch.object(seal, 'run_ars', lambda *args: (False, None, '', 'failed')):
            seal.publish_robots(self.check, self.scene, spec, self.repo)
        self.assertEqual(json.loads((self.check/'inputs/task.json').read_text())['robots'], {'robot_1': {}, 'robot_2': {}})


class FrameEquivalence(unittest.TestCase):
    def test_tip_on_rotated_fixed_child(self):
        from types import SimpleNamespace
        from ars.agent_workflows_verified.checks.robot_frames import compare_semantics

        q = 2 ** -.5
        bodies = [dict(id=1, name='finger'), dict(id=2, name='pad', parentid=1,
                                                  pos=[.02, 0, 0], quat=[q, 0, 0, q])]
        site = dict(name='contact', bodyid=2, pos=[.01, 0, 0], quat=[1, 0, 0, 0])
        ir = SimpleNamespace(bodies=bodies, joints=[dict(bodyid=1)], sites=[site])
        local = dict(body='finger', position=[.02, .01, 0], quaternion=[0, 0, -q, -q])
        reference = dict(gripper_tips={'jaw': {'left_tip': local}})
        prepared = dict(gripper_tips={'jaw': {'left_tip': {'site': 'contact'}}})
        def compare():
            return compare_semantics(ir, reference, prepared)[0]
        self.assertTrue(compare())
        site['pos'][0] += 2e-6
        self.assertFalse(compare())
        site['pos'][0] = .01
        site['quat'] = [1, 0, 0, 2e-6]
        self.assertFalse(compare())
        site['quat'] = [1, 0, 0, 0]
        ir.joints.append(dict(bodyid=2))
        self.assertFalse(compare())


class SelfContacts(unittest.TestCase):
    """_self_contacts: the prepared model alone at home + initial_joints; filtered overlaps are exclusions."""
    XML = """<mujoco><worldbody>
      <body name="base"><geom type="box" size=".1 .1 .1"/>
        <body name="arm"><joint name="j1" type="hinge" axis="0 0 1"/><geom type="box" size=".085 .05 .05" pos=".235 0 0"/>
          <body name="hand" pos=".3 0 0"><joint name="j2" type="hinge" axis="0 0 1"/>
            <geom type="box" size=".12 .02 .02" pos=".12 0 0"/></body></body></body></worldbody></mujoco>"""

    def contacts(self, joints):
        root = Path(tempfile.mkdtemp(prefix='self-contacts-'))
        (root/'robot').mkdir()
        (root/'robot/ars_resolved.xml').write_text(self.XML, encoding='utf-8')
        ir = write(root/'ir.json', dict(model=dict(semantics=dict(home='home'), keyframes=[dict(name='home', qpos=[0., 0.])])))
        return seal._self_contacts(ir, dict(name='r', initial_joints=joints))

    def test_a_folded_hand_penetrates_the_base_and_parents_are_exclusions(self):
        kept, filtered = self.contacts({'j2': 3.14159})  # the hand folds back into the base
        self.assertEqual(list(kept), [('r/base', 'r/hand')])
        self.assertAlmostEqual(kept[('r/base', 'r/hand')], .04, places=3)
        self.assertEqual(filtered, [('r/arm', 'r/hand')])  # parent and child

    def test_home_pose_has_no_self_penetration(self):
        self.assertEqual(self.contacts({}), ({}, [('r/arm', 'r/hand')]))


class AgentCommand(unittest.TestCase):
    """`<C> --robot-evidence` (driver/checks.py): the same rows for the committed HEAD, on demand."""
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='robot-evidence-cli-'))
        self.scene = self.root/'scene'

    def workspace(self, env):
        write(self.scene/'.recon/workspace.json', dict(output_root=str(self.root/'checks'), scene_id='scene',
                                                       ars=dict(src=str(self.root/'repo/src'), candidate='c'*40), env=env))

    def test_publishes_for_the_head_from_the_run_robot_spec(self):
        from ars.agent_workflows_verified.driver import checks
        spec = write(self.root/'robot_spec.json', dict(robots=[]))
        self.workspace(dict(robot_spec=str(spec)))
        calls = []
        with patch('ars.agent_workflows_verified.scene_tools.workspace.head', lambda root: 'a'*40),              patch.object(seal, 'publish_robots', lambda *args: calls.append(args)):
            checks._robot_evidence(str(self.scene))
        self.assertEqual(calls, [(self.root/'checks/runs/scene'/('a'*12), self.scene.resolve(), dict(robots=[]), self.root/'repo')])

    def test_a_run_without_robot_spec_publishes_the_scene_robots(self):
        from ars.agent_workflows_verified.driver import checks
        self.workspace({})
        calls = []
        with patch('ars.agent_workflows_verified.scene_tools.workspace.head', lambda root: 'a'*40), \
                patch.object(seal, 'publish_robots', lambda *args: calls.append(args)):
            checks._robot_evidence(str(self.scene))
        self.assertEqual(calls, [(self.root/'checks/runs/scene'/('a'*12), self.scene.resolve(), None, self.root/'repo')])


if __name__ == '__main__':
    unittest.main()
