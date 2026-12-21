"""video-replay-compose: routing, the driver's check of the agent's composed robot and replay mapping, its prompt."""
import asyncio
import json
import re
import shutil
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace

from ars.agent_workflows_verified import assemble, profiles
from ars.world.robots.library.provision import resolve
from ars.agent_workflows_verified.driver.replay import composed_problem, recorded_base
from ars.base.contracts.recording.streams import streams
from ars.agent_workflows_verified.flows.real2sim import replay as r2s_replay
from ars.agent_workflows_verified.driver import stage as driver_stage
from ars.agent_workflows_verified.flows.real2sim import flow as r2s_flow

LIBRARY_ROW = dict(entry='arm-x', names=['Arm X'], pack='packs/arm-x')
RECORDING = dict(schema='ars.droid-recording.v1', world_frame='robot base; metres; Z-up', principal_camera='cam',
                 control=dict(t_s=[0., .1]), initial=dict(joint_positions=[.1, -.2], gripper_position=0.),
                 actions=dict(joint_position=[[.1, -.2], [.2, -.1]], gripper_position=[0., 1.]))
ROBOTS = [dict(scene=dict(name='robot_1'), channels=dict(
    arm=dict(kind='arm', actuators=['a1', 'a2'], servo_joints=['j1', 'j2'], ranges=dict(a1=[-3, 3], a2=[-3, 3])),
    gripper=dict(kind='gripper', actuators=['g'], servo_joints=[None], ranges=dict(g=[0, 255]))))]
MAPPING = dict(schema='ars.replay-mapping.v2', ignored={}, bindings=[
    dict(instance='robot_1', stream='joint_position', actuators=['a1', 'a2'], map=None),
    dict(instance='robot_1', stream='gripper', actuators=['g'], map=[[0, 0], [1, 255]])])
BASE = dict(position=[0, 0, 0], quaternion=[0, 0, 0, 1])
NAMES = re.compile(r'franka|panda|robotiq|2f-85|2f85|droid|fr3|emika', re.I)


def robot(**fields):
    return SimpleNamespace(**dict(dict(name='robot_1', position=(0., 0., 0.), quaternion=(0., 0., 0., 1.),
                                       initial_joints={'j1': .1, 'j2': -.2}), **fields))


class Fixture(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='replay-compose-'))
        self.addCleanup(shutil.rmtree, self.root, True)
        self.library = self.root/'library'
        self.library.mkdir()
        (self.library/'README.md').write_text('```json robot-index\n'+json.dumps([LIBRARY_ROW])+'\n```\n', encoding='utf-8')

    def named(self, library):
        # as Pipeline.robot_named with the cli ports
        if library is None or not (library/'README.md').is_file():return None
        return lambda text: resolve(text, library)['status'] == 'resolved'

    def inputs(self, name, task, recording=True):
        path = self.root/name
        (path/'videos').mkdir(parents=True)
        (path/'videos'/'cam.mp4').write_bytes(b'')
        (path/'task.md').write_text(task, encoding='utf-8')
        if recording:(path/'recording.json').write_text(json.dumps(RECORDING), encoding='utf-8')
        return path


class Routing(Fixture):
    def test_a_recording_replays_on_the_named_robot_or_on_one_the_agent_composes(self):
        rows = [('Pick it up.\nRobots: 1 Arm X.', self.library, {'video-replay'}),
                ('Pick it up.\nRobots: the robot in the videos; identify it yourself.', self.library, {'video-replay-compose'}),
                ('Pick it up.', self.library, {'video-replay'}),  # no Robots line: unchanged
                ('Pick it up.\nRobots: the robot in the videos.', None, {'video-replay'}),  # no library lookup: unchanged
                ('Pick it up.\nRobots: the robot in the videos.', self.root/'missing', {'video-replay'})]
        for i, (task, library, expected) in enumerate(rows):
            with self.subTest(task=task, library=library):
                self.assertEqual(profiles.route(self.inputs(f'r{i}', task), task, named=self.named(library)), (expected, None))

    def test_override_composes_a_named_robot_but_never_replays_an_unnamed_one(self):
        task = 'profile: video-replay-compose\nPick it up.\nRobots: 1 Arm X.'
        self.assertEqual(profiles.route(self.inputs('o1', task), task, named=self.named(self.library)),
                         ({'video-replay-compose'}, 'video-replay-compose'))
        task = 'profile: video-replay\nPick it up.\nRobots: the robot in the videos.'
        with self.assertWarnsRegex(UserWarning, 'ignored'):
            self.assertEqual(profiles.route(self.inputs('o2', task), task, named=self.named(self.library)),
                             ({'video-replay-compose'}, None))

    def test_profile_is_a_replay_with_the_compose_feature(self):
        data = profiles.load('video-replay-compose')
        base = profiles.load('video-replay')
        self.assertEqual(data['trial'], 'replay')
        features, base_features = (assemble.load(p).features for p in ('video-replay-compose', 'video-replay'))
        self.assertTrue(features['compose_robot'])
        self.assertEqual({k: v for k, v in data.items() if k != 'id'}, {k: v for k, v in base.items() if k != 'id'})
        self.assertEqual({k: v for k, v in features.items() if k != 'compose_robot'}, base_features)
        self.assertTrue(profiles.replays('video-replay-compose') and profiles.replays('video-replay'))
        self.assertFalse(profiles.replays('video-task') or profiles.replays(None))


class Mapping(unittest.TestCase):
    def test_accepts_a_fitting_mapping_base_and_initial_joints(self):
        self.assertIsNone(composed_problem(MAPPING, RECORDING, ROBOTS, [robot()], BASE))
        self.assertIsNone(composed_problem(MAPPING, RECORDING, ROBOTS, [robot(quaternion=(0., 0., 0., -1.))], BASE))

    def test_refuses_with_a_message_for_the_agent(self):
        narrow = dict(MAPPING, bindings=[dict(MAPPING['bindings'][0], actuators=['a1']), MAPPING['bindings'][1]])
        unbound = dict(MAPPING, bindings=MAPPING['bindings'][:1])
        rows = [(MAPPING, [], [robot()], 'no robot'),
                (None, ROBOTS, [robot()], 'ars.replay-mapping.v2'),
                (dict(instance='robot_1', joints=['a1', 'a2']), ROBOTS, [robot()], 'ars.replay-mapping.v2'),
                (narrow, ROBOTS, [robot()], 'actuator width differs'),
                (unbound, ROBOTS, [robot()], 'unbound stream dimensions: gripper'),
                (dict(MAPPING, bindings=[dict(b, instance='robot_2') for b in MAPPING['bindings']]), ROBOTS, [robot()],
                 'unknown actuator or instance'),
                (MAPPING, ROBOTS, [robot(position=(.1, 0., 0.))], 'base_pose must be the recorded base'),
                (MAPPING, ROBOTS, [robot(initial_joints={'j1': .1})], 'set {"j2": -0.2}'),
                (MAPPING, ROBOTS, [robot(initial_joints=None)], 'set {"j1": 0.1, "j2": -0.2}')]
        for mapping, robots, instances, message in rows:
            with self.subTest(message=message):
                self.assertIn(message, composed_problem(mapping, RECORDING, robots, instances, BASE))

    def test_recorded_base(self):
        self.assertEqual(recorded_base(RECORDING, {}), (BASE, False))
        given = dict(position=[1, 2, 3], quaternion=[0, 0, 1, 0])
        self.assertEqual(recorded_base(dict(RECORDING, robot_base=given), {}), (given, True))
        self.assertEqual(recorded_base(RECORDING, dict(robot_base=given)), (given, True))


class Driver(Fixture):
    def test_composed_replay_sends_each_problem_to_the_agent_until_it_fits(self):
        from ars.agent_workflows_verified.driver.run import Pipeline
        path = self.inputs('drv', 'Pick it up.\nRobots: the robot in the videos.')
        workspace = self.root/'ws'
        workspace.mkdir()
        (workspace/'task.json').write_text(json.dumps(dict(replay=dict(MAPPING, bindings=MAPPING['bindings'][:1]))))
        instances = [robot(initial_joints=None)]
        ports = SimpleNamespace(load_project=lambda scene: (SimpleNamespace(model_robots=instances), None),
                                scene_robot_specs=lambda items, run: ROBOTS)
        pipe = Pipeline(path, self.root/'run', ports=ports)
        prompts = []

        class Editor:
            def progress(self):return len(prompts)

            async def turn(self, session, text):
                prompts.append(text)
                if len(prompts) == 1:(workspace/'task.json').write_text(json.dumps(dict(replay=MAPPING)))
                else:instances[0] = robot()

        raw, rows = asyncio.run(r2s_replay.composed_replay(pipe, SimpleNamespace(), Editor(), None, workspace, self.root/'scene',
                                                      RECORDING))
        self.assertEqual((raw['replay'], rows), (MAPPING, ROBOTS))
        self.assertEqual(len(prompts), 2)
        self.assertIn('unbound stream dimensions: gripper', prompts[0])
        self.assertIn('initial_joints must start stream joint_position', prompts[1])
        self.assertIn('fixed once the first replay runs', prompts[1])
        self.assertEqual(json.loads((workspace/'replay-robots.json').read_text())['robots'], ROBOTS)

    def test_scene_robots_that_do_not_load_go_back_to_the_agent(self):
        from ars.agent_workflows_verified.driver.run import Pipeline
        path = self.inputs('bad', 'Pick it up.\nRobots: the robot in the videos.')
        workspace = self.root/'ws2'
        workspace.mkdir()
        (workspace/'task.json').write_text(json.dumps(dict(replay=MAPPING)))
        calls = []

        def specs(items, run):
            calls.append(1)
            if len(calls) == 1:raise ValueError('pack hash mismatch')
            return ROBOTS
        ports = SimpleNamespace(load_project=lambda scene: (SimpleNamespace(model_robots=[robot()]), None), scene_robot_specs=specs)
        prompts = []

        class Editor:
            def progress(self):return len(prompts)

            async def turn(self, session, text):prompts.append(text)

        pipe = Pipeline(path, self.root/'run2', ports=ports)
        asyncio.run(r2s_replay.composed_replay(pipe, SimpleNamespace(), Editor(), None, workspace, self.root/'scene', RECORDING))
        self.assertIn('pack hash mismatch', prompts[0])


class Prompt(Fixture):
    def test_first_prompt_names_no_robot_and_asks_the_agent_to_compose(self):
        from ars.agent_workflows_verified.driver.run import Pipeline
        task = 'Pick it up.\nRobots: the single robot seen in the videos; identify it yourself.'
        path = self.inputs('prompt', task)
        (path/'cameras.json').write_text(json.dumps(dict(frames=[dict(file='f.png', frame_id=0, width=4, height=4,
            intrinsic_matrix=[[1, 0, 2], [0, 1, 2], [0, 0, 1]], camera_to_world_opencv=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            camera='cam', t_s=0.)])), encoding='utf-8')
        pipe = Pipeline(path, self.root/'prun', ports=None)
        spec = dict(status='agent', reason='No unique library entry matches robot line: the single robot seen in the videos', robots=[])
        values = dict(task_text=task, inputs_dir=path, manifest='m', scene_root=str(self.root/'s'), output_root='o',
                      env_config=str(self.root/'env.json'), robot_spec=spec, inputs_summary='{}', budgets={'tokens': 1})
        prompt = driver_stage.recon_prompt(pipe, profiles.load('video-replay-compose'), values, self.root, self.root/'store', self.root/'handoff.json',
            r2s_flow.camera_values)
        start = prompt  # verified text: FLOW.md resident, then the session values
        self.assertTrue(start.startswith('# real2sim flow'))
        self.assertIn('- Profile: `video-replay-compose`', start)
        self.assertIn('If unnamed, identify and compose the robot via `ars_scene_set_robots` and set `initial_joints` from first recorded targets', start)
        self.assertIn('(for `compose_robot`) the composed robot, initial joints, and replay mapping', start)  # frozen after the first replay
        for absent in ('Use the mapped initial_joints in robot_spec', 'Robots are pre-assembled', 'robot base poses',
                       'You choose every base pose', 'Reserve budget for trials'):
            self.assertNotIn(absent, start)
        guides = self.root/'agent'
        self.assertTrue((guides/'flows/real2sim/FLOW.md').is_file())
        for doc in [*guides.rglob('*.md')]:
            # the shared schema reference names the v1 recording format; it is human2sim/shared text, not this episode
            text = doc.read_text(encoding='utf-8').replace(str(self.root), '').replace('(v2 or DROID v1)', '')
            self.assertIsNone(NAMES.search(text), doc)
        self.assertIsNone(NAMES.search(prompt.replace(str(self.root), '')))


class ComposeInput(unittest.TestCase):
    def test_withholds_the_robot_and_the_dataset_identity(self):
        from ars.agent_workflows_verified.driver.inputs import withhold_robot
        root = Path(tempfile.mkdtemp(prefix='compose-input-'))
        self.addCleanup(shutil.rmtree, root, True)
        src = root/'src'
        (src/'videos').mkdir(parents=True)
        (src/'videos'/'1.mp4').write_bytes(b'v')
        (src/'cameras.json').write_text('{"frames": []}', encoding='utf-8')
        (src/'task.md').write_text('profile: video-replay\nPick it up.\nRobots: 1 Franka Panda with Robotiq 2F-85 (DROID).\n', encoding='utf-8')
        (src/'recording.json').write_text(json.dumps(dict(RECORDING, robot=dict(model='franka-panda'), episode_uuid='LAB+1',
                                                          source_files={'trajectory.h5': '0'})), encoding='utf-8')
        withhold_robot(src, root/'out')
        out = root/'out'
        self.assertEqual((out/'task.md').read_text(encoding='utf-8'), 'profile: video-replay-compose\nPick it up.\n'
                         'Robots: the single robot seen in the videos; identify it yourself.\n')
        recording = json.loads((out/'recording.json').read_text(encoding='utf-8'))
        self.assertEqual(recording, {k: v for k, v in RECORDING.items() if k != 'schema'})
        self.assertEqual(streams(recording), streams(RECORDING))
        self.assertEqual((out/'videos'/'1.mp4').read_bytes(), b'v')
        listed = [f['path'] for f in json.loads((out/'manifest.json').read_text(encoding='utf-8'))['files']]
        self.assertEqual(listed, ['cameras.json', 'recording.json', 'task.md', 'videos/1.mp4'])
        self.assertIsNone(NAMES.search(''.join(p.read_text(encoding='utf-8') for p in out.rglob('*') if p.suffix in ('.md', '.json'))))

    def test_v2_keeps_its_schema_and_drops_the_source(self):
        from ars.agent_workflows_verified.driver.inputs import withhold_robot
        root = Path(tempfile.mkdtemp(prefix='compose-input-'))
        self.addCleanup(shutil.rmtree, root, True)
        src = root/'src'
        src.mkdir()
        (src/'task.md').write_text('profile: video-replay\nFold it.\nRobots: one arm.\nSource: dataset x/y episode 3.\n', encoding='utf-8')
        kept = dict(schema='ars.recording.v2', control=dict(t_s=[0.]))
        (src/'recording.json').write_text(json.dumps(dict(kept, robot=dict(description='arm'), source=dict(dataset='x/y'))), encoding='utf-8')
        result = withhold_robot(src, root/'out')
        self.assertEqual(result['withheld'], ['robot', 'source'])
        self.assertEqual(json.loads((root/'out'/'recording.json').read_text(encoding='utf-8')), kept)
        self.assertEqual((root/'out'/'task.md').read_text(encoding='utf-8'), 'profile: video-replay-compose\nFold it.\n'
                         'Robots: the single robot seen in the videos; identify it yourself.\n')


if __name__ == '__main__':
    unittest.main()
