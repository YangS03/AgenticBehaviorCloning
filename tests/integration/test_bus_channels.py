import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from ars.front.agent_terminal.backend import tags
from ars.base.records.artifacts import RunContext
from ars.base.contracts.protocol.bus import Need, compose_visual_state, display_tags, split_display
from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.protocol.wire import encode_value
from ars.app.runtime.session.bus import SimBus
from ars.base.project.loading import load_project
from ars.app.runtime.control.articulation import describe_articulations
from ars.app.runtime.session.commands import CommandService
from ars.world.scene.compiler import compile_scene

REPO = Path(__file__).resolve().parents[2]
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')


def sha(data):
    return hashlib.sha256(data).hexdigest()


class BusChannelsScenes(unittest.TestCase):
    def build(self, config, device):
        temp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        ctx = RunContext.create(task_id='bus-channels', candidate_commit='0' * 40, root=root / 'runs', cache=root / 'cache')
        execution = compile_scene(config, device=device, use_cuda_graph=False, cache=ctx.cache)
        self.addCleanup(execution.close)
        service = CommandService(execution, ctx, realtime=True, recording_policy='operations')
        self.addCleanup(service.close)
        bus = SimBus(queue_wait_s=5, freeze_check=True)
        self.addCleanup(bus.close)
        bus.pump()
        sub = bus.subscribe([Need(s.name, range(1, 2)) for s in bus.specs()], consumer='scene-test')
        self.addCleanup(sub.close)
        return execution, service, bus, sub

    def test_channels_compose_to_display_bytes_across_scene_classes(self):
        scenes = ('tests/fixtures/franka-panda.json', 'examples/soft-goods/panda-sponge/scene.json',
                  'examples/soft-goods/deformables/host/tet.json', 'fba-cloth',
                  'examples/mobile-robots/multi_robots/scene-four-robots.json')
        for scene in scenes:
            with self.subTest(scene=scene):
                if scene == 'fba-cloth':
                    data = json.loads((REPO / 'tests/fixtures/cloth.json').read_text())
                    data.update(solver='fba', fba={'contact_warmstart': True, 'friction_anchors': True},
                                solver_iterations=10, substeps=4)
                    for cloth in data.get('cloths', []):
                        cloth.update(tri_kd=0, edge_kd=0)
                    for soft in data.get('softs', []):
                        soft['stiffness_damping'] = 0
                    config = SceneConfig.from_dict(data)
                    device = os.environ.get('ARS_FBA_TEST_DEVICE', 'cpu')
                else:
                    config = load_project(REPO / scene)[0]
                    device = DEVICE
                execution, service, bus, sub = self.build(config, device)
                for step in (0, 2):
                    if step:
                        execution.step(2)
                    state = service.publish_state()
                    bus.publish(state)
                    frame = sub.latest(after=0, timeout=0)
                    direct = sha(encode_value(compose_visual_state(split_display(state, seq=bus.published, produced_ns=0))))
                    encoded = sha(bus.encoded()[1])
                    subscribed = sha(encode_value(compose_visual_state(frame.samples)))
                    self.assertEqual(direct, encoded)
                    self.assertEqual(subscribed, encoded)
                    self.assertEqual(tags.untagged(state, display_tags()), [])
                self.doCleanups()

    def test_fault_republish_composes_to_display_bytes(self):
        execution, service, bus, sub = self.build(load_project(REPO / 'tests/fixtures/franka-panda.json')[0], DEVICE)
        service.worker_session_id = 'bus-channel-session'
        service.paced_step = 'paced-request'
        service.articulations = describe_articulations(execution)
        bus.publish(service.publish_state())
        frame = sub.latest(after=0, timeout=0)
        self.assertEqual(frame.samples['state.identity'].payload['worker_session_id'], service.worker_session_id)
        self.assertEqual(frame.samples['state.identity'].payload['articulations'], service.articulations)
        self.assertEqual(frame.samples['session.playback'].payload['paced_step'], service.paced_step)
        self.assertEqual(encode_value(compose_visual_state(frame.samples)), bus.encoded()[1])
        with mock.patch.object(type(execution), 'fault', new_callable=mock.PropertyMock, return_value={'code': 'TEST', 'error': 'RuntimeError: test fault'}):
            state = service.publish_state()
            bus.publish(state, readback=False)
        frame = sub.latest(after=0, timeout=0)
        self.assertEqual(encode_value(compose_visual_state(frame.samples)), bus.encoded()[1])
        self.assertEqual(encode_value(compose_visual_state(split_display(state, seq=bus.published, produced_ns=0))), bus.encoded()[1])
        for sample in frame.samples.values():
            self.assertIs(sample.header.health.stale, True)
