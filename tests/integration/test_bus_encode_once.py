"""Bus plan B1 on a real robot scene: the display sample a command publishes reuses its receipt frame, the worker
transport shares one encoding per publish, and both give exactly the bytes of the old path (fresh readback, own encode)."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest

from ars.base.records.artifacts import RunContext
from ars.base.contracts.protocol.wire import RawJSON, encode, encode_value
from ars.app.runtime.session.bus import SimBus
from ars.base.project.loading import load_project
from ars.app.runtime.session.commands import CommandService
from ars.app.runtime.session.worker import _Connection, _Controller, _display_result
from ars.world.scene.compiler import compile_scene

REPO = Path(__file__).resolve().parents[2]
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
GRAPH = os.environ.get('ARS_TEST_GRAPH', '0') == '1'


def sha(data):
    return hashlib.sha256(data).hexdigest()


class EncodeOnce(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.ctx = RunContext.create(task_id='bus-encode-once', candidate_commit='0' * 40, root=root / 'runs', cache=root / 'cache')
        self.execution = compile_scene(load_project(REPO / 'tests/fixtures/franka-panda.json')[0], device=DEVICE,
                                       use_cuda_graph=GRAPH and DEVICE.startswith('cuda'), cache=self.ctx.cache)
        self.addCleanup(self.execution.close)
        self.service = CommandService(self.execution, self.ctx, realtime=True, recording_policy='operations')
        self.addCleanup(self.service.close)
        self.bus = SimBus(queue_wait_s=5, freeze_check=True)  # fails the next publish if anyone changed a published sample
        self.addCleanup(self.bus.close)
        self.bus.pump()  # this thread is the owner, as the worker's main thread
        self.controller = _Controller(self.service, self.bus, 'session')
        self.connection = _Connection()
        self.controller.dispatch(self.connection, {'kind': 'acquire'})
        self.controller.publish()
        self.n = 0

    def dispatch(self, name, payload):
        self.n += 1
        command = dict(schema='ars.command.v1', request_id=f'b1-{self.n}', name=name, payload=payload,
                       generation=self.execution.generation)
        return self.controller.dispatch(self.connection, {'kind': 'command', 'command': command})

    def test_command_publish_reuses_the_receipt_frame_with_identical_bytes(self):
        robot = self.bus.snapshot['model_robots'][0]
        name = sorted(robot['inputs'])[0]
        nudge = {name: robot['inputs'][name]}
        steps = [('status', {}, False), ('step', {'count': 3}, True), ('actuators', {'instance': robot['instance'], 'values': nudge}, True),
                 ('snapshot', {}, True), ('step', {'count': 2}, True), ('reset', {}, True), ('step', {'count': 1}, True),
                 ('history', {}, False)]
        envelope = lambda data, seq: {'schema': 'ars.worker-response.v1', 'session_id': 's' * 32, 'id': 'r' * 32,
                                      'result': {'status': 'READY', 'data': data, 'publish_seq': seq}}
        for name, payload, reused in steps:
            readbacks = self.bus.stats()['channels']['state']['readbacks']
            receipt = self.dispatch(name, payload)
            self.assertEqual(receipt['status'], 'APPLIED', receipt)
            seq, shared = self.bus.encoded()
            # The old path at the same state: a fresh readback and its own encode (nothing ran in between).
            fresh = encode_value(self.service.publish_state())
            self.assertEqual(sha(shared), sha(fresh), name)
            self.assertEqual(self.bus.stats()['channels']['state']['readbacks'] - readbacks, 0 if reused else 1, name)
            # The worker reply line: shared encoding spliced in == the decoded sample encoded in place.
            reply = _display_result(self.bus, {'after': seq - 1, 'timeout_s': 0}, encoded=True)
            self.assertIsInstance(reply['data'], RawJSON)
            self.assertEqual(sha(encode(envelope(reply['data'], seq))),
                             sha(encode(envelope(_display_result(self.bus, {'after': seq - 1, 'timeout_s': 0})['data'], seq))), name)
        state = self.bus.stats()['channels']['state']
        self.assertGreaterEqual(state['encode_cache_hits'], len(steps))
        self.assertLess(state['readbacks'], state['published'])

    def test_rejected_and_stale_commands_read_back_again(self):
        readbacks = self.bus.stats()['channels']['state']['readbacks']
        self.n += 1
        stale = dict(schema='ars.command.v1', request_id=f'b1-{self.n}', name='step', payload={'count': 1},
                     generation=self.execution.generation + 1)
        self.assertEqual(self.controller.dispatch(self.connection, {'kind': 'command', 'command': stale})['status'], 'REJECTED')
        self.assertEqual(self.bus.stats()['channels']['state']['readbacks'], readbacks + 1)
        # A state change outside a command (the owner loop's scheduled steps) never takes an old frame.
        self.assertEqual(self.dispatch('step', {'count': 1})['status'], 'APPLIED')
        self.execution.step(2)
        self.controller.publish()
        self.assertEqual(self.bus.snapshot['step'], self.execution.step_count)
        self.assertEqual(sha(self.bus.encoded()[1]), sha(encode_value(self.service.publish_state())))


if __name__ == '__main__':
    unittest.main()
