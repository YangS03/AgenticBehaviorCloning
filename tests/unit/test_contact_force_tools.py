"""Contact read contract and privileged-only tool boundary."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.tools.core import ArsTools, TOOLS, WorkerBridge, RESULT_LIMIT
from ars.base.contracts.protocol.commands import Command
from ars.world.physics.probes.contact_forces import read_contact_forces
from ars.app.runtime.session.commands import COMMAND_CLASS, INTERVAL_KEEPING, UNRECORDED_READS

SAMPLE = dict(schema='ars.contact-forces.v1', generation=1, step=1, time_s=.01, supported=True,
              sample_valid=True, backend='mujoco', contacts=[dict(shapes=[dict(shape='surface')],
              point_world_m=[0., 0., 0.], force_world_N=[1., 0., 0.])], contact_count=1,
              returned_count=1, truncated=False, complete=True, sample=dict(time_s=.005),
              units=dict(force='N'), sign_convention='on shapes[1]')


class Bridge(WorkerBridge):
    def __init__(self):
        super().__init__(None, None)
        self.reads = []

    async def state(self):
        return dict(generation=1)

    async def read(self, kind, command=None, payload=None):
        self.reads.append(command)
        return dict(status='APPLIED', data=SAMPLE)


class ContactToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_rigid_object_filter_precedes_return_limit(self):
        rows = [dict(shapes=[dict(body='table') , dict(body=body)]) for body in ('cupboard/base', 'cup/base')]
        bridge = Bridge()
        with patch(__name__ + '.SAMPLE', dict(SAMPLE, contacts=rows, contact_count=2, returned_count=2)):
            reply = await ArsTools(bridge, None).ars_contact_forces(filter_object='cup', max_contacts=1)
        self.assertEqual(reply['contacts'], rows[1:])
        self.assertEqual((reply['complete'], reply['contact_count'], reply['returned_count']), (True, 1, 1))

    async def test_large_contact_payload_stays_json_with_complete_metadata(self):
        bridge = Bridge()
        async def ask(*args):
            self.fail('read must not request a write')
        tools = ArsTools(bridge, ask)
        rows = [dict(SAMPLE['contacts'][0], contact_index=i, shapes=[dict(shape='surface/"\\' + '长label'*150)])
                for i in range(256)]
        payload = dict(SAMPLE, contacts=rows, contact_count=256, returned_count=256)
        self.assertGreater(len(json.dumps(payload, ensure_ascii=False)), RESULT_LIMIT)
        with patch(__name__ + '.SAMPLE', payload):
            for tier in (1, 2):
                text, failed = await tools.call('ars_contact_forces', {}, tags.access(tier))
                self.assertFalse(failed, text)
                self.assertLessEqual(len(text), RESULT_LIMIT)
                result = json.loads(text)
                count = result['returned_count']
                self.assertGreater(count, 0)
                self.assertLess(count, 256)
                self.assertEqual(result['contacts'], rows[:count])
                self.assertEqual(result['contact_count'], 256)
                self.assertTrue(result['truncated'])
                self.assertFalse(result['complete'])
                for key in set(payload) - {'contacts', 'returned_count', 'truncated', 'complete'}:
                    self.assertEqual(result[key], payload[key])
            reads = len(bridge.reads)
            text, failed = await tools.call('ars_contact_forces', {}, tags.access(3))
            self.assertTrue(failed)
            self.assertEqual(len(bridge.reads), reads)
            self.assertNotIn('surface', text)
        self.assertEqual(payload['returned_count'], 256)
        self.assertFalse(payload['truncated'])

    async def test_tiers_and_tagged_output(self):
        bridge = Bridge()
        async def ask(*args):
            self.fail('read must not request a write')
        tools = ArsTools(bridge, ask)
        for tier in (1, 2):
            access = tags.access(tier)
            self.assertIn('ars_contact_forces', {t['name'] for t in tools.catalogue(access)})
            output, failed = await tools.call('ars_contact_forces', {}, access)
            self.assertFalse(failed, output)
            self.assertEqual(json.loads(output), SAMPLE)
            self.assertEqual(bridge.reads[-1]['payload'], dict(max_contacts=256))
        self.assertEqual(tags.untagged(SAMPLE, TOOLS['ars_contact_forces'].fields), [])
        reads = len(bridge.reads)
        output, failed = await tools.call('ars_contact_forces', {}, tags.access(3))
        self.assertTrue(failed)
        self.assertNotIn('surface', str(output))
        self.assertEqual(len(bridge.reads), reads)
        self.assertNotIn('ars_contact_forces', {t['name'] for t in tools.catalogue(tags.access(3))})

    def test_command_contract(self):
        self.assertIn('contact_forces', INTERVAL_KEEPING & UNRECORDED_READS)
        self.assertEqual(COMMAND_CLASS['contact_forces'], 'query')
        for value in (0, -1, True, 1.5, 4097):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Command.from_dict(dict(schema='ars.command.v1', request_id='c', generation=0,
                                       name='contact_forces', payload=dict(max_contacts=value)))

    def test_unsupported_has_no_fabricated_force(self):
        execution = SimpleNamespace(solver=None, generation=0, step_count=2, sim_time=.02)
        with patch('ars.world.physics.probes.contact_forces.mujoco_solver', return_value=None):
            result = read_contact_forces(execution, None)
        self.assertFalse(result['supported'])
        self.assertFalse(result['sample_valid'])
        self.assertIsNone(result['contact_count'])
        self.assertEqual(result['contacts'], [])

    def test_multiworld_is_explicitly_unsupported(self):
        execution = SimpleNamespace(solver=None, generation=0, step_count=2, sim_time=.02,
                                    model=SimpleNamespace(world_count=2))
        with patch('ars.world.physics.probes.contact_forces.mujoco_solver', return_value=SimpleNamespace(use_mujoco_cpu=True)):
            result = read_contact_forces(execution, None)
        self.assertFalse(result['supported'])
        self.assertFalse(result['sample_valid'])
        self.assertIsNone(result['contact_count'])


if __name__ == '__main__':
    unittest.main()
