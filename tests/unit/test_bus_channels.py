import unittest
from ars.front.agent_terminal.backend.tags import TAGS
from ars.base.contracts.protocol.bus import DISPLAY_LAYOUT, HEADER_KEYS, HOST_CHANNELS, Need, compose_visual_state, display_tags, split_display
from ars.base.contracts.protocol.wire import encode_value
from ars.app.runtime.session.bus import BusClosed, SimBus


class BusChannels(unittest.TestCase):
    def test_camera_poses_are_world_data_with_the_same_publish_identity(self):
        from ars.front.agent_terminal.backend import tags
        state=dict(generation=2,step=17,camera_poses={'wrist':{'world_from_optical':[[1,0,0,2],[0,1,0,3],[0,0,1,4],[0,0,0,1]]}})
        samples=split_display(state,seq=5,produced_ns=19)
        self.assertEqual(set(samples),{'state.cameras'})
        self.assertEqual(samples['state.cameras'].header.step,17)
        self.assertEqual(compose_visual_state(samples),state)
        self.assertEqual(display_tags()['camera_poses'],'world')
        student=tags.filtered(state,display_tags(),tags.TIER_TAGS[3])
        self.assertEqual(student,{'generation':2,'step':17})

    def test_channel_table_is_complete_and_tagged(self):
        self.assertEqual(len({s.name for s in HOST_CHANNELS}), len(HOST_CHANNELS))
        self.assertEqual(len(dict(DISPLAY_LAYOUT)), len(DISPLAY_LAYOUT))
        expected = {key: s.name for s in HOST_CHANNELS for key in s.fields}
        expected.update({key: None for key in HEADER_KEYS})
        self.assertEqual(dict(DISPLAY_LAYOUT), expected)
        for spec in HOST_CHANNELS:
            for key, field in spec.fields.items():
                self.assertEqual(dict(DISPLAY_LAYOUT)[key], spec.name)
                self.assertIn(field.tag, TAGS)
        self.assertEqual(set(display_tags()), set(expected))
        for tag in display_tags().values():
            self.assertIn(tag, TAGS)

    def test_split_and_compose_round_trip_in_layout_order(self):
        full = {key: 1 for key, _ in DISPLAY_LAYOUT}
        full['health'] = dict(valid=True, stale=False, fault=None)
        keys = ('schema', 'world_id', 'generation', 'step', 'time_s', 'config_sha256',
                'body_names', 'body_q', 'body_qd', 'playback')
        for state in (full, {key: full[key] for key in keys}):
            self.assertEqual(encode_value(compose_visual_state(split_display(state, seq=1, produced_ns=0))), encode_value(state))
        with self.assertRaisesRegex(ValueError, "'surprise'"):
            split_display({'generation': 0, 'step': 0, 'surprise': 1}, seq=1, produced_ns=0)

    def test_compose_refuses_samples_from_different_publishes(self):
        a = dict(generation=0, step=1, body_q=[], body_qd=[])
        b = dict(generation=0, step=2, body_q=[], body_qd=[])
        samples = {'state.poses': split_display(a, seq=1, produced_ns=0)['state.poses'],
                   'state.velocities': split_display(b, seq=2, produced_ns=0)['state.velocities']}
        with self.assertRaisesRegex(ValueError, 'samples from different publishes'):
            compose_visual_state(samples)

    def test_handshake_grants_and_refusal_order(self):
        bus = SimBus()
        self.addCleanup(bus.close)
        sub = bus.subscribe([Need('state.poses', range(1, 2)), Need('nope', range(1, 2)),
                             Need('state.joints', range(2, 3), device='cuda:0'),
                             Need('state.robot', range(1, 2), fields=frozenset({'bogus'})),
                             Need('state.particles', range(1, 2), device='cuda:0'),
                             Need('session.health', range(1, 2), mode='every')], consumer='test')
        self.addCleanup(sub.close)
        self.assertEqual(list(sub.grants), [('state.poses', 1, 'host', 'latest')])
        self.assertEqual([(r.channel, r.code) for r in sub.refusals],
                         [('nope', 'UNKNOWN_CHANNEL'), ('state.joints', 'VERSION_UNSUPPORTED'),
                          ('state.robot', 'FIELD_UNKNOWN'), ('state.particles', 'DEVICE_UNSUPPORTED'),
                          ('session.health', 'MODE_UNSUPPORTED')])
        with self.assertRaises(ValueError):
            bus.subscribe([Need('state.poses', range(1, 2))] * 2, consumer='duplicate')

    def test_latest_is_one_publish_read_only_and_filtered(self):
        bus = SimBus()
        self.addCleanup(bus.close)
        sub = bus.subscribe([Need('state.poses', range(1, 2), fields=frozenset({'body_q'})),
                             Need('state.velocities', range(1, 2))], consumer='test')
        self.addCleanup(sub.close)
        for step in (1, 2, 3):
            bus.publish(dict(generation=3, step=step, body_names=['body'], body_q=[step], body_qd=[step]))
        before = bus.stats()['channels']['state']['coalesced']
        frame = sub.latest(after=1, timeout=0)
        self.assertEqual(frame.seq, 3)
        self.assertEqual(set(frame.samples), {'state.poses', 'state.velocities'})
        for sample in frame.samples.values():
            self.assertEqual((sample.header.seq, sample.header.generation, sample.header.step), (3, 3, 3))
            with self.assertRaises(TypeError):
                sample.payload['changed'] = 1
        self.assertEqual(bus.stats()['channels']['state']['coalesced'] - before, 1)
        self.assertEqual(dict(frame.samples['state.poses'].payload), {'body_q': [3]})
        self.assertIsNone(sub.latest(after=3, timeout=0))
        self.assertEqual(bus.stats()['subscriptions'], 1)
        bus.close()
        with self.assertRaises(BusClosed):
            sub.latest(after=0, timeout=0)
        sub.close()
        self.assertEqual(bus.stats()['subscriptions'], 0)
