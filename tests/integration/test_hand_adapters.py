"""Hand -> ISO 9409-1 tool flange adapters (content/robots/adapters/<hand>-iso9409-50): every catalogue dexterous hand
composes on an arm of each ISO flange size through its reviewed standard adapter, and an arm whose rated payload cannot
carry hand + adapter refuses the edge."""
import json
from pathlib import Path
import tempfile
import unittest

from ars.world.robots.parts.mounts import accepted, record_key

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / 'third_party/mujoco_menagerie'
HANDS = sorted(p.parent.name for p in (ROOT / 'content/robots/hands').rglob('part.json')
               if 'hand' in json.loads(p.read_text(encoding='utf-8'))['roles'])
# One arm per ISO 9409-1 size the adapters serve (standard id -> arm pack).
ARM_PER_SIZE = {'iso9409-1-50-4-M6': 'content/robots/arms/ur5e'}


def spec(arm, hand):
    return {'schema': 'ars.robot-composition.v1', 'name': f'{hand}-on-{Path(arm).name}',
            'root': {'instance': 'arm', 'part': {'pack': arm}},
            'edges': [{'parent': 'arm', 'port': 'flange', 'child': {'instance': 'hand', 'part': {'pack': f'content/robots/hands/{hand}'}}}]}


class HandAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.adapters = accepted(ROOT)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def compose(self, arm, hand):
        from ars.world.robots.parts.compose import compose_tree
        out = self.root / f'{hand}--{Path(arm).name}'
        compose_tree(spec(arm, hand), out, repo=ROOT, source_root=MODELS, cache_root=self.root / 'cache')
        return json.loads((out / 'provenance.json').read_text(encoding='utf-8'))['edges'][0]['ports']

    def test_every_hand_has_a_standard_adapter(self):
        served = {(k[0], k[2]) for k in self.adapters if k[0].startswith('standard:')}
        for standard in ARM_PER_SIZE:
            for hand in HANDS:
                self.assertIn(('standard:' + standard, f'content/robots/hands/{hand}'), served, hand)

    def test_hands_compose_on_each_iso_size(self):
        for standard, arm in ARM_PER_SIZE.items():
            for hand in HANDS:
                with self.subTest(hand=hand, arm=arm):
                    ports = self.compose(arm, hand)
                    self.assertEqual(ports['adapter'], 'reviewed')
                    record = self.adapters[('standard:' + standard, '*', f'content/robots/hands/{hand}', 'mount')]
                    self.assertEqual(ports['adapter_id'], record['id'])
                    self.assertEqual(record_key(record)[0], 'standard:' + standard)

    def test_over_payload_arm_refuses(self):
        # Shadow Hand E (3.8 kg) + adapter on a Panda rated 3 kg: the standard adapter does not serve it.
        with self.assertRaisesRegex(ValueError, 'is rated 3.00 kg < child'):
            self.compose('content/robots/arms/franka-panda-nohand', 'shadow-hand-e-right')


if __name__ == '__main__':
    unittest.main()
