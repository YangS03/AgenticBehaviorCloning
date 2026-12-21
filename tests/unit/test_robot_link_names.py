import unittest

from ars.base.contracts.scene.rules import body_index, short_names
from ars.world.physics.probes.motion_monitor import robot_links

PALM = 'hand/right_shadow_hand/worldbody/rh_forearm/rh_wrist/rh_palm'
LABELS = ['scene_anchor', 'hand/right_shadow_hand/worldbody/rh_forearm', PALM,
          PALM + '/rh_mfknuckle', PALM + '/rh_mfknuckle/rh_mfproximal',
          PALM + '/rh_mfknuckle/rh_mfproximal/rh_mfmiddle', PALM + '/rh_mfknuckle/rh_mfproximal/rh_mfmiddle/rh_mfdistal',
          PALM + '/rh_ffknuckle', 'puzzle/worldbody/core', 'puzzle/worldbody/core/piece06']


class RobotLinkNames(unittest.TestCase):
    def test_leaf_short_and_full_names_resolve(self):
        distal = LABELS[6]
        for name in ('rh_mfdistal', 'hand/rh_mfdistal', distal):
            self.assertEqual(robot_links(LABELS, 'hand', [name]), {distal}, name)

    def test_unknown_link_lists_the_instance_links(self):
        with self.assertRaises(ValueError) as caught:
            robot_links(LABELS, 'hand', ['rh_thdistal'])
        message = str(caught.exception)
        self.assertTrue(message.startswith('unknown robot link: rh_thdistal; links of hand: '), message)
        self.assertIn('hand/rh_mfdistal', message)
        self.assertIn('hand/rh_palm', message)
        self.assertNotIn('puzzle', message)

    def test_listing_is_bounded(self):
        labels = [f'arm/base/link{i}' for i in range(100)]
        with self.assertRaises(ValueError) as caught:
            robot_links(labels, 'arm', ['tool'])
        self.assertIn('(+60 more)', str(caught.exception))

    def test_ambiguous_leaf_keeps_the_full_label(self):
        labels = ['hand/a/tip', 'hand/b/tip', 'hand/b/palm']
        self.assertEqual(short_names(labels, 'hand/'), ['hand/a/tip', 'hand/b/tip', 'hand/palm'])
        with self.assertRaises(ValueError):
            robot_links(labels, 'hand', ['tip'])
        self.assertEqual(robot_links(labels, 'hand', ['hand/b/tip']), {'hand/b/tip'})

    def test_body_index_entity_prefix_leaf_and_error(self):
        self.assertEqual(body_index(LABELS, 'puzzle'), 8)  # an entity: its first body
        self.assertEqual(body_index(LABELS, 'puzzle/piece06'), 9)
        self.assertEqual(body_index(LABELS, 'hand/rh_mfdistal'), 6)
        with self.assertRaises(ValueError) as caught:
            body_index(LABELS, 'hand/rh_nope')
        self.assertIn('bodies under hand/: ', str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            body_index(LABELS, 'cup')
        self.assertEqual(str(caught.exception), 'unknown body or entity: cup')


if __name__ == '__main__':
    unittest.main()
