"""Twenty-centimetre cloth resting on an imported rigid table."""
import unittest
from _physics_cloth import failures, run


class ClothRest(unittest.TestCase):
    def test_rest(self):
        self.assertEqual(failures('rest',run('rest')),[])
