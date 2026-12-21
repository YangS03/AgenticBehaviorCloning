"""Ten-centimetre terry towel dropped 3 cm onto a table beside a parked gripper lands without rebound and lies still."""
import unittest
from _physics_cloth import failures, run


class ClothLanding(unittest.TestCase):
    def test_landing(self):
        self.assertEqual(failures('landing',run('landing')),[])
