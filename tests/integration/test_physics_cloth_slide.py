"""Scene friction changes the onset of sliding on a tilted table."""
import unittest
from _physics_cloth import failures, run


class ClothSlide(unittest.TestCase):
    def test_slide(self):
        self.assertEqual(failures('slide',run('slide')),[])
