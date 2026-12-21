import os
import tempfile
import unittest
from pathlib import Path

from ars.app.evaluation.assets.drop_check import check


class AssetDropCheck(unittest.TestCase):
    def run_box(self, contact):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "box"
            folder.mkdir()
            (folder / "box.xml").write_text(
                '<mujoco model="drop_box"><worldbody><body name="box"><freejoint name="root"/>'
                f'<geom name="box" type="box" size=".04 .04 .04" rgba=".5 .5 .5 1" {contact}/>'
                '</body></worldbody></mujoco>', encoding="utf-8")
            return check(folder, drops=1, timing=False, device=os.environ.get("ARS_TEST_DEVICE", "cpu"))

    def test_box(self):
        report = self.run_box("")
        self.assertTrue(report["ok"], report)

    def test_soft_contact_sinks(self):
        report = self.run_box('priority="1" solref=".15 1" solimp=".5 .5 .01"')
        rest = report["rest"][0]
        self.assertIn("penetration_mm", rest["failures"])
        self.assertAlmostEqual(rest["penetration_excess_mm"], rest["penetration_mm"] - 10., places=4)
