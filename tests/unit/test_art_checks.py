"""ART checks on small constructed inputs: the ART-10b joint-coordinate drift with a fixed base, the ART-08 bound
tolerance, unlimited hinges, declared springs (ART-10c) and the info severity of the demoted items."""
import json
import shutil
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

import mujoco
import numpy as np

from test_r2s_checks import build, pick
from r2s_support import rubric_for, spot_answer, spot_rows

# A box on a free joint with a lid hinged on its top edge (axis y), no ground: without support the box falls.
LIDDED_BOX = '''<mujoco>
  <worldbody>
    <body name="base" pos="0 0 1">
      <freejoint/>
      <geom name="shell" type="box" size="0.2 0.2 0.1" density="500"/>
      <body name="lid" pos="-0.2 0 0.1">
        <joint name="lid_hinge" type="hinge" axis="0 1 0" range="-1.2 0"/>
        <geom name="panel" type="box" pos="0.2 0 0.01" size="0.2 0.2 0.01" density="500"/>
      </body>
    </body>
  </worldbody>
  <keyframe><key name="home" qpos="0 0 1 1 0 0 0 0"/></keyframe>
</mujoco>'''


def state(m, d):
    """An ars.rigid-state.v1 record of every body but the world (body_q xyzw)."""
    return {"joint_q": d.qpos.tolist(), "body_names": [f"box/{m.body(b).name}" for b in range(1, m.nbody)],
            "body_q": [[*d.xpos[b], *d.xquat[b][1:], d.xquat[b][0]] for b in range(1, m.nbody)]}


def rest(m, qpos, secs=1.0):
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    mujoco.mj_forward(m, d)
    initial = state(m, d)
    for _ in range(int(secs / m.opt.timestep)):
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)  # poses of the final qpos
    return initial, state(m, d), d


class JointCoordinateDrift(unittest.TestCase):
    def test_falling_object_is_not_joint_drift(self):
        from ars.agent_workflows_verified.checks.ars import _drift, joint_drift
        m = mujoco.MjModel.from_xml_string(LIDDED_BOX)
        initial, final, _ = rest(m, [0, 0, 1, 1, 0, 0, 0, 0])  # lid closed, the whole box in free fall
        self.assertGreater(_drift(initial, final)["box/lid"]["displacement_m"], 1.0)  # the old world-pose metric
        self.assertLess(joint_drift(initial, final, 7, True), 0.01)

    def test_fixed_base_keeps_the_object_and_measures_the_joint(self):
        from ars.agent_workflows_verified.checks.ars import fix_base, joint_drift
        m = mujoco.MjModel.from_xml_string(LIDDED_BOX)
        root = ET.fromstring(LIDDED_BOX)
        qpos = fix_base(root, m, np.array([0, 0, 1, 1, 0, 0, 0, -0.6]))  # lid half open: gravity closes it
        self.assertEqual(qpos.tolist(), [-0.6])
        self.assertIsNone(root.find(".//freejoint"))
        self.assertIsNone(root.find("keyframe"))
        fixed = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.assertEqual(fixed.nq, 1)
        initial, final, d = rest(fixed, qpos, 0.2)
        self.assertEqual(final["body_q"][0], initial["body_q"][0])  # the base does not move
        drift = joint_drift(initial, final, 0, True)
        self.assertAlmostEqual(drift, abs(np.degrees(d.qpos[0] + 0.6)), places=3)
        self.assertGreater(drift, 1.0)

    def test_without_free_joint_nothing_changes(self):
        from ars.agent_workflows_verified.checks.ars import fix_base
        text = LIDDED_BOX.replace("<freejoint/>", "").replace('qpos="0 0 1 1 0 0 0 0"', 'qpos="0"')
        root = ET.fromstring(text)
        qpos = fix_base(root, mujoco.MjModel.from_xml_string(text), np.array([-0.6]))
        self.assertEqual(qpos.tolist(), [-0.6])
        self.assertIsNotNone(root.find("keyframe"))


class RangeBounds(unittest.TestCase):
    def test_library_quarter_turn_is_90_degrees(self):
        from ars.agent_workflows_verified.checks.mj import _within
        self.assertTrue(_within(float(np.degrees(1.57079632679)), [90.0, 180.0]))
        self.assertFalse(_within(89.9, [90.0, 180.0]))
        self.assertFalse(_within(180.1, [90.0, 180.0]))


class CabinetJoints(unittest.TestCase):
    """The test cabinet's K01 with its MJCF replaced by one jointed body."""

    def setUp(self):
        from ars.agent_workflows_verified.checks.common import Context
        self.box, scene = build()
        self.addCleanup(self.box.cleanup)
        self.ctx = Context(str(scene), rubric_for(scene))
        self.obj = self.ctx.objects[0]
        self.obj.sidecar = {"params": {}}

    def write(self, joint):
        self.obj.entry.write_text(f'<mujoco><worldbody><body name="part">{joint}<geom name="solid" type="box" '
                                  'size="0.03 0.03 0.03" density="500"/></body></worldbody></mujoco>')

    def spot(self):
        from ars.agent_workflows_verified.checks import ars
        from ars.agent_workflows_verified.checks.model import ObjectModel
        bodies = [j["body"] for j in ObjectModel(self.obj).joints]

        def run_spot(ws, args, work):
            record = {"body_names": [f"{self.obj.name}/{b}" for b in bodies], "body_q": [[0, 0, 0, 0, 0, 0, 1] for b in bodies]}
            return spot_answer(work, record)

        self.ctx.ws.config["env"]["git"] = shutil.which("git")
        with patch.object(ars, "run_ars", side_effect=run_spot):
            return spot_rows(self.ctx, self.obj, self.ctx.run_dir, 50, {"runs": {}})

    def test_visual_seam_advice_preserves_verdict_and_exempts_separate_parts(self):
        from ars.agent_workflows_verified.checks import mj
        from ars.agent_workflows_verified.checks.common import summary

        def check(xml):
            self.obj.entry.write_text(xml)
            rows, _ = mj.object_checks(self.ctx, mj.Scene(self.ctx), self.obj, None)
            return pick(rows, 'ART-06')[0]

        # End faces coincide at rest and open by 2 mm (point to face) at 30 degrees.
        links = """<mujoco><asset><mesh name="foam" vertex="-.01 -.02 -.004 .01 -.02 -.004
          -.01 .02 -.004 .01 .02 -.004 -.01 -.02 .004 .01 -.02 .004 -.01 .02 .004 .01 .02 .004"/>
          </asset><worldbody><body name="segment1"><geom name="a" type="mesh" mesh="foam"/>
          <body name="segment2" pos="0 .04 0"><joint name="bend" axis="1 0 0" pos="0 -.02 0"
          limited="true" range="-30 30"/><geom name="b" type="mesh" mesh="foam"/></body>
          </body></worldbody></mujoco>"""
        self.assertNotIn('report', check(links))  # no part roles and no ars_surface tag: n/a (no name rules)
        self.obj.sidecar = {"params": {}, "parts": {"segment1": "segment", "segment2": "segment"}}
        row = check(links)
        self.assertIn('2.00 mm', row['report'])
        self.assertIn('add_skin', summary('mj', [row], 'test'))
        separate = check(links.replace('<asset>', '<custom><text name="ars_surface" data="separate"/></custom><asset>'))
        row.pop('report')
        self.assertEqual(row, separate)
        self.assertNotIn('report', check(LIDDED_BOX))
        for role in ('door', 'drawer', 'lid'):  # a separate part by its sidecar role, whatever its name
            self.obj.sidecar = {"params": {}, "parts": {"segment1": "segment", "segment2": role}}
            self.assertNotIn('report', check(links))
        self.obj.sidecar = {"params": {}, "parts": {"segment1": "segment", "pliers": "segment"}}
        self.assertIn('2.00 mm', check(links.replace('segment2', 'pliers'))['report'])  # a name alone exempts nothing

    def test_unlimited_hinge_is_na(self):
        from ars.agent_workflows_verified.checks import mj
        from ars.agent_workflows_verified.checks.common import UNLIMITED_HINGE
        self.write('<joint name="spindle" type="hinge" axis="0 0 1"/>')
        rows = mj.object_checks(self.ctx, mj.Scene(self.ctx), self.obj, None)[0] + self.spot()
        target = f"{self.obj.name}/spindle"
        for item in ("ART-06", "ART-07", "ART-08", "ART-08b", "ART-10b"):
            v = pick(rows, item, target)[0]
            self.assertEqual((v["verdict"], v["reason"]), ("n/a", UNLIMITED_HINGE), item)
        self.assertEqual(pick(rows, "ART-10a", target)[0]["verdict"], "pass")

    def test_unlimited_slide_still_fails(self):
        from ars.agent_workflows_verified.checks import mj
        self.write('<joint name="rail" type="slide" axis="1 0 0"/>')
        rows = mj.object_checks(self.ctx, mj.Scene(self.ctx), self.obj, None)[0]
        self.assertEqual(pick(rows, "ART-08b", f"{self.obj.name}/rail")[0]["verdict"], "fail")

    def test_declared_spring_reports_as_art10c(self):
        self.write('<joint name="flap" type="hinge" axis="0 1 0" range="0 1" stiffness="0.2"/>')
        rows = {v["id"]: v["verdict"] for v in self.spot()}
        self.assertEqual(rows, {"ART-10b": "n/a", "ART-10c": "pass"})

    def test_clearance_names_the_pairs_a_turning_joint_reaches(self):
        # ART-17 (report only, h2s P9): a cube turning a full turn on an unlimited hinge next to another object
        from dataclasses import replace
        from ars.agent_workflows_verified.checks import mj
        target = f"{self.obj.name}/spin"
        x, y, z = self.obj.position
        rows = {}
        # unlimited, or a range wider than a turn (written as "continuous"): both swept over one turn
        for joint in ('<joint name="spin" type="hinge" axis="0 0 1"/>',
                      '<joint name="spin" type="hinge" axis="0 0 1" limited="true" range="-1e7 1e7"/>'):
            self.write(joint)
            for offset in (.065, .1):  # half size .03: corners reach .042 from the axis
                self.ctx.objects = [self.obj, replace(self.obj, name="K02", position=[x + offset, y, z])]
                row = pick(mj.object_checks(self.ctx, mj.Scene(self.ctx), self.obj, None)[0], "ART-17", target)[0]
                self.assertEqual(rows.setdefault(offset, row)["measure"], row["measure"])
        self.assertEqual((rows[.1]["verdict"], rows[.1]["measure"]["pairs"]), ("pass", []))
        self.assertEqual((rows[.065]["verdict"], rows[.065]["report_only"]), ("fail", True))
        pair = rows[.065]["measure"]["pairs"][0]
        self.assertEqual((pair["moving"], pair["other"]), (f"{self.obj.name}/solid", "K02/solid"))
        self.assertLess(pair["min_m"], 0)
        self.assertEqual(pair["start_m"], .001)  # 5 mm apart at rest: not closer than the limit

class InfoSeverity(unittest.TestCase):
    HINT = ("ART-03a", "ART-04", "ART-05a", "ART-07", "ART-08", "ART-11", "ART-12", "ART-15b")
    REPORT = ("ART-10c",)
    KEPT = ("ART-06", "ART-08b", "ART-10a", "ART-10b", "ART-13", "ART-14", "ART-15", "ART-16")

    def test_levels(self):
        from ars.agent_workflows_verified.rubric.loader import Rubric
        levels = {i["id"]: i["level"] for i in Rubric().items}
        self.assertEqual({k: levels[k] for k in self.HINT}, dict.fromkeys(self.HINT, "hint"))
        self.assertEqual({k: levels[k] for k in self.REPORT}, dict.fromkeys(self.REPORT, "report"))
        self.assertEqual({k: levels[k] for k in self.KEPT}, dict.fromkeys(self.KEPT, "warning"))

    def test_hint_fails_are_never_warning_fails(self):
        from ars.agent_workflows_verified.rubric.loader import ForChecks, Rubric
        from ars.agent_workflows_verified.checks.common import V, summary
        from ars.agent_workflows_verified.checks.seal import level_fails
        rubric = ForChecks(Rubric(), {})
        rows = [V(i, "K01/j", "fail", "model", reason="r") for i in (*self.HINT, *self.REPORT, "ART-08b")]
        self.assertEqual([v["id"] for v in level_fails(rubric, rows)], ["ART-08b"])
        text = summary("mj", rows, "verdicts.json", limit=20, items=rubric.items())
        self.assertIn("warning=1 hint=8 report=1", text.splitlines()[0])
        self.assertEqual([line.split()[0] for line in text.splitlines()[1:] if line.startswith("  ") and "K01/j" in line],
                         ["WARNING"] + ["HINT"] * 8 + ["REPORT"])


if __name__ == "__main__":
    unittest.main()
