"""Fixed probe retirement: no execution or fabricated pass."""
import unittest
from unittest.mock import patch

import mujoco

from test_r2s_checks import build, pick
from r2s_support import rubric_for
from ars.agent_workflows_verified.scene_tools import scorecard
from ars.agent_workflows_verified.checks import mj
from ars.agent_workflows_verified.checks.common import Context

RETIRED = {"COL-03", "COL-04", "ART-09"}


class ProbeRetirement(unittest.TestCase):
    def test_current_world_and_checks_never_insert_probe(self):
        box, scene = build("blocked_cavity")
        self.addCleanup(box.cleanup)
        ctx = Context(str(scene), rubric_for(scene))
        world = mj.Scene(ctx)
        self.assertEqual(mujoco.mj_name2id(world.m, mujoco.mjtObj.mjOBJ_BODY, "recon_probe"), -1)
        self.assertNotIn("PROBE", ctx.thresholds)
        with patch.object(mj, "build_world", wraps=mj.build_world) as compose:
            _, verdicts = mj.run(ctx)
        self.assertEqual(compose.call_count, 1)  # one scene, no per-object probe world
        self.assertFalse(RETIRED & {v["id"] for v in verdicts})
        self.assertTrue(pick(verdicts, "PHY-01"))
        self.assertTrue(pick(verdicts, "COL-02"))
        self.assertTrue(pick(verdicts, "ART-06"))
        card, _ = scorecard.build(ctx.ws, rubric=ctx.rubric)
        self.assertFalse(RETIRED & {c["id"] for c in card["cells"]})


if __name__ == "__main__":
    unittest.main()
