"""An evaluated agent with the simulated motors of a real hand pack: they stop hot, cool down and are switched on
again, and a replay of the recording repeats it."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import test_eval_arms_session as arms_session
from ars.app.evaluation.control_replay import replay
from ars.env import EnvConfig

PACK = arms_session.ROOT/"content/robots/hands/wuji-hand-2-right"
FINGER = "r_index_finger_mcp_flex"


def quick_pack(folder, faster=100.):
    """The pack with its heat capacities divided, so that minutes pass in seconds."""
    shutil.copytree(PACK, folder)
    path = folder/"controller.json"
    record = json.loads(path.read_text())
    for name in ("heat_capacity", "body_heat_capacity", "winding_heat_capacity"):
        record["thermal"][name]["value"] /= faster
    path.write_text(json.dumps(record))
    return folder


class MotorSession(unittest.TestCase):
    def test_a_hot_hand_cools_and_is_switched_on_again(self):
        async def script(call):
            self.assertIn("ars_enable_motors", call.tools)
            spec = await call("ars_policy_spec")
            self.assertIn("Above 100 degC the motor switches off; below 85 degC", spec["motors"])
            hot = await call("ars_act_for", duration_s=.02, end_effector={"hand": {FINGER: .6}})
            self.assertEqual(len(hot["motors"]), 20)
            self.assertRegex(hot["motors"][FINGER], r"^off, \w+, [\d.]+ degC$")
            refused = await call("ars_enable_motors", joints=[FINGER])
            self.assertEqual((refused["enabled"], refused["refused"]), ([], {FINGER: "its error is still present"}))
            for _ in range(20):
                state = await call("ars_act_for", duration_s=1, end_effector={"hand": {FINGER: .6}})
                if all("ready for ars_enable_motors" in text for text in state["motors"].values()):
                    break
            self.assertEqual(set(state["motors"]), set(hot["motors"]))
            self.assertRegex(state["motors"][FINGER], "^off, ready for ars_enable_motors")
            on = await call("ars_enable_motors", joints=[FINGER])
            self.assertEqual((on["enabled"], "refused" in on), ([FINGER], False))
            moved = await call("ars_act_for", duration_s=1, end_effector={"hand": {FINGER: .6}})
            self.assertEqual({j for j, text in moved["motors"].items() if text.startswith("off")}, set(hot["motors"]) - {FINGER})
            rest = await call("ars_enable_motors")
            self.assertEqual(len(rest["enabled"]), 19)
            left = (await call("ars_robot_state")).get("motors", {})
            self.assertFalse([text for text in left.values() if text.startswith("off")])

        def keep(env):
            env._trial("finish")
            env.active = False
            shutil.copyfile(env.samples, folder/"episode.npz")

        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            pack = quick_pack(folder/"pack")
            robot = dict(arms_session.robot("hand", pack/"manifest.json"), source_root=str(pack),
                         motor_model=dict(start_temperature_c=101., ambient_c=15.))
            task = arms_session.write_task(folder, [robot], {})
            data = json.loads(task.read_text())
            data["policy"] = dict(robot="hand")
            task.write_text(json.dumps(data))
            rows = arms_session.TwoArmTests.session(self, folder, task, script, keep)
            again = replay(task, folder/"episode.npz", config=EnvConfig(device="cpu", use_cuda_graph=False))
        self.assertTrue(again["compare"]["identical"], again["compare"])
        self.assertTrue(again["stream_identical"])
        self.assertEqual(sum(row["tool"] == "ars_enable_motors" for row in rows), 3)


if __name__ == "__main__":
    unittest.main()
