"""rec commit report of contact parameters a robot geom overrides, and the PHY-02b reason head."""
import io
import json
import shutil
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

from ars.agent_workflows_verified.scene_tools import rec, render
from ars.world.physics.probes.stability import simulate
import mujoco

PAD = dict(condim=4, friction=[0.7, 0.005, 0.0001], solref=[0.004, 1.0], solimp=[0.95, 0.99, 0.001, 0.5, 2.0])


class ContactOverrideReport(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="r2s-contacts-"))
        self.addCleanup(shutil.rmtree, self.root)
        for name, attrs in (("book", ' condim="4" friction=".9 .02 .0001"'), ("box", "")):
            (self.root / name).mkdir()
            (self.root / name / f"{name}.xml").write_text(f'<mujoco><worldbody><geom size=".1"{attrs}/></worldbody></mujoco>')
            (self.root / "packs" / name).mkdir(parents=True)
            (self.root / "packs" / name / "manifest.json").write_text(json.dumps({"entry": f"{name}/{name}.xml"}))
        scene = {"robots": [{"name": "grip"}], "objects": [dict(name=n, pack=f"packs/{n}/manifest.json", source_root=".")
                                                         for n in ("book", "box")]}
        (self.root / "scene.json").write_text(json.dumps(scene))
        self.ws = types.SimpleNamespace(root=self.root, scene_json=self.root / "scene.json", output_root=self.root / "out",
                                        config={"ars": {"candidate": "0" * 40}})

    def test_objects_that_set_contact_params_get_the_applied_params(self):
        own = dict(PAD, condim=4, friction=[0.9, 0.02, 0.0001], solref=[0.02, 1.0])
        rows = [dict(shape=f"{n}/{n}/worldbody/{n}/g", own=own, applied=PAD, by=["grip/pad (priority 1)"]) for n in ("book", "box")]
        calls = []

        def run_ars(ws, args, run_dir):
            calls.append(args)
            return True, {"receipts": [{"data": rows}]}, "", ""
        out = io.StringIO()
        with mock.patch.object(rec, "changed_objects", return_value=["book", "box"]), \
             mock.patch.object(render, "commit_check", return_value=[]), mock.patch.object(rec, "run_ars", run_ars), \
             mock.patch.object(rec, "head", return_value="a" * 40), redirect_stdout(out):
            rec._commit_check(self.ws, "p", "c", False)
        self.assertEqual(len(calls), 1)
        self.assertEqual(json.loads(Path(calls[0][2]).read_text())[0]["name"], "contact_overrides")
        self.assertEqual(out.getvalue().strip().splitlines(), [
            "contact params of book/book/worldbody/book/g are overridden by grip/pad (priority 1): "
            "friction [0.9, 0.02, 0.0001] -> [0.7, 0.005, 0.0001]; solref [0.02, 1.0] -> [0.004, 1.0]"])

    def test_objects_without_contact_params_skip_the_query(self):
        with mock.patch.object(rec, "changed_objects", return_value=["box"]), \
             mock.patch.object(render, "commit_check", return_value=[]), mock.patch.object(rec, "run_ars") as run_ars, \
             redirect_stdout(io.StringIO()):
            rec._commit_check(self.ws, "p", "c", False)
        run_ars.assert_not_called()


class RestReason(unittest.TestCase):
    def test_reason_names_the_moving_bodies(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="gripper_link2" pos="0 0 .5">'
            '<freejoint/><geom type="box" size=".03 .03 .03"/></body></worldbody></mujoco>')
        result = simulate(model, mujoco.MjData(model), {1: 'gripper_link2'},
                          {'rotation_max_deg': .5}, .001, horizon=.15)
        self.assertIn('gripper_link2 falls near', result['failure'])


if __name__ == "__main__":
    unittest.main()
