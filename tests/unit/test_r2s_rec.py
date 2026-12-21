import json
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from r2s_support import Sandbox, run_rec
from ars.agent_workflows_verified.scene_tools.workspace import Workspace, dirty, head, tree_of
from ars.base.contracts.scene.repo import GIT_ENV, git_executable
from ars.base.project.scene_repo import SceneRepo

WRITE_MODEL = '''
import sys
from pathlib import Path
Path("k01").mkdir(exist_ok=True)
Path("k01/k01.xml").write_text("<mujoco model='k01'>" + sys.argv[1] + "</mujoco>\\n")
'''
MEASURE = '''
import json, os
from pathlib import Path
Path(os.environ["RECON_OUT"], "m.json").write_text(json.dumps({"w": 0.92}))
print("measured")
'''
RANDOM = '''
import os
from pathlib import Path
Path("noise.bin").write_bytes(os.urandom(16))
'''
BAD_PACK = '''
import json, sys
from pathlib import Path
if sys.argv[1:] != ["missing"]:  # a committed pack ARS cannot load (wrong hash, no model)
    Path("packs/k01").mkdir(parents=True)
    Path("packs/k01/manifest.json").write_text("{}")
s = json.loads(Path("scene.json").read_text())
s["objects"] = [{"name": "K01", "pack": "packs/k01/manifest.json", "pack_sha256": "0" * 64, "source_root": ".",
                 "position": [0, 0, 0], "quaternion": [0, 0, 0, 1]}]
Path("scene.json").write_text(json.dumps(s))
'''
# Scripts recorded before lib moved to recon_common import it from recon_agent.
OLD_LIB_IMPORT = '''
from pathlib import Path
from ars.agent_workflows.real2sim_agent import lib
import ars.agent_workflows.real2sim_agent.lib as same
assert same is lib
Path("lib.txt").write_text(lib.__name__ + "\\n")
'''
TOUCH_INPUTS = '''
import os
from pathlib import Path
Path(os.environ["RECON_INPUTS"], "images", "frame_000000.png").write_bytes(b"changed")
'''


class RecTests(unittest.TestCase):
    def setUp(self):
        self.box = Sandbox()
        self.addCleanup(self.box.cleanup)
        self.scene = self.box.init()
        self.ws = Workspace(self.scene)

    def rec(self, *argv, ok=True):
        code, out, err = run_rec(*argv, "--scene", str(self.scene)) if argv[0] != "script" else run_rec(
            "script", "--scene", str(self.scene), *argv[1:])
        if ok:
            self.assertEqual(code, 0, err)
        else:
            self.assertNotEqual(code, 0, out)
        return out, err

    def test_init_is_ars_loadable_and_recorded(self):
        scene = json.loads((self.scene / "scene.json").read_text())
        self.assertEqual(scene["bodies"][0]["name"], "scene_anchor")
        self.assertEqual(dirty(self.scene), "")
        self.assertEqual((self.scene / ".gitignore").read_text(), ".recon/\n.agent/\n")  # .agent/ seeded: no first-write .gitignore commit
        events = self.ws.events()
        self.assertEqual(events[0]["kind"], "init")
        self.assertEqual(events[0]["tree"], tree_of(self.scene))
        self.assertTrue(events[0]["gate"]["ok"])
        self.assertEqual(events[0]["gate"]["GEN-07"]["stage"], "driver seed (before agent work)")
        self.assertEqual(subprocess.run(["git", "-C", str(self.scene), "config", "core.autocrlf"],
                                        capture_output=True, text=True).stdout.strip(), "false")

    def test_recorded_git_without_git_on_path(self):
        # An agent shell has no git on PATH: workspace and scene repository use env.json's git; PATH stays.
        meta = self.scene / ".recon" / "workspace.json"
        config = json.loads(meta.read_text()); config["env"]["git"] = shutil.which("git")
        meta.write_text(json.dumps(config))
        expected = head(self.scene)
        with tempfile.TemporaryDirectory() as empty, mock.patch.dict(os.environ, {"PATH": empty}):
            self.assertEqual((dirty(Workspace(self.scene).root), head(self.scene)), ("", expected))
            self.assertEqual(SceneRepo.open(self.scene / "scene.json").head(), expected)  # ars.base.contracts.scene.repo
            # ARS processes the checker starts get the recorded git for repositories outside the workspace (robot sources).
            _, env = Workspace(self.scene).ars_command()
            with mock.patch.dict(os.environ, {GIT_ENV: env[GIT_ENV]}):
                self.assertEqual(git_executable(empty), config["env"]["git"])
            self.assertEqual(os.environ["PATH"], empty)

    def test_recovered_cameras_are_shared_read_only_and_hash_bound(self):
        from ars.agent_workflows_verified.scene_tools import render
        from ars.agent_workflows_verified.checks import scan
        from ars.agent_workflows_verified.scene_tools.workspace import ReconError, dump_json
        from ars.agent_workflows_verified.scene_tools.lib import sha256_file
        from types import SimpleNamespace
        original = Path(self.ws.config['inputs']['cameras'])
        camera = self.scene / 'recovered.json'
        camera.write_bytes(original.read_bytes())
        side = self.scene / 'evidence/video.json'
        ref = {'path': camera.name, 'sha256': sha256_file(camera)}
        dump_json(side, {'cameras': ref})
        placeholder = self.scene / 'uncalibrated.json'
        dump_json(placeholder, {'calibration': 'unknown', 'frames': []})
        self.ws.config['inputs']['cameras'] = str(placeholder)
        before = (self.ws.meta_dir / 'workspace.json').read_bytes()
        self.assertEqual(self.ws.cameras_path(), camera)
        self.assertEqual(self.ws.script_env()['RECON_CAMERAS'], str(camera))
        self.assertEqual(set(render._frames(self.ws)), set(scan._frames(SimpleNamespace(ws=self.ws))))
        self.assertTrue(render._frames(self.ws))
        self.assertEqual((self.ws.meta_dir / 'workspace.json').read_bytes(), before)
        for bad in ({'path': 'missing.json', 'sha256': ref['sha256']}, {**ref, 'sha256': '0' * 64}, {'path': camera.name}):
            dump_json(side, {'cameras': bad})
            with self.assertRaises(ReconError):
                render._frames(self.ws)
            with self.assertRaises(ReconError):
                self.ws.script_env()
        self.ws.config['inputs']['cameras'] = str(original)
        self.assertEqual(self.ws.cameras_path(), original)  # original inputs beat even invalid recovery evidence
        self.ws.config['inputs']['cameras'] = None
        dump_json(side, {'frames': []})
        self.assertIsNone(self.ws.cameras_path())

    def test_script_edit_and_replay_identical(self):
        self.rec("script", "-m", "model", str(self.box.script("w.py", WRITE_MODEL)), "--", "<worldbody/>")
        self.rec("script", "-m", "measure", str(self.box.script("m.py", MEASURE)))
        (self.scene / "k01" / "k01.xml").write_text("<mujoco model='k01'><worldbody/><!-- hand --></mujoco>\n")
        self.rec("edit", "-m", "hand edit")
        kinds = [(e["kind"], bool(e["commit"])) for e in self.ws.events()]
        self.assertEqual(kinds, [("init", True), ("script", True), ("script", False), ("edit", True)])
        out, _ = self.rec("replay", "--into", str(self.box.root / "replayed"))
        report = json.loads(out)
        self.assertEqual(report["status"], "IDENTICAL", report)
        self.assertEqual(report["final_tree"], tree_of(self.scene))
        saved = self.box.out / "runs" / "scene" / f"replay-{tree_of(self.scene)[:12]}.json"
        self.assertTrue(saved.is_file())

    def test_binary_edit_patch_has_no_bytes_and_replays(self):
        image = bytes(range(256)) * 300
        (self.scene / "texture.png").write_bytes(image)
        self.rec("edit", "-m", "binary file")
        patch = (self.ws.meta_dir / "blobs" / self.ws.events()[-1]["blob_refs"]["patch"]).read_bytes()
        self.assertLess(len(patch), 1000)
        self.assertNotIn(b"GIT binary patch", patch)
        report = json.loads(self.rec("replay", "--into", str(self.box.root / "replayed"))[0])
        self.assertEqual(report["status"], "IDENTICAL", report)
        self.assertEqual((self.box.root / "replayed" / "texture.png").read_bytes(), image)

    def test_script_with_the_old_lib_import_replays(self):
        self.rec("script", "-m", "old import", str(self.box.script("o.py", OLD_LIB_IMPORT)))
        self.assertEqual((self.scene / "lib.txt").read_text(), "ars.agent_workflows_verified.scene_tools.lib\n")
        report = json.loads(self.rec("replay", "--into", str(self.box.root / "replayed"))[0])
        self.assertEqual(report["status"], "IDENTICAL", report)

    def test_tampered_blob_is_located(self):
        self.rec("script", str(self.box.script("w.py", WRITE_MODEL)), "--", "<worldbody/>")
        event = self.ws.events()[1]
        (self.ws.meta_dir / "blobs" / event["blob_refs"]["script"]).write_bytes(b"print('tampered')\n")
        out, _ = self.rec("replay", "--into", str(self.box.root / "replayed"), ok=False)
        report = json.loads(out)
        self.assertEqual(report["first_divergence"]["seq"], 1)
        self.assertIn("modified", report["first_divergence"]["reason"])

    def test_tampered_patch_is_located(self):
        (self.scene / "a.txt").write_text("a\n")
        self.rec("edit", "-m", "add a")
        event = self.ws.events()[1]
        blob = self.ws.meta_dir / "blobs" / event["blob_refs"]["patch"]
        blob.write_bytes(blob.read_bytes().replace(b"+a", b"+b"))
        report = json.loads(self.rec("replay", "--into", str(self.box.root / "replayed"), ok=False)[0])
        self.assertEqual(report["first_divergence"]["seq"], 1)

    def test_stale_base_rejected(self):
        base = head(self.scene)
        self.rec("script", str(self.box.script("w.py", WRITE_MODEL)), "--", "<a/>")
        _, err = self.rec("script", "--base", base, str(self.box.script("w.py", WRITE_MODEL)), "--", "<b/>", ok=False)
        self.assertIn("stale base", err)

    def test_nondeterministic_script_detected(self):
        self.rec("script", str(self.box.script("r.py", RANDOM)))
        report = json.loads(self.rec("replay", "--into", str(self.box.root / "replayed"), ok=False)[0])
        self.assertEqual(report["status"], "DIVERGED")
        self.assertEqual(report["first_divergence"]["seq"], 1)
        self.assertNotEqual(report["first_divergence"]["expected_tree"], report["first_divergence"]["replayed_tree"])

    def test_input_write_refused(self):
        before = head(self.scene)
        _, err = self.rec("script", str(self.box.script("t.py", TOUCH_INPUTS)), ok=False)
        self.assertIn("read-only inputs", err)
        self.assertEqual(self.ws.events()[-1]["status"], "input_modified")
        self.assertEqual(head(self.scene), before)

    def test_unloadable_revision_refused(self):
        before = head(self.scene)
        _, err = self.rec("script", str(self.box.script("b.py", BAD_PACK)), ok=False)
        self.assertIn("ARS cannot load", err)
        self.assertEqual(head(self.scene), before)
        self.assertTrue(dirty(self.scene))  # the agent's changes are kept for fixing
        self.assertEqual(self.ws.events()[-1]["status"], "rejected")
        _, err = self.rec("script", str(self.box.script("w.py", WRITE_MODEL)), "--", "<a/>", ok=False)
        self.assertIn("uncommitted", err)

    def test_unholdable_reference_refused_and_recorded(self):
        # A path no commit can hold is refused like an unloadable revision: recorded, nothing committed, changes kept.
        before = head(self.scene)
        _, err = self.rec("script", str(self.box.script("b.py", BAD_PACK)), "--", "missing", ok=False)
        self.assertIn("scene references no commit can hold; nothing committed (changes kept): objects[0].pack "
                      "'packs/k01/manifest.json' does not exist", err)
        self.assertEqual((head(self.scene), self.ws.events()[-1]["status"]), (before, "rejected"))
        self.assertTrue(dirty(self.scene))

    def test_review_binds_tree(self):
        _, err = self.rec("review", "--id", "NOPE-01", "--target", "K01", "--verdict", "pass", "--by", "user", ok=False)
        self.assertIn("not a rubric item id", err)
        self.rec("review", "--id", "INV-03", "--target", "K01", "--verdict", "pass", "--by", "user")
        self.assertEqual(self.ws.events()[-1]["tree"], tree_of(self.scene))

    def test_output_root_inside_checkout_refused(self):
        inside = self.box.root / "fake_ars" / "out"
        code, _, err = run_rec("init", str(self.box.root / "s2"), "--inputs", str(self.box.inputs), "--manifest",
                               str(self.box.manifest), "--output-root", str(inside), "--env", str(self.box.env), "--no-view")
        self.assertEqual(code, 2)
        self.assertIn("inside a source checkout", err)
        self.assertFalse((self.box.root / "s2").exists())


class EvalInitTests(unittest.TestCase):
    def test_eval_task_layout_and_task_json(self):
        box = Sandbox()
        self.addCleanup(box.cleanup)
        evals = box.root / "evals"
        (evals / "scenes").mkdir(parents=True)
        box.inputs.rename(evals / "scenes" / "s1")
        code, out, err = run_rec("init", "--eval-root", str(evals), "--purpose", "reconstruct_s1", "--scene-id", "s1",
                                 "--env", str(box.env), "--no-view")
        self.assertEqual(code, 0, err)
        result = json.loads(out)
        task_root = Path(result["task_root"])
        self.assertTrue(task_root.name.startswith("reconstruct_s1_"))
        self.assertEqual(Path(result["scene_root"]), task_root / "final" / "ars")
        task = json.loads((task_root / "task.json").read_text(encoding="utf-8"))
        self.assertIn("scan used as reconstruction input", task["scan_mesh_use"])
        self.assertEqual(task["timezone"], "Asia/Taipei (UTC+08:00)")
        self.assertTrue(task["input"]["read_only"])


if __name__ == "__main__":
    unittest.main()
