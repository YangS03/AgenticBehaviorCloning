"""Real ARS integration (synthetic inputs, real ARS). Runs only when RECON_INTEGRATION_ENV names an env.json
with ars_python and ars_src; it calls `ars run` on cpu and cuda:0 and takes minutes."""
import json
import os
import sys
import unittest
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "unit"))  # shared fixtures, as test_visual_objects.py does for tests/fixtures

import r2s_cabinet as cabinet  # noqa: E402
from r2s_support import DOOR_TEXTURE, POSITION, Sandbox, frames, rubric_for, run_rec, texture_png  # noqa: E402

ENV = os.environ.get("RECON_INTEGRATION_ENV")

BALL = '''
from pathlib import Path
p = Path("k01/k01.xml")
p.write_text(p.read_text().replace('type="hinge"', 'type="ball"').replace(' axis="0 0 1" range="-1.75 0"', ""))
'''


@unittest.skipUnless(ENV, "set RECON_INTEGRATION_ENV to an env.json to run against real ARS")
class RealArs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = Sandbox(scan=cabinet.scan_mesh(POSITION), frames=frames())
        env = json.loads(Path(ENV).read_text(encoding="utf-8"))
        env = {k: v for k, v in env.items() if not k.startswith("view")}
        cls.box.env.write_text(json.dumps(env))
        cls.scene = cls.box.init("scene")
        cabinet.write_scene(cls.scene, "good", position=POSITION)
        look = {"schema": "scene-recon.look.v2", "object": "K01", "assign": [
            {"geoms": "door_grip", "material": "steel"}, {"geoms": "drawer_*", "material": "lamp"},
            {"geoms": "door_panel", "material": "paint"}, {"geoms": "top", "material": "tiles"}, {"geoms": "*", "material": "oak"}],
            "materials": {"steel": {"base_color": [0.6, 0.6, 0.62], "metallic": 1.0, "roughness": 0.3, "source": "test"},
                          "lamp": {"emission_strength": 2.0, "source": "test"}, "oak": {"roughness": 0.5, "source": "test"},
                          # ARS maps planar projections on a box as scene_recon does
                          "paint": {"base_color_texture": {**DOOR_TEXTURE, "projection": "planar_yz"}, "source": "test"},
                          "tiles": {"base_color_texture": {"path": "evidence/look/tex/two.png", "projection": "planar_xy",
                                                           "size": [0.1, 0.1]}, "base_color": [0.5, 0.5, 0.5], "source": "test"}}}
        texture_png(cls.scene / "evidence" / "look" / "tex" / "two.png")
        (cls.scene / "evidence" / "look" / "K01.json").write_text(json.dumps(look))
        code, _, err = run_rec("edit", "-m", "good cabinet", "--scene", str(cls.scene))
        assert code == 0, err
        from ars.agent_workflows_verified.checks import ars, reuse
        from ars.agent_workflows_verified.checks.common import Context
        cls.ctx = Context(str(cls.scene), rubric_for(cls.scene))
        # Check-run inputs (the driver's trial files): the ars module reads none of them (PHY-09 is final's).
        inputs = cls.ctx.run_dir / "inputs" / "task.json"
        inputs.parent.mkdir(parents=True, exist_ok=True)
        inputs.write_text(json.dumps({"attempts": [{"trial": 1}]}))
        with reuse.track(cls.ctx):
            cls.verdicts = ars.run(cls.ctx)[1]

    @classmethod
    def tearDownClass(cls):
        cls.box.cleanup()

    def test_ars_level_items(self):
        got = {(v["id"], (v.get("measure") or {}).get("device") if isinstance(v.get("measure"), dict) else None): v["verdict"]
               for v in self.verdicts}
        self.assertEqual(got[("ARS-01", None)], "pass")
        self.assertEqual(got[("ARS-02", None)], "pass")
        self.assertEqual(got[("ARS-03", "cpu")], "pass")
        self.assertEqual(got[("ARS-03", "cuda:0")], "pass")
        self.assertEqual(got[("PHY-02b", "cpu")], "pass")
        self.assertEqual(got[("PHY-02b", "cuda:0")], "pass")
        self.assertEqual(got[("PHY-06", None)], "pass")
        spot = [v for v in self.verdicts if v["id"] == "ART-10b"]
        self.assertEqual(len(spot), 2)
        self.assertTrue(all(v["verdict"] == "pass" for v in spot), spot)

    def test_ars_reads_no_trial_evidence(self):
        """The seal's trial files change nothing the ars module read, so the seal reuses it (PHY-09 is in final)."""
        record = json.loads((self.ctx.run_dir / "verdicts" / "ars.json").read_text())["reuse"]
        self.assertEqual([p for p in [*record["reads"], *record["probed"]] if p.startswith("@run/")], [])
        self.assertNotIn("PHY-09", {v["id"] for v in self.verdicts})

    def test_ars_shows_the_render_materials(self):
        vis05 = [v for v in self.verdicts if v["id"] == "VIS-05"]
        self.assertEqual(len(vis05), 1)
        m = vis05[0]["measure"]
        self.assertEqual(vis05[0]["verdict"], "pass", vis05[0])
        self.assertEqual((m["ars_shapes"], m["mismatched"], m["missing_in_ars"], m["not_predicted"]), (16, 0, 0, 0))
        # ground, door_grip, the 5 glowing drawer geoms, door_panel and top (textures) exactly, then "*" (oak)
        self.assertEqual(m["rules"], 10)

    def test_ars_reads_no_scene_file_outside_the_reuse_key(self):
        """checks.reuse leaves the files `unread` names out of a module's key; reads inside the ARS processes a module
        starts are not recorded, so ARS loading and running the scene must open none of them."""
        import subprocess
        import tempfile
        from ars.agent_workflows_verified.checks import reuse
        ws = self.ctx.ws
        self.assertTrue(any(reuse.unread(p.relative_to(ws.root).as_posix()) for p in (ws.root / "evidence").glob("*.json")))
        with tempfile.TemporaryDirectory(dir=os.environ.get("ARS_TEST_TMP")) as hook:
            log = Path(hook, "opened.txt")
            Path(hook, "sitecustomize.py").write_text(
                "import os, sys\n"
                f"fd = os.open({str(log)!r}, os.O_WRONLY | os.O_CREAT | os.O_APPEND)\n"
                "sys.addaudithook(lambda event, args: event == 'open' and isinstance(args[0], str)"
                " and os.write(fd, (os.path.abspath(args[0]) + '\\n').encode('utf-8', 'surrogateescape')))\n")
            out, cache = ws.ars_roots(Path(hook) / "run")
            command, env = ws.ars_command("run", str(ws.scene_json), "--device", "cpu", "--steps", "1", "--candidate",
                                          ws.config["ars"]["candidate"], "--cache-root", str(cache), "--output-root", str(out))
            env["PYTHONPATH"] = hook + os.pathsep + env["PYTHONPATH"]
            result = subprocess.run(command, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            root = str(ws.root.resolve()) + os.sep
            opened = {os.path.realpath(line)[len(root):].replace(os.sep, "/") for line in log.read_text().splitlines()
                      if os.path.realpath(line).startswith(root)}
        self.assertIn(ws.scene_json.name, opened)
        self.assertEqual(sorted(name for name in opened if reuse.unread(name)), [])

    def test_real_gate_refuses_unloadable_revision(self):
        before = self.ctx.commit
        code, _, err = run_rec("script", "--scene", str(self.scene), str(self.box.script("ball.py", BALL)))
        self.assertEqual(code, 2)
        self.assertIn("ARS cannot load", err)
        from ars.agent_workflows_verified.scene_tools.workspace import head
        self.assertEqual(head(self.scene), before)
        import subprocess
        subprocess.run(["git", "-C", str(self.scene), "checkout", "--", "."], check=True)


class PassivePreparation(unittest.TestCase):
    """Real CPU CLI and the ARS-01 checker, without running the simulation/GPU suite."""
    def test_passive_prepare_and_robot_default_remain_distinct(self):
        from ars.agent_workflows_verified.checks.ars import check_prepare
        from ars.agent_workflows_verified.checks.common import Context
        from ars.agent_workflows_verified.scene_tools.workspace import Workspace, dump_json, run_ars
        from ars.agent_workflows_verified.scene_tools.lib import sha256_file
        box = Sandbox()
        self.addCleanup(box.cleanup)
        scene = box.init('passive')
        source = box.root / 'object_source'  # deliberately outside the scene root
        model = source / 'object' / 'model.xml'
        model.parent.mkdir(parents=True)
        pack = box.root / 'passive_pack'
        pack.mkdir()
        manifest = pack / 'manifest.json'
        body = '<worldbody><body name="b"><joint name="j" type="hinge"/><geom size=".1"/></body></worldbody>'
        cases = [({}, '', 'pass', None),
                 ({'home': 'missing'}, '', 'fail', 'unknown object initial keyframe'),
                 ({}, '<actuator><motor name="m" joint="j"/></actuator>', 'fail', 'passive'),
                 ({}, '<equality><joint joint1="j"/></equality>', 'fail', 'equality/tendon'),
                 ({}, '<tendon><fixed name="t"><joint joint="j" coef="1"/></fixed></tendon>', 'fail', 'equality/tendon')]
        ws = Workspace(scene)
        ws.config['env'] = {'ars_python': sys.executable, 'ars_src': str(Path(__file__).resolve().parents[2] / 'src')}
        for semantics, extra, expected, reason in cases:
            with self.subTest(semantics=semantics, extra=extra):
                model.write_text('<mujoco>' + body + extra + '</mujoco>')
                semantic_sha = dump_json(pack / 'semantics.json', semantics)
                dump_json(pack / 'provenance.json', {'files': {'object/model.xml': sha256_file(model)}})
                digest = dump_json(manifest, dict(schema_version=2, id='object', source='local_robot',
                                                 entry='object/model.xml', semantics='semantics.json',
                                                 semantics_sha256=semantic_sha, overrides=[]))
                item = dict(name='object', pack=str(manifest), pack_sha256=digest, source_root=str(source),
                            position=[0, 0, 0], quaternion=[0, 0, 0, 1])
                # Use Context's real scene-item resolver (no mock CLI or checker verdict).
                context = Context(str(scene), rubric_for(scene))
                context.ws = ws
                obj = context._object(item)
                details = {'runs': {}}
                verdict = check_prepare(context, obj, details)[0]
                self.assertEqual(verdict['verdict'], expected, verdict)
                if reason:
                    self.assertIn(reason, str(verdict['reason']))
                else:
                    self.assertEqual(details['runs']['prepare:object']['result']['status'], 'PREPARED')
                    # Cache reuse must not accidentally make the robot path accept passive semantics.
                    ok, parsed, out, err = run_ars(ws, ['robots', 'prepare', str(manifest), '--source-root', str(source)], context.run_dir)
                    self.assertFalse(ok, (parsed, out, err))
                    self.assertIn('missing initial keyframe', str(parsed) + out + err)


class SubprocessProgress(unittest.IsolatedAsyncioTestCase):
    def test_tabletop_run(self):
        import tempfile
        from test_physics_tabletop_acceptance import write_scene
        from ars.agent_workflows_verified.scene_tools.workspace import Workspace, dump_json, run_ars
        from ars.base.process.watched import parse_progress

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = write_scene(root)
            dump_json(root / ".recon/workspace.json", dict(output_root=tmp, env=dict(
                ars_python=sys.executable, ars_src=str(Path(__file__).resolve().parents[2] / "src"))))
            ok, parsed, _, err = run_ars(Workspace(root), ["run", str(scene), "--device", "cpu", "--steps", "2",
                                                          "--candidate", "0" * 40], root)
            self.assertTrue(ok, err)
            self.assertEqual(parsed["status"], "COMPLETE")
            self.assertTrue(any(parse_progress(line) for line in err.splitlines()))

    async def test_scene_checks(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from ars.front.agent_terminal.tools.scene import SceneTools, CALL_ACCESS
        from ars.agent_workflows_verified.scene_tools.workspace import AUTHOR, dump_json, git
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene"
            dump_json(scene / ".recon/workspace.json", dict(output_root=tmp, scene_id="test", inputs={}))
            dump_json(scene / "scene.json", dict(schema_version=1, bodies=[]))
            git(scene, "init", "-q")
            git(scene, "add", ".")
            git(scene, *AUTHOR, "commit", "-qm", "scene")
            tools = SceneTools()
            tools.flush_scene = AsyncMock()
            tools.bridge = SimpleNamespace(startup=SimpleNamespace(interpreter=sys.executable))
            session = SimpleNamespace(backend=SimpleNamespace(agent_env={"PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")}))
            tools.peer = SimpleNamespace(sessions={0: session}, config=SimpleNamespace(cwd=scene))
            token = CALL_ACCESS.set(SimpleNamespace(session=0))
            try:
                result = await tools.ars_checks(["--shared-only", "--only", "static", "--no-scorecard"])
            finally:
                CALL_ACCESS.reset(token)
            self.assertEqual(result["exit_code"], 0, result)
            self.assertIn("ARS_PROGRESS ", result["output"])
            self.assertNotIn("checker crashed", result["output"])


class InitialPenetration(unittest.TestCase):
    def test_overlapping_bodies_are_named_in_rest_failure(self):
        from ars.agent_workflows_verified.checks import ars
        from ars.agent_workflows_verified.checks.common import Context
        from ars.agent_workflows_verified.scene_tools.workspace import AUTHOR, dump_json, git
        box = Sandbox()
        self.addCleanup(box.cleanup)
        scene = box.init("overlap")
        raw = dict(schema_version=1, solver="mujoco", gravity=0, ground_height=-1,
                         bodies=[dict(name=name, position=[x, 0, 1], half_extents=[.1, .1, .1])
                                 for name, x in (("left", 0), ("right", .15))])
        dump_json(scene / "scene.json", raw)
        git(scene, *AUTHOR, "commit", "-qam", "overlap")  # checks bind to a commit (ars.lanes reads its identity)
        ctx = Context(str(scene), rubric_for(scene))
        ctx.ws.config["env"] = {"ars_python": sys.executable,
                                "ars_src": str(Path(__file__).resolve().parents[2] / "src")}
        ctx.thresholds["ARS-03"] = {"steps": 1, "devices": ["cpu"]}
        _, verdicts = ars.run(ctx)
        verdict = next(v for v in verdicts if v["id"] == "PHY-02b")
        self.assertEqual(verdict["verdict"], "fail", verdict)
        self.assertIn("left slides off near (0.00, 0.00, 1.00): starts interpenetrating right by 50.0 mm.", verdict["reason"])
        self.assertIn("right slides off near (0.15, 0.00, 1.00): starts interpenetrating left by 50.0 mm.", verdict["reason"])
        print(verdict["reason"])


if __name__ == "__main__":
    unittest.main()
