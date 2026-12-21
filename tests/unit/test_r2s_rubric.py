"""The v1 script shim, light imports, the trace hook guard, instruction sizes and the task-check thresholds."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from r2s_support import Sandbox, run_rec
from ars.agent_workflows_verified.rubric.loader import Rubric
from ars.agent_workflows_verified.scene_tools.lib import sha256_file
from ars.agent_workflows_verified.scene_tools.workspace import SCHEMA_V1, SRC_ROOT, Workspace, dump_json, tree_of

REFS = SRC_ROOT / "ars/agent_workflows_verified/refs"
V1_SCRIPT = '''
from pathlib import Path
from recon import lib
Path("v1.txt").write_text(lib.__name__ + "\\n")
'''


class GoalWidths(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_goal_widths_and_replay_base(self):
        import math
        from types import SimpleNamespace
        from ars.agent_workflows_verified.checks.task import task_check
        scene = self.tmp/'scene.json'
        scene.write_text('{}')
        goal = dict(kind='relative_pose', subject='item', frame='target', position=[0,0,0], quaternion=[0,0,0,1],
                    position_tolerance=.03, angle_tolerance=math.radians(15))
        outcome = self.tmp/'outcome.json'
        outcome.write_text(json.dumps(dict(schema='ars.episode-outcome.v1', episode_id='test', state='succeeded', reason='success', coord={})))
        task = self.tmp/'task.json'
        caps = Rubric().thresholds['TSK-01']
        ctx = SimpleNamespace(ws=SimpleNamespace(profile='video-replay', root=self.tmp, scene_json=scene),
                              th=lambda item,key:caps[key])
        for pos, angle in ((.03,15),(.031,15),(.03,16)):
            task.write_text(json.dumps(dict(scene_sha256=sha256_file(scene), goal=dict(kind='all', of=[dict(goal,
                position_tolerance=pos, angle_tolerance=math.radians(angle))]))))
            data = dict(replay=dict(task=dict(path=task.name,sha256=sha256_file(task)),
                                   outcome=dict(path=outcome.name,sha256=sha256_file(outcome))))
            verdict = task_check(ctx,data,'TSK-01')[0]
            self.assertEqual(verdict['verdict'], 'pass')
            self.assertEqual(verdict['measure']['goal_widths']['goal.of[0]'],
                             dict(position_m=pos, angle_rad=math.radians(angle)))
        from ars.agent_workflows_verified.checks.task import base_check
        report = self.tmp/'replay.json'
        caps = dict(position_max_m=.02, rotation_max_deg=2)
        ctx = SimpleNamespace(ws=ctx.ws, scene=dict(robots=[dict(name='robot_1')]), th=lambda item, key: caps[key])
        for mode, error, rob, tsk in (('fixed', None, 'pass', 'n/a'), ('track_pose', .019, 'pass', 'pass'), ('track_pose', .021, 'pass', 'fail'),
                                      ('welded', None, 'fail', 'n/a')):
            row = dict(instance='robot_1', kind='floating6', mode=mode, balance='not validated',
                       **({} if error is None else dict(position_error_max_m=error, rotation_error_max_deg=1)))
            report.write_text(json.dumps(dict(base=[row])))
            data = dict(replay=dict(report=dict(path=report.name, sha256=sha256_file(report))))
            self.assertEqual([base_check(ctx, data, item)[0]['verdict'] for item in ('ROB-05', 'TSK-06')], [rob, tsk])



class V1ScriptShim(unittest.TestCase):
    def setUp(self):
        self.box = Sandbox()
        self.addCleanup(self.box.cleanup)

    def test_v1_script_replays_and_v2_has_no_shim(self):
        v2 = self.box.init("v2")
        script = self.box.script("v1.py", V1_SCRIPT)
        code, _, err = run_rec("script", "--scene", str(v2), "-m", "v1 import", str(script))
        self.assertEqual(code, 2)
        self.assertIn("script exited", err)
        self.assertNotIn("_v1_script_compat", Workspace(v2).script_env()["PYTHONPATH"])

        v1 = self.box.init("v1")
        ws = Workspace(v1)
        dump_json(ws.meta_dir / "workspace.json", {**ws.config, "schema": SCHEMA_V1})
        code, _, err = run_rec("script", "--scene", str(v1), "-m", "v1 import", str(script))
        self.assertEqual(code, 0, err)
        self.assertEqual((v1 / "v1.txt").read_text().strip(), "ars.agent_workflows_verified.scene_tools.lib")
        code, out, err = run_rec("replay", "--into", str(self.box.root / "replayed"), "--scene", str(v1))
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["final_tree"], tree_of(v1))
        self.assertIn("_v1_script_compat", Workspace(v1).script_env()["PYTHONPATH"])


class LightImports(unittest.TestCase):
    def run_python(self, code, **env):
        full = {**os.environ, "PYTHONPATH": str(SRC_ROOT), **env}
        full.pop("RECON_TRACE_HOOK_DIR", None)
        return subprocess.run([sys.executable, "-B", "-c", code], env=full, capture_output=True, text=True, timeout=120)

    def test_package_import_is_light(self):
        result = self.run_python("import sys, ars, ars.agent_workflows_verified, ars.agent_workflows_verified.driver, ars.agent_workflows_verified.scene_tools;"
                                 "print(sorted(m for m in ('numpy', 'warp', 'newton', 'mujoco', 'trimesh', 'PIL') if m in sys.modules))")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "[]")

    def test_trace_hook_inert_when_imported_by_name(self):
        spool = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, spool, True)
        result = self.run_python("import ars.agent_workflows_verified.driver.trace.pyhook.sitecustomize as m; "
                                 "open(m.__file__).close()", RECON_TRACE_SPOOL=str(spool))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(list(spool.iterdir()), [])


class CompactInstructions(unittest.TestCase):
    def test_lighting_is_checked_with_ray_traced_stills(self):
        # Recon round B g1 previewed only with headless ars_view_render (newton_warp ignores scene lighting) and sealed a
        # black final video from a closed room; the view tool and the runtime manual point at ray-traced lighting checks.
        from ars.front.agent_terminal.tools.core import TOOLS
        self.assertIn("ignores scene lighting", TOOLS["ars_view_render"].description)
        self.assertIn("judge lighting with ars_recording_render stills", TOOLS["ars_view_render"].description)
        self.assertIn("Judge lighting only in ray-traced `ars_recording_render` stills",
                      (REFS / "look.md").read_text(encoding="utf-8"))

    def test_pre_trial_thresholds(self):
        from ars.agent_workflows_verified import profiles
        from ars.agent_workflows_verified.checks import pre_trial

        thresholds = Rubric().thresholds
        self.assertEqual(thresholds['TSK-01'], dict(successful_trials_min=1))
        items = set().union(*(pre_trial(profile) for profile in profiles.IDS))
        aliases = {"ART-03a": "ART-03", "ART-05a": "ART-05", "ART-10a": "ART-10",
                   "ART-10b": "ART-10", "ART-10c": "ART-10", "ART-08b": "ART-08", "ART-15b": "ART-15", "PHY-02a": "PHY-02", "PHY-02b": "PHY-02", "FRM-02": "CAM-01"}
        unset = {(item, key) for item in items
                 for key, value in thresholds.get(aliases.get(item, item), {}).items() if value is None}
        # Existing unset fields awaiting rubric decisions.
        known = {("CAM-02", "size_error_max_pct")}  # rubric v2: every other unset threshold is listed as unmeasured
        self.assertFalse(unset - known, sorted(unset - known))

    def test_unmeasured_thresholds_follow_the_profile(self):
        from ars.agent_workflows_verified.rubric.loader import ForChecks
        rubric = Rubric()
        always = {"SIL.iou_min", "EFF-04.thermal_excess_j", "EFF-05.p95_speed_max_mps", "EFF-07.spread_max"}
        self.assertEqual(ForChecks(rubric, {"cameras_inferred": True}).unmeasured(), always | {"CAM-02.size_error_max_pct"})
        self.assertEqual(ForChecks(rubric, {"human_video": True, "has_trial": True, "has_plan": True}).unmeasured(),
                         always | {"HUM-19.subject_pixels_min"})
        self.assertEqual(ForChecks(rubric, {"human_video": False}).unmeasured(), always)


if __name__ == "__main__":
    unittest.main()
