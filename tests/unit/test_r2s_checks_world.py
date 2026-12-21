"""The checks' device lanes from the editor worker's check world (checks/world.py, ars.py) and the once-per-identity
lanes (ars.lanes): which `ars run` lanes still start, and which rows come from the world or the stored lanes."""
import json
import shutil
import tempfile
import threading
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import r2s_support  # noqa: F401  (ARS_TEST_TMP)
from ars.agent_workflows_verified.checks import ars, stability, task, world
from ars.agent_workflows_verified.checks.common import Missing, physical_identity

TABLE = {"ARS-03": {"steps": 500, "devices": ["cpu", "cuda:0"], "fba_steps": {"cpu": 50, "cuda:0": 500}},
         "PHY-02": {"settle_s": 2.0, "displacement_max_m": .001, "rotation_max_deg": .5},
         "EFF-10": {"material_young_pa": {"foam": [1000, 100000]}}, "CAM-03": {"near_m": .05}}


def th(item, key):
    if key not in TABLE.get(item, {}):
        raise Missing(f"{item}.{key}")
    return TABLE[item][key]
STATE = {"body_names": ["box/body"], "body_q": [[0., 0., .1, 0., 0., 0., 1.]],
         "particle_q": [[0., 0., 0.]], "particle_spans": [{"name": "pad", "start": 0, "end": 1}]}


class CheckWorldLanes(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)
        self.identity = "physics-1"

    def ctx(self, fba=False, commit="c1"):
        run_dir = self.root / "runs" / "scene" / commit
        run_dir.mkdir(parents=True, exist_ok=True)
        scene = {"control_hz": 50, **({"fba": {}, "softs": [{"name": "pad", "young": 8000}]} if fba else {})}
        return SimpleNamespace(ws=SimpleNamespace(config={"ars": {"candidate": "x"}}, scene_json="scene.json", root=self.root,
                                                  output_root=self.root),
                               run_dir=run_dir, objects=[], scene=scene, th=th, thresholds=TABLE,
                               pre_trial={"ARS-03"}, commit=commit, tree="t1", modules=["ars", "task"])

    def world(self, ctx, steps, snapshots, status="COMPLETE"):
        out = self.root / "world" / ctx.commit
        out.mkdir(parents=True)
        record = {"commit": ctx.commit, "tree": ctx.tree, "device": "cuda", "steps": steps, "snapshots": snapshots,
                  "status": status, **({} if status == "COMPLETE" else {"error": "FloatingPointError: boom"})}
        for name in ["initial.json", *(f"state-{n}.json" for n in snapshots)]:
            (out / name).write_text(json.dumps(STATE))
        (out / ("manifest.json" if status == "COMPLETE" else "failure.json")).write_text(json.dumps(record))  # last, as the worker
        return out

    def patches(self, calls):
        def run_ars(ws, args, base):
            calls.append((args[args.index("--device") + 1], int(args[args.index("--steps") + 1])))
            path = Path(tempfile.mkdtemp(dir=self.root))
            for name in ("initial.json", "state.json"):
                (path / name).write_text(json.dumps(STATE))
            return True, {"status": "COMPLETE", "artifact_path": str(path)}, "", ""

        def probe(ctx, operation, **data):
            assert operation == "physical_identity"
            return self.identity
        stack = ExitStack()
        stack.enter_context(patch.dict("os.environ", CUDA_VISIBLE_DEVICES="mock"))
        stack.enter_context(patch.object(stability, "verdict", lambda ctx, item, level:
                                        ars.V(item, "scene", "pass", level)))
        for target, name, value in ((ars, "run_ars", run_ars), (ars, "identity", lambda ctx: {}), (task, "probe", probe),
                                    (ars, "write_module", lambda *a: "out")):
            stack.enter_context(patch.object(target, name, value))
        return stack

    def request(self, ctx):
        with self.patches([]):
            return world.request(ctx, "cuda")

    def checks(self, ctx):
        calls = []
        with self.patches(calls):
            _, rows = ars.run(ctx)
        return calls, rows

    def rows(self, rows, item):
        return [(r["measure"]["device"], r["verdict"]) for r in rows if r["id"] == item]

    def test_probe_uses_declared_devices_and_control_rate(self):
        ctx = self.ctx()
        ctx.thresholds = {"ARS-03": {**TABLE["ARS-03"], "probe_s": .1}}
        ctx.scene.update(control_hz=100, target_devices=["cuda:0"])
        self.assertEqual(ars.counts(ctx), {"cuda:0": 10})

    def test_world_results_replace_the_worker_device_lanes(self):
        ctx = self.ctx()
        request = self.request(ctx)
        self.assertEqual((request["steps"], request["snapshots"], request["labels"]), (500, [500], True))
        ctx.world = world.load(self.world(ctx, 500, [500]), ctx)
        calls, rows = self.checks(ctx)
        self.assertCountEqual(calls, [("cpu", 500)])  # no lane on the worker's device
        self.assertEqual(self.rows(rows, "ARS-03"), [("cpu", "pass"), ("cuda:0", "pass")])
        self.assertEqual([r["verdict"] for r in rows if r["id"] == "PHY-02b"], ["pass"])

    def test_a_running_job_gives_the_rows_of_the_finished_job(self):
        ctx = self.ctx()
        job = {"dir": str(self.root / "world" / ctx.commit), "device": "cuda", **self.request(ctx)}
        self.assertIsNone(world.running({**job, "commit": "c0"}, ctx))  # the job of another commit
        ctx.world = world.running(job, ctx)
        writer = threading.Timer(.5, self.world, (ctx, 500, [500]))  # the worker ends the job while the CLI runs
        writer.start()
        self.addCleanup(writer.cancel)
        calls, rows = self.checks(ctx)
        self.assertCountEqual(calls, [("cpu", 500)])
        self.assertEqual(self.rows(rows, "ARS-03"), [("cpu", "pass"), ("cuda:0", "pass")])
        self.assertEqual([r["verdict"] for r in rows if r["id"] == "PHY-02b"], ["pass"])
        finished = self.ctx()
        finished.world = world.load(job["dir"], finished)
        verdicts = lambda rows: [(r["id"], r["verdict"], r["measure"]) for r in rows]  # not the stub lanes' run paths
        self.assertEqual(verdicts(self.checks(finished)[1]), verdicts(rows))

    def test_the_job_carries_the_probes_of_its_request(self):
        ctx = self.ctx()
        job = {"dir": str(self.root / "world" / ctx.commit), "device": "cuda", **self.request(ctx)}
        self.assertEqual(job["probes"]["physical_identity"], "physics-1")
        again = self.ctx()  # the --world-job run of the same commit: no second physical identity probe
        self.assertIsNotNone(world.running(job, again))
        with patch.object(task, "probe", side_effect=AssertionError("probed again")):
            self.assertEqual(physical_identity(again), "physics-1")
        self.assertIsNone(world.running({**job, "tree": "t0"}, self.ctx()))

    def test_a_failed_world_job_fails_its_lanes(self):
        ctx = self.ctx()
        out = self.world(ctx, 500, [500], status="INCOMPLETE")
        ctx.world = world.load(out, ctx)
        _, rows = self.checks(ctx)
        self.assertEqual(self.rows(rows, "ARS-03"), [("cpu", "pass"), ("cuda:0", "fail")])
        self.assertEqual([r["verdict"] for r in rows if r["id"] == "PHY-02b"], ["pass"])

    def test_results_of_another_commit_are_not_used(self):
        old = self.ctx(commit="c0")
        out = self.world(old, 500, [500])
        self.assertIsNone(world.load(out, self.ctx()))

    def test_lanes_run_once_per_physical_identity(self):
        calls, first = self.checks(self.ctx(fba=True))
        self.assertCountEqual(calls, [("cpu", 50), ("cuda:0", 500)])
        ctx = self.ctx(fba=True, commit="c2")  # e.g. a lighting commit: the same physical identity
        self.assertEqual(self.request(ctx)["steps"], 0)  # camera probe only
        calls, again = self.checks(ctx)
        self.assertCountEqual(calls, [])  # both health lanes reused
        reused = lambda rows: [r for r in rows if r["id"] in ("ARS-03", "EFF-10", "PHY-02b")]
        self.assertEqual(reused(again), reused(first))
        self.identity = "physics-2"  # a physics edit
        calls, _ = self.checks(self.ctx(fba=True, commit="c3"))
        self.assertCountEqual(calls, [("cpu", 50), ("cuda:0", 500)])


if __name__ == "__main__":
    unittest.main()
