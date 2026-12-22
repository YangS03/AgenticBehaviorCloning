"""Derived control streams (app.evaluation.control_probes) and the EFF-07/08, RBS-03/04 checkers (checks/control.py)
on recorded probe records: the derivations keep consecutive ticks from the first one, move events with their rows and
never invent signals; the checkers judge only what the probe rollouts recorded and never block."""
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from ars.agent_workflows_verified.checks import control, effects
from ars.agent_workflows_verified.checks.common import Missing, Unmeasured
from ars.agent_workflows_verified.rubric import loader
from ars.app.evaluation import control_probes as cp
from ars.base.records.control_stream import contiguous, read_control

TICKS = 20


def stream(effort=True):
    """One robot, two stack channels and one direct input; waypoints at rows 0, 5, 10, 15; a speed event at row 3 and an
    effort cap at row 12."""
    target = np.zeros((TICKS, 2), np.float32)
    for row, value in ((0, (.1, -.1)), (5, (.3, -.2)), (10, (.5, -.4)), (15, (.6, -.6))):
        target[row:] = value
    issued = np.zeros((TICKS, 2), np.uint8)
    issued[[0, 5, 10, 15]] = 1
    arrays = {'tick': np.arange(TICKS, dtype=np.int64), 'generation': np.zeros(TICKS, np.int64),
              'r0.target': target, 'r0.ramp': np.full((TICKS, 2), 8, np.int32), 'r0.phase': np.where(issued, 0, 3).astype(np.int32),
              'r0.issued': issued, 'r0.input': np.repeat(np.arange(TICKS, dtype=np.float32)[:, None] // 7, 1, axis=1),
              'speed.tick': np.array([3]), 'speed.row': np.array([3]), 'speed.robot': np.array([0], np.int32),
              'speed.fraction': np.array([.5]),
              'effort.tick': np.array([12] if effort else [], np.int64), 'effort.row': np.array([12] if effort else [], np.int64),
              'effort.robot': np.array([0] if effort else [], np.int32), 'effort.actuator': np.array([0] if effort else [], np.int32),
              'effort.limits': np.array([[-5., 5.]] if effort else np.zeros((0, 2)))}
    robots = [dict(instance='arm', joint_target=['j1', 'j2'], actuator_input=['base'], effort_limit=['finger'])]
    return dict(header=dict(schema='ars.control-stream.v1', robots=robots), arrays=arrays)


class Derive(unittest.TestCase):
    def check(self, derived, length):
        a = derived['arrays']
        self.assertIsNone(contiguous(derived))
        self.assertEqual(len(a['tick']), length)
        self.assertEqual(int(a['tick'][0]), 0)
        for kind in ('effort', 'speed'):
            rows = a[f'{kind}.row']
            self.assertTrue(np.all(rows < length))
            np.testing.assert_array_equal(a[f'{kind}.tick'], a['tick'][rows])
        return a

    def test_truncate_holds_after_half_the_success_rows(self):
        derived, meta = cp.derive(stream(), 'truncate', first_success=17)  # ticks 0..16 ran before the success sample
        a = self.check(derived, TICKS)
        self.assertEqual(meta['kept_rows'], 8)
        self.assertFalse(a['r0.issued'][8:].any())
        np.testing.assert_array_equal(a['r0.input'][8:], np.repeat(a['r0.input'][7:8], TICKS - 8, axis=0))
        self.assertEqual(len(a['effort.row']), 0)  # the cap at row 12 is never reached

    def test_no_release_drops_the_last_command_before_the_success(self):
        derived, meta = cp.derive(stream(), 'no_release', first_success=17)
        a = self.check(derived, TICKS)
        self.assertEqual(meta['dropped_from_row'], 15)
        self.assertFalse(a['r0.issued'][15:].any())
        self.assertAlmostEqual(float(a['r0.target'][-1, 0]), .5, places=6)

    def test_swapped_runs_the_second_half_first(self):
        derived, meta = cp.derive(stream(), 'swapped', first_success=17)
        a = self.check(derived, TICKS)
        self.assertEqual(meta['split_row'], 8)
        self.assertAlmostEqual(float(a['r0.target'][0, 0]), .3, places=6)
        self.assertEqual(int(a['speed.row'][0]), 9 + 3)  # row 3 now runs after the nine later rows (8..16)

    def test_timeout_stretches_and_stops_at_the_success_step(self):
        derived, meta = cp.derive(stream(), 'timeout', first_success=17)
        a = self.check(derived, TICKS)
        self.assertEqual(meta['max_steps'], 17)
        self.assertFalse(a['r0.issued'][1::2].any())
        self.assertAlmostEqual(float(a['r0.target'][-1, 0]), .3, places=6)

    def test_time_compression_halves_rows_and_ramps(self):
        derived, _ = cp.derive(stream(), 'time_compression')
        a = self.check(derived, TICKS // 2)
        self.assertTrue((a['r0.ramp'] == 4).all())
        self.assertEqual(int(a['r0.issued'][:, 0].sum()), 4)  # every waypoint survives
        self.assertEqual((int(a['speed.row'][0]), int(a['effort.row'][0])), (2, 6))

    def test_oscillation_and_limit_pull_stay_near_the_recorded_span(self):
        original = stream()['arrays']['r0.target']
        span = original.max(axis=0) - original.min(axis=0)
        a = self.check(cp.derive(stream(), 'oscillation')[0], TICKS)
        self.assertTrue(a['r0.issued'].all())
        self.assertTrue(np.all(np.abs(a['r0.target'] - original) <= .1 * span + 1e-6))
        a = self.check(cp.derive(stream(), 'limit_pull')[0], TICKS)
        self.assertGreater(float(a['r0.target'][-1, 0]), float(original.max(axis=0)[0]))
        self.assertLess(float(a['r0.target'][-1, 1]), float(original.min(axis=0)[1]))

    def test_max_force_press_releases_every_cap(self):
        a = self.check(cp.derive(stream(), 'max_force_press')[0], TICKS)
        self.assertTrue(np.isnan(a['effort.limits']).all())
        with self.assertRaises(cp.NotApplicable):
            cp.derive(stream(effort=False), 'max_force_press')

    def test_inexpressible_and_unsuccessful_derivations_are_not_applicable(self):
        for kind in ('transient', 'sweep', 'zero_force'):
            with self.assertRaises(cp.NotApplicable):
                cp.derive(stream(), kind, 17)
        for kind in ('truncate', 'no_release', 'swapped', 'timeout'):
            with self.assertRaises(cp.NotApplicable):
                cp.derive(stream(), kind, None)

    def test_written_streams_read_back(self):
        derived, _ = cp.derive(stream(), 'swapped', first_success=17)
        with tempfile.TemporaryDirectory() as tmp:
            back = read_control(cp.write_stream(Path(tmp) / 'swapped.npz', derived))
        self.assertIsNone(contiguous(back))
        for name, values in derived['arrays'].items():
            np.testing.assert_array_equal(back['arrays'][name], values, err_msg=name)


def ctx(record):
    thresholds = json.loads((loader.RUBRIC_DIR / "thresholds.json").read_text(encoding="utf-8"))
    def th(item, key):
        value = thresholds.get(item, {}).get(key)
        if value is None:
            raise Unmeasured(f"{item}.{key}") if f"{item}.{key}" in thresholds.get("unmeasured", {}) else Missing(key)
        return value
    return SimpleNamespace(thresholds=thresholds, th=th, scene={}, _control_probe={k: record for k in (
        ("rerun",), ("resume",), cp.DERIVED)})


TRIAL = {"driver_trial": {"samples": {"path": "s.npz"}, "outcome": {"path": "o.json"}}}


class Rollouts(unittest.TestCase):
    """How the checkers run the probe rollouts of a trial."""

    def test_a_long_replay_reports_its_progress(self):
        from ars.app.evaluation import control_replay
        status = SimpleNamespace(step=0, done=False)
        env = SimpleNamespace(evaluate=lambda: status, replay_controls=lambda samples: None,
                              step=lambda action: setattr(status, "step", status.step + action["payload"]["count"]))
        long = dict(arrays=dict(tick=np.arange(1200)))
        with mock.patch.object(control_replay, "emit_progress") as progress:
            control_replay.run_stream(env, "s.npz", long)
        self.assertEqual([(c.args[1], c.args[2]) for c in progress.call_args_list], [(500, 1200), (1000, 1200), (1200, 1200)])

    def test_the_idle_rollout_runs_on_the_device_of_the_trial(self):
        from ars.agent_workflows_verified.checks import probes
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, value in {"scene.json": {}, "task.json": dict(max_steps=50),
                                "outcome.json": dict(coord=dict(step=40), device="cuda:0")}.items():
                (root / name).write_text(json.dumps(value))
            from ars.agent_workflows_verified.scene_tools.lib import sha256_file
            ref = lambda name: dict(path=name, sha256=sha256_file(root / name))
            ws = SimpleNamespace(root=root, scene_json=root / "scene.json", config=dict(ars=dict(candidate="c")))
            run = SimpleNamespace(ws=ws, run_dir=root / "run", th=ctx({}).th)
            trial = {"driver_trial": dict(task=ref("task.json"), outcome=ref("outcome.json"))}
            with mock.patch.object(probes, "run_ars", return_value=(False, None, "", "stop")) as call:
                probes.idle_rollout(run, trial)
            args = call.call_args.args[1]
            self.assertEqual(args[args.index("--device") + 1], "cuda:0")


class Checkers(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(control, "_trial", return_value=(Path("s.npz"), {"state": "succeeded"}))
        patch.start()
        self.addCleanup(patch.stop)

    def record(self, **runs):
        return dict(recorded=dict(first_success=40, device="cpu", steps=41), runs=runs)

    def test_eff08_same_success_step_passes_and_a_different_one_fails(self):
        same = dict(verdict={"state": "succeeded"}, first_success=40, identical=True, stream_identical=True,
                    first_divergence=None)
        row, = control.rerun(ctx(self.record(rerun=[same, same])), TRIAL)
        self.assertEqual(row["verdict"], "pass")
        late = dict(same, first_success=43, identical=False, first_divergence={"step": 12, "keys": ["body_q"]})
        row, = control.rerun(ctx(self.record(rerun=[same, late])), TRIAL)
        self.assertEqual((row["verdict"], row["level"]), ("fail", "ars"))
        self.assertIn("rerun 2", row["reason"])

    def test_eff07_identical_passes_a_bitwise_difference_fails_a_spread_one_is_reported(self):
        cmp = dict(steps=100, identical=True, first_divergence=None, keys={"body_q": dict(max_abs=0., mismatched=0)})
        run = dict(mid_step=20, resume_steps=100, compare=cmp)
        row, = control.resume(ctx(self.record(resume=run)), TRIAL, [{"step": 1}])
        self.assertEqual(row["verdict"], "pass")
        differ = dict(cmp, identical=False, first_divergence={"step": 23, "keys": ["body_q"]},
                      keys={"body_q": dict(max_abs=1e-6, mismatched=4)})
        row, = control.resume(ctx(self.record(resume=dict(run, compare=differ))), TRIAL, [{"step": 1}])
        self.assertEqual(row["verdict"], "fail")  # no active effect: the rigid core restores bitwise
        states = [{"step": 1, "effect_health": {"thermal": {}}}]
        row, = control.resume(ctx(self.record(resume=dict(run, compare=differ))), TRIAL, states)
        self.assertEqual(row["verdict"], "n/a")
        self.assertEqual(row["measure"]["spread_effects"], ["thermal"])

    def test_rbs03_goal_true_in_a_probe_fails(self):
        runs = {k: dict(applicable=True, first_success=None, steps=40) for k in cp.INCOMPLETE[:4]}
        runs["transient"] = dict(applicable=False, reason=cp.NOT_EXPRESSIBLE["transient"])
        row, = control.incomplete(ctx(self.record(**runs)), TRIAL)
        self.assertEqual(row["verdict"], "pass")
        self.assertFalse(row["measure"]["probes"]["transient"]["applicable"])
        runs["swapped"] = dict(runs["swapped"], first_success=33)
        row, = control.incomplete(ctx(self.record(**runs)), TRIAL)
        self.assertEqual(row["verdict"], "fail")
        self.assertIn("swapped at step 33", row["reason"])
        none = {k: dict(applicable=False, reason="the recorded episode never succeeded") for k in cp.INCOMPLETE}
        with self.assertRaises(Missing):
            control.incomplete(ctx(self.record(**none)), TRIAL)

    def test_rbs04_reads_the_probe_samples_with_the_effect_checks(self):
        good = [{"step": s, "body_q": [[0.] * 7]} for s in (1, 2)]
        bad = [{"step": 1, "body_q": [[0.] * 7]}, {"step": 2, "body_q": [[math.nan] * 7]}]
        runs = {k: dict(applicable=True, samples=k) for k in cp.ROUGH[:4]}
        runs.update({k: dict(applicable=False, reason="n/a") for k in cp.ROUGH[4:]})
        samples = {k: good for k in runs}
        with mock.patch("ars.base.records.samples.read_samples", side_effect=lambda path, keys=None: samples[path]):
            row, = control.rough(ctx(self.record(**runs)), TRIAL)
            self.assertEqual(row["verdict"], "pass")
            self.assertTrue(row["measure"]["vis09"].startswith("not judged"))
            samples["oscillation"] = bad
            row, = control.rough(ctx(self.record(**runs)), TRIAL)
        self.assertEqual(row["verdict"], "fail")
        self.assertIn("oscillation: EFF-01", row["reason"])

    def test_without_a_stream_the_rows_are_framework_not_judged(self):
        from ars.agent_workflows_verified.checks import common
        with mock.patch.object(control, "_trial", side_effect=Missing(control.NO_STREAM)):
            rows = effects.run(ctx(self.record()), ["EFF-07", "EFF-08"])
        self.assertEqual({r["verdict"] for r in rows}, {"unknown"})
        self.assertTrue(all(common.framework_error(r) for r in rows))


class Cli(unittest.TestCase):
    def test_writes_the_record_and_rejects_unknown_kinds(self):
        from ars.front.cli import control_probe
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(cp, "probe", return_value={"schema": cp.SCHEMA}) as run:
            out = Path(tmp) / "record.json"
            self.assertEqual(control_probe.main(["t.json", "s.npz", str(out), "--kinds", "rerun,truncate"]), 0)
            self.assertEqual(json.loads(out.read_text())["schema"], cp.SCHEMA)
            self.assertEqual(run.call_args.args[2], ["rerun", "truncate"])
            with self.assertRaises(SystemExit):
                control_probe.main(["t.json", "s.npz", str(out), "--kinds", "jump"])


if __name__ == "__main__":
    unittest.main()
