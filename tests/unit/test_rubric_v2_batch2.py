"""Rubric v2 (batch 2): the effect self-check interface (EffectInfo declarations, Effect.invariants published as
effect_health), the EFF checkers that read it (EFF-01..06b, 09, 11), RBS-02 displacement, RBS-05b, HUM-19 subject
pixels, the PHY-02b creep rule and the G-2 trial stop."""
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from ars.agent_workflows_verified.checks import ars as ars_checks
from ars.agent_workflows_verified.checks import effects, probes
from ars.agent_workflows_verified.checks.common import Missing
from ars.agent_workflows_verified.flows.human2sim.checks import card
from ars.agent_workflows_verified.rubric import loader
from ars.app.evaluation.trial import stop_reason
from ars.app.runtime.media.camera_probe import body_pixels
from ars.base.contracts.physics.effects import EFFECTS, INVARIANT_KEYS, EffectInfo, declaration_issues
from ars.world.physics.core.execution.health import effect_health


def ctx(scene=None):
    thresholds = json.loads((loader.RUBRIC_DIR / "thresholds.json").read_text(encoding="utf-8"))
    def th(item, key):
        value = thresholds.get(item, {}).get(key)
        if value is None:
            raise Missing(f"{item}.{key}")
        return value
    return SimpleNamespace(thresholds=thresholds, th=th, scene=scene or {})


def sample(step, health=None, effect=None, **extra):
    return dict(step=step, time_s=step * .01, run_health=dict(step=step, time_s=step * .01, **(health or {})),
                effect_health=effect or {}, **extra)


class Declarations(unittest.TestCase):
    def test_every_effect_declaration_is_well_formed(self):
        for info in EFFECTS:
            self.assertEqual(declaration_issues(info), [], info.name)

    def test_malformed_declarations_are_named(self):
        bad = EffectInfo(name="x", kind="stage", config_field="", devices=("tpu",), restore="maybe",
                         render_support=(("blender", True), ("nyx", "")), invariants=("energy",))
        issues = " ".join(declaration_issues(bad))
        for word in ("devices", "restore", "blender", "'nyx', ''", "energy"):
            self.assertIn(word, issues)
        self.assertIn("ledger", INVARIANT_KEYS)

    def test_effect_health_publishes_every_effect_plain_and_catches_errors(self):
        class Good:
            info = SimpleNamespace(name="good")
            def invariants(self, state):
                return {"ledger": [dict(quantity="q", initial=np.float32(1), sources=np.int64(2), sinks=0,
                                        parts={"a": np.array([3.0])[0]})], "finite": {"a": np.array([1.0, 2.0])}}
        class Silent:
            info = SimpleNamespace(name="silent")
            def invariants(self, state):
                return {}
        class Broken:
            info = SimpleNamespace(name="broken")
            def invariants(self, state):
                raise RuntimeError("boom")
        out = effect_health([Good(), Silent(), Broken()], None)
        json.dumps(out)
        self.assertEqual(out["good"]["finite"]["a"], [1.0, 2.0])
        self.assertEqual(out["silent"], {})
        self.assertIn("boom", out["broken"]["error"])

    def test_snapshot_keys_are_valid_state_and_bus_fields(self):
        from ars.base.contracts.protocol.bus import split_display
        from ars.base.records.state import validate_state
        state = dict(schema="ars.rigid-state.v1", world_id=0, generation=0, step=0, time_s=0., config_sha256="a" * 64,
                     body_names=["a"], body_q=[[0., 0., 0., 0., 0., 0., 1.]], body_qd=[[0.] * 6], run_health={"step": 0}, effect_health={"gas": {}})
        self.assertEqual(validate_state(state)["effect_health"], {"gas": {}})
        self.assertIn("state.health", split_display(state, seq=1, produced_ns=0))


class TrialStop(unittest.TestCase):
    def test_first_bad_step_stops_with_a_reason(self):
        self.assertIsNone(stop_reason({"step": 3, "run_health": {"nonfinite": 0, "overflow_events": 0}}))
        self.assertIsNone(stop_reason({"step": 3}))
        reason = stop_reason({"step": 7, "run_health": {"nonfinite": 2, "overflow_events": 1}})
        self.assertEqual(reason, "stopped at step 7: NONFINITE, OVERFLOW")


class EffChecks(unittest.TestCase):
    def ledger(self, sinks):
        return {"thermal": {"ledger": [dict(quantity="energy", unit="J", initial=0, sources=10., sinks=sinks,
                                            parts={"stored": 6.}, tol_abs=1e-6)]}}

    def test_eff02_balanced_passes_unbalanced_fails(self):
        self.assertEqual(effects.ledgers(ctx(), [sample(1, effect=self.ledger(4.))])[0]["verdict"], "pass")
        row, = effects.ledgers(ctx(), [sample(1, effect=self.ledger(4.)), sample(2, effect=self.ledger(1.))])
        self.assertEqual(row["verdict"], "fail")
        self.assertIn("thermal/energy", row["reason"])

    def test_eff02_not_judged_for_a_state_effect_without_a_ledger_and_na_without_one(self):
        plugin = dict(effects._info(), plugin=EffectInfo(name="plugin", kind="solver", config_field=""))
        with mock.patch.object(effects, "_info", return_value=plugin):  # an effect that declares no self-checks
            row, = effects.ledgers(ctx(), [sample(1, effect={"plugin": {}})])
            self.assertTrue(effects.draw_support(ctx(), [sample(1, effect={"plugin": {}})])[0]["reason"].startswith("not judged"))
        self.assertEqual(row["verdict"], "unknown")
        self.assertTrue(row["reason"].startswith("not judged: effect plugin does not declare ledger"))
        self.assertEqual(effects.ledgers(ctx(), [sample(1, effect={"control_stack": {}})])[0]["verdict"], "n/a")
        row, = effects.ledgers(ctx(), [sample(1, effect={"fba": {"error": "ValueError: x"}})])
        self.assertIn("self-check raised", row["reason"])

    def test_eff03_rest_pass_through_fails_manipulation_share_passes(self):
        q = [[0., 0., 0.]] * 1000
        states = [sample(1, {"particle_pass_through": 0}, particle_q=q),
                  sample(2, {"particle_pass_through": 0, "robot_contact": True}, particle_q=q),
                  sample(3, {"particle_pass_through": 5}, particle_q=q)]
        self.assertEqual(effects.containment(ctx(), states)[0]["verdict"], "pass")
        states[0]["run_health"]["particle_pass_through"] = 1
        row, = effects.containment(ctx(), states)
        self.assertEqual(row["verdict"], "fail")
        self.assertIn("before the first robot contact", row["reason"])

    def test_eff04_speed_fails_and_an_unmeasured_bound_is_only_reported(self):
        thermal = {"thermal": {"bounds": [dict(signal="thermal_excess_j", unit="J", value=50., limit=None)]}}
        row, = effects.blowup(ctx(), [sample(1, {"particle_max_speed": 3.}, effect=thermal, particle_q=[[0, 0, 0]])])
        self.assertEqual(row["verdict"], "pass")
        self.assertTrue(row["measure"]["declared"]["thermal/thermal_excess_j"]["reported_only"])
        row, = effects.blowup(ctx(), [sample(1, {"particle_max_speed": 30.}, particle_q=[[0, 0, 0]])])
        self.assertEqual(row["verdict"], "fail")

    def rest_states(self, step_m):
        spans = [dict(name="towel", start=0, end=2)]
        return [dict(step=n, time_s=n * .5, run_health={}, effect_health={"fba": {}}, particle_spans=spans,
                     particle_q=[[n * step_m, 0, 0], [n * step_m, 1, 0]], particle_qd=[[0, 0, 0], [0, 0, 0]])
                for n in range(10)]

    def test_eff05_drift_fails_still_passes_short_window_na(self):
        self.assertEqual(effects.rest(ctx(), self.rest_states(0.))[0]["verdict"], "pass")
        row, = effects.rest(ctx(), self.rest_states(.01))
        self.assertEqual(row["verdict"], "fail")
        self.assertIn("towel drifts", row["reason"])
        self.assertEqual(effects.rest(ctx(), self.rest_states(0.)[:4])[0]["verdict"], "n/a")

    def test_eff06a_reads_render_support(self):
        row, = effects.draw_support(ctx(), [sample(1, effect={"wiping": {}})])
        self.assertEqual(row["verdict"], "fail")
        self.assertIn("ovrtx", row["reason"])
        self.assertEqual(effects.draw_support(ctx(), [sample(1, effect={"cloth_uipc": {}})])[0]["verdict"], "pass")
        self.assertEqual(effects.draw_support(ctx(), [sample(1, effect={"control_stack": {}})])[0]["verdict"], "n/a")

    def test_eff06b_and_eff09_declared_rows(self):
        drawn = {"cutting": {"drawn": {"radish": dict(pieces=2, physical_pieces=3)}}}
        self.assertEqual(effects.drawn(ctx(), [sample(1, effect=drawn)])[0]["verdict"], "fail")
        event = dict(kind="cut", step=4, required={"contact": True, "force_n_min": 5.}, measured={"contact": True, "force_n_min": 2.})
        row, = effects.transitions(ctx(), [sample(4, effect={"cable_cutting": {"transitions": [event]}}),
                                           sample(5, effect={"cable_cutting": {"transitions": [event]}})])
        self.assertEqual(row["verdict"], "fail")
        self.assertEqual(row["measure"]["count"], 1)
        event["measured"]["force_n_min"] = 8.
        self.assertEqual(effects.transitions(ctx(), [sample(4, effect={"cable_cutting": {"transitions": [event]}})])[0]["verdict"], "pass")

    def test_eff11_real_time_factor_against_min_rtf(self):
        states = [dict(step=0, time_s=0., usage={"wall_s": 0.}), dict(step=100, time_s=1., usage={"wall_s": 4.})]
        row, = effects.realtime(ctx({"particle_options": {"min_rtf": .5}}), states)
        self.assertEqual(row["verdict"], "fail")
        self.assertAlmostEqual(row["measure"]["rtf"], .25)
        self.assertEqual(effects.realtime(ctx(), states)[0]["verdict"], "pass")
        self.assertEqual(effects.realtime(ctx(), states[:1])[0]["verdict"], "unknown")

    def test_eff01_counts_declared_finite_arrays(self):
        row, = effects.finite_state([sample(1, effect={"thermal": {"finite": {"temperature": [300., math.nan]}}})])
        self.assertEqual(row["verdict"], "fail")

    def test_eff07_and_eff08_without_a_bound_trial_are_not_judged(self):
        self.assertEqual(set(effects.CONTROL), {"EFF-07", "EFF-08"})
        rows = effects.run(ctx(), ["EFF-07", "EFF-08"])
        self.assertTrue(all(r["reason"].startswith("not judged: ") for r in rows))


class RbsBatch2(unittest.TestCase):
    def test_displacement_of_goal_subject_bodies(self):
        goal = {"kind": "all", "of": [{"kind": "body_axis", "subject": "cup"}, {"kind": "surface_clean", "surface": "plate"}]}
        self.assertEqual(probes.goal_subjects(goal), {"cup", "plate"})
        self.assertEqual(probes.goal_kinds(goal), {"all", "body_axis", "surface_clean"})
        start = dict(body_names=["cup/body", "table", "arm/link"], body_q=[[0, 0, 0] + [0] * 4] * 3)
        end = dict(body_names=["cup/body", "table", "arm/link"], body_q=[[.3, .4, 0] + [0] * 4] * 3)
        self.assertEqual(probes.displacement(start, end, {"cup"}), {"cup/body": .5})

    def test_rbs05b_certified_kinds_from_test_map(self):
        repo = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, repo)
        (repo / "tests" / "unit").mkdir(parents=True)
        (repo / "tests" / "test_map.toml").write_text(
            '[[map]]\npaths = ["src/ars/base/tasks/goals.py"]\ntests = ["unit/test_goals"]\n'
            '[[map]]\npaths = ["src/other.py"]\ntests = ["unit/test_other"]\n', encoding="utf-8")
        (repo / "tests" / "unit" / "test_goals.py").write_text('G = {"kind": "body_axis"}\n', encoding="utf-8")
        (repo / "tests" / "unit" / "test_other.py").write_text('G = {"kind": "joint"}\n', encoding="utf-8")
        found = probes.certified_kinds(["body_axis", "joint"], repo)
        self.assertEqual(found, {"body_axis": ["unit/test_goals"], "joint": []})
        self.assertIsNone(probes.certified_kinds(["x"], repo / "missing"))

    def test_rbs05b_runs_on_the_repo_test_map(self):
        task = {"goal": {"kind": "all", "of": [{"kind": "joint"}]}}
        old = probes.bound_task
        probes.bound_task = lambda ctx, data: (task, 10)
        self.addCleanup(setattr, probes, "bound_task", old)
        row, = probes.kind_tests(None, {})
        self.assertIn(row["verdict"], ("pass", "fail", "unknown"))
        self.assertEqual(sorted(row["measure"]["kinds"]), ["all", "joint"])


class Phy02bCreep(unittest.TestCase):
    def state(self, speeds):
        return dict(body_names=list(speeds), body_qd=[[v, 0, 0, 0, 0, 0] for v in speeds.values()])

    def test_a_body_that_does_not_slow_down_is_reported(self):
        drift = {n: {"finite": True} for n in ("cup", "plate", "arm/link", "held")}
        tail = self.state({"cup": .002, "plate": .004, "arm/link": .01, "held": .01})
        final = self.state({"cup": .003, "plate": .002, "arm/link": .01, "held": .01})
        found = ars_checks.creeping(drift, tail, final, ("arm/",), {"held"}, .001)
        self.assertEqual(set(found), {"cup"})
        self.assertEqual(ars_checks.creeping(drift, None, final, ("arm/",), set(), .001), {})

    def test_model_robots_with_initial_ctrl_hold(self):
        scene = {"model_robots": [{"name": "franka", "initial_ctrl": {"g": 0}}, {"name": "ur5"}]}
        self.assertEqual(ars_checks._holder_prefixes(scene), ("franka/",))


class Hum19(unittest.TestCase):
    def test_body_pixels_from_a_segment_image(self):
        seg = np.array([[0, 0, 1], [2, -1, 5]])
        self.assertEqual(body_pixels(seg, [0, 1, -1], ["cup/body", "plate"]), {"cup/body": 2, "plate": 1})

    def test_subject_pixels_over_the_designated_views(self):
        steps = {"steps": [{"id": "s1", "goal": {"kind": "body_axis", "subject": "cup"}},
                           {"id": "s2", "goal": {"kind": "all", "of": [{"kind": "joint", "subject": "lid"}]}}]}
        cams = {"cameras": [{"id": "a", "body_pixels": {"cup/body": 40}}, {"id": "b", "body_pixels": {"cup/body": 90, "lid": 3}}]}
        row = card.subject_view_row(steps, cams, None)
        self.assertEqual(row["verdict"], "pass")
        self.assertEqual(row["measure"]["subject_pixels"], {"cup": 90, "lid": 3})
        self.assertEqual(card.subject_view_row(steps, cams, 10)["verdict"], "fail")
        cams["cameras"][1]["body_pixels"].pop("lid")
        self.assertIn("lid: in no designated start view", card.subject_view_row(steps, cams, None)["reason"])
        self.assertEqual(card.subject_view_row(steps, None, None)["verdict"], "unknown")


if __name__ == "__main__":
    unittest.main()
