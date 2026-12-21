"""Rubric v2 (batch 3): every registered effect declares the judged self-check keys (an empty value: nothing of that
kind, n/a), the per-effect ledgers, bounds, transitions and drawn rows read from the effect's own state, a declared
limit_source threshold, and ARS-03 lanes chosen from the effects' declared devices."""
import json
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from ars.agent_workflows_verified.checks import ars as ars_checks
from ars.agent_workflows_verified.checks import effects
from ars.base.contracts.physics.effects import (EFFECTS, EMPTY, RENDERERS, SELF_CHECK_KEYS, EffectInfo, declared_rows,
                                                 declaration_issues)
from ars.agent_workflows_verified.checks.common import Missing
from ars.agent_workflows_verified.rubric import loader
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
    def test_every_effect_declares_the_judged_keys(self):
        for info in EFFECTS:
            self.assertTrue(set(SELF_CHECK_KEYS) <= set(info.invariants), info.name)
            self.assertEqual(declaration_issues(info), [], info.name)

    def test_render_support_names_every_renderer_when_declared(self):
        for info in EFFECTS:
            if info.render_support:
                self.assertEqual({r for r, _ in info.render_support}, set(RENDERERS), info.name)

    def test_every_built_in_effect_with_state_declares_render_support(self):
        # EFF-06a judges only effects that declare what each renderer draws (evidence renders, RUBRIC-V2 section 10).
        missing = [info.name for info in EFFECTS if effects._holds_state(info) and not info.render_support]
        self.assertEqual(missing, [])

    def test_declared_rows_fill_empty_values_and_keep_published_ones(self):
        info = EffectInfo(name="x", kind="stage", config_field="", invariants=("finite",) + SELF_CHECK_KEYS)
        row = declared_rows(info, {"ledger": [1]})
        self.assertEqual(row["ledger"], [1])
        self.assertEqual({k: row[k] for k in ("finite", "bounds", "rest", "transitions", "drawn")},
                         {k: EMPTY[k] for k in ("finite", "bounds", "rest", "transitions", "drawn")})
        self.assertNotIn("params", row)
        self.assertEqual(declared_rows(SimpleNamespace(name="y"), {}), {})

    def test_effect_health_of_a_declaring_effect_without_content_is_na_not_unknown(self):
        class Fba:
            info = next(i for i in EFFECTS if i.name == "fba")
            def invariants(self, state):
                return {}
        health = effect_health([Fba()], None)
        self.assertEqual(health["fba"]["ledger"], [])
        for check in (effects.ledgers, effects.transitions):
            self.assertEqual(check(ctx(), [sample(1, effect=health)])[0]["verdict"], "n/a", check.__name__)

    def test_an_out_of_tree_effect_without_the_key_stays_not_judged(self):
        silent = EffectInfo(name="plugin", kind="solver", config_field="", render_support=(("nyx", True), ("ovrtx", True)))
        with mock.patch.object(effects, "_info", return_value={"plugin": silent}):
            row, = effects.ledgers(ctx(), [sample(1, effect={"plugin": {}})])
        self.assertEqual(row["verdict"], "unknown")
        self.assertIn("plugin does not declare ledger", row["reason"])


class Bounds(unittest.TestCase):
    def test_limit_source_names_the_rubric_threshold(self):
        stretch = ctx().thresholds["EFF-04"]["stretch_max"]
        rows = [dict(signal="cloth edge stretch", unit="ratio", value=stretch * 2, limit=None,
                     limit_source="EFF-04.stretch_max", window="manipulation"),
                dict(signal="other", unit="x", value=1e9, limit=None, limit_source="EFF-99.missing")]
        row, = effects.blowup(ctx(), [sample(1, effect={"cloth_uipc": {"bounds": rows}})])
        self.assertEqual(row["verdict"], "fail")
        self.assertIn("cloth_uipc/cloth edge stretch", row["reason"])
        self.assertTrue(row["measure"]["declared"]["cloth_uipc/other"]["reported_only"])
        rows[0]["value"] = stretch / 2
        self.assertEqual(effects.blowup(ctx(), [sample(1, effect={"cloth_uipc": {"bounds": rows}})])[0]["verdict"], "pass")


class Lanes(unittest.TestCase):
    def test_lanes_follow_declared_devices(self):
        cloth = SimpleNamespace(scene={"cloth_uipc": {"cloths": [{"name": "towel"}]}, "gas": {"parcels": [1]}})
        self.assertEqual(ars_checks.effect_devices(cloth.scene), {"cloth_uipc": ("cuda",), "gas": ("cpu", "cuda")})
        kept, skipped = ars_checks.declared_lanes(cloth, ["cpu", "cuda:0"])
        self.assertEqual(kept, ["cuda:0"])
        self.assertIn("cloth_uipc", skipped["cpu"])
        self.assertEqual(ars_checks.declared_lanes(SimpleNamespace(scene={"cloth_uipc": None}), ["cpu"]), (["cpu"], {}))


class Ledgers(unittest.TestCase):
    def test_cutting_volume_transitions_and_drawn_pieces(self):
        from ars.world.physics.effects.common.cutting.effect import Cutting
        piece = lambda name, root: SimpleNamespace(name=name, spec=SimpleNamespace(name=root))
        pieces = SimpleNamespace(volumes=lambda: {"radish": {"radish/1": 2e-6, "radish/2": 1e-6}},
                                 initial_volume=lambda name: 3.5e-6, dropped={"radish": .5e-6},
                                 entries=[dict(step=3, piece="radish", force_n=4., required_n=2.)],
                                 parts={"a": piece("radish/1", "radish"), "b": piece("radish/2", "radish")})
        me = SimpleNamespace(pieces=pieces, execution=SimpleNamespace(model=SimpleNamespace(body_label=["radish/1"])))
        out = Cutting.invariants(me, None)
        ledger, = out["ledger"]
        self.assertAlmostEqual(ledger["initial"] + ledger["sources"] - ledger["sinks"], sum(ledger["parts"].values()))
        self.assertEqual(out["transitions"][0]["measured"], {"entry_force_n_min": 4.})
        self.assertEqual(out["drawn"], {"radish": {"pieces": 1, "physical_pieces": 2}})
        row, = effects.drawn(ctx(), [sample(1, effect={"cutting": out})])
        self.assertIn("draws 1 pieces of 2", row["reason"])
        self.assertEqual(effects.ledgers(ctx(), [sample(1, effect={"cutting": out})])[0]["verdict"], "pass")

    def test_cable_length_cut_force_and_spans(self):
        from ars.world.physics.effects.common.cutting.cables import CableCutting
        cuts = SimpleNamespace(cables={"rope": SimpleNamespace(length=.5, cut_force_n=1.)},
                               lengths=lambda: {"rope": {"rope/1": .35, "rope/2": .15}},
                               history=[dict(cable="rope", step=40, forces_n=[1.5, 2.])],
                               pieces={"rope": [SimpleNamespace(name="rope/1"), SimpleNamespace(name="rope/2")]},
                               cuttable=["rope"])
        me = SimpleNamespace(cuts=cuts, execution=SimpleNamespace(particle_spans=[("rope/1", 0, 18), ("rope/2", 18, 26)]))
        out = CableCutting.invariants(me, None)
        self.assertEqual(effects.ledgers(ctx(), [sample(1, effect={"cable_cutting": out})])[0]["verdict"], "pass")
        self.assertEqual(effects.transitions(ctx(), [sample(1, effect={"cable_cutting": out})])[0]["verdict"], "pass")
        self.assertEqual(out["drawn"]["rope"], {"pieces": 2, "physical_pieces": 2})

    def test_writing_canvas_liquid(self):
        from ars.world.physics.effects.common.writing.effect import WritingEffect
        canvas = SimpleNamespace(ledger_nl=np.array([100, 30], np.int64), absorbed_nl=np.array([[40, 30]], np.int64))
        me = SimpleNamespace(surfaces=[SimpleNamespace(spec=SimpleNamespace(name="paper"), canvas=canvas)])
        out = WritingEffect.invariants(me, None)
        self.assertEqual(effects.ledgers(ctx(), [sample(1, effect={"writing": out})])[0]["verdict"], "pass")
        canvas.absorbed_nl[0, 0] = 140
        self.assertEqual(effects.ledgers(ctx(), [sample(1, effect={"writing": WritingEffect.invariants(me, None)})])[0]["verdict"],
                         "fail")

    def test_wiping_coverage_stays_a_fraction(self):
        from ars.world.physics.effects.common.wiping.wiping import Wiping
        field = SimpleNamespace(mask=np.array([0., .5, 1.]), spec={"name": "panel"})
        out = Wiping.invariants(SimpleNamespace(fields={"panel": field}), None)
        self.assertEqual(effects.blowup(ctx(), [sample(1, effect={"wiping": out})])[0]["verdict"], "pass")
        field.mask = np.array([0., 1.2])
        row, = effects.blowup(ctx(), [sample(1, effect={"wiping": Wiping.invariants(SimpleNamespace(fields={"panel": field}), None)})])
        self.assertEqual(row["verdict"], "fail")

    def test_surface_fluid_layer_without_motion(self):
        from ars.world.physics.effects.common.surface_fluid.effect import SurfaceFluidLayer
        scalars = np.zeros(max(SurfaceFluidLayer.S_ABS_ML, SurfaceFluidLayer.S_VOL) + 1)
        scalars[SurfaceFluidLayer.S_ABS_ML], scalars[SurfaceFluidLayer.S_VOL] = 20., 50e-6
        me = SimpleNamespace(motion=None, name="latte", spec=SimpleNamespace(initial_ml=30.), _host_scalars=scalars,
                             S_ABS_ML=SurfaceFluidLayer.S_ABS_ML, S_VOL=SurfaceFluidLayer.S_VOL)
        row = SurfaceFluidLayer.ledger(me)
        self.assertAlmostEqual(row["initial"] + row["sources"] - row["sinks"], row["parts"]["layer"])


if __name__ == "__main__":
    unittest.main()
