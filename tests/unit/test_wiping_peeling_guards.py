"""Unit tests for build-time unsupported tool guardrails in Wiping and PeelingEffect."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ars.base.contracts.scene.config import SceneConfig
from ars.base.records.artifacts import RunContext
from ars.world.physics.effects.common.cutting.peeling.effect import _check_peeling_body
from ars.world.physics.effects.common.wiping.wiping import SoftContacts, Wiping, _validate_wiping_tool
from ars.world.scene.compiler import compile_scene

CABLE = dict(name="cord", start=[0, 0, 0.12], direction=[1, 0, 0], length=0.1, segments=4, radius=0.005, mass=0.01, young=1e6)


def _named(*names):
    return tuple(SimpleNamespace(name=n) for n in names)


class WipingToolGuardTests(unittest.TestCase):
    def _mock_config(self):
        return SimpleNamespace(
            particles=(SimpleNamespace(name="water", material="water"), SimpleNamespace(name="sand", material="sand")),
            cables=_named("cord"),
            rods=_named("stick"),
            cloths=_named("vbd_cloth"),
            softs=_named("sponge"),
            cloth_uipc=SimpleNamespace(
                cloths=_named("uipc_towel"),
                rind=SimpleNamespace(name="orange_rind"),
                films=_named("cling_film"),
                soft_substrates=_named("cushion"),
                cargo=_named("parcel0"),
                needles=_named("needle0"),
                threads=_named("floss0"),
            ),
        )

    def test_validate_wiping_tool_rejects_particles_cables_rods_and_uipc_subentities(self):
        cfg = self._mock_config()
        for tool_name, expected in [
            ("water", "particle entity"),
            ("sand", "particle entity"),
            ("cord", "cable"),
            ("stick", "rod"),
            ("cling_film", "cloth_uipc film"),
            ("cushion", "cloth_uipc soft_substrate"),
            ("parcel0", "cloth_uipc cargo"),
            ("needle0", "cloth_uipc needle"),
            ("floss0", "cloth_uipc thread"),
        ]:
            with self.subTest(tool=tool_name):
                with self.assertRaisesRegex(ValueError, tool_name) as ctx:
                    _validate_wiping_tool(cfg, "counter_top", tool_name, allow_uipc_cloths=False)
                self.assertIn(expected, str(ctx.exception))
                # Even when UipcContacts is present, these remain unsupported wiping tools.
                with self.assertRaisesRegex(ValueError, tool_name):
                    _validate_wiping_tool(cfg, "counter_top", tool_name, allow_uipc_cloths=True)

    def test_validate_wiping_tool_coordinates_with_uipc_contacts(self):
        cfg = self._mock_config()
        for tool_name in ("uipc_towel", "orange_rind"):
            with self.subTest(tool=tool_name):
                with self.assertRaisesRegex(ValueError, tool_name):
                    _validate_wiping_tool(cfg, "counter_top", tool_name, allow_uipc_cloths=False)
                # Allowed when UipcContacts handles cloth_uipc cloths/rinds.
                _validate_wiping_tool(cfg, "counter_top", tool_name, allow_uipc_cloths=True)
        # Supported Newton deformables and rigid bodies pass validation.
        for ok_name in ("vbd_cloth", "sponge", "rigid_pad"):
            _validate_wiping_tool(cfg, "counter_top", ok_name, allow_uipc_cloths=False)

    def test_compile_wiping_rejects_cable_tool_on_cpu(self):
        ctx = RunContext.create(task_id="wipe-guard-cpu", candidate_commit="0" * 40)
        raw = dict(
            schema_version=1, solver="mujoco", mujoco_integrator="discrete", control_hz=120, substeps=4, ground_height=0.0,
            bodies=[dict(name="counter", position=[0, 0, 0.05], half_extents=[0.2, 0.2, 0.05], density=1000.0)],
            cables=[CABLE],
            contaminated_surfaces=[dict(name="top", shape="counter", tools=[dict(body="cord", **{"class": "cloth"})])],
        )
        with self.assertRaisesRegex(ValueError, r"cord.*cable"):
            compile_scene(SceneConfig.from_dict(raw), device="cpu", use_cuda_graph=False, cache=ctx.cache)

    def test_wiping_raises_when_soft_contacts_unavailable(self):
        ctx = RunContext.create(task_id="wipe-soft-reason", candidate_commit="0" * 40)
        raw = dict(
            schema_version=1, solver="mujoco", control_hz=120, substeps=4, ground_height=0.0,
            bodies=[dict(name="counter", position=[0, 0, 0.05], half_extents=[0.2, 0.2, 0.05], density=1000.0)],
            one_way={},
            cloths=[dict(name="rag", position=[-0.05, -0.05, 0.14], size=[0.1, 0.1], cells=[4, 4],
                         areal_density=0.2, particle_radius=0.002, tri_ke=100., tri_ka=100., tri_kd=0.1, edge_ke=1., edge_kd=0.01)],
            contaminated_surfaces=[dict(name="top", shape="counter", tools=[dict(body="rag", **{"class": "cloth"})])],
        )
        cfg = SceneConfig.from_dict(raw)

        def _fake_soft_init(self, execution):
            self.solver = execution.solver
            self.observables = None
            self.reason = "soft solver does not export contact-resolved force and slip"
            self.fba = False

        with patch.object(SoftContacts, "__init__", _fake_soft_init):
            with self.assertRaisesRegex(ValueError, r"rag.*does not export"):
                compile_scene(cfg, device="cpu", use_cuda_graph=False, cache=ctx.cache)


class PeelingToolGuardTests(unittest.TestCase):
    def test_check_peeling_body_rejects_non_rigid_entities(self):
        cfg = SimpleNamespace(
            particles=(SimpleNamespace(name="water", material="water"),),
            cables=_named("cord"),
            cloths=_named("rag"),
            softs=_named("sponge"),
            rods=_named("stick"),
            statics=_named("bench"),
            cloth_uipc=SimpleNamespace(
                cloths=_named("towel"),
                rind=SimpleNamespace(name="rind"),
                films=_named("film"),
                soft_substrates=(),
                cargo=(),
                needles=(),
                threads=(),
            ),
        )
        for name, expected in [
            ("water", "particle entity"),
            ("cord", "cable"),
            ("rag", "cloth"),
            ("sponge", "soft body"),
            ("stick", "rod"),
            ("bench", "static shape"),
            ("towel", "cloth_uipc"),
            ("rind", "cloth_uipc"),
            ("film", "cloth_uipc"),
            ("world", "world"),
        ]:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, name) as ctx:
                    _check_peeling_body(cfg, "apple_peel", "blade tool", name)
                self.assertIn(expected, str(ctx.exception))
        # A rigid body name passes without error.
        _check_peeling_body(cfg, "apple_peel", "blade tool", "peeler_knife")

    def test_compile_peeling_rejects_cable_and_static_tool_on_cpu(self):
        ctx = RunContext.create(task_id="peel-guard-cpu", candidate_commit="0" * 40)
        for label, extra, blade_body, pattern in [
            ("cable", dict(cables=[CABLE], mujoco_integrator="discrete"), "cord", r"cord.*cable"),
            ("static", dict(statics=[dict(name="bench", kind="box", position=[0.3, 0, 0.05], half_extents=[0.1, 0.1, 0.05])]), "bench", r"bench.*static"),
        ]:
            with self.subTest(label=label):
                raw = dict(
                    schema_version=1, solver="mujoco", control_hz=120, substeps=4, ground_height=0.0,
                    bodies=[dict(name="apple", position=[0, 0, 0.1], half_extents=[0.04, 0.04, 0.04], density=900.0)],
                    peeling=dict(name="apple_peel", body="apple", radii=[0.04, 0.04, 0.04],
                                 blade=dict(body=blade_body, edge=[[0, -0.02, 0], [0, 0.02, 0]], feed=[1, 0, 0], half_thickness=0.001)),
                    **extra,
                )
                with self.assertRaisesRegex(ValueError, pattern):
                    compile_scene(SceneConfig.from_dict(raw), device="cpu", use_cuda_graph=False, cache=ctx.cache)


if __name__ == "__main__":
    unittest.main()
