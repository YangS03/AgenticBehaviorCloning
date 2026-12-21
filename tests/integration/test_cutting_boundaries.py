from pathlib import Path
import os, tempfile, unittest
from dataclasses import replace
from unittest.mock import patch
import hashlib
import warp as wp
import numpy as np
from ars.base.records.samples import write_samples
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
from ars.world.render.scene import render_scene
from ars.app.runtime.media.inspect import inspect
from ars.world.physics.probes.motion_monitor import MotionMonitor

SCENE = Path(__file__).resolve().parents[2] / "examples/articulated/special-objects/radish-cut/scene.json"


class CuttingBoundaries(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ex = compile_scene(
            load_project(SCENE)[0],
            device="cpu",
            use_cuda_graph=False,
            cache=Path(os.environ.get("ARS_CACHE_ROOT", self.root)),
        )
        self.addCleanup(lambda: self.ex.close())

    def split(self):
        self.ex._rebuild(self.ex.geometry.divide("radish", [1.0, 0.0, 0.0], 0.06))

    def test_split_reuses_imported_arm(self):
        from time import process_time

        arm = load_project(Path(__file__).resolve().parents[1] / "fixtures/franka-panda.json")[0]
        config = replace(self.ex.config, model_robots=arm.model_robots)
        options = dict(device="cpu", use_cuda_graph=False, cache=Path(os.environ.get("ARS_CACHE_ROOT", self.root)))
        self.ex.close()
        self.ex = compile_scene(config, **options)
        self.split()
        # Same two fragments, warm kernels and asset cache on both paths.
        def cost(build):
            samples = []
            for _ in range(3):
                start = process_time()
                candidate = build()
                samples.append(process_time() - start)
                candidate.close()
            return np.median(samples)

        pieces = self.ex.geometry
        incremental = cost(lambda: self.ex.build(pieces))
        full = cost(lambda: compile_scene(config, _pieces=pieces, **options))
        self.assertLess(incremental, 0.8 * full)

    def test_static_version(self):
        ex = self.ex
        for x in (0.01, 0.02):
            ex.set_static_position("board", [x, 0.0, 0.01])
        version = ex.environment_version
        scene = render_scene(ex)
        self.split()
        self.assertGreater(ex.environment_version, version)
        self.assertIsNot(render_scene(ex), scene)

    def test_monitor_lifetime(self):
        ex = self.ex
        guard = MotionMonitor(ex, dict(instance="knife", stop_if=[{"max_force_N": 100}]))
        ex.motion_monitor = guard
        self.split()
        self.assertIsNone(ex.motion_monitor)
        self.assertEqual(guard.reason, "topology changed")

    def test_health(self):
        ex = self.ex
        ex.snapshot()
        ex._health.publication = ex.health_signals()
        ex._health.publication["max_body_speed"][:] = 3.25
        ex._health.robot_partners[ex.ids["radish"]] = True
        ex._health.touched[ex.ids["radish"]] = True
        self.split()
        np.testing.assert_allclose(ex.health_signals()["max_body_speed"], 3.25)
        self.assertIn("radish", ex.snapshot()["run_health"]["robot_touched"])
        self.assertTrue(all(ex._health.touched[ex.ids[n]] for n in ("radish/1", "radish/2")))

    def test_behavior_wrench_and_stain_survive_split(self):
        from ars.base.contracts.physics.effects import effect
        from ars.base.contracts.scene.behavior import ObjectBehavior, Script

        script = self.root / "force.py"
        script.write_text("API_VERSION = 1\ndef step(ctx): ctx.apply_force('knife', (1, 0, 0))\n")
        behavior = ObjectBehavior(script=Script(str(script), hashlib.sha256(script.read_bytes()).hexdigest()))
        config = replace(self.ex.config, behavior=behavior,
                         contaminated_surfaces=({"name": "stain", "shape": "board", "tools": []},))
        self.ex.close()
        ex = self.ex = compile_scene(config, device=os.environ.get("ARS_TEST_DEVICE", "cpu"),
                                     use_cuda_graph=False, cache=self.root)
        field, = effect(ex, "wiping").fields.values()
        for fraction in (.8, .3):
            field.restore(field.initial * fraction)
        stain = effect(ex, "wiping").snapshot()
        source = effect(ex, 'scene_rules').behavior
        rows = np.arange(ex.model.body_count * 6, dtype=np.float32).reshape(-1, 6) + 1
        source.wrench.assign(rows)
        source.wrench_active[0] = True
        original = rows[ex.ids["radish"]].copy()
        knife = rows[ex.ids["knife"]].copy()
        self.split()
        dest = effect(ex, 'scene_rules').behavior
        self.assertTrue(dest.wrench_active[0])
        self.assertEqual(effect(ex, "wiping").snapshot(), stain)
        np.testing.assert_allclose(dest.wrench.numpy()[ex.ids["knife"]], knife)
        ids = [ex.ids[n] for n in ("radish/1", "radish/2")]
        masses = ex.model.body_mass.numpy()[ids]
        np.testing.assert_allclose(
            dest.wrench.numpy()[ids], original * masses[:, None] / masses.sum(), rtol=1e-6
        )

    def test_reset_without_topology_change(self):
        ex = self.ex
        model = ex.model
        ex.step()
        ex.reset()
        self.assertIs(ex.model, model)
        self.assertEqual(ex.step_count, 0)

    def test_inspect_split_recording(self):
        ex = self.ex
        rows = [ex.snapshot()]
        self.split()
        ex.step()
        rows.append(ex.snapshot())
        path = self.root / "cut.npz"
        write_samples(path, rows)
        devices = ["cpu"]
        if wp.get_cuda_device_count():
            devices.append("cuda:0")
        for device in devices:
            with self.subTest(device=device):
                result = inspect(
                    dict(
                        scene=str(SCENE),
                        samples=str(path),
                        device=device,
                        cache=os.environ.get("ARS_CACHE_ROOT", str(self.root)),
                        cameras=["board"],
                        height=64,
                        at=[0, 1],
                        objects=["radish", "radish/1"],
                        measures=["visibility", "aabb"],
                    )
                )
                rows = {(r["sample"], r["object"]): r for r in result["visibility"]}
                self.assertEqual(rows[0, "radish/1"]["projected_px"], 0)
                self.assertTrue(
                    all(rows[k]["projected_px"] for k in ((0, "radish"), (1, "radish"), (1, "radish/1")))
                )
                self.assertEqual([r["sample"] for r in result["aabb"] if r["object"] == "radish"], [0, 1])

    def check_openings(self, two_knives):
        cfg = self.ex.config
        first = cfg.blades[0]
        second = replace(first, body="second") if two_knives else first
        if two_knives:
            cfg = replace(
                cfg, bodies=(*cfg.bodies, replace(cfg.bodies[0], name="second")), blades=(first, second)
            )
        else:
            cfg = replace(cfg, cuttables=(*cfg.cuttables, replace(cfg.cuttables[0], name="other")))
        self.ex.close()
        ex = self.ex = compile_scene(
            cfg, device="cpu", use_cuda_graph=False, cache=Path(os.environ.get("ARS_CACHE_ROOT", self.root))
        )
        pairs = [(first, "radish", 0.045), (second, "radish" if two_knives else "other", 0.095)]
        edge = lambda x, z: np.array([[x, -0.045, z], [x, 0.045, z]])
        force = [
            dict(
                shapes=[{"body": b.body}, {"body": name}],
                point_world_m=[x, 0, 0.01],
                force_normal_N=1.0,
                normal_world=[0, 0, 1],
            )
            for b, name, x in pairs
        ]

        def oriented(i, x, z):
            pts = edge(x, z)
            return pts[::-1] if two_knives and i == 1 else pts

        def stroke(z, side=0.0):
            return [
                (
                    b,
                    ex.geometry.parts[name],
                    oriented(i, x + (side if i == 0 else 0.0), z),
                    np.array([0.0, 0.0, -1.0]),
                    oriented(i, x, z),
                    np.array([0.0, 0.0, -1.0]),
                )
                for i, (b, name, x) in enumerate(pairs)
            ]

        with patch.object(ex.cut_bodies, "contacts", return_value=force):
            for rows in (stroke(0.03), stroke(0.01)):
                with patch.object(ex, "_edges", return_value=rows):
                    ex._cut()
        self.assertEqual(sum(len(p.kerfs) for p in ex.geometry.parts.values()), 2)
        with patch.object(ex, "_edges", return_value=stroke(0.009, 0.01)):
            ex._cut()
        self.assertEqual(set(ex.geometry.openings), {(pairs[1][1], second)})

        rows = stroke(-0.04, 0.01)
        with patch.object(ex, "_edges", return_value=rows):
            ex._cut()
        first_id, second_id = ex.geometry.history[-1]["children"]
        from ars.world.physics.effects.common.cutting.geometry import surface

        left, right = [
            surface(ex.geometry.parts[name].shape).center_mass[0] for name in (first_id, second_id)
        ]
        self.assertLess(left, right)

    def test_two_blades_and_sideways_withdrawal(self):
        self.check_openings(True)

    def test_wide_blade_over_two_objects(self):
        self.check_openings(False)

    def test_worker_publishes_split_geometry(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import Mock
        from ars.app.runtime.session.worker import _Controller
        from ars.app.runtime.session.visual_resources import VisualPublication

        def write(name, value):
            path = self.root / name
            path.write_text(json.dumps(value))
            return path

        ex = self.ex
        service = SimpleNamespace(execution=ex, publish_state=ex.snapshot)
        controller = _Controller(service, Mock(), "cut-session")
        controller.publication = VisualPublication(
            SimpleNamespace(cache=self.root, write=write), "cut-session"
        )
        controller.publish()
        before = controller.publication.root
        self.split()
        controller.publish()
        after = controller.publication.root
        self.assertNotEqual(before["manifest_id"], after["manifest_id"])
        self.assertEqual(controller.bus.publish.call_args.args[0]["visual_manifest_id"], after["manifest_id"])
        self.assertEqual(after["header"]["topology_revision"], ex.revision)
