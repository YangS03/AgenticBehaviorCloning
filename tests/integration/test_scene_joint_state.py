"""A build-mode commit reproduces the authored open drawer and its supported free box on cold load; live joint
state is carried across the reload but never written into the scene."""
import asyncio
import importlib.util
import itertools
import json
from pathlib import Path
import unittest
import numpy as np

from ars.front.editor.server import EditorStartup
from ars.front.agent_terminal.tools.core import ArsTools, WorkerBridge
from ars.base.records.artifacts import RunContext
from ars.base.project.loading import load_project
from ars.app.runtime.session.process import current_interpreter
from ars.app.runtime.reload.scene_reload import SceneReloader
from ars.app.runtime.session.scene_carry import joint_table
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("joint_fixture", ROOT / "tests/fixtures/scene_joint_state.py")
fx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fx)

class SceneJointRevision(unittest.IsolatedAsyncioTestCase):
    async def test_commit_cold_load_and_supported_box(self):
        ctx = RunContext.create(task_id="scene-joint-state", candidate_commit="0" * 40, repository=ROOT)
        path = fx.build(ctx.temporary / "scene")
        startup = EditorStartup(path, ctx, current_interpreter(), "cpu", 0, use_cuda_graph=False)
        async def broadcast(event):pass
        async def drop(session):return 0
        reloader = SceneReloader(startup, gate=asyncio.Lock(), holder=lambda: startup.owner.worker.client,
                                 broadcast=broadcast, switched=lambda: None, drop=drop)
        startup.reloader = reloader
        async def control(command):
            if command is None:return {}
            return await asyncio.to_thread(startup.owner.worker.client.exchange, "command", command)
        async def ask(*args):return True
        bridge = WorkerBridge(startup, control)
        tools = ArsTools(bridge, ask)
        try:
            startup.begin()
            async with asyncio.timeout(300):
                while startup.status != "READY":
                    self.assertNotIn(startup.status, {"FAILED", "CANCELLED"}, startup.error)
                    await asyncio.sleep(.1)
            moves = itertools.count()
            def move_drawer(q):
                # Live state only (a hand-moved drawer, a trial's end state), never authored by itself.
                client = startup.owner.worker.client
                self.assertEqual(client.exchange("acquire")["status"], "ACQUIRED")
                carry = client.exchange("carry_export")["data"]
                drawer = next(j for e in carry["entities"] if e["name"] == "cabinet" for j in e["joints"] if j["type"] == "prismatic")
                drawer["q"] = [q]
                generation = (client.exchange("display").get("data") or {}).get("generation", 0)
                command = dict(schema="ars.command.v1", request_id=f"move-{next(moves)}", generation=generation, name="scene_carry", payload={"carry": carry})
                moved = client.exchange("command", command)
                self.assertEqual(moved["status"], "APPLIED", moved)
            move_drawer(.25)
            result, failed = await tools.call("ars_scene_set_params", {"name": "cabinet", "params": {"drawer_slide.initial": ".2"}, "reload": True})
            self.assertFalse(failed, result)
            move_drawer(.25)
            startup.owner.worker.client.exchange("acquire")
            result, failed = await tools.call("ars_scene_add_object", {"name": "box", "spec": fx.BOX, "position": [.34, 0, .066], "reload": True})
            self.assertFalse(failed, result)
            result = json.loads(result)
            self.assertEqual(result["status"], "RELOADED")
            committed = json.loads(fx.git(path.parent, "show", result["commit"] + ":scene.json"))
            # The explicit initial state is kept; the live .25 is not written into the scene.
            self.assertAlmostEqual(committed["objects"][0]["initial_joints"]["drawer_slide"], .2, delta=1e-6)
            self.assertNotIn("initial_joints", committed["objects"][1])
            model_info, failed = await tools.call("ars_scene_object_model", {"name": "cabinet"})
            self.assertFalse(failed, model_info)
            self.assertIn("initial_joints", json.loads(model_info)["item"])
            live = startup.owner.worker.client
            self.assertEqual(live.exchange("acquire")["status"], "ACQUIRED")
            shown = live.exchange("carry_export")["data"]
            visible_q = next(j["q"][0] for e in shown["entities"] if e["name"] == "cabinet" for j in e["joints"] if j["type"] == "prismatic")
            self.assertAlmostEqual(visible_q, .25, delta=1e-6)  # the unchanged cabinet keeps its live joints (runtime carry)
            config, _ = load_project(path)
            cold = compile_scene(config, device="cpu", use_cuda_graph=False, cache=ctx.cache)
            try:
                row = next(r for r in joint_table(cold.model, ["cabinet"])["cabinet"] if r["type"] == "prismatic")
                with cold.read_state() as state:
                    self.assertAlmostEqual(float(state.joint_q.numpy()[row["q"][0]]), .2, delta=1e-6)
                from ars.agent_workflows_verified.scene_tools.rendering.geometry import load
                self.assertAlmostEqual(load(path.parent).joints["cabinet/drawer_slide"], .2, delta=1e-6)
                cold.step(100)
                with cold.read_state() as state:
                    poses = state.body_q.numpy()
                    drawer_i = next(i for i, n in enumerate(cold.model.body_label) if n.endswith("/drawer"))
                    box_i = next(i for i, n in enumerate(cold.model.body_label) if n.startswith("box/"))
                    relative = poses[box_i, :3] - poses[drawer_i, :3]
                self.assertTrue(np.all(relative - .025 >= [-.15, -.2, .009]), relative)
                self.assertTrue(np.all(relative + .025 <= [.18, .2, .23]), relative)
            finally:
                cold.close()
            for value in (.15, 0.):
                startup.owner.worker.client.exchange("acquire")
                result, failed = await tools.call("ars_scene_set_params", {"name": "cabinet", "params": {"drawer_slide.initial": str(value)}, "reload": True})
                self.assertFalse(failed, result)
                scene = json.loads(path.read_text())
                self.assertEqual(scene["objects"][0].get("initial_joints", {}), {"drawer_slide": value} if value else {})
                startup.owner.worker.client.exchange("acquire")
                shown = startup.owner.worker.client.exchange("carry_export")["data"]
                q = next(j["q"][0] for e in shown["entities"] if e["name"] == "cabinet" for j in e["joints"] if j["type"] == "prismatic")
                self.assertAlmostEqual(q, value, delta=1e-6)
        finally:
            await bridge.close()
            await reloader.close()
            await startup.close()

if __name__ == "__main__":unittest.main()
