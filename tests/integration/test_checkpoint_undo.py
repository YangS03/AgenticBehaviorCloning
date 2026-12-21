import json
from pathlib import Path
import unittest
from unittest.mock import patch
import warp as wp
from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.geometry import Box
from ars.base.contracts.scene.config import SceneConfig
from ars.world.scene.compiler import compile_scene
from ars.app.runtime.session.commands import CommandService, CommandRecordingError

import os
import tempfile
ROOT = Path(os.environ.get("ARS_TEST_TMP", tempfile.gettempdir())) / "ars-undo-tests"


class CheckpointUndo(unittest.TestCase):
    def setUp(self):
        wp.config.enable_cuda = False
        self.ctx = RunContext.create(task_id="undo-tests", candidate_commit='a' * 40,
                                     root=ROOT / "test-runs", cache=ROOT / "cache")
        self.e = compile_scene(SceneConfig(bodies=(Box("box0", (0, 0, 1), (.1, .1, .1)),)),
                               device="cpu", use_cuda_graph=False, cache=self.ctx.cache, checkpoints=True)
        self.addCleanup(self.e.close)
        self.s = CommandService(self.e, self.ctx, realtime=True, recording_policy='operations')
        self.n = 0

    def call(self, name, payload=None, rid=None, generation=None, schema="ars.command.v2"):
        self.n += 1
        return self.s.execute(dict(schema=schema, name=name, payload=payload or {}, request_id=rid or f"r{self.n}",
                                   generation=self.e.generation if generation is None else generation))

    def action_spec(self, x):
        return dict(name="rigid_drag", payload=dict(body="box0", position=[x, 0, 1.1], quaternion=[0, 0, 0, 1]))

    def action(self, tx, x):
        action = self.action_spec(x)
        start = self.call("interaction_begin", dict(transaction_id=tx, action=action))
        self.assertEqual(start["status"], "APPLIED", start)
        for name, payload in [
            ("interaction_update", dict(transaction_id=tx, sequence=0, action=action)),
            ("interaction_end", dict(transaction_id=tx)),
        ]:
            result = self.call(name, payload)
            self.assertEqual(result["status"], "APPLIED", result)
        return start["data"]

    def undo(self, **kwargs):
        return self.call("undo", {"expected_version": self.s.history.version}, **kwargs)

    def test_running_undo_preserves_speed_advances_generation_and_is_idempotent(self):
        self.action("a", .1)
        self.call("step", {"count": 3})
        self.action("b", .2)
        self.call("play", {"speed": .5})
        old_generation = self.e.generation
        version = self.s.history.version
        result = self.undo(rid="same-undo")
        self.assertEqual(result["status"], "APPLIED", result)
        self.assertEqual(self.e.step_count, 3)
        self.assertEqual(self.e.generation, old_generation + 1)
        self.assertTrue(self.s.running)
        self.assertEqual(self.s.speed, .5)
        self.assertEqual(result["data"]["checkpoint_undo_depth"], 1)
        duplicate = self.call("undo", {"expected_version": version}, rid="same-undo", generation=old_generation)
        self.assertEqual(duplicate, result)
        self.assertEqual(self.e.generation, old_generation + 1)
        self.assertNotEqual(self.call("play", {"speed": 1}, generation=old_generation)["status"], "APPLIED")
        self.assertTrue(self.s.tick(now=1e30))
        self.assertEqual(self.e.step_count, 4)
        self.assertEqual(self.undo()["status"], "APPLIED")
        self.assertEqual(self.e.step_count, 0)
        self.assertFalse(self.call("history")["data"]["can_undo"])
        self.assertNotEqual(self.undo()["status"], "APPLIED")

    def test_paused_branch_edit_refresh_and_manual_restore_boundary(self):
        first = self.action("a", .1)
        self.action("b", .2)
        self.assertEqual(self.undo()["status"], "APPLIED")
        self.assertFalse(self.s.running)
        self.action("c", .3)
        self.assertEqual(self.call("history")["data"]["checkpoint_undo_depth"], 2)
        self.assertEqual(self.undo()["status"], "APPLIED")
        self.assertEqual(self.undo()["status"], "APPLIED")
        self.assertEqual(self.call("checkpoint_restore", {"path": first["path"]})["status"], "APPLIED")
        self.assertFalse(self.call("history")["data"]["can_undo"])
        self.assertFalse(self.s.running)

    def test_stale_active_v1_and_redo_rejected_without_restore(self):
        self.action("a", .1)
        generation = self.e.generation
        for name, payload, schema in [
            ("undo", {"expected_version": 0}, "ars.command.v2"),
            ("undo", {"expected_version": self.s.history.version}, "ars.command.v1"),
            ("redo", {"expected_version": self.s.history.version}, "ars.command.v2"),
        ]:
            self.assertNotEqual(self.call(name, payload, schema=schema)["status"], "APPLIED")
        self.assertEqual(generation, self.e.generation)
        action = self.action_spec(.2)
        self.call("interaction_begin", dict(transaction_id="active", action=action))
        self.assertNotEqual(self.undo()["status"], "APPLIED")
        self.assertEqual(generation, self.e.generation)

    def test_publication_failure_never_resumes(self):
        self.action("a", .1)
        self.call("play", {"speed": 1})
        with patch("ars.app.runtime.session.checkpoint.register_branch", side_effect=OSError("injected branch failure")):
            result = self.undo()
        self.assertNotEqual(result["status"], "APPLIED")
        self.assertFalse(self.s.running)
        self.assertEqual(self.e.fault["stage"], "checkpoint_publication")

    def test_receipt_failure_never_resumes(self):
        self.action("a", .1)
        self.call("play", {"speed": 1})
        original = self.ctx.write
        def fail_receipt(name, *args, **kwargs):
            if name.startswith("command-"):
                raise OSError("injected receipt failure")
            return original(name, *args, **kwargs)
        with patch.object(RunContext, "write", side_effect=fail_receipt):
            with self.assertRaises(CommandRecordingError):
                self.undo()
        self.assertFalse(self.s.running)

    def test_worker_lease_is_retained_and_disconnect_stops_play(self):
        from ars.app.runtime.session.worker import _Controller, _Connection
        from types import SimpleNamespace
        owner, observer = _Connection(), _Connection()
        server = _Controller(self.s, SimpleNamespace(publish=lambda state: None), "test-session")
        self.assertEqual(server.dispatch(owner, {"kind": "acquire"})["status"], "ACQUIRED")
        self.action("a", .1)
        self.call("play", {"speed": 1})
        command = dict(schema="ars.command.v2", request_id="worker-undo", generation=self.e.generation,
                       name="undo", payload={"expected_version": self.s.history.version})
        self.assertEqual(server.dispatch(observer, {"kind": "command", "command": command})["status"], "REJECTED")
        self.assertEqual(server.dispatch(owner, {"kind": "command", "command": command})["status"], "APPLIED")
        self.assertIs(server.lease, owner)
        self.assertTrue(self.s.running)
        owner.alive.clear()
        server.check_connection()
        self.assertIsNone(server.lease)
        self.assertFalse(self.s.running)


if __name__ == "__main__":
    unittest.main()
