import contextlib
import gc
import json
import sqlite3
import sys
import threading
import time
import unittest
import warnings
from pathlib import Path

from r2s_support import seal_session, Sandbox
from ars.agent_workflows_verified.driver import agent_run
from ars.agent_workflows_verified.scene_tools.workspace import SRC_ROOT, Workspace

FAKE_AGENT = r'''
import json, os, subprocess, sys
prompt = sys.stdin.read()
print(json.dumps({"type": "thread.started"}))
print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 7}}))
if "init" in prompt:
    args = json.loads(prompt.split("ARGS:", 1)[1])
    env = {**os.environ, "PYTHONPATH": args["src"]}
    subprocess.run([sys.executable, "-B", "-m", args["rec"], "init", args["scene"], "--inputs", args["inputs"], "--manifest",
                    args["manifest"], "--output-root", args["out"], "--env", args["env"], "--no-view"], check=True,
                   stdout=subprocess.DEVNULL, env=env)
    subprocess.run([sys.executable, "-B", "-m", args["rec"], "review", "--id", "INV-03", "--target", "K01", "--verdict", "pass",
                    "--by", "user", "--scene", args["scene"]], check=True, stdout=subprocess.DEVNULL, env=env)
print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 50, "output_tokens": 3}}))
print("not json")
'''


class AgentRunTests(unittest.TestCase):
    def setUp(self):
        self.box = Sandbox()
        self.addCleanup(self.box.cleanup)
        agent = self.box.root / "agent.py"
        agent.write_text(FAKE_AGENT)
        self.runner = self.box.root / "runner.json"
        self.runner.write_text(json.dumps({
            "id": "fake", "model": "fake-1", "command": [sys.executable, "-B", str(agent)], "prompt": "stdin", "events": "jsonl",
            "usage": {"match": {"type": "turn.completed"}, "path": "usage",
                      "fields": {"input_tokens": "input_tokens", "cached_input_tokens": "cached_input_tokens",
                                 "output_tokens": "output_tokens", "reasoning_tokens": "reasoning_output_tokens"}},
            "turn": {"match": {"type": "turn.completed"}}}))

    def test_timeout_kills_process_tree_and_records_reason(self):
        marker = self.box.root / "child-survived"
        child = "import time; from pathlib import Path; time.sleep(3); Path(" + repr(str(marker)) + ").write_text('alive')"
        agent = self.box.root / "timeout.py"
        agent.write_text("import subprocess, sys, time\nsubprocess.Popen([sys.executable, '-c', " + repr(child) +
                         "])\nprint('child started', flush=True)\ntime.sleep(30)\n")
        runner = json.loads(self.runner.read_bytes())
        runner["command"] = [sys.executable, "-B", str(agent)]
        self.runner.write_text(json.dumps(runner))
        prompt = self.box.root / "p.md"
        prompt.write_text("x" * 1_000_000)  # blocked stdin delivery must also time out
        started = time.monotonic()
        summary = agent_run.run(self.runner, prompt, str(self.box.root), self.box.root / "records", timeout_s=1.5)
        self.assertLess(time.monotonic() - started, 3)
        self.assertEqual((summary["status"], summary["reason"], summary["timeout_s"]), ("TIMEOUT", "timeout", 1.5))
        record = self.box.root / "records" / summary["run_id"]
        self.assertIn(b"child started", (record / "events.jsonl").read_bytes())
        self.assertEqual(json.loads((record / "agent_run.json").read_bytes())["reason"], "timeout")
        time.sleep(3.2)
        self.assertFalse(marker.exists())

    def test_usage_summed_and_unknown_kept_null(self):
        prompt = self.box.root / "p.md"
        prompt.write_text("hello")
        summary = agent_run.run(self.runner, prompt, str(self.box.root), self.box.root / "records")
        self.assertEqual(summary["usage"]["input_tokens"], 150)
        self.assertEqual(summary["usage"]["cached_input_tokens"], 40)
        self.assertEqual(summary["usage"]["output_tokens"], 10)
        self.assertIsNone(summary["usage"]["reasoning_tokens"])  # never reported -> unknown, not 0
        self.assertEqual(summary["turns"], 2)
        self.assertEqual(summary["event_count"], 3)
        self.assertTrue((self.box.root / "records" / summary["run_id"] / "events.jsonl").is_file())

    def test_scene_found_and_agent_event_recorded(self):
        scene = self.box.root / "agent_scene"
        args = {"rec": "ars.agent_workflows_verified.scene_tools.rec", "src": str(SRC_ROOT), "scene": str(scene), "inputs": str(self.box.inputs),
                "manifest": str(self.box.manifest), "out": str(self.box.out), "env": str(self.box.env)}
        prompt = self.box.root / "p.md"
        prompt.write_text("please init ARGS:" + json.dumps(args))
        summary = agent_run.run(self.runner, prompt, str(self.box.root), self.box.root / "records", search=self.box.root,
                                rubric=seal_session("video-task").for_checks())
        self.assertEqual(len(summary["scenes"]), 1)
        events = Workspace(scene).events()
        self.assertEqual(events[0]["actor"], "agent:fake")
        self.assertEqual(events[-1]["kind"], "agent")
        self.assertEqual(events[-1]["usage"]["input_tokens"], 150)
        card = json.loads(Path(summary["scenes"][0]["scorecard"]).read_text(encoding="utf-8"))
        self.assertEqual(card["cost"]["input_tokens"], 150)
        self.assertIsNone(card["cost"]["reasoning_tokens"])
        self.assertEqual(card["void_reviews"][0]["why"], "reviews do not judge rubric v2 items")  # no item takes a review

    def test_trace_stops_before_its_store_closes(self):
        """The record (with the trace database) lies inside the watched root here; the trace must not archive it, and
        no recorder thread may still be writing once the run returns (it used to hit the closed database)."""
        args = {"rec": "ars.agent_workflows_verified.scene_tools.rec", "src": str(SRC_ROOT), "scene": str(self.box.root / "agent_scene"),
                "inputs": str(self.box.inputs), "manifest": str(self.box.manifest), "out": str(self.box.out),
                "env": str(self.box.env)}
        prompt = self.box.root / "p.md"
        prompt.write_text("please init ARGS:" + json.dumps(args))
        errors = []
        hook, threading.excepthook = threading.excepthook, errors.append
        self.addCleanup(setattr, threading, "excepthook", hook)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            summary = agent_run.run(self.runner, prompt, str(self.box.root), self.box.root / "records", search=self.box.root,
                                rubric=seal_session("video-task").for_checks())
            gc.collect()
        self.assertEqual([f"{e.thread.name}: {e.exc_value!r}" for e in errors], [])
        self.assertEqual([t.name for t in threading.enumerate() if t.name.endswith(("(_worker_safe)", "(_loop)"))], [])
        self.assertEqual([str(w.message) for w in caught if issubclass(w.category, ResourceWarning)], [])
        with contextlib.closing(sqlite3.connect(summary["trace"])) as db:
            paths = {row[0] for row in db.execute("SELECT path FROM artifacts")}
        self.assertEqual(sorted(p for p in paths if p.startswith("records/")), [])
        self.assertIn("agent_scene/scene.json", paths)  # the agent's own files are still archived


if __name__ == "__main__":
    unittest.main()
