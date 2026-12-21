"""Editor scene reload orchestration with scripted workers (no physics engine, no processes)."""
import asyncio
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from ars.base.contracts.checkpoint import CheckpointMode
from ars.base.contracts.protocol.visual import validate_request, validate_scene_reload
from ars.app.runtime.reload import scene_reload
from ars.app.runtime.reload.replacement import EditorRevision
from ars.app.runtime.reload.scene_reload import SceneReloader

OLD, NEW = "a" * 64, "b" * 64
REPORT = {"unchanged": ["door"], "moved": [], "changed": [], "new": ["wedge"], "removed": []}


class Client:
    """A worker connection answering from a script: {kind or command name: result or callable}."""
    def __init__(self, session, script=None):
        self.session_id = session; self.client_id = "client-" + session; self.calls = []; self.script = dict(script or {})
        self.closed = False
    def exchange(self, kind, command=None, payload=None):
        key = command["name"] if kind == "command" else kind
        self.calls.append(key)
        answer = self.script.get(key, {"status": "OK"})
        return answer(command) if callable(answer) else answer


class Worker:
    def __init__(self, session, script=None):
        self.ready = {"session_id": session, "access_file": session + ".json"}
        self.client = Client(session, script); self.closed = False
    def close(self):
        self.closed = True
        return {"status": "CLOSED", "returncode": 0, "forced": False, "error": None, "cleanup_error": None}


class Context:
    def __init__(self, path):
        self.path = Path(path); self.cache = self.path / "cache"
    def write(self, name, value, **_):
        target = self.path / name
        target.write_text(json.dumps(value), encoding="utf-8")
        return target
    def read(self, name):
        return json.loads((self.path / name).read_text(encoding="utf-8"))


def old_worker(running=False, lease="ACQUIRED"):
    return Worker("old", {"acquire": {"status": lease}, "carry_export": {"status": "READY", "data": {"carry": 1}},
                          "display": {"status": "READY", "data": {"generation": 4, "step": 12, "time_s": .5,
                                                                    "playback": {"running": running, "speed": 2.}}}})


def candidate_worker(carry=None):
    return Worker("new", {"display": {"status": "READY", "data": {"generation": 0}}, "release": {"status": "RELEASED"},
                          "scene_carry": carry or {"status": "APPLIED", "data": REPORT}})


def closed_page(session="old"):
    """A lease holder page whose WorkerClient closed on a reply past its socket timeout: every exchange raises."""
    page = Client(session); page.closed = True
    def gone(*_): raise RuntimeError("worker connection closed; reconnect before retrying")
    page.exchange = gone
    return page


class Reloads(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=os.environ.get("ARS_TEST_TMP"))
        self.addCleanup(temp.cleanup)
        self.ctx = Context(temp.name)
        self.events = []; self.switches = 0; self.dropped = []

    def editor(self, old, holder=None, regrant=frozenset(), **startup):
        values = dict(status="READY", config=str(self.ctx.path / "scene.json"), context=self.ctx, interpreter="python", device="cpu",
                      use_cuda_graph=False, allow_ik_objectives=False, checkpoint_mode=CheckpointMode.parse(False), index=0,
                      manifest={"manifest_id": "m0"}, resources={})
        values.update(startup)
        self.startup = SimpleNamespace(**values)
        self.startup.owner = EditorRevision(old, {"index": 0, "config_sha256": OLD}, self.ctx, "python", "cpu")
        async def broadcast(event): self.events.append(event)
        def switched(): self.switches += 1
        async def drop(session):
            self.dropped.append(session)
            old.client.script["acquire"] = {"status": "ACQUIRED"}
            return 1
        return SceneReloader(self.startup, gate=asyncio.Lock(), holder=lambda: holder, broadcast=broadcast, switched=switched, drop=drop,
                             regrant_origins=regrant)

    def patched(self, candidate, prepare=None):
        def worker(*args, **kwargs):
            if isinstance(candidate, Exception):raise candidate
            kwargs["progress"]({"stage": "worker_starting", "completed": None, "total": None})
            self.worker_args = (args, kwargs)
            return candidate
        patches = [mock.patch("ars.base.project.revisions.prepare_revision", prepare or (lambda path, ctx, index: {"index": index, "config_sha256": NEW})),
                   mock.patch("ars.app.runtime.session.process.WorkerProcess", worker),
                   mock.patch("ars.app.runtime.session.visual_resources.load_publication", lambda access, cache: ({"manifest_id": "m1"}, {"r": 1})),
                   mock.patch.object(scene_reload, "scene_commit", lambda path: {"commit": "c" * 40, "dirty": False})]
        for p in patches:
            p.start(); self.addCleanup(p.stop)

    async def test_switch_with_the_editor_lease(self):
        old, new = old_worker(), candidate_worker()
        reloader = self.editor(old); self.patched(new)
        receipt = await reloader.reload("r1", {}, origin="http")
        self.assertEqual(receipt["status"], "RELOADED", receipt)
        self.assertEqual((receipt["carry"], receipt["via"], receipt["from"]["session_id"], receipt["to"]["session_id"]),
                         (dict(REPORT, policy="unchanged"), "editor", "old", "new"))
        self.assertEqual((receipt["from"]["step"], receipt["from"]["time_s"], receipt["from"]["commit"]), (12, .5, None))
        self.assertEqual(receipt["to"]["index"], 1); self.assertEqual(receipt["to"]["commit"], "c" * 40)
        self.assertEqual(set(receipt["timing"]), {"prepare_s", "candidate_ready_s", "publication_s", "switch_s", "total_s"})
        self.assertEqual([s["stage"] for s in receipt["candidate_stages"]], ["worker_starting"])
        self.assertEqual(old.client.calls[:3], ["acquire", "display", "carry_export"])
        self.assertEqual(new.client.calls, ["display", "scene_carry", "release"])
        self.assertEqual(self.worker_args[1]["checkpoints"], False); self.assertTrue(self.worker_args[1]["visual_publication"])
        # The same EditorRevision now points at the candidate: pages holding it see their old session as stale.
        self.assertIs(self.startup.owner.worker, new); self.assertEqual(self.startup.owner.revision["config_sha256"], NEW)
        self.assertEqual((self.startup.manifest, self.startup.resources, self.switches), ({"manifest_id": "m1"}, {"r": 1}, 1))
        kinds = [(e["type"], e.get("status")) for e in self.events]
        self.assertEqual(kinds[0], ("scene_reload", "PREPARING")); self.assertIn(("scene_reload", "SWITCHING"), kinds)
        self.assertEqual(kinds[-2:], [("scene_reload", "RELOADED"), ("scene_changed", None)])
        self.assertEqual(reloader.commit, "c" * 40)
        self.assertEqual(self.events[-1]["to"], {"session_id": "new", "config_sha256": NEW, "manifest_id": "m1", "commit": "c" * 40})
        self.assertEqual((receipt["lease"], self.events[-1]["lease"]), ({"policy": "drop"}, {"policy": "drop"}))
        self.assertEqual(self.ctx.read("scene-reload-0001.json")["status"], "RELOADED")
        line = json.loads((self.ctx.path / "scene-revisions.jsonl").read_text(encoding="utf-8"))
        self.assertEqual((line["index"], line["reason"], line["config_sha256"]), (1, "reload", NEW))
        await reloader.close()
        self.assertTrue(old.closed)
        retire = self.ctx.read("scene-retire-0001.json")
        self.assertEqual((retire["status"], retire["lease"], retire["pages_dropped"]), ("CLOSED", "ACQUIRED", 0))

    async def test_reloads_wait_for_scene_reads(self):
        """Every reload holds the scene gate exclusively: it waits for agent tools reading the scene, and answers BUSY
        (nothing touched) when they outlast GATE_WAIT_S."""
        old, new = old_worker(), candidate_worker()
        reloader = self.editor(old); self.patched(new)
        release = asyncio.Event()

        async def read():
            async with reloader.scene_gate.shared():
                await release.wait()
        reader = asyncio.create_task(read())
        await asyncio.sleep(0)
        with mock.patch.object(scene_reload, "GATE_WAIT_S", 0.05):
            receipt = await reloader.reload("r1", {}, origin="page")
        self.assertEqual((receipt["status"], receipt["error"]["code"], old.client.calls), ("BUSY", "BUSY", []))
        waiting = asyncio.create_task(reloader.reload("r2", {}, origin="page"))
        await asyncio.sleep(0.05)
        self.assertFalse(waiting.done())
        release.set(); await reader
        self.assertEqual((await waiting)["status"], "RELOADED")
        await reloader.close()

    async def test_lease_holder_page_exports_and_carry_none_skips_the_carry(self):
        old, new = old_worker(), candidate_worker()
        page = Client("old", old.client.script)
        reloader = self.editor(old, holder=page); self.patched(new)
        receipt = await reloader.reload("r2", {"carry": "none", "expected_config_sha256": OLD}, origin="page")
        self.assertEqual((receipt["status"], receipt["via"], receipt["carry"]), ("RELOADED", "page", {"policy": "none"}))
        self.assertEqual(page.calls, ["display"]); self.assertEqual(new.client.calls, ["release"])
        await reloader.close()

    async def test_a_closed_lease_holder_connection_reloads_with_the_editor_lease(self):
        old, new = old_worker(), candidate_worker()
        reloader = self.editor(old, holder=closed_page()); self.patched(new)
        receipt = await reloader.reload("r9", {"carry": "none"}, origin="http")
        self.assertEqual((receipt["status"], receipt["via"]), ("RELOADED", "editor"), receipt)
        self.assertEqual(old.client.calls[:2], ["acquire", "display"])
        await reloader.close()

    async def test_carry_none_after_a_physics_fault_pauses_without_exporting(self):
        old, new = old_worker(running=True), candidate_worker()
        old.client.script.update(carry_export={"status": "REJECTED", "error": "execution faulted; reset, rebuild or close required"},
                                 pause={"status": "APPLIED", "after": {"generation": 5}})
        reloader = self.editor(old); self.patched(new)
        receipt = await reloader.reload("r-fault", {"carry": "none"}, origin="http")
        self.assertEqual((receipt["status"], receipt["carry"], receipt["from"]["step"]), ("RELOADED", {"policy": "none"}, 12), receipt)
        self.assertEqual(old.client.calls[:3], ["acquire", "display", "pause"])
        self.assertNotIn("carry_export", old.client.calls)
        self.assertIs(self.startup.owner.worker, new)
        await reloader.close()

    async def test_carry_none_leaves_an_exited_worker_alone(self):
        old, new = old_worker(running=True), candidate_worker()
        old.process = SimpleNamespace(poll=lambda: -9)  # the worker process died mid-trial
        reloader = self.editor(old); self.patched(new)
        receipt = await reloader.reload("r-dead", {"carry": "none"}, origin="http")
        self.assertEqual((receipt["status"], receipt["from"]["step"], receipt["resumed"]), ("RELOADED", None, {"playing": False, "speed": None}))
        self.assertFalse({"display", "pause", "carry_export"} & set(old.client.calls))
        await reloader.close()

    async def test_carry_none_pause_rejected_resumes_nothing_and_fails(self):
        old, new = old_worker(running=True), candidate_worker()
        old.client.script["pause"] = {"status": "REJECTED", "error": "stale generation"}
        reloader = self.editor(old); self.patched(new)
        receipt = await reloader.reload("r-pause", {"carry": "none"}, origin="http")
        self.assertEqual((receipt["status"], receipt["error"]["code"]), ("FAILED", "CARRY_FAILED"))
        self.assertIs(self.startup.owner.worker, old); self.assertTrue(new.closed)
        self.assertEqual(old.client.calls, ["acquire", "display", "pause", "release"])

    async def test_agent_reloads_regrant_the_holder_page_and_others_drop(self):
        for origin, holder, expected in (("agent", True, {"policy": "regrant", "client_id": "client-old"}),
                                         ("page", True, {"policy": "drop"}), ("http", True, {"policy": "drop"}),
                                         ("agent", False, {"policy": "drop"})):
            with self.subTest(origin=origin, holder=holder):
                self.events = []
                old, new = old_worker(), candidate_worker()
                reloader = self.editor(old, holder=Client("old", old.client.script) if holder else None, regrant={"agent"})
                self.patched(new)
                receipt = await reloader.reload("r-" + origin, {}, origin=origin)
                self.assertEqual((receipt["status"], receipt["origin"], receipt["lease"]), ("RELOADED", origin, expected), receipt)
                self.assertEqual(self.events[-1]["type"], "scene_changed"); self.assertEqual(self.events[-1]["lease"], expected)
                self.assertEqual(self.ctx.read(f"scene-reload-{receipt['to']['index']:04d}.json")["lease"], expected)
                await reloader.close()
        rejected = await self.editor(old_worker(), regrant={"agent"}).reload("r-stale", {"expected_config_sha256": "0" * 64}, origin="agent")
        self.assertEqual((rejected["status"], rejected["lease"]), ("REJECTED", None))

    async def test_old_worker_stops_cleanly_after_pages_are_dropped(self):
        old, new = old_worker(lease="BUSY"), candidate_worker()  # a page that never reconnects keeps the old lease
        page = Client("old", dict(old.client.script, acquire={"status": "ACQUIRED"}))
        reloader = self.editor(old, holder=page); self.patched(new)
        with mock.patch.object(scene_reload, "RETIRE_LEASE_S", .2):
            receipt = await reloader.reload("r3", {}, origin="http")
            await reloader.close()
        self.assertEqual(receipt["status"], "RELOADED"); self.assertEqual(self.dropped, ["old"])
        self.assertEqual(self.ctx.read("scene-retire-0001.json")["pages_dropped"], 1); self.assertTrue(old.closed)

    async def test_rejected_carry_closes_the_candidate_and_resumes_the_old_worker(self):
        old, new = old_worker(running=True), candidate_worker({"status": "REJECTED", "error": "scene carry is not available"})
        reloader = self.editor(old); self.patched(new)
        receipt = await reloader.reload("r4", {}, origin="http")
        self.assertEqual((receipt["status"], receipt["error"]["code"]), ("FAILED", "CARRY_FAILED"))
        self.assertIs(self.startup.owner.worker, old); self.assertEqual(self.switches, 0)
        self.assertTrue(new.closed); self.assertIn("acquire", new.client.calls)
        self.assertEqual(old.client.calls, ["acquire", "display", "carry_export", "play", "release"])  # resumed at its speed, lease returned
        self.assertEqual(self.events[-1]["status"], "FAILED"); self.assertEqual(self.ctx.read("scene-reload-0001.json")["status"], "FAILED")

    async def test_failures_before_the_switch_never_touch_the_old_worker(self):
        cases = [("SCENE_INVALID", candidate_worker(), lambda path, ctx, index: (_ for _ in ()).throw(ValueError("bad scene json"))),
                 ("WORKER_FAILED", RuntimeError("worker failed: no module; see F:/x/worker-0001-stderr.log"), None)]
        for code, candidate, prepare in cases:
            with self.subTest(code=code):
                old = old_worker(); reloader = self.editor(old); self.patched(candidate, prepare)
                receipt = await reloader.reload("r5", {}, origin="http")
                self.assertEqual((receipt["status"], receipt["error"]["code"]), ("FAILED", code))
                self.assertNotIn("; see", receipt["error"]["message"])
                self.assertEqual(old.client.calls, []); self.assertIs(self.startup.owner.worker, old)

    async def test_neighbour_prewarm_is_requested_after_a_switch_only(self):
        requests = []
        prewarm = SimpleNamespace(request=requests.append)
        old, new = old_worker(), candidate_worker()
        reloader = self.editor(old, prewarm=prewarm); self.patched(new)
        self.assertEqual((await reloader.reload("p1", {}, origin="http"))["status"], "RELOADED")
        self.assertEqual(requests, [1])
        old = old_worker(); reloader = self.editor(old, prewarm=prewarm)
        self.patched(candidate_worker({"status": "REJECTED", "error": "no"}))
        self.assertEqual((await reloader.reload("p2", {}, origin="http"))["status"], "FAILED")
        self.assertEqual(requests, [1])

    async def test_requests_that_cannot_reload(self):
        old = old_worker(); reloader = self.editor(old); self.patched(candidate_worker())
        stale = await reloader.reload("r6", {"expected_config_sha256": NEW}, origin="http")
        self.assertEqual((stale["status"], stale["error"]["code"]), ("REJECTED", "STALE_REVISION"))
        reloader.active = "other"
        self.assertEqual((await reloader.reload("r7", {}, origin="http"))["status"], "BUSY")
        reloader.active = None
        self.startup.checkpoint_mode = CheckpointMode.parse(True)  # operation checkpoints (undo); boundary ones reload
        self.assertEqual((await reloader.reload("r8", {}, origin="http"))["error"]["code"], "CHECKPOINTS_UNSUPPORTED")
        attached = SceneReloader(SimpleNamespace(status="READY", owner=SimpleNamespace(worker=old)), gate=asyncio.Lock(),
                                 holder=lambda: None, broadcast=None, switched=None, drop=None)
        self.assertEqual((await attached.reload("r9", {}, origin="http"))["error"]["code"], "RELOAD_UNAVAILABLE")
        with self.assertRaises(ValueError):
            await reloader.reload("r10", {"carry": "all"}, origin="http")
        self.assertEqual(old.client.calls, [])

    async def test_the_new_worker_takes_the_spare_and_a_new_spare_starts(self):
        events = []
        class Pool:
            def take(self): events.append("take"); return "spare-1"
            def start(self): events.append("start")
        old, new = old_worker(), candidate_worker()
        reloader = self.editor(old, spares=Pool()); self.patched(new)
        receipt = await reloader.reload("s1", {}, origin="http")
        self.assertEqual((receipt["status"], self.worker_args[1]["spare"], events), ("RELOADED", "spare-1", ["take", "start"]))

    async def test_a_failed_start_still_starts_the_next_spare(self):
        events = []
        class Pool:
            def take(self): events.append("take"); return None
            def start(self): events.append("start")
        reloader = self.editor(old_worker(), spares=Pool()); self.patched(RuntimeError("worker exited before ready (1)"))
        receipt = await reloader.reload("s2", {}, origin="http")
        self.assertEqual((receipt["status"], receipt["error"]["code"], events), ("FAILED", "WORKER_FAILED", ["take", "start"]))


# Build-mode reloads below that start a new worker use a paused scene: resuming a playing one waits for the gate
# scene_edit holds.
PAUSED = {"display": {"status": "READY", "data": {"generation": 4, "step": 12, "time_s": .5, "playback": {"running": False}}}}


class ResetInPlace(Reloads):
    """Trial reloads asked with reuse: the running worker resets in place unless one condition calls for a new worker."""
    def reusable(self, script=None):
        old = Worker("old", {"acquire": {"status": "ACQUIRED"}, "release": {"status": "RELEASED"},
                             "carry_export": {"status": "READY", "data": {"carry": 1}},
                             "display": {"status": "READY", "data": {"generation": 4, "step": 12, "time_s": .5,
                                                                       "playback": {"running": True, "speed": 2.}}},
                             "status": {"status": "APPLIED", "data": {"fault": None}},
                             "reset": lambda command: {"status": "APPLIED", "after": {"generation": 5}, "payload": command["payload"]},
                             "play": {"status": "APPLIED"}, "pause": {"status": "APPLIED", "after": {"generation": 5}},
                             **(script or {})})
        old.process = SimpleNamespace(poll=lambda: None)
        reloader = self.editor(old); reloader.commit = "d" * 40
        self.changed = ["log.md", "evidence/video.json", "evidence/final/a.png"]
        self.patched(candidate_worker(), prepare=lambda path, ctx, index: {"index": index, "config_sha256": OLD})
        for p in (mock.patch.object(scene_reload, "changed_files", lambda path, base, head: self.changed),
                  mock.patch.object(scene_reload, "scene_path_in_repo", lambda path: "scene.json")):
            p.start(); self.addCleanup(p.stop)
        return old, reloader

    async def test_records_only_commit_resets_the_running_worker(self):
        old, reloader = self.reusable()
        self.startup.owner.published_sample = {"session_id": "old", "state": {"generation": 4}}
        receipt = await reloader.reload("t1", {"carry": "none"}, origin="http", reuse=True)
        self.assertIsNone(self.startup.owner.published_sample)
        self.assertEqual((receipt["status"], receipt["carry"], receipt["lease"]), ("RELOADED", {"policy": "none", "reset": True},
                                                                                    {"policy": "kept"}))
        self.assertEqual((receipt["from"]["session_id"], receipt["to"]["session_id"], receipt["to"]["commit"]), ("old", "old", "c" * 40))
        self.assertEqual(receipt["resumed"], {"playing": True, "speed": 2.})
        self.assertEqual(old.client.calls, ["acquire", "display", "status", "reset", "play", "release"])
        self.assertIs(self.startup.owner.worker, old); self.assertFalse(old.closed)
        self.assertEqual((reloader.commit, self.switches, self.startup.owner.revision["index"]), ("c" * 40, 0, 1))
        self.assertNotIn("scene_changed", [e["type"] for e in self.events])
        self.assertEqual(self.ctx.read("scene-reload-0001.json")["lease"], {"policy": "kept"})

    async def test_a_closed_lease_holder_connection_resets_with_the_editor_lease(self):
        old, reloader = self.reusable()
        reloader.holder = closed_page
        receipt = await reloader.reload("t9", {"carry": "none"}, origin="http", reuse=True)
        self.assertEqual((receipt["status"], receipt["via"], receipt["carry"]), ("RELOADED", "editor", {"policy": "none", "reset": True}),
                         receipt)
        self.assertEqual(old.client.calls, ["acquire", "display", "status", "reset", "play", "release"])

    async def test_reset_clears_the_control_history(self):
        sent = []
        old, reloader = self.reusable({"reset": lambda command: sent.append(command["payload"]) or {"status": "APPLIED", "after": {"generation": 5}}})
        await reloader.reload("t2", {"carry": "none"}, origin="http", reuse=True)
        self.assertEqual(sent, [{"history": "clear"}])

    async def test_each_condition_alone_starts_a_new_worker(self):
        def deferred(reloader, old): reloader.deferred = {"index": 1}
        def unrecorded(reloader, old): reloader.commit = None
        def dirty(reloader, old): scene_reload.scene_commit = lambda path: {"commit": "c" * 40, "dirty": True}
        def physics(reloader, old): self.changed.append("scene.json")
        def unknown(reloader, old): self.changed = None
        def config(reloader, old): self.startup.owner.revision = {"index": 0, "config_sha256": NEW}
        def exited(reloader, old): old.process = SimpleNamespace(poll=lambda: 1)
        def fault(reloader, old): old.client.script["status"] = {"status": "APPLIED", "data": {"fault": {"kind": "nan"}}}
        def refused(reloader, old): old.client.script["reset"] = {"status": "REJECTED"}
        cases = {deferred: "reload:false batch pending", unrecorded: "scene checkout not clean or not recorded",
                 dirty: "scene checkout not clean or not recorded", physics: "worker-read files changed",
                 unknown: "worker-read files changed", config: "config_sha256 changed", exited: "worker not running",
                 fault: "worker reset refused", refused: "worker reset refused"}
        for change, reason in cases.items():
            with self.subTest(change.__name__):
                old, reloader = self.reusable()
                with mock.patch.object(scene_reload, "scene_commit", scene_reload.scene_commit):
                    change(reloader, old)
                    receipt = await reloader.reload("t3", {"carry": "none"}, origin="http", reuse=True)
                self.assertEqual((receipt["status"], receipt["carry"], receipt["lease"]),
                                 ("RELOADED", {"policy": "none", "reset": False, "reset_refused": reason}, {"policy": "drop"}))
                self.assertEqual(receipt["to"]["session_id"], "new")

    async def test_without_reuse_or_with_carry_a_new_worker_starts(self):
        for value, reuse in (({"carry": "none"}, False), ({}, True)):
            with self.subTest(value=value, reuse=reuse):
                old, reloader = self.reusable()
                receipt = await reloader.reload("t4", value, origin="http", reuse=reuse)
                self.assertEqual(receipt["to"]["session_id"], "new")
                self.assertNotIn("reset", receipt["carry"])

    async def edit(self, reloader):
        """A build-mode write or flush (snapshot, carry unchanged) of a commit whose worker-read files are unchanged."""
        async with reloader.scene_edit() as snapshot:
            return await reloader.reload("w1", {}, origin="agent", snapshot=snapshot)

    async def test_same_inputs_keep_the_worker(self):
        """same_inputs: same config_sha256 and no worker-read file changed besides the scene file itself."""
        for changed in ([".gitignore", "log.md"], ["scene.json", "evidence/video.json"], []):
            with self.subTest(changed=changed):
                old, reloader = self.reusable(); self.changed = changed; reloader.deferred = {"index": 1}
                receipt = await self.edit(reloader)
                self.assertEqual((receipt["status"], receipt["carry"], receipt["lease"]),
                                 ("RELOADED", {"policy": "unchanged", "same_inputs": True}, {"policy": "kept"}))
                self.assertEqual((receipt["from"]["session_id"], receipt["to"]["session_id"], receipt["to"]["commit"]), ("old", "old", "c" * 40))
                self.assertEqual((receipt["from"]["step"], receipt["to"]["config_sha256"]), (12, OLD))
                # Frozen as for any build-mode write, then checked (status) and resumed as it was (playing at 2x).
                self.assertEqual(old.client.calls, ["acquire", "display", "carry_export", "status", "play", "release"])
                self.assertIs(self.startup.owner.worker, old); self.assertFalse(old.closed)
                self.assertEqual((reloader.commit, reloader.deferred, self.switches, self.startup.owner.revision["index"]), ("c" * 40, None, 0, 1))
                self.assertNotIn("scene_changed", [e["type"] for e in self.events])
                self.assertEqual(self.ctx.read("scene-reload-0001.json")["carry"], {"policy": "unchanged", "same_inputs": True})
                line = json.loads((self.ctx.path / "scene-revisions.jsonl").read_text(encoding="utf-8").splitlines()[-1])
                self.assertEqual((line["index"], line["config_sha256"]), (1, OLD))

    async def test_any_other_input_starts_a_new_worker(self):
        def config(reloader, old): self.startup.owner.revision = {"index": 0, "config_sha256": NEW}
        def physics(reloader, old): self.changed.append("robots/arm.xml")
        def nested(reloader, old): scene_reload.scene_path_in_repo = lambda path: "sub/scene.json"; self.changed.append("scene.json")
        def unknown(reloader, old): self.changed = None
        def unrecorded(reloader, old): reloader.commit = None
        def dirty(reloader, old): scene_reload.scene_commit = lambda path: {"commit": "c" * 40, "dirty": True}
        def exited(reloader, old): old.process = SimpleNamespace(poll=lambda: 1)
        def fault(reloader, old): old.client.script["status"] = {"status": "APPLIED", "data": {"fault": {"kind": "nan"}}}
        def lost(reloader, old): old.client.script["status"] = {"status": "REJECTED"}
        for change in (config, physics, nested, unknown, unrecorded, dirty, exited, fault, lost):
            with self.subTest(change.__name__):
                old, reloader = self.reusable(PAUSED)
                with mock.patch.object(scene_reload, "scene_commit", scene_reload.scene_commit), \
                        mock.patch.object(scene_reload, "scene_path_in_repo", scene_reload.scene_path_in_repo):
                    change(reloader, old)
                    receipt = await self.edit(reloader)
                self.assertEqual(receipt["status"], "RELOADED", receipt)
                self.assertEqual(receipt["to"]["session_id"], "new"); self.assertNotIn("same_inputs", receipt["carry"])

    async def test_without_a_snapshot_or_with_carry_none_a_new_worker_starts(self):
        old, reloader = self.reusable()
        self.assertEqual((await reloader.reload("w2", {}, origin="http"))["to"]["session_id"], "new")
        old, reloader = self.reusable(PAUSED)
        async with reloader.scene_edit() as snapshot:
            receipt = await reloader.reload("w3", {"carry": "none"}, origin="agent", snapshot=snapshot)
        self.assertEqual(receipt["to"]["session_id"], "new")


class SceneRepoPath(unittest.TestCase):
    def test_scene_path_relative_to_the_checkout(self):
        import subprocess
        with tempfile.TemporaryDirectory(dir=os.environ.get("ARS_TEST_TMP")) as temp:
            (Path(temp) / "sub").mkdir()
            self.assertIsNone(scene_reload.scene_path_in_repo(Path(temp) / "sub" / "scene.json"))
            subprocess.run(["git", "init", "-q", temp], check=True)
            self.assertEqual(scene_reload.scene_path_in_repo(Path(temp) / "scene.json"), "scene.json")
            self.assertEqual(scene_reload.scene_path_in_repo(Path(temp) / "sub" / "scene.json"), "sub/scene.json")


class Requests(unittest.TestCase):
    def test_scene_reload_request(self):
        base = {"schema": "ars.editor-request.v1", "id": "reload-1", "session_id": "s", "kind": "scene_reload"}
        self.assertEqual(validate_request(dict(base, reload={"carry": "unchanged", "expected_config_sha256": None}), "s"), "scene_reload")
        self.assertEqual(validate_scene_reload({}), {"carry": "unchanged", "expected_config_sha256": None})
        for bad in [dict(base), dict(base, reload={"carry": "x"}), dict(base, reload={"expected_config_sha256": "A" * 64}),
                    dict(base, reload={"extra": 1}), dict(base, reload={}, command={}),
                    {**base, "kind": "acquire", "reload": {}}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_request(bad, "s")


class SceneCommit(unittest.TestCase):
    def test_outside_git_is_null(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("ARS_TEST_TMP")) as temp:
            self.assertEqual(scene_reload.scene_commit(Path(temp) / "scene.json"), {"commit": None, "dirty": None})


class GroundLookRenderRefresh(unittest.TestCase):
    def test_worker_render_refresh_picks_up_and_clears_ground_look(self):
        from ars.app.runtime.session.worker import _Controller
        from ars.base.contracts.render.appearance import material_for
        from ars.base.project.loading import load_project
        from ars.base.project.revisions import prepare_revision
        from ars.world.render.registry import appearance

        with tempfile.TemporaryDirectory(dir=os.environ.get("ARS_TEST_TMP")) as tmp:
            root = Path(tmp)
            scene_dir = root / "scene"
            scene_dir.mkdir()
            scene_path = scene_dir / "scene.json"
            scene_path.write_text(json.dumps({"schema_version": 1, "solver": "mujoco", "bodies": [{"name": "b", "position": [0., 0., 1.], "half_extents": [.1, .1, .1]}]}), encoding="utf-8")
            run_dir = root / "run"
            run_dir.mkdir()
            ctx = Context(run_dir)

            rev0 = prepare_revision(scene_path, ctx, 0)
            cfg0, origins0 = load_project(rev0["definition"])
            (run_dir / "config.json").write_text(json.dumps({
                "effective": cfg0.to_dict(), "sources": origins0, "sha256": cfg0.sha256}), encoding="utf-8")

            execution = SimpleNamespace(config=cfg0)
            stream = mock.Mock()
            app = _Controller.__new__(_Controller)
            app.trial = None
            app.loaded = cfg0
            app.service = SimpleNamespace(execution=execution)
            app.stream = stream
            app.publication = None
            app.context = ctx
            app.close_check_world = mock.Mock()
            app.publish = mock.Mock()

            fake_scene = SimpleNamespace(visual_shapes=lambda: [SimpleNamespace(index=0, label="ground")])
            with mock.patch("ars.world.render.registry.render_scene", return_value=fake_scene):
                self.assertTrue(material_for(appearance(execution), "ground")["base_color_texture"]["path"].endswith("checker.png"))

                tex = scene_dir / "evidence" / "look" / "tex" / "ground" / "stone.png"
                tex.parent.mkdir(parents=True)
                tex.write_bytes(b"\x89PNG\r\n\x1a\n")
                look_path = scene_dir / "evidence" / "look" / "ground.json"
                look_path.write_text(json.dumps({
                    "schema": "scene-recon.look.v2", "object": "ground",
                    "materials": {"stone": {
                        "base_color": [0.8, 0.8, 0.78], "roughness": 0.75, "source": "frame 1",
                        "base_color_texture": {"path": "evidence/look/tex/ground/stone.png",
                                               "projection": "planar_xy", "size": [1.0, 1.0]}}},
                    "assign": [{"geoms": "*", "material": "stone"}]}), encoding="utf-8")
                rev1 = prepare_revision(scene_path, ctx, 1)
                self.assertEqual(rev1["config_sha256"], rev0["config_sha256"])

                res = app.render_refresh({"definition": rev1["definition"], "config_sha256": rev1["config_sha256"]})
                self.assertEqual(res["status"], "READY", res)
                self.assertEqual(res["data"]["physics_sha256"], cfg0.physics_sha256)
                stream.refresh.assert_called_once()
                self.assertIn("ground", execution.config.looks)
                self.assertEqual(Path(material_for(appearance(execution), "ground")["base_color_texture"]["path"]), tex.resolve())

                look_path.unlink()
                rev2 = prepare_revision(scene_path, ctx, 2)
                res2 = app.render_refresh({"definition": rev2["definition"], "config_sha256": rev2["config_sha256"]})
                self.assertEqual(res2["status"], "READY", res2)
                self.assertIsNone(execution.config.looks)
                self.assertTrue(material_for(appearance(execution), "ground")["base_color_texture"]["path"].endswith("checker.png"))


if __name__ == "__main__":
    unittest.main()
