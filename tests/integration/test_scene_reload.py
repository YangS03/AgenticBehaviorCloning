"""Editor scene reload end to end: real editor app, real worker processes (CPU), real WebSocket pages.

A page holds the lease and steps the scene; the scene file changes; the page asks for a reload. The editor builds
the next revision in a candidate worker, carries the unchanged entities over through the page's lease, switches,
tells every page (scene_changed) and stops the old worker gracefully. A reconnected page is an observer until it
acquires again (decision 6(b)). Then: an invalid file keeps the scene, a stale request is rejected, a second reload
while one runs is BUSY, and closing the editor stops every worker cleanly. Neutral EX-S1 fixtures only.
"""
import asyncio
import importlib.util
import json
from pathlib import Path
import unittest
from unittest import mock

import aiohttp
from aiohttp import web

from ars.front.editor.server import EditorStartup, create_app
from ars.base.records.artifacts import RunContext
from ars.app.runtime.reload import scene_reload
from ars.app.runtime.session.process import current_interpreter

ROOT = Path(__file__).resolve().parents[2]
HEAD = "0" * 40
INPUTS = {"a1": .3, "a2": .2, "a3": .1}


def fixtures():
    spec = importlib.util.spec_from_file_location("ex_s1_fixtures", ROOT / "tests/fixtures/ex_s1_fixtures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Page:
    """One browser page: hello, then requests by id; state pushes are kept as the latest state."""
    def __init__(self, http, port):
        self.http = http; self.port = port; self.inbox = []; self.state = None; self.count = 0

    async def open(self):
        self.ws = await self.http.ws_connect(f"http://127.0.0.1:{self.port}/ws")
        self.messages = asyncio.Queue()
        self.reader = asyncio.create_task(self.read_frames())
        await self.ws.send_json({"schema": "ars.editor-hello.v2"})
        hello = await self.next(lambda m: m["type"] == "hello")
        self.session = hello["session_id"]; self.client_id = hello["client_id"]
        await self.next(lambda m: m["type"] == "state", timeout=60)
        return self

    async def read_frames(self):
        # A browser services control frames while the test is doing other work.
        try:
            async for raw in self.ws:
                self.messages.put_nowait(raw)
        finally:
            self.messages.put_nowait(None)

    async def next(self, match, timeout=300):
        async with asyncio.timeout(timeout):
            while True:
                if self.state is not None and match({"type": "state", "state": self.state}):
                    return {"type": "state", "state": self.state}
                for index, message in enumerate(self.inbox):
                    if match(message):
                        return self.inbox.pop(index)
                raw = await self.messages.get()
                if raw is None:
                    await self.reader
                    raise ConnectionError(f"page connection ended: {self.ws.close_code}")
                if raw.type != aiohttp.WSMsgType.TEXT:
                    raise ConnectionError(f"page connection ended: {raw.type} {raw.data} {raw.extra}")
                message = json.loads(raw.data)
                if message["type"] == "state":
                    self.state = message["state"]
                    if match(message):
                        return message
                    continue
                self.inbox.append(message)

    async def send(self, kind, **fields):
        self.count += 1
        rid = f"{kind}-{self.count}"
        await self.ws.send_json({"schema": "ars.editor-request.v1", "id": rid, "session_id": self.session, "kind": kind, **fields})
        return rid

    async def request(self, kind, **fields):
        rid = await self.send(kind, **fields)
        return (await self.next(lambda m: m["type"] == "result" and m["id"] == rid))["result"]

    async def command(self, name, payload):
        generation = self.state["generation"]
        return await self.request("command", command={"schema": "ars.command.v1", "request_id": f"c{self.count}x",
                                                      "generation": generation, "name": name, "payload": payload})


def poses(state, names):
    return {name: q for name, q in zip(state["body_names"], state["body_q"]) if name.split("/")[0] in names}


class EditorReload(unittest.IsolatedAsyncioTestCase):
    async def test_playing_reload_resumes_at_the_old_speed(self):
        for origin in ("http", "agent"):
            with self.subTest(origin=origin):
                ctx = RunContext.create(task_id="scene-reload-playing-" + origin, candidate_commit=HEAD, repository=ROOT)
                fx = fixtures(); f = fx.build(ctx.temporary / "fixtures")
                path = ctx.temporary / "scene.json"
                path.write_text(json.dumps(fx.scene(objects=[fx.instance(f, "hinge-door", "door")])), encoding="utf-8")
                startup = EditorStartup(path, ctx, current_interpreter(), "cpu", 0, use_cuda_graph=False)
                runner = web.AppRunner(create_app(ROOT / "src/ars/front/editor/web", startup))
                await runner.setup(); site = web.TCPSite(runner, "127.0.0.1", 0); await site.start()
                port = startup.port = site._server.sockets[0].getsockname()[1]
                try:
                    startup.begin()
                    async with asyncio.timeout(300):
                        while startup.status != "READY":
                            self.assertNotIn(startup.status, {"FAILED", "CANCELLED"}, startup.error)
                            await asyncio.sleep(.2)
                    async with aiohttp.ClientSession() as http:
                        page = await Page(http, port).open() if origin == "agent" else None
                        if page is not None:
                            self.assertEqual((await page.request("acquire"))["status"], "ACQUIRED")
                            self.assertEqual((await page.command("play", {"speed": 2.}))["status"], "APPLIED")
                        else:
                            client = startup.owner.worker.client
                            self.assertEqual((await asyncio.to_thread(client.exchange, "acquire"))["status"], "ACQUIRED")
                            display = await asyncio.to_thread(client.exchange, "display")
                            played = await asyncio.to_thread(client.exchange, "command",
                                dict(schema="ars.command.v1", request_id="play-before-reload",
                                     generation=display["data"]["generation"], name="play", payload={"speed": 2.}))
                            self.assertEqual(played["status"], "APPLIED")
                        old = startup.owner.worker
                        reload = asyncio.create_task(startup.reloader.reload("playing", {}, origin=origin))
                        if page is not None:
                            changed = await page.next(lambda m: m["type"] == "scene_changed")
                            self.assertEqual(changed["lease"], {"policy": "regrant", "client_id": page.client_id})
                            await page.ws.close()
                            page = await Page(http, port).open()
                            self.assertEqual((await page.request("acquire"))["status"], "ACQUIRED")
                        receipt = await reload
                        self.assertEqual(receipt["status"], "RELOADED", receipt)
                        self.assertEqual(receipt["resumed"], {"playing": True, "speed": 2.})
                        self.assertIsNot(startup.owner.worker, old)
                        display = await asyncio.to_thread(startup.owner.worker.client.exchange, "display")
                        self.assertTrue(display["data"]["playback"]["running"])
                        self.assertEqual(display["data"]["playback"]["speed"], 2.)
                        saved = json.loads((ctx.path / "scene-reload-0001.json").read_text(encoding="utf-8"))
                        self.assertEqual(saved["resumed"], receipt["resumed"])
                        if page is not None:
                            await page.ws.close()
                finally:
                    await runner.cleanup()

    async def test_reload_switches_carries_and_retires(self):
        ctx = RunContext.create(task_id="scene-reload-editor", candidate_commit=HEAD, repository=ROOT)
        fx = fixtures(); f = fx.build(ctx.temporary / "fixtures")
        arm = fx.instance(f, "neutral-arm", "arm"); door = fx.instance(f, "hinge-door", "door", (.8, 0., 0.))
        path = ctx.temporary / "scene.json"
        def write(**fields):
            path.write_text(json.dumps(fx.scene(**fields)), encoding="utf-8")
        write(model_robots=[arm], objects=[door])
        startup = EditorStartup(path, ctx, current_interpreter(), "cpu", 0, use_cuda_graph=False)
        runner = web.AppRunner(create_app(ROOT / "src/ars/front/editor/web", startup))
        await runner.setup(); site = web.TCPSite(runner, "127.0.0.1", 0); await site.start()
        port = startup.port = site._server.sockets[0].getsockname()[1]
        self.assertIsInstance(startup.reloader, scene_reload.SceneReloader)  # in-process handle for editor tools
        closed = False
        try:
            startup.begin()
            async with asyncio.timeout(300):
                while startup.status != "READY":
                    self.assertNotIn(startup.status, {"FAILED", "CANCELLED"}, startup.error)
                    await asyncio.sleep(.2)
            async with aiohttp.ClientSession() as http:
                page = await Page(http, port).open()
                first = page.session
                self.assertEqual((await page.request("acquire"))["status"], "ACQUIRED")
                self.assertEqual((await page.command("actuators", {"instance": "arm", "values": INPUTS}))["status"], "APPLIED")
                self.assertEqual((await page.command("step", {"count": 60}))["status"], "APPLIED")
                before = (await page.next(lambda m: m["type"] == "state" and m["state"]["step"] == 60, timeout=60))["state"]

                # 1. Reload through the page (it holds the lease): carry, switch, scene_changed, observer reconnect.
                write(model_robots=[arm], objects=[door, fx.instance(f, "mesh-wedge", "wedge", (.4, -.5, .2))])
                with mock.patch.object(scene_reload, "RETIRE_LEASE_S", 2.):
                    rid = await page.send("scene_reload", reload={"carry": "unchanged", "expected_config_sha256": before["config_sha256"]})
                    changed = await page.next(lambda m: m["type"] == "scene_changed")
                    receipt = (await page.next(lambda m: m["type"] == "result" and m["id"] == rid))["result"]
                    self.assertEqual(receipt["status"], "RELOADED", receipt)
                    self.assertEqual(receipt["resumed"], {"playing": False, "speed": None})
                    display = await asyncio.to_thread(startup.owner.worker.client.exchange, "display")
                    self.assertFalse(display["data"]["playback"]["running"])
                    carry = receipt["carry"]
                    self.assertEqual((carry["unchanged"], carry["new"], carry["removed"], carry["qd"]), (["arm", "door"], ["wedge"], [], "zeroed"))
                    self.assertEqual((carry["actuators_carried"], receipt["via"], receipt["origin"]), (3, "page", "page"))
                    self.assertEqual(changed["from"]["session_id"], first)
                    self.assertEqual(changed["to"]["session_id"], receipt["to"]["session_id"])
                    self.assertNotEqual(receipt["to"]["config_sha256"], before["config_sha256"])
                    progress = [m for m in page.inbox if m["type"] == "scene_reload" and m["request_id"] == rid]
                    self.assertEqual({m["status"] for m in progress}, {"PREPARING", "SWITCHING", "RELOADED"})
                    self.assertEqual((receipt["from"]["step"], carry["policy"]), (60, "unchanged"))
                    for key in ("prepare_s", "candidate_ready_s", "publication_s", "switch_s", "total_s"):
                        self.assertGreaterEqual(receipt["timing"][key], 0.)
                    self.assertTrue(receipt["candidate_stages"])
                    stale = await page.command("step", {"count": 1})
                    self.assertEqual(stale["status"], "REJECTED"); self.assertIn("stale session", stale["error"])
                    # This page never reconnects (an older frontend): the editor drops it so the old worker stops cleanly.
                    dropped = page.reader
                    async with asyncio.timeout(60):
                        while not (ctx.path / "scene-retire-0001.json").exists():
                            await asyncio.sleep(.2)
                retire = json.loads((ctx.path / "scene-retire-0001.json").read_text(encoding="utf-8"))
                self.assertEqual((retire["status"], retire["forced"], retire["returncode"], retire["session_id"], retire["pages_dropped"]),
                                 ("CLOSED", False, 0, first, 1), retire)
                await asyncio.wait_for(dropped, 10)
                self.assertEqual(page.ws.close_code, 1012)

                page = await Page(http, port).open()
                self.assertEqual(page.session, receipt["to"]["session_id"])
                observer = await page.command("step", {"count": 1})
                self.assertEqual(observer["status"], "REJECTED"); self.assertIn("lease", observer["error"])  # no lease hand-over
                carried = poses(page.state, {"arm", "door"})
                self.assertTrue(carried); self.assertEqual(set(carried), set(poses(before, {"arm", "door"})))
                for name, q in poses(before, {"arm", "door"}).items():
                    for a, b in zip(q, carried[name]):
                        self.assertAlmostEqual(a, b, places=5, msg=name)
                self.assertEqual((await page.request("acquire"))["status"], "ACQUIRED")
                self.assertEqual((await page.command("step", {"count": 5}))["status"], "APPLIED")
                watcher = await Page(http, port).open()  # an observer cannot reload while another page controls
                refused = await watcher.request("scene_reload", reload={"carry": "unchanged", "expected_config_sha256": None})
                self.assertEqual(refused["status"], "REJECTED"); self.assertIn("lease", refused["error"])
                await watcher.ws.close()

                # 2. An invalid scene file keeps the active scene and its lease holder.
                path.write_text("{not json", encoding="utf-8")
                async with http.post(f"http://127.0.0.1:{port}/scene/reload", json={}) as response:
                    failed = await response.json()
                self.assertEqual((failed["status"], failed["error"]["code"], failed["origin"]), ("FAILED", "SCENE_INVALID", "http"), failed)
                self.assertEqual((await page.command("step", {"count": 5}))["status"], "APPLIED")
                # 3. A stale expectation and a bad body are rejected before any work.
                async with http.post(f"http://127.0.0.1:{port}/scene/reload", json={"expected_config_sha256": "0" * 64}) as response:
                    self.assertEqual((await response.json())["error"]["code"], "STALE_REVISION")
                async with http.post(f"http://127.0.0.1:{port}/scene/reload", json={"carry": "everything"}) as response:
                    self.assertEqual(response.status, 400)
                # 4. A second reload while one runs is BUSY; the first switches through the page's lease.
                write(model_robots=[arm], objects=[door, fx.instance(f, "mesh-wedge", "wedge", (.4, -.3, .2))])
                running = asyncio.create_task(http.post(f"http://127.0.0.1:{port}/scene/reload", json={}))
                await page.next(lambda m: m["type"] == "scene_reload" and m["status"] == "PREPARING" and m["request_id"] != failed["request_id"], timeout=60)
                async with http.post(f"http://127.0.0.1:{port}/scene/reload", json={}) as response:
                    self.assertEqual((await response.json())["status"], "BUSY")
                await page.next(lambda m: m["type"] == "scene_changed")
                async with await running as response:
                    second = await response.json()
                self.assertEqual((second["status"], second["via"], second["carry"]["moved"], second["carry"]["unchanged"]),
                                 ("RELOADED", "page", ["wedge"], ["arm", "door"]), second)
                await page.ws.close()  # a reconnecting page lets go at once: the old worker stops without a drop
                async with asyncio.timeout(60):
                    while not (ctx.path / f"scene-retire-{second['to']['index']:04d}.json").exists():
                        await asyncio.sleep(.2)
                retire = json.loads((ctx.path / f"scene-retire-{second['to']['index']:04d}.json").read_text(encoding="utf-8"))
                self.assertEqual((retire["status"], retire["forced"], retire["pages_dropped"]), ("CLOSED", False, 0), retire)
                lines = [json.loads(line) for line in (ctx.path / "scene-revisions.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual([line["reason"] for line in lines], ["reload", "reload"])

                self.assertEqual((receipt["lease"], second["lease"]), ({"policy": "drop"}, {"policy": "drop"}))
                page = await Page(http, port).open()
                self.assertEqual((await page.request("acquire"))["status"], "ACQUIRED")
                write(model_robots=[arm], objects=[door, fx.instance(f, "mesh-wedge", "wedge", (.4, -.1, .2))])
                agent = await startup.reloader.reload("agent-1", {"carry": "unchanged", "expected_config_sha256": None}, origin="agent")
                self.assertEqual((agent["status"], agent["origin"], agent["via"]), ("RELOADED", "agent", "page"), agent)
                self.assertEqual(agent["lease"], {"policy": "regrant", "client_id": page.client_id})
                regrant = await page.next(lambda m: m["type"] == "scene_changed")
                self.assertEqual(regrant["lease"], agent["lease"])
                await page.ws.close()
                page = await Page(http, port).open()  # the frontend re-acquires once after this reconnect
                self.assertEqual((await page.request("acquire"))["status"], "ACQUIRED")
                self.assertEqual((await page.command("step", {"count": 2}))["status"], "APPLIED")
                await page.ws.close()
            await runner.cleanup(); closed = True
            close = json.loads((ctx.path / "editor-close.json").read_text(encoding="utf-8"))
            self.assertEqual((close["status"], close["forced"]), ("CLOSED", False), close)
        finally:
            if not closed:
                await runner.cleanup()


if __name__ == "__main__":
    unittest.main()
