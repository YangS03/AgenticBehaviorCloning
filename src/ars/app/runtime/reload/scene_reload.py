"""Editor scene reload: build the next revision in a candidate worker, carry the state over, switch.

The old worker stays live (stepping, rendering, controllable) while the candidate starts. Only the
hand-off runs under the editor's command gate: the lease holder's connection exports the old state
(``carry_export``), the candidate applies it (``scene_carry``), the editor's active owner, manifest
and resources switch to the candidate, and every page is told to reconnect (``scene_changed``). The
lease is not handed over (pages re-acquire as after any reconnect), except for reloads whose origin is in
``regrant_origins`` (the agent's): the receipt and ``scene_changed`` then name the page client that held the
lease, and that page acquires again once after it reconnects. The old worker then stops
gracefully in the background. Any failure before the switch closes the candidate and resumes the
old worker if it was playing. One reload runs at a time.

A reload asked with ``reuse`` (the pipeline's trial start and end, carry none) resets the running worker in place when
nothing it reads changed since its revision (``reuse_refusal``): no reload:false batch pending, a clean scene checkout whose
commits since the running one change only ``worker_unread`` files, the same config_sha256, and a live worker without a
physics fault. The worker's ``reset`` (with its control history cleared) then gives the state a new worker starts in; the
session, lease and pages stay (receipt lease ``kept``). Otherwise the reload starts a new worker as above.

A build-mode reload (a scene write or flush holding a snapshot, carry unchanged) keeps the running worker when the new
revision gives it exactly the inputs it already read (``same_inputs``: the same config_sha256, and no file a worker reads
changed in Git besides the scene file itself; e.g. a commit that only touched .gitignore or log.md, or a scene.json edit
that resolves to the same config). The receipt then has carry ``{"policy": "unchanged", "same_inputs": true}`` and
lease ``kept``, as a render-only switch; a worker with a physics fault still gets a new worker.

The new worker of a reload is a pre-started spare when the editor keeps one (``startup.spares``, process.SparePool):
the spare's imports are already done and it has read no scene, so it becomes the same worker a
fresh process would; one new spare starts after each switch.
"""
import asyncio
from contextlib import asynccontextmanager, nullcontext
import json
from pathlib import Path
import subprocess
import time

from ars.base.records.artifacts import atomic_json
from ars.base.contracts.scene.repo import git_command, worker_unread
from ars.base.contracts.protocol.visual import RELOAD_RECEIPT_SCHEMA, validate_scene_reload
from ars.app.runtime.reload.scene_gate import GateTimeout, SceneGate

RESUME_LEASE_S = 15.  # wait for the agent regrant page to reconnect and acquire
RETIRE_LEASE_S = 15.  # pages drop their old connections on scene_changed; then the old lease is free
GATE_WAIT_S = 900.  # a reload waits this long for running scene reads (agent tools) before it answers BUSY


def validate_candidate(path, cache, cloth_report=False):
    """Worker-interpreter validation; keep physics out of the editor server."""
    from ars.base.project.loading import load_project
    from ars.world.scene.compiler import compile_scene
    from ars.world.render.cameras import bind_camera_rig
    config = load_project(path)[0]
    execution = compile_scene(config, device='cpu', use_cuda_graph=False, cache=Path(cache))
    try:
        if config.camera_rig is not None:
            bind_camera_rig(execution, config.camera_rig)
        if config.particles:
            print("PARTICLES=" + json.dumps(execution.particle_report))
        if cloth_report:
            from ars.world.physics.probes.cloth.resolution import cloth_pad_report
            print("CLOTH_PADS=" + json.dumps(cloth_pad_report(execution)))
    finally:
        execution.close()


class ReloadError(Exception):
    def __init__(self, code, message, diagnostic=None):
        super().__init__(message)
        self.code = code; self.diagnostic = diagnostic


def scene_commit(path):
    """{commit, dirty} of the Git checkout holding the scene file, or nulls outside Git."""
    folder = Path(path).resolve().parent
    def git(*args):
        return subprocess.run([*git_command(folder), *args],
                              capture_output=True, text=True, timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    head = git("rev-parse", "HEAD")
    if head.returncode:
        return {"commit": None, "dirty": None}
    status = git("--no-optional-locks", "status", "--porcelain", "--untracked-files=all")  # never takes index.lock
    return {"commit": head.stdout.strip(), "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None}


def changed_files(path, base, head):
    """Files that differ between two commits of the checkout holding the scene file; None when Git cannot tell."""
    folder = Path(path).resolve().parent
    done = subprocess.run([*git_command(folder), "diff", "--name-only", "--no-renames", base, head], capture_output=True,
                          text=True, timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return None if done.returncode else done.stdout.splitlines()


def scene_path_in_repo(path):
    """The scene file's path relative to its Git checkout root, as changed_files names it; None when Git cannot tell."""
    path = Path(path).resolve()
    done = subprocess.run([*git_command(path.parent), "rev-parse", "--show-prefix"], capture_output=True, text=True, timeout=30,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return None if done.returncode else done.stdout.strip() + path.name


class SceneReloader:
    """Single-flight reloads for an EditorStartup.

    ``gate`` is the editor's command gate; ``holder()`` returns the WorkerClient of the page holding
    the control lease (or None; it is used only when connected to the active worker); ``broadcast(event)`` sends a JSON event to every
    ready page; ``switched()`` runs after the switch (the editor forgets the old lease holder);
    ``drop(session_id)`` closes the pages still connected to a replaced worker and returns their count;
    ``regrant_origins`` are the request origins whose lease holder gets the lease back after the switch."""

    def __init__(self, startup, *, gate, holder, broadcast, switched, drop, regrant_origins=frozenset()):
        self.startup = startup; self.gate = gate; self.holder = holder; self.regrant_origins = frozenset(regrant_origins)
        self.broadcast = broadcast; self.switched = switched; self.drop = drop
        self.active = None; self.task = None
        self.retiring = set()
        # Git commit of the active revision: the startup checkout's when it is clean (an attached worker has no scene
        # file), then the one each reload records.
        start = scene_commit(startup.config) if hasattr(startup, "config") else {"dirty": None}
        self.commit = start["commit"] if start["dirty"] is False else None
        self.deferred = None  # build-mode reload:false batch committed after it (scene_tools._scene_write); a reload ends it
        self.scene_gate = SceneGate()  # agent tools read under it (shared); writes and every reload hold it exclusively

    def _index(self):
        startup = self.startup
        index = max(startup.index, startup.owner.index) + 1
        startup.index = startup.owner.index = index
        return index

    @asynccontextmanager
    async def scene_edit(self):
        """Freeze once under the command gate; the commit and reload use this same snapshot."""
        async with self.gate:
            if self.active is not None:raise ReloadError("BUSY", "a scene reload is already running")
            snapshot = await asyncio.to_thread(self._freeze, self.holder(), self.startup.owner.worker)
            before = self.startup.owner.worker
            try:
                yield snapshot
            finally:
                if self.task is not None and not self.task.done():
                    await asyncio.shield(self.task)
                if self.startup.owner.worker is before:
                    await asyncio.to_thread(self._resume, *snapshot[1])

    async def reload(self, request_id, value, *, origin, snapshot=None, render_only=False, reuse=False):
        """render_only: the caller (a build-mode scene write, holding `snapshot`) proved that every file changed since
        the running revision is render-only; the running worker then swaps its render fields (_render_switch) instead of
        a new worker starting. Its refusal fails the reload. reuse (carry none, no snapshot): reset the running worker in
        place when reuse_refusal finds nothing against it (_reset_in_place), else start a new worker."""
        reload = validate_scene_reload(value)
        startup = self.startup
        if getattr(getattr(startup, 'episode', None), 'active', False):
            return self._receipt(request_id, origin, "REJECTED", error=dict(code="EPISODE_ACTIVE", message="end the physical trial before reloading"))
        if self.active is not None:
            return self._receipt(request_id, origin, "BUSY", error=dict(code="BUSY", message="a scene reload is already running"))
        if getattr(startup, "status", None) != "READY" or not hasattr(startup, "config") or getattr(startup, "owner", None) is None:
            return self._receipt(request_id, origin, "REJECTED", error=dict(code="RELOAD_UNAVAILABLE", message="this editor cannot reload its scene"))
        if startup.checkpoint_mode.barrier:  # operation checkpoints (editor undo) bind one worker; boundary ones do not
            return self._receipt(request_id, origin, "REJECTED", error=dict(code="CHECKPOINTS_UNSUPPORTED", message="scene reload is not available with scene checkpoints"))
        current = startup.owner.revision["config_sha256"]
        expected = reload["expected_config_sha256"]
        if expected is not None and expected != current:
            return self._receipt(request_id, origin, "REJECTED", error=dict(code="STALE_REVISION", message="the scene changed since this request was made"))
        self.active = request_id
        # Shielded: a dropped HTTP request or closed page never cancels a reload halfway (a candidate worker
        # would be left running); close() waits for it.
        self.task = asyncio.create_task(self._gated(request_id, origin, self._run(
            request_id, reload, origin, snapshot, render_only and snapshot is not None and reload["carry"] == "unchanged",
            reuse and snapshot is None and reload["carry"] == "none")))
        self.task.add_done_callback(lambda _: setattr(self, "active", None))
        return await asyncio.shield(self.task)

    async def _gated(self, request_id, origin, run):
        """`run` under the scene gate, exclusively: no agent tool reads the scene while it switches. A tool's own write or
        flush already holds it (the task inherits that hold)."""
        try:
            async with self.scene_gate.exclusive(GATE_WAIT_S):
                return await run
        except GateTimeout:
            run.close()
            return self._receipt(request_id, origin, "BUSY", error=dict(code="BUSY", message="agent tools are still reading the scene"))

    async def _progress(self, request_id, status, started, **values):
        await self.broadcast({"type": "scene_reload", "request_id": request_id, "status": status,
                              "elapsed_s": time.monotonic() - started, **values})

    async def _run(self, request_id, reload, origin, snapshot=None, render_only=False, reuse=False):
        from ars.base.project.revisions import prepare_revision
        from ars.app.runtime.session.process import WorkerProcess
        from ars.app.runtime.session.visual_resources import load_publication
        startup = self.startup; owner = startup.owner; old = owner.worker
        started = time.monotonic(); timing = {}; stages = []; candidate = None
        loop = asyncio.get_running_loop()
        source = {"index": owner.index, "commit": self.commit, "config_sha256": owner.revision["config_sha256"],
                  "session_id": old.ready["session_id"], "step": None, "time_s": None}
        index = self._index()
        await self._progress(request_id, "PREPARING", started, stage="config_loading", completed=None, total=None)
        try:
            try:
                revision = await asyncio.to_thread(prepare_revision, startup.config, startup.context, index)
            except (ValueError, OSError) as exc:
                raise ReloadError("SCENE_INVALID", str(exc)) from exc
            commit = await asyncio.to_thread(scene_commit, startup.config)
            timing["prepare_s"] = time.monotonic() - started
            if render_only:
                return await self._render_switch(request_id, origin, revision, commit, snapshot, source, started, timing)
            if snapshot is not None and reload["carry"] == "unchanged" and await asyncio.to_thread(self.same_inputs, revision, commit, snapshot):
                return await self._keep_worker(request_id, origin, revision, commit, snapshot, source, started, timing)
            refused = None
            if reuse:
                refused = await asyncio.to_thread(self.reuse_refusal, revision, commit)
                if refused is None:
                    receipt = await self._reset_in_place(request_id, origin, revision, commit, source, started, timing)
                    if receipt is not None:return receipt
                    refused = "worker reset refused"

            def progress(event):
                if not stages or stages[-1]["stage"] != event.get("stage"):
                    stages.append({"stage": event.get("stage"), "elapsed_s": round(time.monotonic() - started, 3)})
                asyncio.run_coroutine_threadsafe(self._progress(request_id, "PREPARING", started, stage=event.get("stage"),
                    completed=event.get("completed"), total=event.get("total")), loop)
            spares = getattr(startup, "spares", None)  # process.SparePool, or None
            try:
                from ars.app.runtime.session.segments import worker_checkpoints
                mode = startup.checkpoint_mode  # enabled here: boundary checkpoints, where the new revision's physics allows
                checkpoints = (await asyncio.to_thread(worker_checkpoints, mode, revision["definition"], startup.device,
                                                       startup.use_cuda_graph)
                               if mode.enabled else mode.value)
                candidate = await asyncio.to_thread(WorkerProcess, startup.interpreter, revision, startup.context, device=startup.device,
                    index=index, progress=progress, use_cuda_graph=startup.use_cuda_graph,
                    visual_publication=True, checkpoints=checkpoints, allow_ik_objectives=startup.allow_ik_objectives,
                    **({"spare": spares.take()} if spares is not None else {}))
            except Exception as exc:
                raise ReloadError("WORKER_FAILED", str(exc).split("; see ")[0], diagnostic=f"worker-{index:04d}-stderr.log") from exc
            finally:
                if spares is not None:  # the next reload's spare starts once this candidate no longer competes with it
                    try:
                        await asyncio.to_thread(spares.start)
                    except OSError:
                        pass
            timing["candidate_ready_s"] = time.monotonic() - started
            await self._progress(request_id, "PREPARING", started, stage="publication_validation", completed=None, total=None)
            try:
                manifest, resources = await asyncio.to_thread(load_publication, candidate.ready["access_file"], startup.context.cache)
            except (ValueError, OSError) as exc:
                raise ReloadError("PUBLICATION_INVALID", str(exc)) from exc
            timing["publication_s"] = time.monotonic() - started
            await self._progress(request_id, "SWITCHING", started, stage="carry_export", completed=None, total=None)
            switch_started = time.monotonic()
            async with (self.gate if snapshot is None else nullcontext()):
                holder = self._holder(source["session_id"])
                report, resume, display = await asyncio.to_thread(self._hand_off, holder, old, candidate, request_id, reload["carry"], snapshot)
                source.update(step=display.get("step"), time_s=display.get("time_s"))
                # Who controls the new worker: nobody (pages re-acquire), or the old holder's page once it reconnects.
                lease = ({"policy": "regrant", "client_id": holder.client_id} if holder is not None and origin in self.regrant_origins
                         else {"policy": "drop"})
                try:
                    # Until the owner switches, any failure leaves the old worker active and resumed.
                    if (await asyncio.to_thread(candidate.client.exchange, "release")).get("status") != "RELEASED":
                        raise ReloadError("CARRY_FAILED", "candidate lease release failed")
                    receipt = self._receipt(request_id, origin, "RELOADED", source=source, target={
                        "index": index, **commit, "config_sha256": revision["config_sha256"], "session_id": candidate.ready["session_id"],
                        "manifest_id": manifest["manifest_id"]}, carry={"policy": reload["carry"], **(report or {}),
                        **({"reset": False, "reset_refused": refused} if reuse else {})}, via="editor" if holder is None else "page",
                        timing=dict(timing, switch_s=time.monotonic() - switch_started, total_s=time.monotonic() - started), stages=stages,
                        lease=lease)
                    startup.context.write(f"scene-reload-{index:04d}.json", receipt)  # durable receipt precedes the switch
                except Exception:
                    if snapshot is None:await asyncio.to_thread(self._resume, *resume)
                    raise
                owner.replace(candidate, revision)
                startup.manifest = manifest; startup.resources = resources
                candidate = None; self.commit = commit["commit"]; self.deferred = None
                self.switched()
            await self._progress(request_id, "RELOADED", started, stage="switch", completed=None, total=None)
            await self.broadcast({"type": "scene_changed", "request_id": request_id,
                                  "from": {"session_id": source["session_id"], "config_sha256": source["config_sha256"]},
                                  "to": {k: receipt["to"][k] for k in ("session_id", "config_sha256", "manifest_id", "commit")},
                                  "lease": lease})
            receipt["resumed"] = await self._resume_switched(owner.worker, resume, lease)
            atomic_json(Path(startup.context.path) / f"scene-reload-{index:04d}.json", receipt)
            self._append_revision(receipt)
            prewarm = getattr(startup, "prewarm", None)  # neighbour kernel prewarm for the new revision (editor_server)
            if prewarm is not None:
                try:
                    prewarm.request(index)
                except OSError:
                    pass
            task = asyncio.create_task(self._retire(old, index))
            self.retiring.add(task); task.add_done_callback(self.retiring.discard)
            return receipt
        except ReloadError as exc:
            receipt = self._receipt(request_id, origin, "FAILED", source=source, timing=dict(timing, total_s=time.monotonic() - started),
                                    stages=stages, error=dict(code=exc.code, message=str(exc), diagnostic=exc.diagnostic))
        except Exception as exc:
            receipt = self._receipt(request_id, origin, "FAILED", source=source, timing=dict(timing, total_s=time.monotonic() - started),
                                    stages=stages, error=dict(code="RELOAD_FAILED", message=f"{type(exc).__name__}: {exc}", diagnostic=None))
        if candidate is not None:
            await asyncio.to_thread(self._close_candidate, candidate)
        startup.context.write(f"scene-reload-{index:04d}.json", receipt)
        await self._progress(request_id, "FAILED", started, code=receipt["error"]["code"], message=receipt["error"]["message"],
                             diagnostic=receipt["error"]["diagnostic"])
        return receipt

    async def _render_switch(self, request_id, origin, revision, commit, snapshot, source, started, timing):
        """Render-only revision on the running worker: under the scene_edit snapshot's lease, the worker checks that the
        prepared definition hashes to the revision and keeps its physics part (worker render_refresh), then swaps its
        render fields. The editor checks the returned identity, takes the new publication and moves the owner's
        revision; the session, lease and pages stay (the display loop sends `topology` for the new manifest)."""
        from ars.app.runtime.session.visual_resources import load_publication
        startup = self.startup; owner = startup.owner; worker = owner.worker
        client = snapshot[1][0]
        refreshed = await asyncio.to_thread(client.exchange, "render_refresh", None,
                                            {"definition": revision["definition"], "config_sha256": revision["config_sha256"]})
        if refreshed.get("status") != "READY":  # no new-worker fallback: it would not bind the cameras before running
            raise ReloadError(refreshed.get("code", "RENDER_REFUSED"), str(refreshed.get("error", refreshed.get("status"))))
        data = refreshed["data"]
        timing["render_refresh_s"] = time.monotonic() - started
        try:
            if data["config_sha256"] != revision["config_sha256"]:
                raise ReloadError("IDENTITY", "worker render refresh identity differs from prepared revision")
            try:
                manifest, resources = await asyncio.to_thread(load_publication, worker.ready["access_file"], startup.context.cache)
            except (ValueError, OSError) as exc:
                raise ReloadError("PUBLICATION_INVALID", str(exc)) from exc
            if manifest["manifest_id"] != data["manifest_id"]:
                raise ReloadError("PUBLICATION_INVALID", "published manifest differs from the refreshed one")
        except ReloadError:  # the worker goes back to the running revision's render fields
            await asyncio.to_thread(client.exchange, "render_refresh", None, {"definition": owner.revision["definition"],
                                                                         "config_sha256": owner.revision["config_sha256"]})
            raise
        display = snapshot[2]
        source.update(step=display.get("step"), time_s=display.get("time_s"))
        receipt = self._receipt(request_id, origin, "RELOADED", source=source, target={
            "index": revision["index"], **commit, "config_sha256": revision["config_sha256"], "session_id": source["session_id"],
            "manifest_id": manifest["manifest_id"]}, carry={"policy": "unchanged", "render_only": True},
            via="editor" if snapshot[1][1] else "page", timing=dict(timing, total_s=time.monotonic() - started),
            lease={"policy": "kept"})
        startup.context.write(f"scene-reload-{revision['index']:04d}.json", receipt)
        owner.replace(worker, revision)
        startup.manifest = manifest; startup.resources = resources
        self.commit = commit["commit"]; self.deferred = None
        self._append_revision(receipt)
        await self._progress(request_id, "RELOADED", started, stage="render_refresh", completed=None, total=None)
        return receipt

    def same_inputs(self, revision, commit, snapshot):
        """Whether the running worker (built from self.commit) already read everything `revision` at `commit` gives a
        worker and has no physics fault: a new worker would be the same worker."""
        if revision["config_sha256"] != self.startup.owner.revision["config_sha256"] or commit["dirty"] is not False:
            return False
        if self.commit is None or commit["commit"] is None:
            return False
        # Git compares content hashes; the scene file's own content reaches the worker only as the config (config_sha256).
        changed = changed_files(self.startup.config, self.commit, commit["commit"])
        scene = scene_path_in_repo(self.startup.config)
        if changed is None or scene is None or not all(name in (scene, ".gitignore") or worker_unread(name) for name in changed):
            return False
        worker = self.startup.owner.worker
        if getattr(worker, "process", None) is not None and worker.process.poll() is not None:
            return False
        try:
            status = snapshot[1][0].exchange("command", dict(schema="ars.command.v1", request_id=f"same-inputs-{time.monotonic_ns()}",
                                                             generation=snapshot[2].get("generation", 0), name="status", payload={}))
        except (ValueError, OSError, RuntimeError, AttributeError):
            return False
        return status.get("status") == "APPLIED" and (status.get("data") or {}).get("fault") is None

    async def _keep_worker(self, request_id, origin, revision, commit, snapshot, source, started, timing):
        """same_inputs: the running worker stays (no new worker, no carry); the owner moves to `revision`; the session,
        lease and pages stay, and scene_edit resumes playback as after a render-only switch."""
        startup = self.startup; owner = startup.owner
        display = snapshot[2]
        source.update(step=display.get("step"), time_s=display.get("time_s"))
        receipt = self._receipt(request_id, origin, "RELOADED", source=source, target={
            "index": revision["index"], **commit, "config_sha256": revision["config_sha256"], "session_id": source["session_id"],
            "manifest_id": startup.manifest["manifest_id"]}, carry={"policy": "unchanged", "same_inputs": True},
            via="editor" if snapshot[1][1] else "page", timing=dict(timing, total_s=time.monotonic() - started),
            lease={"policy": "kept"})
        startup.context.write(f"scene-reload-{revision['index']:04d}.json", receipt)
        owner.replace(owner.worker, revision)
        self.commit = commit["commit"]; self.deferred = None
        self._append_revision(receipt)
        await self._progress(request_id, "RELOADED", started, stage="same_inputs", completed=None, total=None)
        return receipt

    def reuse_refusal(self, revision, commit):
        """Why the running worker cannot simply reset for `revision` at `commit` (scene_commit), or None."""
        if self.deferred is not None:return "reload:false batch pending"
        if self.commit is None or commit["commit"] is None or commit["dirty"] is not False:
            return "scene checkout not clean or not recorded"
        changed = changed_files(self.startup.config, self.commit, commit["commit"])
        if changed is None or not all(map(worker_unread, changed)):return "worker-read files changed"
        if revision["config_sha256"] != self.startup.owner.revision["config_sha256"]:return "config_sha256 changed"
        worker = self.startup.owner.worker
        if worker.process is None or worker.process.poll() is not None or worker.client is None:return "worker not running"
        return None

    def _holder(self, session_id):
        """The lease holder's connection to the running worker, or None (the editor takes its own lease). A closed one
        (a reply past its socket timeout) holds nothing: the worker dropped its lease when it closed."""
        holder = self.holder()
        return None if holder is None or holder.session_id != session_id or holder.closed else holder

    async def _reset_in_place(self, request_id, origin, revision, commit, source, started, timing):
        """The running worker resets to the committed start state (worker `reset`, history cleared, playback resumed as a
        new worker's would be); the owner moves to `revision`. None when the worker refuses (a physics fault, a lost
        connection): the caller then starts a new worker."""
        startup = self.startup; owner = startup.owner; worker = owner.worker
        async with self.gate:
            holder = self._holder(source["session_id"])
            done = await asyncio.to_thread(self._reset_worker, holder, worker, request_id)
        if done is None:return None
        display, resumed = done
        source.update(step=display.get("step"), time_s=display.get("time_s"))
        receipt = self._receipt(request_id, origin, "RELOADED", source=source, target={
            "index": revision["index"], **commit, "config_sha256": revision["config_sha256"], "session_id": source["session_id"],
            "manifest_id": startup.manifest["manifest_id"]}, carry={"policy": "none", "reset": True},
            via="editor" if holder is None else "page", timing=dict(timing, total_s=time.monotonic() - started),
            lease={"policy": "kept"})
        receipt["resumed"] = resumed
        startup.context.write(f"scene-reload-{revision['index']:04d}.json", receipt)
        owner.replace(worker, revision)
        owner.published_sample = None  # a pre-reset sample carries the same session id; drop it as a new worker would
        self.commit = commit["commit"]
        self._append_revision(receipt)
        await self._progress(request_id, "RELOADED", started, stage="reset", completed=None, total=None)
        return receipt

    @staticmethod
    def _reset_worker(client, worker, request_id):
        """Gate-held: pause+reset through the lease holder's connection (else the editor's own lease), then play again
        if it was playing. (display before the reset, resumed) or None when the worker has a fault or refuses."""
        own = client is None
        try:
            if own:
                client = worker.client
                if client.exchange("acquire").get("status") != "ACQUIRED":return None
            try:
                display = client.exchange("display").get("data") or {}
                playback = display.get("playback") or {}

                def command(name, generation, payload):
                    return client.exchange("command", dict(schema="ars.command.v1", request_id=f"reset-{name}-{request_id}"[:128],
                                                            generation=generation, name=name, payload=payload))
                status = command("status", display.get("generation", 0), {})
                if status.get("status") != "APPLIED" or (status.get("data") or {}).get("fault") is not None:return None
                reset = command("reset", display.get("generation", 0), {"history": "clear"})
                if reset.get("status") != "APPLIED":return None
                resumed = {"playing": False, "speed": None}
                if playback.get("running"):
                    played = command("play", reset["after"]["generation"], {"speed": playback.get("speed", 1.)})
                    resumed = ({"playing": True, "speed": playback.get("speed", 1.)} if played.get("status") == "APPLIED"
                               else {"playing": False, "speed": None, "error": str(played.get("error", played.get("status")))})
                return display, resumed
            finally:
                if own:client.exchange("release")
        except (ValueError, OSError, RuntimeError, AttributeError):
            return None

    def _freeze(self, client, old):
        own = client is None
        if own:
            client = old.client
            acquired = client.exchange("acquire")
            if acquired.get("status") != "ACQUIRED":
                raise ReloadError("CARRY_FAILED", "old worker lease unavailable: " + str(acquired.get("error", acquired.get("status"))))
        resume = (client, own, False, 1., 0)
        try:
            display = client.exchange("display").get("data") or {}
            playback = display.get("playback") or {}
            resume = (client, own, bool(playback.get("running")), playback.get("speed", 1.), display.get("generation", 0))
            exported = client.exchange("carry_export")
            if exported.get("status") != "READY":
                raise ReloadError("CARRY_FAILED", "carry export rejected: " + str(exported.get("error", exported.get("status"))))
            return exported["data"], resume, display
        except Exception:
            self._resume(*resume)
            raise

    @staticmethod
    def _pause(client, old):
        """(resume, display) for a carry-none hand-off: a running old worker is paused (allowed under a physics fault);
        one whose process has exited, or that has no connection, is left alone (nothing to pause or resume)."""
        process = getattr(old, "process", None)
        if old.client is None or (process is not None and process.poll() is not None):
            return (old.client, False, False, 1., 0), {}
        own = client is None
        if own:
            client = old.client
            acquired = client.exchange("acquire")
            if acquired.get("status") != "ACQUIRED":
                raise ReloadError("CARRY_FAILED", "old worker lease unavailable: " + str(acquired.get("error", acquired.get("status"))))
        resume = (client, own, False, 1., 0)
        try:
            display = client.exchange("display").get("data") or {}
            playback = display.get("playback") or {}
            generation = display.get("generation", 0)
            if playback.get("running"):
                paused = client.exchange("command", dict(schema="ars.command.v1", request_id="reload-pause-" + str(time.monotonic_ns()),
                                                         generation=generation, name="pause", payload={}))
                if paused.get("status") != "APPLIED":
                    raise ReloadError("CARRY_FAILED", "pause rejected: " + str(paused.get("error", paused.get("status"))))
                generation = (paused.get("after") or {}).get("generation", generation)
            return (client, own, bool(playback.get("running")), playback.get("speed", 1.), generation), display
        except Exception:
            SceneReloader._resume(*resume)
            raise

    def _hand_off(self, client, old, candidate, request_id, policy, snapshot=None):
        """Gate-held hand-off; build-mode commits supply the snapshot taken before writing. Carry none never exports
        the old worker's state (_pause instead of _freeze), so a physics fault in it cannot fail the reload."""
        carry, resume, display = snapshot if snapshot is not None else (
            self._freeze(client, old) if policy != "none" else (None, *self._pause(client, old)))
        try:
            if policy == "none":return None, resume, display
            generation = (candidate.client.exchange("display").get("data") or {}).get("generation", 0)
            applied = candidate.client.exchange("command", dict(schema="ars.command.v1", request_id=f"reload-{request_id}"[:128],
                                                generation=generation, name="scene_carry", payload={"carry": carry}))
            if applied.get("status") != "APPLIED":
                raise ReloadError("CARRY_FAILED", "scene carry rejected: " + str(applied.get("error", applied.get("status"))))
            return applied["data"], resume, display
        except Exception as exc:
            if snapshot is None:self._resume(*resume)
            raise ReloadError("CARRY_FAILED", f"carry failed: {type(exc).__name__}: {exc}") from exc

    async def _resume_switched(self, worker, resume, lease):
        """Resume through the editor lease or the page's regranted lease after scene_changed."""
        _, own, running, speed, _ = resume
        result = {"playing": False, "speed": None}
        if not running:
            return result
        try:
            if not own and lease["policy"] != "regrant":
                raise ReloadError("RESUME_FAILED", "control lease dropped; playback not resumed")
            deadline = time.monotonic() + RESUME_LEASE_S
            while True:
                async with self.gate:
                    client = worker.client if own else self.holder()
                    if client is not None and client.session_id == worker.ready["session_id"]:
                        if own:
                            acquired = await asyncio.to_thread(client.exchange, "acquire")
                            if acquired.get("status") != "ACQUIRED":
                                raise ReloadError("RESUME_FAILED", "resume lease unavailable: " + str(acquired.get("error", acquired.get("status"))))
                        display = await asyncio.to_thread(client.exchange, "display")
                        played = await asyncio.to_thread(client.exchange, "command",
                            dict(schema="ars.command.v1", request_id="reload-resume-" + str(time.monotonic_ns()),
                                 generation=display["data"]["generation"], name="play", payload={"speed": speed}))
                        if played.get("status") != "APPLIED":
                            raise ReloadError("RESUME_FAILED", "play rejected: " + str(played.get("error", played.get("status"))))
                        return {"playing": True, "speed": speed}
                if time.monotonic() >= deadline:
                    raise ReloadError("RESUME_FAILED", "regrant lease unavailable; playback not resumed")
                await asyncio.sleep(.1)
        except Exception as exc:
            result["error"] = str(exc)
            return result

    @staticmethod
    def _resume(client, own, running, speed, generation):
        """After a failed hand-off: the old worker plays again if it was playing; an editor-held lease is released."""
        try:
            if running:
                client.exchange("command", dict(schema="ars.command.v1", request_id="reload-resume-" + str(time.monotonic_ns()),
                                                generation=generation, name="play", payload={"speed": speed}))
            if own:
                client.exchange("release")
        except Exception:
            pass

    @staticmethod
    def _close_candidate(candidate):
        try:
            if candidate.client is not None:
                candidate.client.exchange("acquire")
        except Exception:
            pass
        candidate.close()

    async def _retire(self, old, index):
        """Graceful stop of the replaced worker once its pages have let go of the lease.

        Pages reconnect on scene_changed, which drops their old connections and so the lease. A page that
        does not (an older frontend) is disconnected after RETIRE_LEASE_S so the worker can still stop cleanly."""
        async def acquire(seconds):
            deadline = time.monotonic() + seconds; status = None
            while time.monotonic() < deadline:
                try:
                    status = (await asyncio.to_thread(old.client.exchange, "acquire")).get("status")
                except Exception as exc:
                    return f"{type(exc).__name__}: {exc}"
                if status == "ACQUIRED":
                    return status
                await asyncio.sleep(.1)
            return status
        acquired = await acquire(RETIRE_LEASE_S); dropped = 0
        if acquired != "ACQUIRED":
            dropped = await self.drop(old.ready["session_id"])
            acquired = await acquire(5.)
        closed = await asyncio.to_thread(old.close)
        self.startup.context.write(f"scene-retire-{index:04d}.json", dict(schema="ars.scene-retire.v1", session_id=old.ready["session_id"],
                                   lease=acquired, pages_dropped=dropped, **closed))

    def _append_revision(self, receipt):
        line = json.dumps({"index": receipt["to"]["index"], "commit": receipt["to"]["commit"], "dirty": receipt["to"]["dirty"],
                           "config_sha256": receipt["to"]["config_sha256"], "session_id": receipt["to"]["session_id"],
                           "reason": "reload", "request_id": receipt["request_id"],
                           "receipt": f"scene-reload-{receipt['to']['index']:04d}.json"}, sort_keys=True)
        with (Path(self.startup.context.path) / "scene-revisions.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def _receipt(self, request_id, origin, status, *, source=None, target=None, carry=None, via=None, timing=None, stages=None, error=None,
                 lease=None):
        # via: whose old-worker connection exported the state ("page": the lease holder's, "editor": its own).
        # lease: {policy: drop} or {policy: regrant, client_id} after a switch, {policy: kept} when the worker stayed
        # (render-only switch, reset in place); null when nothing switched.
        return {"schema": RELOAD_RECEIPT_SCHEMA, "request_id": request_id, "origin": origin, "status": status,
                "from": source, "to": target, "carry": carry, "via": via, "lease": lease, "timing": timing or {},
                "candidate_stages": stages or [], "resumed": {"playing": False, "speed": None}, "error": error}

    async def close(self):
        """Wait for a running reload and the background retirements (editor shutdown)."""
        if self.task is not None and not self.task.done():
            await asyncio.gather(self.task, return_exceptions=True)
        if self.retiring:
            await asyncio.gather(*list(self.retiring), return_exceptions=True)
