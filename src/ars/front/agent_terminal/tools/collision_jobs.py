"""Fitted collision in the background (ars_scene_add_object; a mixin of SceneTools: needs `_build`, `_repo`,
`_check_summary`, `_discard`, `bridge` and `scene_gate`).

A mesh or import object with the default fitted collision (pack._collision: CoACD and the fit loop; L2b's sofa meshes
took 165 s and 419 s on a reference laptop) whose fit is not built within FIT_WAIT_S is added with one convex hull as its
collision. Its visual meshes are final, so renders do not change. The fit goes on as its own build (`ars assets pack`,
cached in .agent/build/ and by mesh content in the convex cache) outside the scene gate and the line lock. When it
ends, one commit replaces the hull with the fitted pieces: only the collision geoms, their mesh files and their sidecar
keys change; the agent's later edits of the hull geom (attributes and their evidence) carry over to every piece, a
total mass as the density that gives it. An object replaced, re-added or removed meanwhile keeps its new state. The
adding session reads the outcome in its next tool reply (FIT_FIELD). Tools that read the running scene and the checks
(core.FIT_TOOLS), merges, line ends, session ends and the driver (ars.base.process.pending_commits: trials, replays,
the seal gate) wait for the fits of their scene first."""
import asyncio
import contextvars
import json
import os
from pathlib import Path
import re
import shutil
import time
import uuid
import xml.etree.ElementTree as ET

from ars.app.runtime.reload import scene_gate
from ars.base.process import pending_commits

from ..session.common import CALL_ACCESS, ToolError
from ..session.session_log import CALL_RECORD
from .scene_line import line_write_lock
from .scene_preflight import contract_refusal

FIT_WAIT_S = 5.0  # a fit ready by then (a convex-cache hit) is added at once, with no hull and no second commit
FIT_FIELD = 'fitted_collision'
PENDING = 'one convex hull until the fitted collision is committed (minutes); live-scene tools, checks and merges wait for it'
FAILED = 'the object keeps its one-hull collision'


def fitted(spec):
    """Whether `spec` asks for the fitted collision (a mesh or import with collision coacd, the default, and no given pieces)."""
    return (isinstance(spec, dict) and spec.get('kind') in ('mesh', 'import') and spec.get('collision', 'coacd') == 'coacd'
            and spec.get('pieces') is None)


def _line(line):
    return None if line is None else str(Path(line).resolve())


def _colliders(document, name):
    """[(parent, element)] of the collision geoms and of their mesh assets (named <name>_col_<k> by the pack)."""
    pattern = re.compile(re.escape(name) + r'_col_\d+\Z')
    found = {'geom': [], 'mesh': []}
    for parent in document.iter():
        for child in parent:
            if child.tag in found and pattern.match(child.get('name') or ''):
                found[child.tag].append((parent, child))
    return found['geom'], found['mesh']


def _mesh_file(document, xml_path, mesh):
    compiler = document.find('compiler')
    meshdir = compiler.get('meshdir', '') if compiler is not None else ''
    return Path(xml_path).parent / meshdir / mesh.get('file')


def _replace(old, new):
    """Put the `new` elements where the first `old` one was, removing all `old` ones."""
    parent, first = old[0]
    index = list(parent).index(first)
    for owner, element in old:
        owner.remove(element)
    for offset, element in enumerate(new):
        parent.insert(index + offset, element)


def _density(files, mass):
    """The density (as pack._add_colliders writes it) that gives the pieces in `files` the total `mass`."""
    import trimesh
    volume = sum(abs(trimesh.load(str(f), force='mesh', process=True).volume) for f in files)
    return '%g' % (float(mass) / volume) if volume > 0 else None


def swap(root, name, item, hull, fit):
    """Replace the hull collision of the committed object `item` with the fitted pieces, in the working tree of the scene
    repository at `root`. hull, fit: (build out dir, entry) of the two builds. Returns the number of pieces, or None when
    the object no longer carries the hull build's collision (replaced or edited into another model meanwhile)."""
    root = Path(root)
    if item.get('source_root') not in ('.', './', ''):
        return None
    entry = json.loads((root / item['pack']).read_text(encoding='utf-8'))['entry']
    path = root / entry
    if entry != hull[1] or entry != fit[1] or not path.is_file():
        return None
    tree = ET.parse(path, ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    document = tree.getroot()
    geoms, meshes = _colliders(document, name)
    hull_path, fit_path = Path(hull[0]) / entry, Path(fit[0]) / entry
    hull_document, fit_document = ET.parse(hull_path).getroot(), ET.parse(fit_path).getroot()
    hull_geoms, hull_meshes = _colliders(hull_document, name)
    fit_geoms, fit_meshes = _colliders(fit_document, name)
    if not (len(geoms) == len(meshes) == len(hull_geoms) == len(hull_meshes) == 1) or not fit_geoms:
        return None
    old_file = _mesh_file(document, path, meshes[0][1])
    if not old_file.is_file() or old_file.read_bytes() != _mesh_file(hull_document, hull_path, hull_meshes[0][1]).read_bytes():
        return None
    # Attributes the agent set on the hull geom since (ars_scene_set_params) carry over to every fitted piece; a mass is
    # the object's total, so the pieces get the density that gives it over their volumes (pack._add_colliders).
    edits = {k: v for k, v in geoms[0][1].attrib.items() if k not in ('name', 'mesh') and hull_geoms[0][1].get(k) != v}
    density = None
    if 'mass' in edits:
        density = _density([_mesh_file(fit_document, fit_path, m) for _, m in fit_meshes], edits.pop('mass'))
        if density is None:
            return None
        edits['density'] = density
    for _, geom in fit_geoms:
        geom.attrib.pop('mass', None)
        geom.attrib.update(edits)
    old_file.unlink()
    for _, mesh in fit_meshes:
        target = _mesh_file(document, path, mesh)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_mesh_file(fit_document, fit_path, mesh), target)
    _replace(geoms, [g for _, g in fit_geoms])
    _replace(meshes, [m for _, m in fit_meshes])
    path.write_bytes(ET.tostring(document, encoding='unicode').encode('utf-8') + b'\n')
    sidecars = [p / 'evidence' / f'{name}.json' for p in (root, Path(fit[0]), Path(hull[0]))]
    _swap_sidecar(*sidecars, name, geoms[0][1].get('name'), [g.get('name') for _, g in fit_geoms], density)
    return len(fit_geoms)


def _params(path):
    side = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None
    return side, (side.get('params') if isinstance(side, dict) else None)


def _swap_sidecar(path, fitted_path, hull_path, name, hull_geom, pieces, density):
    """The sidecar's collision keys follow the pieces (the fit build's entries); an entry of the hull geom the agent
    added or changed since the hull build (set_params, write_evidence) is carried to every piece, a mass entry as the
    pieces' density. The other keys and the agent's other evidence stay."""
    side, params = _params(path)
    if not isinstance(params, dict):
        return
    hull_params = _params(hull_path)[1] or {}
    pattern = re.compile(re.escape(name) + r'_col_\d+\.')
    kept = {k: v for k, v in params.items() if not pattern.match(k)}
    kept.update({k: v for k, v in (_params(fitted_path)[1] or {}).items() if pattern.match(k)})
    for key, entry in params.items():
        if not key.startswith(f'{hull_geom}.') or hull_params.get(key) == entry:
            continue
        attr = key[len(hull_geom) + 1:]
        if attr == 'mass' and density is not None:
            attr, entry = 'density', ({**entry, 'value': density} if isinstance(entry, dict) and 'value' in entry else entry)
        for piece in pieces:
            kept[f'{piece}.{attr}'] = entry
    for key in [f'{piece}.density' for piece in pieces] if density is not None else []:
        if isinstance(kept.get(key), dict) and 'value' in kept[key]:
            kept[key] = {**kept[key], 'value': density}
    side['params'] = kept
    path.write_bytes((json.dumps(side, indent=2, sort_keys=True) + '\n').encode())


class CollisionJobs:
    """self.collision_jobs: (scene root, name) -> job {name, repo, line, session, spec, hull, build, task, state, ...};
    self.fit_builds: the background fit builds {task: (session, line)}, the unused ones included (a failed add's)."""

    @property
    def collision_jobs(self):
        return self.__dict__.setdefault('_collision_jobs', {})

    @property
    def fit_builds(self):
        return self.__dict__.setdefault('_fit_builds', {})

    def _fit_slots(self):
        """Bounded concurrency pool scaled to available CPU cores (or ARS_FIT_CONCURRENCY override) so adding many
        objects concurrently uses cores without thrashing or blocking scene writes."""
        sem = self.__dict__.get('_fit_semaphore')
        if sem is None:
            from ars.world.assets.collision.convex_cache import fit_concurrency
            limit = fit_concurrency()
            sem = asyncio.Semaphore(limit)
            self.__dict__['_fit_semaphore'] = sem
            self.__dict__['_fit_limit'] = limit
        return sem

    def _background(self, coroutine, root=None):
        """A task outside the calling tool's context: it holds no gate, records into no call and outlives the call.
        `root`: the scene repository it may commit to (pending_commits)."""
        def run():
            scene_gate._HELD.set(())
            CALL_RECORD.set(None)
            return asyncio.get_running_loop().create_task(coroutine)
        task = contextvars.copy_context().run(run)
        if root is not None:
            pending_commits.track(root, task)
        return task

    async def object_builds(self, repo, objects, found, *, single):
        """(builds, fits) of an add's objects {name, spec}, built and checked together (CPU subprocesses; found: their
        _preflight answers). A batch reports every failure; `single` raises its failure as it is."""
        slots = asyncio.Semaphore(os.cpu_count() or 1)

        async def check(row, checked):
            async with slots:
                build, fit = await self._object_build(repo, row['name'], row['spec'], checked)
            if not build[1].get('ok'):
                raise contract_refusal(self._check_summary(build[1]))
            return build, fit
        if single:
            done = [await check(objects[0], found[0])]
        else:
            done = await asyncio.gather(*map(check, objects, found), return_exceptions=True)
            if errors := [f"{row['name']}: {error}" for row, error in zip(objects, done) if isinstance(error, Exception)]:
                raise ToolError('\n'.join(errors), 'structure')
        return [build for build, _ in done], [fit for _, fit in done]

    async def _object_build(self, repo, name, spec, checked):
        """((out, result, inputs), fit): the build to commit now and, when that is the hull stand-in, the pending fit."""
        if not fitted(spec):
            return await self._build(repo, name, spec, checked), None
        access = CALL_ACCESS.get()
        session, line = getattr(access, 'session', None), _line(on_line_of(access))
        async def _bounded_build():
            from ars.world.assets.collision.convex_cache import async_host_fit_slot
            sem = self._fit_slots()
            async with sem:
                async with async_host_fit_slot(self.__dict__.get('_fit_limit')):
                    return await self._build(repo, name, spec, checked)
        build = self._background(_bounded_build())
        # Tracked until it ends, used or not (an add that fails later leaves it building into the build cache): session
        # and line ends wait for it, so no build writes into a removed worktree.
        self.fit_builds[build] = (session, line)
        build.add_done_callback(lambda task: (self.fit_builds.pop(task, None), task.cancelled() or task.exception()))
        done, _ = await asyncio.wait({build}, timeout=FIT_WAIT_S)
        if done:
            return build.result(), None
        hull = await self._build(repo, name, dict(spec, collision='hull'), checked)
        return hull, dict(name=name, repo=repo, line=line, spec=spec, build=build, hull=(hull[0], hull[1].get('entry')),
                          session=session)

    def fits_supersede(self, repo, names):
        """In a write that adds or replaces `names` (under the scene gate or line lock, which a fit commit takes too):
        the running fits of earlier adds of these names never commit."""
        root = str(Path(repo.root).resolve())
        for name in names:
            if (older := self.collision_jobs.pop((root, name), None)) is not None:
                older['superseded'] = True

    def fits_start(self, repo, fits):
        """After the add committed: each pending fit commits its pieces when built. Returns {name: PENDING} or {}."""
        root = str(Path(repo.root).resolve())
        pending = {}
        for fit in fits:
            if fit is None:
                continue
            fit.update(state='fitting', started=time.monotonic(), told=False, superseded=False)
            fit['task'] = self._background(self._fit(fit), repo.root)
            self.collision_jobs[(root, fit['name'])] = fit
            pending[fit['name']] = PENDING
        return pending

    async def _fit(self, job):
        try:
            out, result, _ = await job['build']
            if not result.get('ok'):
                check = result.get('check') or result
                raise ToolError('the fitted build fails the asset contract: ' + json.dumps(check.get('errors'))[:400])
            pieces = None if job['superseded'] else await self._fit_commit(job, out, result['entry'])
            job.update(state='fitted' if pieces else 'superseded', pieces=pieces)
        except asyncio.CancelledError:
            job['state'] = 'cancelled'
            raise
        except Exception as exc:  # the object keeps its hull; the session is told
            job.update(state='failed', error=f'{type(exc).__name__}: {exc}'[:600])
        finally:
            job['seconds'] = round(time.monotonic() - job['started'], 1)

    async def _fit_commit(self, job, out, entry):
        repo, name = job['repo'], job['name']
        subject = f'ars: fitted collision of {name}'
        request = 'agent-' + uuid.uuid4().hex[:24]

        def commit():
            with repo.lock():
                repo.require_clean()
                item = next((o for o in repo.scene().get('objects') or [] if o.get('name') == name), None)
                if item is None or job['superseded']:
                    return None, None, None
                base = repo.head()
                try:
                    pieces = swap(repo.root, name, item, job['hull'], (out, entry))
                    made = pieces and repo.commit(subject, {'ARS-Tool': 'ars_scene_add_object', 'ARS-Request': request,
                                                            **({'ARS-Line': 'worker'} if job['line'] else {})})
                except BaseException:
                    self._discard(repo)
                    raise
                return pieces, made, base
        if job['line'] is not None:  # a worker line: its write lock, then the headless compile as line writes do
            async with line_write_lock(repo.root):
                pieces, made, _ = await asyncio.to_thread(commit)
                if made:
                    from .line_sim import compile_line
                    try:
                        await asyncio.to_thread(compile_line, repo)
                    except Exception as exc:
                        await asyncio.to_thread(repo.revert, made['commit'], f'HEADLESS_COMPILE_FAILED: {exc}',
                                                {'ARS-Tool': 'ars_scene_add_object', 'ARS-Request': request})
                        raise
                    from ars.base.process.stability import StabilityWatch
                    await asyncio.to_thread(StabilityWatch.for_repo(repo).changed)
            return pieces
        async with self.scene_gate().exclusive():  # the main scene: deferred like a reload:false write
            pieces, made, base = await asyncio.to_thread(commit)
            if not made:
                return pieces
            reloader = getattr(getattr(self.bridge, 'startup', None), 'reloader', None)
            if reloader is not None:
                batch = reloader.deferred or {'base': getattr(reloader, 'commit', None) or base, 'commits': []}
                batch['commits'].append(made['commit'])
                batch['head'] = made['commit']
                reloader.deferred = batch
            await asyncio.to_thread(repo.record_event, {
                'kind': 'edit', 'base': base, 'rationale': subject, 'commit': made['commit'], 'tree': made['tree'],
                'tool': 'ars_scene_add_object', 'request_id': request, 'status': 'ok',
                'gate': {'reload': 'deferred', 'request_id': request}}, made['patch'])
            return pieces

    def _fits(self, *, line=..., session=None):
        line = line if line is ... else _line(line)
        return [job for job in self.collision_jobs.values() if not job['task'].done()
                and (line is ... or job['line'] == line) and (session is None or job['session'] == session)]

    async def collision_wait(self, line=..., *, session=None, builds=False):
        """Wait for the running fits of a scene (line: a worker line's path, None the main scene, ... every scene) or
        of one session; `builds` also for their unused fit builds (before the session or line ends). A RUNNING answer
        of the waiting call says which fits it waits for."""
        jobs = self._fits(line=line, session=session)
        key = line if line is ... else _line(line)
        tasks = [job['task'] for job in jobs] + ([t for t, (s, l) in list(self.fit_builds.items())
                                                  if (key is ... or l == key) and (session is None or s == session)]
                                                 if builds else [])
        if not tasks:
            return
        from ..session.common import CALL_RUN
        run = CALL_RUN.get()
        if isinstance(run, dict) and jobs:
            run['progress'] = lambda: {FIT_FIELD: {j['name']: f"fitting for {time.monotonic() - j['started']:.0f} s"
                                                   for j in jobs if not j['task'].done()}}
        await asyncio.gather(*(asyncio.shield(task) for task in tasks), return_exceptions=True)

    async def fits_settled(self, line, *, main=False, builds=False):
        """Wait for the fits of a worker `line` (a path; None: none) and with `main` of the main scene; `builds` also
        for the line's unused fit builds: before a merge (main and line), a line's result and its removal (builds)."""
        if main:
            await self.collision_wait(None)
        if line:
            await self.collision_wait(str(line), builds=builds)

    def collision_attach(self, session, result):
        """`result` with the ended fits of `session` the session was not told about yet."""
        if not isinstance(result, dict):
            return result
        told = {}
        for job in self.collision_jobs.values():
            if job['session'] != session or job['told'] or not job['task'].done() or job['state'] in ('superseded', 'cancelled'):
                continue
            job['told'] = True
            told[job['name']] = (dict(state='fitted', pieces=job['pieces'], seconds=job['seconds']) if job['state'] == 'fitted'
                                 else dict(state='failed', error=job.get('error'), note=FAILED))
        return {**result, FIT_FIELD: {**(result.get(FIT_FIELD) or {}), **told}} if told else result


def on_line_of(access):
    return None if access is None else access.line
