"""Scene tools on a delegated worker's line (Access.line: the worker's git worktree of the scene repository) and the
coordinator's merge of a line. A mixin of SceneTools: needs its `bridge`, `_main_repo`, `_discard`, `_write_result`,
`scene_gate` and `flush_scene`. Line writes commit and compile headless (line_sim.compile_line); no live reload."""
import asyncio
import hashlib
import os
from pathlib import Path
import uuid

from ..session.common import CALL_ACCESS, ToolError


class MergeReverted(ToolError):
    """The merge commit was made but the live reload refused it, so a new commit reverted it."""
    def __init__(self, text, commit, reverted_by):
        super().__init__(text, 'structure')
        self.commit, self.reverted_by = commit, reverted_by
from ..session.session_log import CALL_RECORD


# Line root -> the lock its scene writes and ars_line_sync hold (one at a time per line); dropped with the worktree.
LINE_WRITE_LOCKS = {}


def line_write_lock(root):
    return LINE_WRITE_LOCKS.setdefault(str(Path(root).resolve()), asyncio.Lock())


def on_line():
    """The calling session's line worktree path, or None (not a line worker)."""
    access = CALL_ACCESS.get()
    return None if access is None else access.line


class SceneLineTools:
    def _line_repo(self):
        from ars.base.project.scene_repo import SceneRepo, SceneRepoError
        main_config = getattr(getattr(self.bridge, 'startup', None), 'config', None)
        scene_name = Path(main_config).name if main_config else 'scene.json'
        try:
            return SceneRepo.open(Path(on_line()) / scene_name)
        except SceneRepoError as exc:
            raise ToolError(f'SCENE_REPO: {exc}') from None

    @staticmethod
    def _agent_used_bytes(root, *, exclude=None):
        """Total file bytes under `.agent/`, excluding linked worker worktrees (`.agent/lines/`) and optional `exclude`."""
        root = Path(root)
        excl = Path(exclude) if exclude is not None else None
        total = 0
        for dirpath, dirnames, filenames in os.walk(root):
            cur = Path(dirpath)
            if cur == root and 'lines' in dirnames:
                dirnames.remove('lines')
            if excl is not None and cur.is_relative_to(excl):
                dirnames.clear()
                continue
            for fn in filenames:
                p = cur / fn
                if excl is not None and p.is_relative_to(excl):
                    continue
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        return total

    async def _line_scene_write(self, tool, prepare, apply, subject, *, unchanged_ok=False, checked=None):
        """Scene write on a worker's isolated Git line: commit under per-worktree lock + headless MuJoCo compile.
        No live editor reload, no SceneGate, no expected_head, no .recon trajectory entry. A line's writes run one at a
        time: `prepare` builds on the HEAD it reads, so overlapping writes would commit a stale scene.json over each
        other (T31: an add during a 90 s cloth import dropped seven objects)."""
        repo = self._repo()
        async with line_write_lock(repo.root):
            return await self._line_scene_write_locked(repo, tool, prepare, apply, subject,
                                                       unchanged_ok=unchanged_ok, checked=checked)

    async def _line_scene_write_locked(self, repo, tool, prepare, apply, subject, *, unchanged_ok, checked):
        from ars.base.project.scene_repo import SceneRepoError
        from .line_sim import compile_line
        try:
            await asyncio.to_thread(repo.require_clean)
        except SceneRepoError as exc:
            raise ToolError(str(exc)) from None
        base = await asyncio.to_thread(repo.head)
        if base is None:
            raise ToolError('line repository has no commit yet')
        context = await prepare(repo)
        request = uuid.uuid4().hex[:12]

        def commit_it():
            with repo.lock():
                if repo.head() != base:  # the line moved while this write was prepared (not through this lock)
                    raise ToolError(f'the line HEAD moved from {base[:12]} while this write was prepared; nothing was '
                                    'written. Retry the call')
                try:
                    apply(repo, context)
                    return repo.commit(subject, {'ARS-Tool': tool, 'ARS-Request': request, 'ARS-Line': 'worker'})
                except BaseException:
                    self._discard(repo)
                    raise

        try:
            made = await asyncio.to_thread(commit_it)
        except SceneRepoError as exc:
            raise ToolError(str(exc), 'structure') from None
        if made is None:
            if unchanged_ok:
                return dict(status='UNCHANGED', commit=base, parent=base, request_id=request,
                            lease=dict(policy='line', state='line'))
            raise ToolError('the edit changes nothing')
        # Headless MuJoCo compile on the committed line (reverts on failure, just like a failed main reload).
        try:
            await asyncio.to_thread(compile_line, repo)
        except Exception as exc:
            reason = f'HEADLESS_COMPILE_FAILED: {type(exc).__name__}: {exc}'
            await asyncio.to_thread(repo.revert, made['commit'], reason, {'ARS-Tool': tool, 'ARS-Request': request})
            raise ToolError(f'line headless compile failed (commit {made["commit"][:12]} reverted): {exc}', 'structure') from None
        from ars.base.process.stability import StabilityWatch
        await asyncio.to_thread(StabilityWatch.for_repo(repo).changed)
        config_sha = hashlib.sha256(repo.scene_json.read_bytes()).hexdigest()
        receipt = {'status': 'COMMITTED', 'to': {'commit': made['commit'], 'config_sha256': config_sha},
                   'lease': {'policy': 'line'}}
        record = CALL_RECORD.get()
        if record is not None:
            record['receipts'].append(receipt)
        return dict(self._write_result(made, base, request, receipt, dict(policy='line', state='line')),
                    **({'checked': checked(context) if callable(checked) else checked} if checked else {}))

    async def merge_and_reload(self, worker_id, branch, *, resolve=None, scope=None,
                               expected_parent=None, expected_tree=None, base=None, preview=None):
        """Accept a worker line merge onto main: flush pending edits, commit-tree + fast-forward, record one
        .recon trajectory event, and reload the live editor once (reverting the merge commit if reload fails)."""
        from ars.base.project.scene_repo import SceneRepoError
        repo = self._main_repo()
        reloader = getattr(getattr(self.bridge, 'startup', None), 'reloader', None)
        gate = self.scene_gate()
        # Flush any deferred parent edits first so HEAD matches the running revision before merging.
        if reloader is not None and getattr(reloader, 'deferred', None):
            await self.flush_scene('ars_delegate_merge')
        request = uuid.uuid4().hex[:12]
        async with gate.hold(True):
            startup = getattr(self.bridge, 'startup', None)
            owner = getattr(startup, 'owner', None)
            # The reloader compares this with the revision it runs now (the one before the merge), like scene writes do;
            # the merged scene.json's own hash never matched it (T29: every accept was STALE_REVISION).
            running_sha = (getattr(owner, 'revision', None) or {}).get('config_sha256')
            try:
                made = await asyncio.to_thread(
                    repo.merge_commit, branch,
                    subject=f'Merge worker line {worker_id} ({branch})',
                    trailers={'ARS-Tool': 'ars_delegate_merge', 'ARS-Worker': worker_id, 'ARS-Line': branch, 'ARS-Request': request},
                    resolve=resolve, scope=scope, expected_parent=expected_parent, expected_tree=expected_tree, base=base,
                    preview=preview)
            except SceneRepoError as exc:
                raise ToolError(str(exc), 'structure') from None
            if not made.get('committed', True):
                return dict(made, reload={'status': 'NONE'})
            # Settle-bake newly merged free-body objects onto their supports before reloading.
            def _bake_merged():
                diff = (made.get('preview') or {}).get('diff') or {}
                merged_names = sorted({r['name'] for k in ('added', 'moved', 'changed')
                                       for r in (diff.get(k) or ()) if isinstance(r, dict) and r.get('name')})
                if not merged_names:
                    return None
                from .line_sim import apply_settle
                with repo.lock():
                    try:
                        report = apply_settle(repo.scene_json, merged_names)
                    except Exception:
                        return None
                    if not report.get('settled'):
                        return None
                    repo.git('add', repo.scene_name)
                    repo.git('commit', '-q', '--amend', '--no-edit', '--no-verify', env=repo._author_env())
                    new_head = repo.head()
                    new_tree = repo.git('rev-parse', 'HEAD^{tree}')
                    new_patch = repo.git('diff', '--full-index', made['parent'], new_head, binary=True)
                    return new_head, new_tree, new_patch, report['settled']
            baked = await asyncio.to_thread(_bake_merged)
            if baked is not None:
                made['commit'], made['tree'], made['patch'], made['settled'] = baked
            event = {'kind': 'edit', 'base': made['parent'], 'rationale': f'Merge worker {worker_id}',
                     'commit': made['commit'], 'tree': made['tree'], 'tool': 'ars_delegate_merge',
                     'request_id': request, 'worker_id': worker_id, 'second_parent': made['second_parent']}
            if reloader is None or getattr(getattr(self.bridge, 'startup', None), 'status', None) != 'READY':
                await asyncio.to_thread(repo.record_event, {**event, 'status': 'ok', 'gate': {'reload': 'none', 'request_id': request}},
                                        made['patch'])
                return dict(made, reload={'status': 'NONE'})
            snapshot = None
            try:
                receipt = await reloader.reload(request, {'carry': 'unchanged', 'expected_config_sha256': running_sha},
                                                origin='agent', snapshot=snapshot, render_only=False)
            except Exception as exc:
                receipt = {'status': 'FAILED', 'error': {'code': 'RELOAD_FAILED', 'message': f'{type(exc).__name__}: {exc}'}}
            record = CALL_RECORD.get()
            if record is not None:
                record['receipts'].append(receipt)
            if receipt.get('status') != 'RELOADED':
                error = receipt.get('error') or {}
                # Revert merge commit with -m 1 (keep main parent 1) on failed reload.
                def revert_merge():
                    with repo.lock():
                        repo.git('revert', '-m', '1', '--no-edit', '--no-commit', made['commit'])
                        msg = (f"Revert merge {made['commit'][:12]}: {error.get('code')}: {str(error.get('message') or '')[:140]}\n\n"
                               f"ARS-Reverts: {made['commit']}\nARS-Gate: rejected\nARS-Tool: ars_delegate_merge\n")
                        repo.git('commit', '-q', '--no-verify', '-F', '-', stdin=msg, env=repo._author_env())
                        return repo.head()
                reverted = await asyncio.to_thread(revert_merge)
                if getattr(reloader, 'commit', None) == made['parent']:  # as scene writes: the revert runs the same tree
                    reloader.commit = reverted
                await asyncio.to_thread(repo.record_event, {**event, 'status': 'rejected', 'reverted_by': reverted,
                                                            'gate': {'reload': receipt.get('status'), 'request_id': request}},
                                        made['patch'])
                raise MergeReverted(f"merge reload failed ({error.get('code')}: {error.get('message')}); merge {made['commit'][:12]} "
                                    f"reverted by {reverted[:12]}", made['commit'], reverted)
            reloader.commit = made['commit']
            await asyncio.to_thread(repo.record_event, {**event, 'status': 'ok',
                                                        'gate': {'reload': receipt.get('status'), 'request_id': request}},
                                    made['patch'])
            return dict(made, reload=receipt)
