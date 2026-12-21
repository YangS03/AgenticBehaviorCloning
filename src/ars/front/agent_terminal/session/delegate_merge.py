"""Merge helpers of session/delegate.py (ars_delegate_merge, ars_line_sync): the resolve argument, the refusal
that names the next step, the problems of a physical merge preview, and the previews prepared when a worker ends."""
import asyncio

from .common import ToolError


def _validate_resolve(resolve):
    if resolve is None:
        return None
    if not isinstance(resolve, dict) or not all(isinstance(k, str) and v in ('mine', 'theirs') for k, v in resolve.items()):
        raise ToolError("resolve must map entity/path strings to 'mine' or 'theirs'")
    return dict(resolve)


def _merge_failed(worker_id, detail):
    return ToolError(f"{detail}. Worker {worker_id!r} is not merged and its line is kept; other workers can still be "
                     "merged. Next: ars_delegate_merge again with resolve={entity: mine|theirs} for the names above, or "
                     "continue the worker (ars_delegate(worker_id=..., brief=...)) to ars_line_sync and fix its line, "
                     "then merge again.", 'structure')


def _physical_findings(physical):
    """The problems a physical merge preview (line_sim.physical_delta) reports, as comparable keys; empty when ok."""
    if not physical or physical.get('ok', True):
        return set()
    keys = {('penetration', tuple(r.get('geoms', ()))) for r in physical.get('new_penetrations', ())}
    keys |= {('lost support', r.get('part')) for r in physical.get('lost_support', ())}
    keys |= {('settle drift', r.get('body')) for r in physical.get('new_settle_drift', ())}
    keys |= {(k,) for k in ('nan', 'compile_error') if physical.get(k)}
    return keys or {('not ok',)}


class PreparedPreviews:
    """Delegations' merge previews computed in the background when a worker ends (merge takes one while HEAD and
    the line are still its own), and the physical preview of a merge."""

    def _prepare_preview(self, record):
        """Start the merge preview (resolve none) of an ended worker's line in the background: the coordinator's
        ars_delegate_merge preview takes it while HEAD, the line and the request are still its own (_prepared)."""
        if record.get('merged') or not record.get('branch') or record.get('_branch_deleted'):
            return
        if record.get('_prepared') is not None:
            record['_prepared'].cancel()
        record['_prepared_at'] = None  # (HEAD, line) it previews, once read
        record['_prepared'] = asyncio.create_task(self._prepared_preview(record))

    async def _prepared_preview(self, record):
        """{preview, physical} against the HEAD of now, or None (failed, or HEAD moved during the physical preview)."""
        try:
            tools = self.service.tools
            if hasattr(tools, 'fits_settled'):  # as merge(): a fit commit would move HEAD
                await tools.fits_settled(record.get('line'), main=True)
            main_repo = self._main_repo()
            record['_prepared_at'] = tuple((await asyncio.to_thread(main_repo.git, 'rev-parse', 'HEAD', record['branch'])).split())
            preview = await asyncio.to_thread(main_repo.merge_preview, record['branch'], scope=record.get('scope'),
                                              base=record.get('reapply_base'))
            physical = None
            if not preview.get('nothing_to_merge'):
                physical = await self._physical_preview(main_repo, preview, record)
                if await asyncio.to_thread(main_repo.head) != preview['mine']:
                    return None
            return dict(preview=preview, physical=physical)
        except Exception:  # noqa: BLE001 - no prepared preview: the merge previews as before
            return None

    async def _take_prepared(self, record, main_repo):
        """The prepared preview of `record` if it is the preview a merge (resolve none) would compute now, else None.
        A preparation still running is waited for only while HEAD and the line are still the ones it started on."""
        task = record.get('_prepared')
        if task is None or task.cancelled() or not hasattr(main_repo, 'git'):
            return None
        mine, theirs = (await asyncio.to_thread(main_repo.git, 'rev-parse', 'HEAD', record['branch'])).split()
        if not task.done() and (record.get('_prepared_at') or (mine, theirs)) != (mine, theirs):
            return None
        try:
            ready = await asyncio.shield(task)
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                raise
            return None  # replaced by a newer preparation
        if ready is None:
            return None
        preview = ready['preview']
        request = dict(resolve={}, scope=record.get('scope'), base=record.get('reapply_base'))
        if (preview['mine'], preview['theirs'], preview.get('request')) != (mine, theirs, request):
            return None
        return ready

    async def _physical_preview(self, main_repo, preview, record):
        """In-process plain-MuJoCo delta preview (new penetrations, lost support, settle drift vs main HEAD)."""
        if preview.get('errors') or not getattr(main_repo, 'scene_json', None) or not main_repo.scene_json.is_file():
            return None
        from ..tools.line_sim import physical_delta
        try:
            return await asyncio.to_thread(physical_delta, main_repo, preview['tree'], diff=preview.get('diff'))
        except Exception as exc:
            return dict(ok=False, compile_error=f'{type(exc).__name__}: {exc}',
                        new_penetrations=[], lost_support=[], new_settle_drift=[])
