"""The fitted collision of an added mesh object in the background (tools/collision_jobs.py): the add commits one hull
without holding the scene gate during the fit, the fit swaps in later (edits kept), a convex-cache hit is added at once,
live-scene tools, the driver, merges and session ends wait for the fit, edits of the hull carry over, and a failed,
replaced or orphaned fit is handled."""
import asyncio
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from ars.front.agent_terminal.tools import collision_jobs, scene as scene_tools
from ars.world.assets.collision import fidelity

import test_agent_scene_tools as scene_tests
from test_agent_scene_tools import git, in_process_assets

SPEC = {'kind': 'mesh', 'dir': 'pot_in', 'free': False}


def l_mesh():
    """An L of two boxes: its hull is one piece, its fit two."""
    import trimesh
    a = trimesh.creation.box([0.3, 0.1, 0.1])
    a.apply_translation([0.15, 0.05, 0.05])
    b = trimesh.creation.box([0.1, 0.3, 0.1])
    b.apply_translation([0.05, 0.15, 0.05])
    return a, b


class CollisionJobTests(unittest.IsolatedAsyncioTestCase):
    setUp_scene = scene_tests.SceneToolTests.setUp
    tearDown = scene_tests.SceneToolTests.tearDown
    call = scene_tests.SceneToolTests.call

    def setUp(self):
        self.setUp_scene()
        import trimesh
        stage = self.root / '.agent' / 'pot_in'
        stage.mkdir(parents=True)
        trimesh.util.concatenate(list(l_mesh())).export(stage / 'pot.obj')
        self.reloader.commit = git(self.root, 'rev-parse', 'HEAD')
        self.release, self.fits, self.broken = asyncio.Event(), [], None
        cache = Path(tempfile.mkdtemp(prefix='convex-', dir=self.temp))
        fail = self

        def fit(mesh, decompose, coacd, budget, **_):
            fail.fits.append(len(mesh.faces))
            if fail.broken:
                raise ValueError(fail.broken)
            return list(l_mesh()), dict(schema=fidelity.SCHEMA, strategy='coacd', pieces=2)

        async def assets(tools_, *args):
            if str(args[0]) == 'pack':
                spec = json.loads(Path(str(args[1])).read_text(encoding='utf-8'))
                if collision_jobs.fitted(spec):
                    await self.release.wait()  # the decomposition
            return await in_process_assets(tools_, *args)
        for p in (patch.object(scene_tools.SceneTools, '_assets', assets), patch.object(fidelity, 'fit', fit),
                  patch.object(collision_jobs, 'FIT_WAIT_S', 0.2), patch.dict(os.environ, {'ARS_ASSET_CACHE_ROOT': str(cache)})):
            p.start()
            self.addCleanup(p.stop)

    def colliders(self):
        import xml.etree.ElementTree as ET
        return sum(g.get('name', '').startswith('pot_col_') for g in ET.parse(self.root / 'pot' / 'pot.xml').iter('geom'))

    async def test_hull_first_then_fitted_swap(self):
        added, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': SPEC, 'position': [0, 0, 0.5]})
        self.assertFalse(failed, added)
        self.assertEqual((added[collision_jobs.FIT_FIELD], self.colliders()), ({'pot': collision_jobs.PENDING}, 1))
        # The scene is free while the fit runs: a read and a write go through, and a parameter edit of the hull carries over.
        moved, failed = await asyncio.wait_for(self.call('ars_scene_move_object', {'name': 'cab', 'position': [0.2, 0, 0]}), 5)
        self.assertFalse(failed, moved)
        changed, failed = await self.call('ars_scene_set_params', {'name': 'pot', 'params': {'pot_col_0.friction': '0.5 0.005 0.0001'}})
        self.assertFalse(failed, changed)
        self.assertNotIn(collision_jobs.FIT_FIELD, changed)
        self.release.set()
        await asyncio.wait_for(self.tools.collision_wait(None), 10)
        xml = (self.root / 'pot' / 'pot.xml').read_text(encoding='utf-8')
        self.assertEqual((self.colliders(), xml.count('friction="0.5 0.005 0.0001"')), (2, 2))
        self.assertEqual(git(self.root, 'status', '--porcelain'), '')
        self.assertEqual(git(self.root, 'log', '-1', '--format=%s'), 'ars: fitted collision of pot')
        self.assertEqual(self.reloader.deferred['head'], git(self.root, 'rev-parse', 'HEAD'))
        side = json.loads((self.root / 'evidence' / 'pot.json').read_text(encoding='utf-8'))
        cols = sorted(k for k in side.get('params', {}) if k.startswith('pot_col_'))
        self.assertTrue(cols and all(k.split('.')[0] in ('pot_col_0', 'pot_col_1') for k in cols), cols)
        revisions, _ = await self.call('ars_scene_revisions', {})
        told = revisions[collision_jobs.FIT_FIELD]['pot']
        self.assertEqual((told['state'], told['pieces']), ('fitted', 2))
        again, _ = await self.call('ars_scene_revisions', {})
        self.assertNotIn(collision_jobs.FIT_FIELD, again)  # told once

    async def test_cache_hit_is_added_at_once(self):
        """A mesh decomposed before (another session or run: the convex cache) is added with its fit, one commit."""
        self.release.set()
        added, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': SPEC, 'position': [0, 0, 0.5]})
        self.assertFalse(failed, added)
        self.assertNotIn(collision_jobs.FIT_FIELD, added)
        removed, failed = await self.call('ars_scene_remove_object', {'names': ['pot']})
        self.assertFalse(failed, removed)
        shutil.rmtree(self.root / '.agent' / 'build')  # a new session's build folder; the convex cache stays
        added, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': SPEC, 'position': [0, 0, 0.5]})
        self.assertFalse(failed, added)
        self.assertEqual((collision_jobs.FIT_FIELD in added, self.colliders(), len(self.fits)), (False, 2, 1))
        self.assertEqual(self.tools.collision_jobs, {})

    async def test_physics_waits_for_the_fit(self):
        added, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': SPEC, 'position': [0, 0, 0.5]})
        self.assertFalse(failed, added)
        seen = []

        async def checks(args):
            seen.append(self.colliders())
            return {'ok': True}
        with patch.object(self.tools, 'ars_checks', checks):
            call = asyncio.ensure_future(self.call('ars_checks', {'args': ['--help']}))
            await asyncio.sleep(0.3)
            self.assertEqual((call.done(), seen), (False, []))
            self.release.set()
            result, failed = await asyncio.wait_for(call, 10)
        self.assertFalse(failed, result)
        self.assertEqual((seen, result[collision_jobs.FIT_FIELD]['pot']['state']), ([2], 'fitted'))

    async def test_failed_fit_is_reported_and_keeps_the_hull(self):
        self.broken = 'coacd crashed'
        added, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': SPEC, 'position': [0, 0, 0.5]})
        self.assertFalse(failed, added)
        head = git(self.root, 'rev-parse', 'HEAD')
        self.release.set()
        await asyncio.wait_for(self.tools.collision_wait(None), 10)
        revisions, _ = await self.call('ars_scene_revisions', {})
        told = revisions[collision_jobs.FIT_FIELD]['pot']
        self.assertEqual((told['state'], told['note']), ('failed', collision_jobs.FAILED))
        self.assertIn('coacd crashed', told['error'])
        self.assertEqual((self.colliders(), git(self.root, 'rev-parse', 'HEAD')), (1, head))

    async def test_removed_object_is_not_swapped(self):
        added, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': SPEC, 'position': [0, 0, 0.5]})
        self.assertFalse(failed, added)
        removed, failed = await self.call('ars_scene_remove_object', {'names': ['pot']})
        self.assertFalse(failed, removed)
        head = git(self.root, 'rev-parse', 'HEAD')
        self.release.set()
        await asyncio.wait_for(self.tools.collision_wait(None), 10)
        job = next(iter(self.tools.collision_jobs.values()))
        self.assertEqual((job['state'], git(self.root, 'rev-parse', 'HEAD')), ('superseded', head))
        revisions, _ = await self.call('ars_scene_revisions', {})
        self.assertNotIn(collision_jobs.FIT_FIELD, revisions)

    async def add_pending(self):
        added, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': SPEC, 'position': [0, 0, 0.5]})
        self.assertFalse(failed, added)
        self.assertIn(collision_jobs.FIT_FIELD, added)

    def pieces(self):
        import xml.etree.ElementTree as ET
        return {g.get('name'): g.attrib for g in ET.parse(self.root / 'pot' / 'pot.xml').iter('geom')
                if g.get('name', '').startswith('pot_col_')}

    def side(self):
        return json.loads((self.root / 'evidence' / 'pot.json').read_text(encoding='utf-8'))['params']

    async def test_edits_and_evidence_of_the_hull_reach_every_piece(self):
        """Review 3/4: set_params friction and its sidecar entry, write_evidence levels, and a total mass (as density
        over the fitted volumes, never the mass on each piece) carry over."""
        await self.add_pending()
        for params in ({'pot_col_0.friction': '0.5 0.005 0.0001'}, {'pot_col_0.mass': '2.0'}):
            changed, failed = await self.call('ars_scene_set_params', {'name': 'pot', 'params': params})
            self.assertFalse(failed, changed)
        wrote, failed = await self.call('ars_scene_write_evidence', dict(object='pot', entries=[
            {'kind': 'params', 'payload': {'pot_col_0.friction': {'level': 'inferred'}}}]))
        self.assertFalse(failed, wrote)
        before = self.side()
        self.release.set()
        await asyncio.wait_for(self.tools.collision_wait(None), 10)
        pieces, side = self.pieces(), self.side()
        self.assertEqual(sorted(pieces), ['pot_col_0', 'pot_col_1'])
        volume = sum(abs(m.volume) for m in l_mesh())
        for name, attrib in pieces.items():
            self.assertNotIn('mass', attrib)
            self.assertAlmostEqual(float(attrib['density']), 2.0 / volume, delta=0.01)
            self.assertEqual(attrib['friction'], '0.5 0.005 0.0001')
            self.assertEqual(side[f'{name}.friction'], before['pot_col_0.friction'])
            self.assertEqual(side[f'{name}.density']['value'], attrib['density'])
        self.assertNotIn('pot_col_0.mass', side)

    async def test_replace_supersedes_the_running_fit(self):
        """Review 6: a replace that commits (here: the hull elsewhere) stops the earlier add's fit, under the gate a fit
        commit takes; the fit would have overwritten the replaced object."""
        await self.add_pending()
        duplicate, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': SPEC, 'position': [0, 0, 0]})
        self.assertTrue(failed, duplicate)  # a refused add (no replace) leaves the running fit alone
        self.assertEqual([j['superseded'] for j in self.tools.collision_jobs.values()], [False])
        replaced, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': dict(SPEC, collision='hull'),
                                                                    'position': [0, 0, 0.2], 'replace': True})
        self.assertFalse(failed, replaced)
        head = git(self.root, 'rev-parse', 'HEAD')
        self.release.set()
        await asyncio.wait_for(asyncio.gather(*self.tools.fit_builds, return_exceptions=True), 10)
        await asyncio.sleep(0.1)
        self.assertEqual((self.colliders(), git(self.root, 'rev-parse', 'HEAD'), self.tools.collision_jobs), (1, head, {}))

    async def test_unchanged_replace_leaves_the_running_fit(self):
        """Regression: a replace that changes nothing (the same hull XML) is refused as unchanged; it used
        to stop the fit first, leaving the object on its stand-in hull for good."""
        await self.add_pending()
        replaced, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': dict(SPEC, collision='hull'),
                                                                    'position': [0, 0, 0.5], 'replace': True})
        self.assertTrue(failed and 'changes nothing' in replaced, replaced)
        self.assertEqual([j['superseded'] for j in self.tools.collision_jobs.values()], [False])
        self.release.set()
        await asyncio.wait_for(asyncio.gather(*(j['task'] for j in self.tools.collision_jobs.values())), 10)
        self.assertEqual(self.colliders(), 2)

    async def test_refused_replace_leaves_the_running_fit(self):
        from unittest.mock import AsyncMock
        await self.add_pending()
        with patch.object(self.tools, 'auto_approved', return_value=False), \
                patch.object(self.tools, 'ask', AsyncMock(return_value='declined')):
            refused, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': dict(SPEC, collision='hull'),
                                                                       'position': [0, 0, 0.2], 'replace': True})
        self.assertTrue(failed, refused)
        self.assertEqual([j['superseded'] for j in self.tools.collision_jobs.values()], [False])
        self.release.set()
        await asyncio.wait_for(asyncio.gather(*(j['task'] for j in self.tools.collision_jobs.values())), 10)
        self.assertEqual(self.colliders(), 2)

    async def test_editor_close_cancels_every_session_before_waiting(self):
        """Regression: close() waited for session 1's fit, whose commit needs the scene gate, while session 2's
        call still held it (a hang under service.lock). Every session's calls are cancelled and questions dropped
        first, then the fits are waited for."""
        from unittest.mock import AsyncMock, Mock
        from ars.front.agent_terminal.backend import tags
        from ars.front.agent_terminal.session.config import read_config
        from ars.front.agent_terminal.session.service import AgentTerminalService
        await self.add_pending()  # session 0's fit
        entered = asyncio.Event()

        async def diff(**_):
            entered.set()
            await asyncio.Event().wait()
        service = AgentTerminalService(read_config({'ARS_AGENT_TERMINAL': '1'}), {}, self.tools)
        service.cancel_tools = self.tools.cancel_runs
        asked = asyncio.get_running_loop().create_future()
        for number in (0, 2):
            service.sessions[number] = Mock(number=number, active=True, backend=AsyncMock(), worker=None,
                                            asks={'q': asked} if number == 2 else {}, ask_info={}, preapproved={})
        with patch.object(self.tools, 'ars_scene_diff', diff):
            call = asyncio.ensure_future(self.tools.call('ars_scene_diff', {}, tags.FULL._replace(session=2)))
            await asyncio.wait_for(entered.wait(), 5)
            self.release.set()
            await asyncio.wait_for(service.close(), 10)
        await asyncio.gather(call, return_exceptions=True)
        self.assertEqual((self.colliders(), asked.result(), self.tools.runs), (2, 'withdrawn', {}))

    async def test_every_live_scene_tool_waits(self):
        """Review 7: the waiting tools derive from the live-scene class (core.FIT_TOOLS)."""
        from ars.front.agent_terminal.tools import core
        self.assertLessEqual({'ars_ik', 'ars_contact_forces', 'ars_surface_state', 'ars_set_state', 'ars_explore_snapshot',
                              'ars_step', 'ars_trial_mark', 'ars_checks'}, core.FIT_TOOLS)
        self.assertLessEqual(core.LIVE_SCENE_TOOLS - {'ars_pause'}, core.FIT_TOOLS)
        self.assertNotIn('ars_pause', core.FIT_TOOLS)

    async def test_session_end_cancels_its_calls_before_waiting(self):
        """Review 2: a call of the session holding the scene gate is cancelled first, so the fit commit (which takes the
        gate) and the session end both finish."""
        await self.add_pending()
        entered = asyncio.Event()

        async def diff(**_):
            entered.set()
            await asyncio.Event().wait()
        with patch.object(self.tools, 'ars_scene_diff', diff):
            call = asyncio.ensure_future(self.call('ars_scene_diff', {}))
            await asyncio.wait_for(entered.wait(), 5)
            session = next(iter(self.tools.runs.values()))['session']
            self.release.set()
            await asyncio.wait_for(self.tools.cancel_runs(session), 10)
        await asyncio.gather(call, return_exceptions=True)
        self.assertEqual(self.colliders(), 2)

    async def test_failed_add_build_is_tracked_until_the_session_ends(self):
        """Review 8: an add refused after its builds leaves its fit build tracked; the session end waits for it."""
        from unittest.mock import AsyncMock
        from ars.front.agent_terminal.session.common import ToolError
        with patch.object(self.tools, '_scene_write', AsyncMock(side_effect=ToolError('refused'))):
            text, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': SPEC, 'position': [0, 0, 0.5]})
        self.assertTrue(failed, text)
        self.assertEqual(len(self.tools.fit_builds), 1)
        end = asyncio.ensure_future(self.tools.cancel_runs(next(iter(self.tools.fit_builds.values()))[0]))
        await asyncio.sleep(0.2)
        self.assertFalse(end.done())
        self.release.set()
        await asyncio.wait_for(end, 10)
        self.assertEqual(self.tools.fit_builds, {})

    async def test_driver_trial_start_waits_for_the_fit(self):
        """Review 1: the driver's trial and replay start (flush_edits) and the seal gate (pending_commits.settled) wait
        for the fit, then load it: no trial or check on the stand-in hull."""
        import types
        from ars.agent_workflows_verified.driver.editor import flush_edits
        from ars.base.process import pending_commits
        await self.add_pending()
        editor = types.SimpleNamespace(startup=self.startup, service=types.SimpleNamespace(tools=self.tools))
        flush = asyncio.ensure_future(flush_edits(None, editor, None, 0))
        settled = asyncio.ensure_future(pending_commits.settled(self.root))
        await asyncio.sleep(0.3)
        self.assertEqual((flush.done(), settled.done(), self.reloader.calls), (False, False, []))
        self.release.set()
        self.assertEqual(await asyncio.wait_for(flush, 10), (True, 0))
        await asyncio.wait_for(settled, 1)
        self.assertEqual((self.colliders(), self.reloader.calls[-1]['head']), (2, git(self.root, 'rev-parse', 'HEAD')))

    async def test_merge_waits_for_main_and_line_fits(self):
        """Review 2/5: a merge waits for main's and the line's fits; a line's end waits for its fits and builds."""
        import types
        from unittest.mock import AsyncMock
        from ars.front.agent_terminal.session.delegate import Delegations
        waits = []

        async def wait(line=..., *, session=None, builds=False):
            waits.append((line, builds))
        delegations = Delegations.__new__(Delegations)
        delegations.service = types.SimpleNamespace(tools=self.tools)
        record = {'line': str(self.temp / 'line')}
        with patch.object(self.tools, 'collision_wait', wait), \
                patch.object(delegations, '_record', return_value=record, create=True), \
                patch.object(delegations, '_mergeable', create=True), \
                patch.object(delegations, '_merge', AsyncMock(return_value={'ok': True}), create=True):
            self.assertEqual(await delegations.merge(None, 'w1'), {'ok': True})
            await self.tools.fits_settled(record['line'], builds=True)  # a line's end (Delegations._run)
        self.assertEqual(waits, [(None, False), (record['line'], False), (record['line'], True)])
        # The line filter matches however the path is spelt.
        job = dict(line=collision_jobs._line(self.temp / 'line'), task=asyncio.ensure_future(self.release.wait()),
                   session=None, name='x')
        self.tools.collision_jobs[('r', 'x')] = job
        self.assertEqual(self.tools._fits(line=str(self.temp / 'line') + '/'), [job])
        self.release.set()
        await job['task']

    async def test_background_fit_concurrency_is_bounded(self):
        """Concurrent background fits share a bounded semaphore so many adds use cores without thrashing."""
        with patch.dict(os.environ, {'ARS_FIT_CONCURRENCY': '2'}):
            self.tools.__dict__.pop('_fit_semaphore', None)
            sem = self.tools._fit_slots()
            self.assertEqual(sem._value, 2)


    async def test_fit_concurrency_scales_with_available_cores_and_host_slots(self):
        """Default concurrency scales with available cores and coordinates across sessions via host file locks."""
        from ars.world.assets.collision import convex_cache as cc
        for cores, expected in ((1, 1), (2, 1), (4, 2), (8, 3), (16, 4)):
            with patch.dict(os.environ, {}, clear=False), patch.object(cc, 'available_cores', return_value=cores):
                os.environ.pop('ARS_FIT_CONCURRENCY', None)
                self.assertEqual(cc.fit_concurrency(), expected)
        lock_dir = self.temp / 'fit-slots'
        order = []
        with patch.dict(os.environ, {'ARS_FIT_LOCK_DIR': str(lock_dir)}):
            entered = asyncio.Event()
            release = asyncio.Event()
            async def holder():
                async with cc.async_host_fit_slot(1, poll_s=0.01):
                    order.append('a-in')
                    entered.set()
                    await release.wait()
                    order.append('a-out')
            async def waiter():
                await entered.wait()
                async with cc.async_host_fit_slot(1, poll_s=0.01):
                    order.append('b-in')
            t1 = asyncio.create_task(holder())
            t2 = asyncio.create_task(waiter())
            await entered.wait()
            await asyncio.sleep(0.05)
            self.assertEqual(order, ['a-in'])
            release.set()
            await asyncio.gather(t1, t2)
            self.assertEqual(order, ['a-in', 'a-out', 'b-in'])

    async def test_readonly_fit_slot_dir_falls_back_with_warning(self):
        """An existing read-only fit slot directory never hangs polling; it warns and falls back to local-only fitting."""
        import stat, warnings
        from ars.world.assets.collision import convex_cache as cc
        ro_dir = self.temp / 'ro-fit-slots'
        ro_dir.mkdir(parents=True, exist_ok=True)
        cc._WARNED_LOCK_DIRS.clear()
        orig_mode = ro_dir.stat().st_mode
        try:
            os.chmod(ro_dir, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
            # On POSIX non-root, real chmod 0555 causes PermissionError; if running as root/Windows, mock os.open.
            real_blocked = False
            try:
                probe_fd = os.open(str(ro_dir / 'probe.lock'), os.O_CREAT | os.O_RDWR, 0o666)
                os.close(probe_fd)
                (ro_dir / 'probe.lock').unlink(missing_ok=True)
            except OSError:
                real_blocked = True

            with patch.dict(os.environ, {'ARS_FIT_LOCK_DIR': str(ro_dir)}):
                if real_blocked:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always')
                        with cc.host_fit_slot(1, poll_s=0.01):
                            pass
                        async with asyncio.timeout(1.0):
                            async with cc.async_host_fit_slot(1, poll_s=0.01):
                                pass
                    self.assertTrue(any('falling back' in str(w.message) for w in caught))
                else:
                    with patch('os.open', side_effect=PermissionError(13, 'Read-only')):
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter('always')
                            with cc.host_fit_slot(1, poll_s=0.01):
                                pass
                            async with asyncio.timeout(1.0):
                                async with cc.async_host_fit_slot(1, poll_s=0.01):
                                    pass
                    self.assertTrue(any('falling back' in str(w.message) for w in caught))
        finally:
            os.chmod(ro_dir, orig_mode | stat.S_IWUSR)

if __name__ == '__main__':
    unittest.main()
