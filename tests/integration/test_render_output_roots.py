"""Runtime outputs stay under the artifact root: a render run whose ARS_DATA_ROOT names the experiment-data store
(set to read datasets) writes nothing there. The worker render path draws a frame (Nyx on CUDA, the thin-film fixture;
newton_warp on the CPU) and every file the run creates under the test folder must lie in the artifact root."""
import asyncio
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock
import warnings

from ars.base.records.artifacts import RunContext, checked_root, inside_data_store, runtime_root
from test_render_stream import DEVICE, GRAPH, HEAD, REPO, _centred_view, _worker_frame

NYX = importlib.util.find_spec('gs_nyx') is not None and DEVICE.startswith('cuda')


def files(root):
    return {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}


class RenderOutputRoots(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        base = os.environ.get('ARS_TEST_TMP') or tempfile.gettempdir()
        Path(base).mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix='ars-output-roots-', dir=base)).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.artifacts, self.store = self.tmp / 'artifacts', self.tmp / 'store'
        (self.store / 'clip' / 'raw').mkdir(parents=True)
        (self.store / 'registry.json').write_text(json.dumps({'datasets': []}), encoding='utf-8')
        (self.store / 'clip' / 'raw' / 'frame.bin').write_bytes(b'raw')
        # Kernel and OVRTX caches stay where the host keeps them; everything else follows the artifact root.
        env = {k: v for k, v in os.environ.items() if k not in ('ARS_CACHE_ROOT', 'ARS_DATA_ROOT')}
        env.update(ARS_ARTIFACT_ROOT=str(self.artifacts), ARS_DATA_ROOT=str(self.store),
                   TMPDIR=str(self.artifacts / 'tmp'), TMP=str(self.artifacts / 'tmp'), TEMP=str(self.artifacts / 'tmp'))
        (self.artifacts / 'tmp').mkdir(parents=True)
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        tempfile.tempdir = None
        self.addCleanup(setattr, tempfile, 'tempdir', None)

    def test_store_is_never_a_run_or_cache_root(self):
        self.assertEqual(inside_data_store(self.store / 'clip' / 'raw'), self.store)
        self.assertIsNone(inside_data_store(self.artifacts))
        # The store is recognised by its registry's dataset table, not by any schema name; other registry.json files are not.
        for other, registry in (('entries', {'entries': {}}), ('list', []), ('plain', {'schema': 'x'}), ('broken', None)):
            folder = self.tmp / 'registries' / other
            folder.mkdir(parents=True)
            (folder / 'registry.json').write_text('{' if registry is None else json.dumps(registry), encoding='utf-8')
            self.assertEqual(inside_data_store(folder) == folder, other == 'entries', other)
        for root in (self.store, self.store / 'clip' / 'derived'):
            with self.assertRaisesRegex(ValueError, 'experiment-data store'):
                checked_root(root)
        with self.assertRaisesRegex(ValueError, 'experiment-data store'):
            RunContext.create(task_id='explicit', candidate_commit=HEAD, root=self.store)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            self.assertEqual(Path(runtime_root('ARS_DATA_ROOT', 'data')), self.artifacts / 'data')
            ctx = RunContext.create(task_id='inherited', candidate_commit=HEAD)
        self.assertTrue(any('experiment-data store' in str(w.message) for w in caught))
        self.assertTrue(ctx.path.is_relative_to(self.artifacts / 'data'), ctx.path)
        self.assertTrue(ctx.cache.is_relative_to(self.artifacts), ctx.cache)

    async def test_worker_render_writes_only_under_the_artifact_root(self):
        from ars.base.project.revisions import prepare_revision
        from ars.app.runtime.session.process import WorkerProcess, current_interpreter
        store = files(self.store)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ctx = RunContext.create(task_id='render-output-roots', candidate_commit=HEAD)
        fixture = 'tests/fixtures/film-transmission/scene.json' if NYX else 'tests/fixtures/drop.json'
        path = ctx.temporary / 'scene.json'
        path.write_text((REPO / fixture).read_text(encoding='utf-8'), encoding='utf-8')
        revision = prepare_revision(path, ctx, 0)
        worker = await asyncio.to_thread(WorkerProcess, current_interpreter(), revision, ctx, device=DEVICE, index=0,
                                         use_cuda_graph=GRAPH, visual_publication=True)
        try:
            exchange = lambda kind, payload=None: asyncio.to_thread(worker.client.exchange, kind, None, payload)  # noqa: E731
            self.assertEqual((await exchange('acquire'))['status'], 'ACQUIRED')
            view = _centred_view(64, 48, 'nyx_fast' if NYX else 'newton_warp', eye=(.3, -.3, .5), target=(0., 0., .1))
            self.assertEqual((await exchange('view', view))['status'], 'ACCEPTED')
            frame = await _worker_frame(worker.client, 0)
            self.assertEqual(frame['status'], 'READY')
        finally:
            await asyncio.to_thread(worker.client.exchange, 'acquire')
            await asyncio.to_thread(worker.close)
        self.assertEqual(files(self.store), store, 'the run changed the experiment-data store')
        outside = sorted(str(p) for p in files(self.tmp) if not p.is_relative_to(self.artifacts) and p not in store)
        self.assertEqual(outside, [], 'files written outside the artifact root')
        self.assertTrue(any(p.is_relative_to(self.artifacts / 'data' / 'runs') for p in files(self.artifacts)))


if __name__ == '__main__':
    unittest.main()
