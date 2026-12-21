"""The per-run mesh parse cache (world/robots/adapters/mesh_parse_cache.py): same meshes and model as Newton's own parse."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import newton
from newton._src.utils import import_mjcf
from ars.agent_workflows_verified.driver import run_cleanup
from ars.world.robots.adapters import mesh_parse_cache as cache
from ars.agent_workflows_verified.driver import editor as driver_editor
from ars.agent_workflows_verified.driver import run as driver_run

NEWTON_LOAD = import_mjcf.load_meshes_from_file if import_mjcf.load_meshes_from_file is not cache.load else cache._original
OBJ = 'mtllib box.mtl\n' + ''.join(f'v {x} {y} {z}\n' for x in (0, 1) for y in (0, 1) for z in (0, 1)) + \
      'vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nusemtl skin\n' + \
      ''.join(f'f {a}/1 {b}/2 {c}/3\n' for a, b, c in ((1, 3, 2), (2, 3, 4), (5, 6, 7), (6, 8, 7), (1, 2, 5), (2, 6, 5),
                                                      (3, 7, 4), (4, 7, 8), (1, 5, 3), (3, 5, 7), (2, 4, 6), (4, 8, 6)))
POINTERS = {'shape_source_ptr'}  # wp.Mesh ids: addresses, new on every finalize
MJCF = ('<mujoco><asset><mesh name="box" file="{}" scale="1 2 1"/></asset><worldbody><body name="b"><freejoint/>'
        '<geom type="mesh" mesh="box" density="500"/></body></worldbody></mujoco>')


def same(test, a, b, where=''):
    """Bit-equal values: arrays by dtype, shape and bytes; Warp vectors and matrices as arrays; containers by item."""
    if isinstance(a, (list, tuple)) and not hasattr(a, '_length_'):
        test.assertEqual(len(a), len(b), where)
        for i, (x, y) in enumerate(zip(a, b)):
            same(test, x, y, f'{where}[{i}]')
    elif isinstance(a, dict):
        test.assertEqual(sorted(a), sorted(b), where)
        for k in a:
            same(test, a[k], b[k], f'{where}.{k}')
    elif isinstance(a, np.ndarray) or hasattr(a, '_length_'):
        a, b = np.asarray(a), np.asarray(b)
        test.assertEqual((a.dtype, a.shape, a.tobytes()), (b.dtype, b.shape, b.tobytes()), where)
    else:
        test.assertEqual((type(a), a), (type(b), b), where)


class MeshParseCache(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.run_dir = self.root / 'run'
        self.mesh = self.mesh_dir(self.root / 'scene')
        self.env = patch.dict(os.environ, {cache.ENV: str(self.run_dir / run_cleanup.STARTUP_CACHE)})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.addCleanup(setattr, import_mjcf, 'load_meshes_from_file', import_mjcf.load_meshes_from_file)
        self.addCleanup(setattr, cache, '_original', cache._original)
        import_mjcf.load_meshes_from_file = NEWTON_LOAD
        cache._original = None

    def mesh_dir(self, folder, colour='0.2 0.4 0.6'):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'box.obj').write_text(OBJ)
        (folder / 'box.mtl').write_text(f'newmtl skin\nKd {colour}\nmap_Kd skin.png\n')
        Image.fromarray(np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)).save(folder / 'skin.png')
        return folder / 'box.obj'

    def entries(self):
        return sorted(p.name for p in cache.directory().glob('*')) if cache.directory().exists() else []

    def load(self, path, **options):
        cache._original = cache._original or NEWTON_LOAD
        return cache.load(str(path), maxhullvert=options.pop('maxhullvert', 64), **options)

    def test_hit_is_bit_equal_to_newton_and_needs_no_parse(self):
        options = dict(scale=(1.0, 2.0, 1.0), maxhullvert=-1)
        reference = NEWTON_LOAD(str(self.mesh), **options)
        self.assertIsInstance(reference[0].texture, np.ndarray)  # the mtl's png, read by trimesh
        first = self.load(self.mesh, **options)
        self.assertEqual(len(self.entries()), 1)
        with patch.object(cache, '_original', side_effect=AssertionError('parsed again')):
            second = self.load(self.mesh, **options)
            copy = self.load(self.mesh_dir(self.root / 'copy'), **options)  # same name and bytes elsewhere: one entry
        for meshes in (first, second, copy):
            self.assertEqual(len(meshes), len(reference))
            for got, want in zip(meshes, reference):
                self.assertEqual(sorted(vars(got)), sorted(vars(want)))
                same(self, vars(got), vars(want))
        self.assertIsNot(first[0], second[0])  # every call gets its own Mesh objects, as from Newton

    def test_changed_sidecar_or_path_texture_is_a_miss(self):
        self.load(self.mesh)
        (self.mesh.parent / 'box.mtl').write_text('newmtl skin\nKd 0.9 0.1 0.1\nmap_Kd skin.png\n')
        self.assertEqual(self.load(self.mesh)[0].color, NEWTON_LOAD(str(self.mesh), maxhullvert=64)[0].color)
        (self.mesh.parent / 'skin.png').unlink()
        same(self, vars(self.load(self.mesh)[0]), vars(NEWTON_LOAD(str(self.mesh), maxhullvert=64)[0]))
        # a texture path string names a file of this directory: such an entry serves no other directory
        first, other = self.mesh_dir(self.root / 'a'), self.mesh_dir(self.root / 'b')
        texture = self.load(first, override_texture='skin.png')
        with patch.object(cache, '_original', wraps=NEWTON_LOAD) as parse:
            self.load(first, override_texture='skin.png')
            self.load(other, override_texture='skin.png')
        self.assertEqual(parse.call_count, 1)
        self.assertEqual(texture[0].texture, 'skin.png')

    def test_key_changes_on_each_input(self):
        (self.root / 't.png').write_bytes(b'a')
        base = dict(path=str(self.mesh), digest='0' * 64, scale=(1.0, 1.0, 1.0), maxhullvert=64, color=None, texture=None)
        variants = dict(path=str(self.root / 'other.obj'), digest='1' * 64, scale=(1.0, 1.0, 2.0), maxhullvert=-1,
                        color=(1.0, 0.0, 0.0), texture=str(self.root / 't.png'))
        keys = {cache._key(**base)}
        for name, value in variants.items():
            keys.add(cache._key(**{**base, name: value}))
        keys.add(cache._key(**{**base, 'texture': np.zeros((2, 2, 3), np.uint8)}))
        keys.add(cache._key(**{**base, 'texture': np.ones((2, 2, 3), np.uint8)}))
        with_texture = cache._key(**{**base, 'texture': str(self.root / 't.png')})
        (self.root / 't.png').write_bytes(b'b')
        keys.add(cache._key(**{**base, 'texture': str(self.root / 't.png')}))
        with patch.object(cache, 'FORMAT', cache.FORMAT + 1):
            keys.add(cache._key(**base))
        with patch.object(cache, '_versions', ['other', *cache._versions[1:]]):
            keys.add(cache._key(**base))
        self.assertIn(with_texture, keys)
        self.assertEqual(len(keys), 12)
        self.assertEqual(cache._key(**base), cache._key(**base))

    def test_hook_only_for_pinned_newton_and_a_run_directory(self):
        with patch.object(newton, '__version__', '1.7.1'):
            self.assertFalse(cache.install())
        self.assertIs(import_mjcf.load_meshes_from_file, NEWTON_LOAD)
        with patch.dict(os.environ, {cache.ENV: ''}):
            self.assertFalse(cache.install())
            self.assertIsNone(cache.directory())
        self.assertIs(import_mjcf.load_meshes_from_file, NEWTON_LOAD)
        self.assertTrue(cache.install())
        self.assertIs(import_mjcf.load_meshes_from_file, cache.load)
        profiler = import_mjcf.load_meshes_from_file = lambda *a, **k: cache.load(*a, **k)  # wraps the wrapper
        self.assertTrue(cache.install())
        self.assertIs(import_mjcf.load_meshes_from_file, profiler)
        self.assertIs(cache._original, NEWTON_LOAD)  # installing again never makes a wrapper of load its _original

    def test_no_run_directory_no_cache(self):
        os.environ.pop(cache.ENV)
        meshes = self.load(self.mesh)
        same(self, vars(meshes[0]), vars(NEWTON_LOAD(str(self.mesh), maxhullvert=64)[0]))
        self.assertFalse(self.run_dir.exists())

    def test_model_equal_with_and_without_cache(self):
        """Newton's MJCF import through the hook: the finalized CPU model's arrays are bit-equal (cold and warm)."""
        (self.mesh.parent / 'box.xml').write_text(MJCF.format(self.mesh.name))

        def model():
            builder = newton.ModelBuilder()
            builder.add_mjcf(str(self.mesh.parent / 'box.xml'), parse_mujoco_options=False, mesh_maxhullvert=-1)
            finalized = builder.finalize(device='cpu')
            return {k: v.numpy() for k, v in vars(finalized).items() if hasattr(v, 'numpy') and k not in POINTERS}

        reference = model()
        self.assertTrue(cache.install())
        cold = model()
        self.assertEqual(len(self.entries()), 1)
        with patch.object(cache, '_original', side_effect=AssertionError('parsed again')):
            warm = model()
        for name in ('shape_type', 'shape_scale', 'body_mass', 'body_inertia', 'body_com'):
            self.assertIn(name, reference)
        same(self, cold, reference)
        same(self, warm, reference)

    def test_concurrent_writers_leave_a_whole_entry(self):
        """Two workers storing one key at once: every read is a miss or the whole entry, never a broken one."""
        entry = dict(deps=[], meshes=NEWTON_LOAD(str(self.mesh), maxhullvert=64), pad=os.urandom(16 << 20))
        target = cache.directory() / 'shared.pkl'
        script = ('import sys,pickle; from pathlib import Path; from ars.world.robots.adapters import mesh_parse_cache as c\n'
                  'entry=pickle.loads(Path(sys.argv[1]).read_bytes())\n'
                  'for _ in range(40): c._write(Path(sys.argv[2]), entry)\n')
        source = self.root / 'entry.pkl'
        import pickle
        source.write_bytes(pickle.dumps(entry))
        writers = [subprocess.Popen([sys.executable, '-c', script, str(source), str(target)]) for _ in range(2)]
        while any(w.poll() is None for w in writers):
            got = cache._read(target)
            if got is not None:
                self.assertEqual(got['pad'], entry['pad'])
        self.assertEqual([w.wait() for w in writers], [0, 0])
        same(self, vars(cache._read(target)['meshes'][-1]), vars(entry['meshes'][-1]))
        self.assertEqual(self.entries(), ['shared.pkl'])  # no temporary file left
        target.write_bytes(target.read_bytes()[:-1])
        self.assertIsNone(cache._read(target))  # a damaged entry is a miss

    def test_run_end_removes_the_startup_cache(self):
        self.load(self.mesh)
        self.assertTrue(self.entries())
        (self.run_dir / 'scene.json').write_text('{}')
        self.assertEqual(run_cleanup.category((run_cleanup.STARTUP_CACHE, 'mesh-parse', 'v1', 'x.pkl')), 'derived_cache')
        run_cleanup.drop_startup_cache(self.run_dir)
        self.assertFalse((self.run_dir / run_cleanup.STARTUP_CACHE).exists())
        self.assertTrue((self.run_dir / 'scene.json').exists())
        run_cleanup.drop_startup_cache(self.run_dir)  # nothing left: no error

    def test_pipeline_sets_and_removes_the_run_cache(self):
        """run_settings points the workers at <run>/startup-cache, the agent's shell gets none, and driver_run.run
        removes the directory also when the run raises."""
        settings = driver_run.run_settings(self.run_dir, Path('repo'))
        self.assertEqual(settings[cache.ENV], str(self.run_dir / run_cleanup.STARTUP_CACHE))
        with patch.dict(os.environ, {'ARS_CACHE_ROOT': str(self.run_dir / 'cache')}):
            self.assertEqual(driver_editor.agent_sandbox()[1][cache.ENV], '')
        self.load(self.mesh)

        class Crash:
            out = self.run_dir

            async def run(self):
                raise RuntimeError('crash')
        with patch.object(driver_run, 'Pipeline', lambda *a, **k: Crash()), self.assertRaisesRegex(RuntimeError, 'crash'):
            driver_run.run(self.root, self.run_dir)
        self.assertFalse((self.run_dir / run_cleanup.STARTUP_CACHE).exists())


if __name__ == '__main__':
    unittest.main()
