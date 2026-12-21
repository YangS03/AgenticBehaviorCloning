"""Built-in scene loading with a fresh asset cache and no authoring tools."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from ars.base.project.loading import load_project

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / 'examples'
sys.path.insert(0, str(REPO / 'tools/dev'))
from perf_guard import discover_showcases, load_showcase_entry


class ExampleAssets(unittest.TestCase):
    def test_committed_assets_match_their_pins(self):
        """Every content/examples/<scene> file is listed in its SHA256SUMS with the same digest, and nothing else."""
        scenes = sorted(p.parent for p in (REPO / 'content/examples').glob('*/SHA256SUMS'))
        self.assertGreaterEqual(len(scenes), 6)
        for scene in scenes:
            with self.subTest(scene=scene.name):
                pinned = {}
                for line in (scene / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
                    digest, name = line.split(maxsplit=1)
                    pinned[name.removeprefix('./')] = digest
                files = {f.relative_to(scene).as_posix(): f for f in scene.rglob('*')
                         if f.is_file() and f.name != 'SHA256SUMS'}
                self.assertEqual(sorted(files), sorted(pinned))
                for name, path in files.items():
                    self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), pinned[name], name)

    def test_multi_robot_scenes_start(self):
        """Loading only reads a scene; starting it also prepares every robot from its source."""
        from ars.world.scene.compiler import compile_scene
        folder = EXAMPLES / 'mobile-robots/multi_robots'
        for name in ('scene.json', 'scenes/group-04.json', 'scenes/group-05.json', 'scenes/kinova-gen3.json',
                     'scenes/trossen-vx300s.json'):
            with self.subTest(scene=name), tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as cache:
                scene = load_project(folder / name)[0]
                execution = compile_scene(scene, device='cpu', use_cuda_graph=False,
                                          cache=Path(os.environ.get('ARS_CACHE_ROOT', cache)))
                execution.close()

    def test_clean_load(self):
        cases = discover_showcases(REPO)
        covered = {entry.with_name('scene.json') for _, entry in cases}
        for path in sorted(EXAMPLES.rglob('*.json')):
            if path in covered:
                continue
            if path.name != 'scene.json':
                data = json.loads(path.read_text(encoding='utf-8-sig'))
                if not isinstance(data, dict) or 'schema_version' not in data or 'solver' not in data:
                    continue
            cases.append((str(path.relative_to(EXAMPLES)), path))
        cases.extend((name, EXAMPLES / name) for name in (
            'articulated/screw-engage/run.py', 'sensing-render/renderer_tests/franka_tabletop.py',
            'soft-goods/film-peel/props.py', 'mechanics/thin-pinch/scene.py'))
        script_builders = {
            'articulated/mailer-box/run.py': lambda m, w: m['scene'](w),
            'cleaning/coffee-spill-wipe/demo.py': lambda m, w: m['build_scene'](),
            'cleaning/stain-shapes/stains.py': lambda m, w: m['scene_for']({'shapes': [{'kind': 'disc', 'center': [0, 0], 'radius': .07}]}),
            'fluids-granular/water-bag/bag.py': lambda m, w: m['scene'](w, m['carriage'](w)),
            'mechanics/peeling/demo.py': lambda m, w: m['scene'](w, hand=True),
            'mechanics/mujoco4-cpu-worlds/run.py': lambda m, w: m['rig']().scene(w),
            'mechanics/mujoco4-sleeping/run.py': lambda m, w: m['scene'](w, sleep=True),
            'mechanics/mujoco4-speculative/run.py': lambda m, w: m['scene'](w, speculative=True),
            'sensing-render/generated-primitives/primitives.py': lambda m, w: m['build_scene'](w),
            'sensing-render/lidar-demo/run.py': lambda m, w: m['build']('cpu'),
            'soft-goods/bags/run.py': lambda m, w: m['scene'](w, 'drawstring'),
            'soft-goods/cloth-grasp/scene.py': lambda m, w: m['scene'](REPO / 'content/robots/assemblies/unitree-z1-dex1', w),
            'soft-goods/cushions/scene.py': lambda m, w: m['scene'](),
            'soft-goods/origami/scene.py': lambda m, w: m['build_scene'](REPO, w),
        }
        for entry in sorted(EXAMPLES.glob('mechanics/mujoco4-*/run.py')):
            script_builders.setdefault(entry.relative_to(EXAMPLES).as_posix(), lambda m, w: m['scene'](w))
        cases.extend((name, EXAMPLES / name) for name in script_builders)
        cases.extend((name, EXAMPLES / name) for name in (
            'articulated/robot-mechanisms/build.py', 'mobile-robots/mobile-manipulator-assembly/run.py',
            'cleaning/curved-stains/curved_stains.py', 'mobile-robots/robot-composition/ur10e-piper-stacked.json'))
        for name, entry in cases:
            with self.subTest(example=name), tempfile.TemporaryDirectory() as folder:
                work = Path(folder)
                cache = work / 'cache'
                cache.mkdir()
                path = os.pathsep.join(p for p in os.get_exec_path() if not shutil.which('blender', path=p))
                with patch.dict(os.environ, PATH=path, ARS_CACHE_ROOT=str(cache), ARS_BLENDER='', ARS_BLENDER_BIN=''):
                    for variable in ('ARS_EXPERIMENT_DATA', 'ARS_DATA_ROOT'):   # no data store configured
                        os.environ.pop(variable, None)
                    self.assertIsNone(shutil.which('blender'))
                    if name == 'mobile-robots/robot-composition/ur10e-piper-stacked.json':
                        from ars.world.robots.parts.compose import compose_tree
                        compose_tree(json.loads(entry.read_bytes()), work / 'pack', repo=REPO,
                                     source_root=REPO / 'third_party/mujoco_menagerie', cache_root=cache)
                    elif entry.suffix == '.json':
                        scene = entry
                        builder = entry.parent.parent / 'special_objects.py'
                        if builder.is_file() and entry.with_name('interaction.json').is_file():
                            scene = runpy.run_path(str(builder))['build'](entry.parent.name, work / 'scene')
                        load_project(scene)
                    elif name in script_builders:
                        with patch.object(sys, 'path', [str(entry.parent), *sys.path]):
                            scene = script_builders[name](runpy.run_path(str(entry)), work)
                        if isinstance(scene, dict):
                            path = work / 'scene.json'
                            path.write_text(json.dumps(scene), encoding='utf-8')
                            load_project(path)
                        elif isinstance(scene, Path):
                            load_project(scene)
                    elif name == 'mobile-robots/mobile-manipulator-assembly/run.py':
                        mobile = runpy.run_path(str(entry))
                        mobile['compose'](work / 'pack', cache)
                        load_project(mobile['scene'](work / 'pack', work))
                    elif entry.name == 'curved_stains.py':
                        bowl = runpy.run_path(str(entry))['bowl']
                        with patch.dict(bowl.__globals__, render=lambda out, path, *args: load_project(path)):
                            bowl(work)
                    elif name == 'articulated/robot-mechanisms/build.py':
                        result = subprocess.check_output([sys.executable, str(entry), '--out', str(work)], text=True)
                        load_project(Path(json.loads(result)['scene']))
                    elif entry.name == 'perf.py':
                        hook = load_showcase_entry(entry, REPO, case=name.partition(':')[2] or None)
                        load_project(hook['prepare'](work, REPO))
                    elif entry.name == 'franka_tabletop.py':
                        result = subprocess.check_output([sys.executable, str(entry), '--output-root', str(work)], text=True)
                        load_project(Path(json.loads(result)['scene']))
                    elif entry.name == 'run.py':
                        screw = runpy.run_path(str(entry))
                        for kind in screw['ALL_KINDS']:
                            scene, *_ = screw['build_example'](kind, work / kind, screw['MESH_DIR'], cache)
                            load_project(scene)
                    elif entry.name == 'props.py':
                        film = runpy.run_path(str(entry))
                        for key in ('phone', 'yogurt', 'table', 'mushroom_a', 'mushroom_d', 'mushroom_f'):
                            film['pack_library_asset'](key, work / key, key)
                        film['build_mushroom_tub_pack'](work / 'tub')
                    else:
                        runpy.run_path(str(entry))['part']('card', .003)
                        props = runpy.run_path(str(entry.with_name('film.py')))['load_props']()
                        self.assertIn('card3', props)
