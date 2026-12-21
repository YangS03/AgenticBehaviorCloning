import ast
from contextlib import nullcontext
import json
from pathlib import Path
import re
import runpy
import shlex
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


class ContractRegressions(unittest.TestCase):
    def test_pack_provenance_source_paths_resolve(self):
        # Check only source citations whose exact file still ships under the new layout.
        pattern = re.compile(r'(?:third_party/robot_library|content/robots)/[\w./-]+')
        robots = ROOT / 'content/robots'
        packs = {p.parent.name: p.parent for p in robots.glob('*/*/manifest.json')}
        broken = []
        for pack in packs.values():
            for file in ('mount.json', 'provenance.json'):
                path = pack / file
                if not path.exists():
                    continue
                for old in set(pattern.findall(path.read_text(encoding='utf-8'))):
                    if (ROOT / old).exists():
                        continue
                    first, *rest = Path(old).parts[2:]
                    moved = packs[first].joinpath(*rest) if first in packs else robots / first
                    if moved.is_file() and (first in packs or not rest):
                        broken.append(f'{pack.name}/{file}: {old}')
        self.assertEqual(sorted(broken), [])

    def test_pack_prepare_commands(self):
        from contextlib import chdir, redirect_stdout
        from io import StringIO
        from tempfile import TemporaryDirectory
        from ars.front.cli.main import main
        with TemporaryDirectory() as cache, chdir(ROOT):
            for readme in (ROOT / 'content/robots').glob('*/*/README.md'):
                for command in re.findall(r'ars robots prepare ([^`\n]+)', readme.read_text(encoding='utf-8')):
                    args = shlex.split(command)
                    if args[0] == '<manifest.json of this directory>':
                        args[0] = str(readme.with_name('manifest.json'))
                    args = ['third_party/mujoco_menagerie' if s == '<absolute Menagerie root>' else s for s in args]
                    if '--cache-root' in args:
                        i = args.index('--cache-root') + 1
                        if args[i].startswith('<') and args[i].endswith('>'):
                            args[i] = cache
                    with self.subTest(readme=readme.relative_to(ROOT)), redirect_stdout(StringIO()):
                        self.assertEqual(main(['robots', 'prepare', *args]), 0)

    def test_pack_documentation_is_present(self):
        packs = (ROOT / 'content/robots').glob('*/*/manifest.json')
        missing = [p.parent.relative_to(ROOT).as_posix() for p in packs if not p.with_name('README.md').is_file()]
        self.assertEqual(sorted(missing), [])

    def test_cable_tie_station_rows_load(self):
        example = ROOT / 'examples/playground/cable-tie/scene.py'
        with patch.object(sys, 'path', sys.path.copy()):
            self.assertTrue(runpy.run_path(str(example))['station_rows']())

    def test_patch_goal_includes_target_in_task_objects(self):
        from ars.agent_workflows_verified.driver.diagnostics import task_objects
        goal = dict(kind='contact_patch_area', subject='hand/F0/tip', targets=['part'], lower=.00007, upper=.00009)
        self.assertEqual(task_objects(goal, {'hand'}), {'part': ['part']})

    def test_backends_do_not_lookup_named_effects(self):
        from ars.base.contracts.physics.effects import EFFECTS
        names = {e.name for e in EFFECTS}
        hits = []
        folders = ('physics/solvers', 'render')
        for path in sorted(p for folder in folders for p in (ROOT / 'src/ars/world' / folder).rglob('*.py')):
            for node in ast.walk(ast.parse(path.read_bytes())):
                if isinstance(node, ast.Constant) and node.value in names:
                    hits.append((path.relative_to(ROOT).as_posix(), node.value))
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'effect'
                        and len(node.args) > 1 and isinstance(node.args[1], ast.Constant)):
                    hits.append((path.relative_to(ROOT).as_posix(), node.args[1].value))
        self.assertEqual(hits, [])

    def test_two_temperature_owners_cannot_silently_diverge(self):
        import warp as wp
        from ars.world.physics.core.particles.coupling import ParticleCoupler
        def field(kelvin):
            return SimpleNamespace(particle_temperature=wp.array([kelvin], dtype=float, device='cpu'))
        for temps in ((300., 350.), (350., 300.)):
            owners = [field(t) for t in temps]
            state = field(0.)
            with self.subTest(order=temps):
                try:
                    ParticleCoupler.bind_state_fields(None, state, field(0.), field(0.), owners)
                except ValueError:
                    continue
                for owner in owners:
                    owner.particle_temperature.fill_(401.)
                    self.assertEqual(state.particle_temperature.numpy().item(), 401.)
                    owner.particle_temperature.fill_(293.)

    def test_render_export_keeps_both_surface_providers(self):
        import newton
        from ars.base.contracts.physics.effects import CLOTH_UIPC, PEELING
        from ars.world.physics.core.render_export import export_render_scene
        model = newton.ModelBuilder().finalize(device='cpu')
        import numpy as np
        import warp as wp
        from ars.world.render.deformables import Surfaces
        def provider(info, name, value):
            data = dict(surfaces=((name, 0, 3, [[0, 1, 2]], None),),
                        vertices=wp.array(np.full((3, 3), value), dtype=wp.vec3, device='cpu'))
            return SimpleNamespace(info=info, render=lambda: data)
        cloth, peel = provider(CLOTH_UIPC, 'cloth', 1.), provider(PEELING, 'strip', 2.)
        for effects in ((cloth, peel), (peel, cloth)):
            execution = SimpleNamespace(model=model, model_bindings=(), effects=effects, read_state=nullcontext,
                                        render_srgb=(), render_materials={})
            with self.subTest(order=[e.info.name for e in effects]):
                scene = export_render_scene(execution)
                self.assertCountEqual([row[0] for row in scene.effect_surfaces], ['cloth', 'strip'])
                surfaces = Surfaces(scene, 'cpu')
                out = wp.zeros(surfaces.vertex_count, dtype=wp.vec3, device='cpu')
                surfaces.write(model, None, out, {i: e.render() for i, e in enumerate(effects)})
                for block, row in zip(out.numpy().reshape(2, 3, 3), scene.effect_surfaces):
                    np.testing.assert_array_equal(block, 1. if row[0] == 'cloth' else 2.)

    def test_art_studio_mount_cites_shipped_flange_source(self):
        mount = ROOT / 'examples/sensing-render/art-studio/anymal-c-piper-mount.json'
        source = json.loads(mount.read_bytes())['flange']['source']
        for path in re.findall(r'content/robots/[\w./-]+\.xml', source):
            self.assertTrue((ROOT / path).is_file(), path)

    def test_behavior_install_example_matches_tool_schema(self):
        from ars.front.agent_terminal.tools.scene import SCENE_RULES, SCENE_TOOLS
        required = set(SCENE_TOOLS['ars_scene_set_rules'][2]['required'])
        for snippet in re.findall(r'`(ars_scene_set_rules\([^\n`]+\))`', SCENE_RULES):
            call = ast.parse(snippet, mode='eval').body
            self.assertFalse(required - {arg.arg for arg in call.keywords}, snippet)


class SceneEdits(unittest.IsolatedAsyncioTestCase):
    async def test_cloth_edit_does_not_discard_requested_porous_bath(self):
        from unittest.mock import AsyncMock
        from ars.front.agent_terminal.session.common import ToolError
        from ars.front.agent_terminal.tools.scene import SceneTools
        tools = SceneTools()
        tools._repo = lambda: SimpleNamespace(root=ROOT, scene=lambda: {})
        tools._scene_fields = AsyncMock(return_value={})
        towel = dict(name='towel', kind='grid', center=[0, 0, .8], size=[.6, .34], fabric='terry')
        bath = json.loads((ROOT / 'examples/soft-goods/porous-sponge/scene.json').read_bytes())['porous_bath']
        with self.assertRaises((ToolError, ValueError)):
            await tools.ars_scene_set_deformables([], cloths=[towel], backend='uipc', porous_bath=bath)
