"""MuJoCo multi-contact convex collision: a flat mesh tray rests on a box table top (solver_options.multiccd)."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import unittest

from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.config import SceneConfig
from ars.world.physics.core.assembly import multiccd_enabled
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
TOP = 0.8  # table top height, metres


def tray_obj(radius=0.22, height=0.018, segments=48):
    """Closed flat cylinder (a tray) with its base at z = 0, metres."""
    rows = []
    for z in (0., height):
        rows += [(radius * math.cos(2 * math.pi * k / segments), radius * math.sin(2 * math.pi * k / segments), z) for k in range(segments)]
    rows += [(0., 0., 0.), (0., 0., height)]
    faces = []
    for k in range(segments):
        a, b = k, (k + 1) % segments
        faces += [(a, b, b + segments), (a, b + segments, a + segments), (2 * segments, b, a), (2 * segments + 1, a + segments, b + segments)]
    return ''.join('v %.6f %.6f %.6f\n' % v for v in rows) + ''.join('f %d %d %d\n' % tuple(i + 1 for i in f) for f in faces)


def build(root, soft=False, **solver_options):
    # soft: both geoms declare a soft contact, so the test does not depend on the ARS contact default
    contact = ' solref="0.03 1"' if soft else ''
    source = root / 'source'
    (source / 'tray').mkdir(parents=True)
    (source / 'tray' / 'tray.obj').write_text(tray_obj(), encoding='ascii')
    (source / 'tray' / 'desk.xml').write_text(f'''<mujoco model="desk">
  <asset><mesh name="tray" file="tray.obj"/></asset>
  <worldbody>
    <body name="table"><geom name="top" type="box" size="0.6 0.4 0.02" pos="0 0 {TOP - 0.02}"{contact}/></body>
    <body name="tray" pos="0 0 {TOP + 0.01}"><freejoint name="tray_root"/><geom name="tray" type="mesh" mesh="tray" density="600"{contact}/></body>
  </worldbody>
</mujoco>
''', encoding='utf-8')
    from ars.base.contracts.scene.repo import git_command
    git = git_command(source)
    subprocess.run([*git, 'init', '-q'], check=True)
    subprocess.run([*git, 'config', 'core.autocrlf', 'false'], check=True)
    subprocess.run([*git, 'add', '-A'], check=True)
    subprocess.run([*git, '-c', 'user.name=ars-test', '-c', 'user.email=test@invalid', 'commit', '-q', '-m', 'tray'], check=True)
    pack = root / 'pack'
    pack.mkdir()
    (pack / 'semantics.json').write_text('{}\n', encoding='utf-8')
    manifest = dict(schema_version=2, id='tray-desk', source='multiccd-test', entry='tray/desk.xml', semantics='semantics.json',
                    semantics_sha256=hashlib.sha256((pack / 'semantics.json').read_bytes()).hexdigest())
    (pack / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    scene = dict(schema_version=1, bodies=[], solver='mujoco', control_hz=100, substeps=2, solver_iterations=50, contact_gap=0,
                 ground_height=0., objects=[dict(name='desk', pack=str(pack / 'manifest.json'),
                                                 pack_sha256=hashlib.sha256((pack / 'manifest.json').read_bytes()).hexdigest(),
                                                 source_root=str(source), position=[0., 0., 0.], quaternion=[0., 0., 0., 1.])])
    if solver_options:
        scene['solver_options'] = solver_options
    path = root / 'scene.json'
    path.write_text(json.dumps(scene), encoding='utf-8')
    return path


class MultiCCD(unittest.TestCase):
    def rest_height(self, soft=False, **solver_options):
        ctx = RunContext.create(task_id='multiccd-test', candidate_commit='0' * 40)
        config = load_project(build(ctx.temporary, soft, **solver_options))[0]
        execution = compile_scene(config, device=DEVICE, use_cuda_graph=False, cache=ctx.cache)
        self.addCleanup(execution.close)
        execution.step(300)
        tray = list(execution.model.body_label).index('desk/desk/worldbody/tray')
        with execution.read_state() as state:
            return float(state.body_q.numpy()[tray][2]), config

    def test_flat_mesh_rests_on_box_by_default(self):
        z, config = self.rest_height()
        self.assertIsNone(config.solver_options)  # default: field absent, configuration identity unchanged
        self.assertLess(abs(z - TOP), 0.002, z)

    def test_explicit_single_contact_keeps_previous_behaviour(self):
        # The sink shows with a soft contact (declared here, timeconst 30 ms); the ARS default contact is stiff enough
        # (2 x substep dt) that one contact per pair sinks only ~1 mm.
        z, config = self.rest_height(soft=True, multiccd=False)
        self.assertIs(config.solver_options.multiccd, False)
        self.assertLess(z, TOP - 0.005, 'one contact per pair lets the flat mesh sink')

    def test_contract(self):
        from ars.base.contracts.scene.solver import SolverOptions
        self.assertTrue(multiccd_enabled(None))
        self.assertTrue(multiccd_enabled(SolverOptions()))
        self.assertFalse(multiccd_enabled(SolverOptions(multiccd=False)))
        with self.assertRaises(ValueError):
            SolverOptions(multiccd=1)
        base = dict(schema_version=1, bodies=[dict(name='block', position=[0, 0, 1], half_extents=[.1, .1, .1])], solver='mujoco')
        self.assertIs(SceneConfig.from_dict({**base, 'solver_options': {'multiccd': True}}).to_dict()['solver_options']['multiccd'], True)
        with self.assertRaises(ValueError):
            SceneConfig.from_dict({**base, 'solver': 'xpbd', 'solver_options': {'multiccd': True}})


if __name__ == '__main__':
    unittest.main()
