"""libuipc cloth Effect (cloth_uipc) on the CUDA lane: drape, coupled Franka side-pinch, checkpoint round trip, Nyx and OVRTX.

Contact only: the towel is never attached to the fingers. The pinch is the stage-2 layout (corner over the table edge,
hand approaching along -y, closing axis vertical, lift until the towel hangs free). TIGHT tolerance throughout: the
arm-side load is the finger wrench the effect feeds back, and it must equal the towel weight.
μ=0 drops at a light squeeze; a firm squeeze still holds through IPC cogging (docs/known-gaps/cloth-uipc-cogging.md).
"""
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ars.base.records.artifacts import RunContext

ROOT = Path(__file__).resolve().parents[2]
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
MENAGERIE = ROOT/'third_party/mujoco_menagerie'
TOP = .75                 # table top of the measure fixture
LOAD_TOLERANCE = .05      # arm-side load vs towel weight (measured 0.2-0.7 %)
LIGHT_CLOSE = 15.6        # actuator8 width command for a 2.9 N pre-lift squeeze


def available():
    return DEVICE.startswith('cuda') and importlib.util.find_spec('uipc') is not None


def fixture():
    spec = importlib.util.spec_from_file_location('cloth_measure', ROOT/'tests/fixtures/physics_cloth/measure.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(available(), 'CUDA device and pyuipc required')
class ClothUipcTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = fixture()
        cls.ctx = RunContext.create(task_id='cloth-uipc', candidate_commit='0' * 40)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))

    def drape(self, z, cells, **cloth):
        table = self.m.table(self.tmp/'table', half=(.3, .25, .025), friction=.5)
        raw = dict(schema_version=1, bodies=[], objects=[table], solver='mujoco', control_hz=120, substeps=4,
                   ground_height=0., cloth_uipc=dict(
                       cloths=[dict(name='towel', position=[-.2, -.2, z], size=[.4, .4], cells=[cells, cells], **cloth)],
                       colliders=[dict(body='table/table', friction=.5)]))
        e = self.m.compile_at(self.tmp/'scene', raw, DEVICE, self.ctx.cache)
        self.addCleanup(e.close)
        from ars.base.contracts.physics.coupling import UIPC_MUJOCO, wrench_pairings
        from ars.base.contracts.physics.effects import effect
        u = effect(e, 'cloth_uipc')
        self.assertEqual(wrench_pairings(e.config), [UIPC_MUJOCO])
        self.assertIs(u.feed.pairing, UIPC_MUJOCO)
        return e, u

    def test_scene_start_restores_towel_and_support(self):
        import hashlib
        import shutil
        from unittest.mock import patch
        from ars.world.assets.shapes.shell import grid_surface
        from ars.base.project.loading import load_project
        from ars.front.cli.stability_watch import sealed_coupled
        from ars.world.scene.compiler import compile_scene
        initial = self.tmp/'authored'
        initial.mkdir()
        vertices, faces = grid_surface((.16,.16), (8,8))
        mesh = initial/'sheet.npz'
        np.savez(mesh, vertices=vertices, faces=faces)
        surface = dict(root='.', path=mesh.name, sha256=hashlib.sha256(mesh.read_bytes()).hexdigest(), license='generated')
        raw = dict(schema_version=1, solver='mujoco', control_hz=120, substeps=4, contact_gap=0,
                   bodies=[dict(name='block', position=[0,0,.04], half_extents=[.12,.12,.04])],
                   solver_options=dict(sleep=True), cloth_uipc=dict(colliders=[dict(body='block')],
                       cloths=[dict(name='sheet', position=[-.08,-.08,.16], surface=surface)]))
        scene = initial/'scene.json'
        scene.write_text(json.dumps(raw))
        with patch.dict(os.environ, ARS_DATA_ROOT=str(self.tmp/'runs')):
            row = sealed_coupled(scene, '0'*40)
            self.assertIsNone(row['reason'])
            final = json.loads(next((self.tmp/'runs').rglob('state.json')).read_bytes())
        relocated = self.tmp/'reopened'
        shutil.copytree(initial, relocated)
        ex = compile_scene(load_project(relocated/'scene.json')[0], device=DEVICE, cache=self.ctx.cache, use_cuda_graph=False)
        self.addCleanup(ex.close)
        start = ex.snapshot()
        for key in ('particle_q', 'particle_qd', 'body_q', 'body_qd'):
            np.testing.assert_array_equal(start[key], final[key])
        self.assertLess(np.mean(start['particle_q'], axis=0)[2], .1)

    def test_free_rotating_proxy_has_no_contact_torque(self):
        from ars.base.contracts.physics.effects import effect
        sheets = [dict(name=name, position=[x, -.04, .5], size=[.08, .08], cells=[4, 4])
                  for name, x in [('left', -.48), ('right', .4)]]
        raw = dict(schema_version=1, solver='mujoco', control_hz=120, substeps=4,
                   bodies=[dict(name='block', position=[0., 0., .5], half_extents=[.02, .03, .04])],
                   cloth_uipc=dict(cloths=sheets, colliders=[dict(body='block')]))
        e = self.m.compile_at(self.tmp/'spin', raw, DEVICE, self.ctx.cache)
        self.addCleanup(e.close)
        cloth = effect(e, 'cloth_uipc')
        state = e.state_0
        twist = state.body_qd.numpy()
        twist[0, 3:] = [2., 3., -1.]
        state.body_qd.assign(twist)
        before = cloth._transform(cloth.driven[0])
        cloth.before_control(state)
        after = cloth._transform(cloth.driven[0])
        self.assertGreater(np.linalg.norm(after[:3, :3] - before[:3, :3]), .001)
        np.testing.assert_allclose(cloth.wrench[0, 3:], 0., atol=1e-9)

    def test_idle_free_proxy_then_cloth_load(self):
        from ars.base.contracts.physics.effects import effect
        raw = dict(schema_version=1, solver='mujoco', control_hz=120, substeps=4, contact_gap=0,
                   bodies=[dict(name='block', position=[0, 0, .04], half_extents=[.12, .12, .04])],
                   solver_options=dict(sleep=True),
                   cloth_uipc=dict(cloths=[dict(name='sheet', position=[-.08, -.08, .16],
                                                size=[.16, .16], cells=[8, 8])], colliders=[dict(body='block')]))
        e = self.m.compile_at(self.tmp/'loaded', raw, DEVICE, self.ctx.cache)
        self.addCleanup(e.close)
        u = effect(e, 'cloth_uipc')
        e.step()
        self.assertEqual(float(np.linalg.norm(u.wrench)), 0.)
        e.step(60)
        self.assertLess(u.wrench[0, 2], -.001)

    def test_drape_rests_without_penetration(self):
        e, u = self.drape(.76, 32)
        e.step(120)
        x = u.cloth_positions('towel')
        self.assertTrue(np.isfinite(x).all())
        self.assertGreaterEqual(float(x[:, 2].min()), TOP, 'cloth below the table top')
        self.assertLess(float(x[:, 2].max()), TOP + .01, 'cloth did not settle')
        self.assertLess(float(np.abs(x[:, :2]).max()), .21, 'cloth spread beyond its size')

    def test_checkpoint_round_trip(self):
        e, u = self.drape(.85, 24)
        e.scene_snapshots()
        e.step(4)
        point = e.capture_checkpoint()
        captured = u.cloth_positions('towel').copy()
        e.step(20)
        reference = u.cloth_positions('towel').copy()
        self.assertGreater(float(np.abs(reference - captured).max()), .05, 'cloth should still be falling')
        e.restore_checkpoint(point)
        np.testing.assert_array_equal(u.cloth_positions('towel'), captured)
        e.step(20)
        np.testing.assert_allclose(u.cloth_positions('towel'), reference, rtol=0, atol=1e-6)

    @unittest.skipUnless(importlib.util.find_spec('gs_nyx') is not None, 'Nyx not installed')
    def test_newton_warp_draws_cloth(self):
        self.draws_cloth('newton_warp')

    def test_nyx_draws_cloth(self):
        self.draws_cloth('nyx_fast')

    @unittest.skipUnless(importlib.util.find_spec('ovrtx') is not None and importlib.util.find_spec('pxr') is not None,
                         'OVRTX not installed')
    def test_ovrtx_draws_cloth(self):
        self.draws_cloth('ovrtx_fast')

    def draws_cloth(self, name):
        from ars.world.render.cameras import look_at_matrix
        from ars.world.render.registry import renderers
        e, u = self.drape(.95, 16, color=[.9, .05, .05])
        registry = renderers({**os.environ, 'ARS_RENDER_OVRTX': '1'})
        spec = registry[name]
        self.assertIsNone(spec.availability(e))
        renderer = spec.create(e, self.tmp/name)
        self.addCleanup(renderer.close)
        W, H = 96, 72
        view = dict(width=W, height=H, intrinsics=dict(fx=.9*H, fy=.9*H, cx=(W-1)/2, cy=(H-1)/2),
                    world_from_optical=look_at_matrix((0., -1.6, 1.3), (0., 0., .8)).tolist(),
                    options={} if name == 'newton_warp' else dict(spp=16, denoise=True))

        def red_rows():
            with e.read_state() as state:
                image = renderer.capture(state, view)[0]['color']
            image = np.asarray(image.cpu() if hasattr(image, 'cpu') else image)[..., :3].astype(float)
            image = image * 255 if image.max() <= 1.5 else image
            rows = np.nonzero((image[..., 0] > image[..., 1] + 40) & (image[..., 0] > image[..., 2] + 40))[0]
            self.assertGreater(len(rows), 20, 'red cloth not drawn')
            return rows.mean()
        before = red_rows()
        e.step(90)
        self.assertGreater(red_rows() - before, 3., 'drawn cloth did not follow the simulation down')

    @unittest.skipUnless((MENAGERIE/'franka_emika_panda').is_dir(), 'menagerie submodule missing')
    def test_franka_side_pinch(self):
        for mu, close, holds in ((.8, 0., True), (0., LIGHT_CLOSE, False)):
            with self.subTest(mu=mu):
                result = self.pinch(mu, close)
                if holds:
                    self.assertGreater(result['zmin'], TOP + .05, 'towel not lifted free')
                    self.assertLess(abs(result['load'] - result['weight']) / result['weight'], LOAD_TOLERANCE)
                else:
                    self.assertAlmostEqual(result['squeeze'], 2.9, delta=.5)
                    self.assertLess(result['zmax'], TOP + .03, 'frictionless light pinch should drop the towel')

    def pinch(self, mu, close):
        from scipy.spatial.transform import Rotation
        from ars.base.contracts.physics.effects import effect
        from ars.base.contracts.scene.rules import resolve
        from ars.world.robots.tcp import TcpSolver
        root = self.tmp/f'pinch-{mu}'
        manifest = ROOT/'content/robots/arms/franka-panda/manifest.json'
        # speed_fraction 1: the scripted close (0.3 s), settle (3 s) and lift (1.2 s) assume the Panda's full datasheet
        # joint and gripper speed (control stack; at the default 0.2 the 80 mm hand needs 4 s to close).
        robot = dict(name='arm', pack=str(manifest), source_root=str(MENAGERIE),
                     position=[.335, .62, .55], speed_fraction=1.)
        corner = np.array([.335, 0., TOP + .004])
        hand = np.stack([[-1., 0, 0], [0, 0, -1.], [0, -1., 0]], 1)   # hand x, y (closing), z (approach) in world
        quaternion = Rotation.from_matrix(hand).as_quat().tolist()
        targets = dict(pre=corner + [0, .12, 0], grasp=corner, up=corner + [0, 0, .35])
        seed = self.m.compile_at(root/'ik', dict(schema_version=1, bodies=[], solver='mujoco', robots=[robot],
                                                 control_hz=120, substeps=4, ground_height=0.), 'cpu', self.ctx.cache)
        try:
            ik = TcpSolver(seed, 'arm')
            q = {k: ik.solve([*p, *quaternion])['inputs'] for k, p in targets.items()}
            joints = dict(zip(ik.local.problem.joints, ik.local.problem.actuators))
        finally:
            seed.close()
        robot['initial_joints'] = {j: float(q['pre'][a]) for j, a in joints.items()}
        robot['initial_joints'].update(finger_joint1=.04, finger_joint2=.04)
        size = .2
        table = self.m.table(root/'table', half=(.3, .3, .025), friction=.3)
        raw = dict(schema_version=1, bodies=[], objects=[table], robots=[robot], solver='mujoco', control_hz=120,
                   substeps=4, solver_iterations=100, ground_height=0., cloth_uipc=dict(
                       cloths=[dict(name='towel', position=[.36 - size*np.sqrt(2), 0., TOP + .004], size=[size, size],
                                    cells=[20, 20], quaternion=Rotation.from_euler('z', -45, degrees=True).as_quat().tolist())],
                       colliders=[dict(body='table/table', friction=.3), dict(body='arm/left_finger', friction=mu),
                                  dict(body='arm/right_finger', friction=mu)]))
        e = self.m.compile_at(root/'scene', raw, DEVICE, self.ctx.cache)
        self.addCleanup(e.close)
        u = effect(e, 'cloth_uipc')
        labels = list(e.model.body_label)
        fingers = [resolve(labels, 'arm/left_finger'), resolve(labels, 'arm/right_finger')]
        arm = list(joints.values())

        def drive(a, b, s, grip, steps):
            for k in range(steps):
                t = min(1., s * (k + 1) / steps)
                t = t * t * (3 - 2 * t)
                command = {n: float(q[a][n] + (q[b][n] - q[a][n]) * t) for n in arm}
                e.robots.set_actuator_controls('arm', {**command, 'actuator8': float(grip(k / steps))})
                e.step()
        drive('pre', 'pre', 1., lambda s: 255., 36)
        drive('pre', 'grasp', 1., lambda s: 255., 84)
        drive('grasp', 'grasp', 1., lambda s: 255. + (close - 255.) * min(1., s * 10), 360)   # fingers settle ~2 s
        squeeze = (u.wrench[fingers[1], 2] - u.wrench[fingers[0], 2]) / 2
        drive('grasp', 'up', 1., lambda s: close, 144)
        loads = []
        for _ in range(60):
            drive('up', 'up', 1., lambda s: close, 1)
            loads.append(-u.wrench[fingers, 2].sum())
        x = u.cloth_positions('towel')
        return dict(squeeze=float(squeeze), weight=size * size * .3 * 9.81, load=float(np.mean(loads)), zmin=float(x[:, 2].min()),
                    zmax=float(x[:, 2].max()))


    def test_pinned_sets_auto_colliders_goals_and_cloth_state(self):
        from ars.app.runtime.observe.cloth_state import cloth_state
        from ars.base.contracts.physics.effects import effect
        from ars.base.tasks.definition import Goal
        from ars.base.tasks.goals import GoalEvaluator
        from ars.front.agent_terminal.tools.cloth import uipc_cloths

        import json
        (self.tmp/'evidence').mkdir(exist_ok=True)
        (self.tmp/'evidence/towel.json').write_text(json.dumps(dict(fixed_sets={'left_edge': dict(frame='world', level='observed', cue='clamp')})))
        table = self.m.table(self.tmp/'table', half=(.3, .25, .025), friction=.5)
        uipc_cfg, report = uipc_cloths([
            dict(name='towel', kind='grid', center=[0., 0., .82], size=[.2, .12], spacing=.02, fabric='terry',
                 sets=[dict(name='left_edge', axis=0, lower=0., upper=.005),
                       dict(name='right_edge', axis=0, lower=.195, upper=.205)],
                 fixed_sets=['left_edge'])
        ], self.tmp)
        self.assertEqual(report['backend'], 'uipc')
        self.assertTrue(uipc_cfg['auto_colliders'])
        raw = dict(schema_version=1, bodies=[], objects=[table], solver='mujoco', control_hz=120, substeps=4,
                   ground_height=0., cloth_uipc=uipc_cfg)
        e = self.m.compile_at(self.tmp/'scene_pin', raw, DEVICE, self.ctx.cache)
        self.addCleanup(e.close)
        u = effect(e, 'cloth_uipc')
        e.scene_snapshots()
        e.step(60)
        snap = e.snapshot()
        self.assertEqual(snap['schema'], 'ars.particle-state.v4')
        self.assertIn('towel/left_edge', snap['particle_sets'])
        # Left edge stayed pinned at z ~= 0.82 while right edge drooped below 0.78.
        left_z = Goal.parse(dict(kind='particle_set_axis', subject='towel/left_edge', index=2, stat='mean', lower=.815, upper=.825))
        right_z = Goal.parse(dict(kind='particle_set_axis', subject='towel/right_edge', index=2, stat='mean', lower=.60, upper=.79))
        left_z.bind(e.config); right_z.bind(e.config)
        self.assertTrue(GoalEvaluator(left_z)(snap).success)
        self.assertTrue(GoalEvaluator(right_z)(snap).success)
        # ars_cloth_state readout works on cloth_uipc including Goal leaves.
        cs = cloth_state(e, 'towel', ['left_edge', 'right_edge', 'all'],
                         [dict(kind='particle_set_distance', subject='towel/left_edge', other='towel/right_edge', lower=0., upper=.25)])
        self.assertEqual(cs['solver']['backend'], 'uipc')
        self.assertAlmostEqual(cs['sets']['left_edge'][2], .82, places=3)
        self.assertLess(cs['sets']['right_edge'][2], .79)
        self.assertGreater(cs['leaves'][0]['value'], .05)
        # Checkpoint round-trip preserves pinned edge & free drape.
        point = e.capture_checkpoint()
        before = u.cloth_positions('towel').copy()
        e.step(20)
        e.restore_checkpoint(point)
        np.testing.assert_array_equal(u.cloth_positions('towel'), before)

    @unittest.skipUnless(importlib.util.find_spec('gs_nyx') is not None, 'Nyx not installed')
    def test_recording_replay_moves_uipc_cloth_in_nyx(self):
        from ars.world.render.cameras import look_at_matrix
        from ars.world.render.registry import renderers
        from ars.world.physics.core.render_export import RecordedPoses

        e, u = self.drape(.95, 16, color=[.9, .05, .05])
        s0 = e.snapshot()
        e.step(90)
        s1 = e.snapshot()
        poses = RecordedPoses(e)
        spec = renderers()['nyx_fast']
        renderer = spec.create(e, self.tmp/'nyx_replay')
        self.addCleanup(renderer.close)
        W, H = 96, 72
        view = dict(width=W, height=H, intrinsics=dict(fx=.9*H, fy=.9*H, cx=(W-1)/2, cy=(H-1)/2),
                    world_from_optical=look_at_matrix((0., -1.6, 1.3), (0., 0., .8)).tolist(),
                    options=dict(spp=16, denoise=True))

        def red_row(sample):
            poses.set(sample['body_q'], sample['particle_q'])
            image = renderer.capture(poses.state, view)[0]['color']
            image = np.asarray(image.cpu() if hasattr(image, 'cpu') else image)[..., :3].astype(float)
            image = image * 255 if image.max() <= 1.5 else image
            rows = np.nonzero((image[..., 0] > image[..., 1] + 40) & (image[..., 0] > image[..., 2] + 40))[0]
            self.assertGreater(len(rows), 20)
            return float(rows.mean())

        self.assertGreater(red_row(s1) - red_row(s0), 3., 'RecordedPoses did not move cloth_uipc vertices')


    def _make_finger_robot(self, out):
        import hashlib, json, subprocess
        from ars.world.assets.build.pack import write_pack
        source = out / 'source'
        rig = source / 'finger'
        rig.mkdir(parents=True, exist_ok=True)
        (rig / 'model.xml').write_text("""<mujoco model="finger">
        <worldbody><body name="base" pos="0 0 0.5">
          <body name="tip" pos="0 0 0">
            <joint name="z" type="slide" axis="0 0 1" range="-0.5 0.5"/>
            <geom name="tip_box" type="box" size="0.02 0.02 0.02" mass="0.2"/>
          </body>
        </body></worldbody>
        <actuator><position name="z" joint="z" kp="2000" kv="50" ctrlrange="-0.5 0.5"/></actuator>
        <keyframe><key name="home" qpos="0" ctrl="0"/></keyframe>
        </mujoco>""")
        for args in (['init', '-q'], ['add', '.'], ['-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 'f']):
            subprocess.run(['git', '-C', str(source), *args], check=True)
        write_pack(out, 'finger', 'finger/model.xml')
        folder = out / 'packs/finger'
        sem = folder / 'semantics.json'
        sem.write_text('{"home":"home"}')
        mf = folder / 'manifest.json'
        mf.write_text(json.dumps(dict(json.loads(mf.read_text()), semantics_sha256=hashlib.sha256(sem.read_bytes()).hexdigest())))
        sha = hashlib.sha256(mf.read_bytes()).hexdigest()
        return dict(name='finger', pack=str(mf), source_root=str(source), pack_sha256=sha, position=[0, 0, 0], quaternion=[0, 0, 0, 1])

    def _make_plane_object(self, out, *, pos='0 0 0.40', euler='0 0 0'):
        import hashlib, subprocess
        from ars.world.assets.build.pack import write_pack
        source = out / 'source'
        pl = source / 'shelf'
        pl.mkdir(parents=True, exist_ok=True)
        (pl / 'model.xml').write_text(f"""<mujoco model="shelf">
        <compiler angle="radian"/>
        <worldbody>
          <geom name="deck_plane" type="plane" pos="{pos}" euler="{euler}" size="0.5 0.5 0.01"/>
        </worldbody>
        </mujoco>""")
        for args in (['init', '-q'], ['add', '.'], ['-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 'p']):
            subprocess.run(['git', '-C', str(source), *args], check=True)
        write_pack(out, 'shelf', 'shelf/model.xml')
        mf = out / 'packs/shelf/manifest.json'
        sha = hashlib.sha256(mf.read_bytes()).hexdigest()
        return dict(name='shelf', pack=str(mf), source_root=str(source), pack_sha256=sha, position=[0, 0, 0], quaternion=[0, 0, 0, 1])

    def test_default_auto_colliders_block_bowl_and_robot_finger(self):
        import warnings
        from ars.base.contracts.physics.effects import effect
        from ars.base.contracts.scene.config import SceneConfig
        from ars.world.scene.compiler import compile_scene

        robot = self._make_finger_robot(self.tmp / 'finger')
        raw = dict(
            schema_version=1, solver='mujoco', control_hz=120, substeps=4, ground_height=0.0,
            bodies=[dict(name='bowl', position=[0.07, 0.0, 0.345], half_extents=[0.03, 0.03, 0.02], density=2500.0)],
            model_robots=[robot],
            cloth_uipc=dict(
                cloths=[dict(
                    name='towel', position=[-0.15, -0.15, 0.30], size=[0.30, 0.30], cells=[12, 12],
                    sets=[dict(name='left', axis=0, lower=-0.01, upper=0.01),
                          dict(name='right', axis=0, lower=0.29, upper=0.31)],
                    fixed_sets=['left', 'right'],
                )],
            ),
        )
        cfg = SceneConfig.from_dict(raw)
        self.assertTrue(cfg.cloth_uipc.auto_colliders)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            e = compile_scene(cfg, device=DEVICE, use_cuda_graph=False, cache=self.ctx.cache)
        self.addCleanup(e.close)
        u = effect(e, 'cloth_uipc')
        self.assertEqual(u.unmirrored_colliders, ())
        self.assertEqual([w for w in caught if 'cloth_uipc:' in str(w.message)], [])
        bowl_idx = list(e.model.body_label).index('bowl')
        tip_idx = next(i for i, l in enumerate(e.model.body_label) if l.endswith('/tip'))
        max_wrench = 0.0
        for _ in range(90):
            e.robots.set_actuator_controls('finger', dict(z=-0.26))
            e.step()
            max_wrench = max(max_wrench, float(np.linalg.norm(u.wrench)))
        q = e.state_0.body_q.numpy()
        towel_z = u.cloth_positions('towel')[:, 2]
        # Neither the unlisted bowl nor the robot finger can pass through the towel.
        self.assertGreater(float(q[bowl_idx, 2]), 0.20, 'unlisted bowl fell through towel')
        self.assertLess(float(q[bowl_idx, 2]), 0.345, 'towel launched the bowl above its release height')
        self.assertGreater(float(q[tip_idx, 2]), float(towel_z.min()), 'robot finger passed below deformed towel')
        self.assertLess(float(towel_z.min()), 0.285, 'robot finger did not depress towel')
        self.assertGreater(max_wrench, 0.5, 'missing two-way reaction wrench on auto-mirrored colliders')

    def test_plane_shape_collides_by_default_horizontal_and_tilted(self):
        import math
        from ars.base.contracts.physics.effects import effect
        from ars.base.contracts.scene.config import SceneConfig
        from ars.world.scene.compiler import compile_scene

        # Horizontal explicit PLANE at z=0.40 with implicit_ground=False
        shelf = self._make_plane_object(self.tmp / 'plane_flat', pos='0 0 0.40', euler='0 0 0')
        raw = dict(
            schema_version=1, solver='mujoco', control_hz=120, substeps=4, implicit_ground=False,
            bodies=[dict(name='anchor', position=[1.0, 0.0, 0.5], half_extents=[0.05, 0.05, 0.05], density=1000.0)],
            objects=[shelf],
            cloth_uipc=dict(cloths=[dict(name='towel', position=[-0.1, -0.1, 0.50], size=[0.2, 0.2], cells=[8, 8])]),
        )
        e = compile_scene(SceneConfig.from_dict(raw), device=DEVICE, use_cuda_graph=False, cache=self.ctx.cache)
        self.addCleanup(e.close)
        u = effect(e, 'cloth_uipc')
        self.assertTrue(any('deck_plane' in p.label for p in u.plane_proxies))
        e.step(60)
        z = u.cloth_positions('towel')[:, 2]
        self.assertGreaterEqual(float(z.min()), 0.399, 'cloth penetrated horizontal plane')
        self.assertLess(float(z.max()), 0.42, 'cloth did not settle onto horizontal plane')

        # Tilted explicit PLANE (pitched 20 deg about +Y -> normal = (sin(0.35), 0, cos(0.35)))
        tilt = 0.35
        ramp = self._make_plane_object(self.tmp / 'plane_tilt', pos='0 0 0.40', euler=f'0 {tilt} 0')
        raw_tilt = dict(
            schema_version=1, solver='mujoco', control_hz=120, substeps=4, implicit_ground=False,
            bodies=[dict(name='anchor', position=[1.0, 0.0, 0.5], half_extents=[0.05, 0.05, 0.05], density=1000.0)],
            objects=[ramp],
            cloth_uipc=dict(
                collider_friction=0.1,
                cloths=[dict(name='towel', position=[-0.05, -0.05, 0.50], size=[0.1, 0.1], cells=[6, 6])],
            ),
        )
        et = compile_scene(SceneConfig.from_dict(raw_tilt), device=DEVICE, use_cuda_graph=False, cache=self.ctx.cache)
        self.addCleanup(et.close)
        ut = effect(et, 'cloth_uipc')
        et.step(70)
        pts = ut.cloth_positions('towel')
        normal = np.array([math.sin(tilt), 0.0, math.cos(tilt)])
        signed = (pts - np.array([0.0, 0.0, 0.40])) @ normal
        self.assertGreaterEqual(float(signed.min()), -1e-4, 'cloth penetrated tilted plane')
        self.assertGreater(float(pts[:, 0].mean()), 0.02, 'cloth did not slide down tilted plane')

    def test_opt_out_auto_colliders_false_warns_unmirrored_bodies(self):
        import warnings
        from ars.base.contracts.physics.effects import effect
        from ars.base.contracts.scene.config import SceneConfig
        from ars.world.scene.compiler import compile_scene

        robot = self._make_finger_robot(self.tmp / 'warn_finger')
        shelf = self._make_plane_object(self.tmp / 'warn_plane', pos='0 0 0.40', euler='0 0 0')
        raw = dict(
            schema_version=1, solver='mujoco', control_hz=120, substeps=4, implicit_ground=False,
            bodies=[dict(name='bowl', position=[0.08, 0.0, 0.50], half_extents=[0.03, 0.03, 0.02], density=1000.0)],
            objects=[shelf],
            model_robots=[robot],
            cloth_uipc=dict(
                auto_colliders=False,
                cloths=[dict(name='towel', position=[-0.1, -0.1, 0.50], size=[0.2, 0.2], cells=[6, 6])],
            ),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            e = compile_scene(SceneConfig.from_dict(raw), device=DEVICE, use_cuda_graph=False, cache=self.ctx.cache)
        self.addCleanup(e.close)
        u = effect(e, 'cloth_uipc')
        msgs = [str(w.message) for w in caught if 'cloth_uipc:' in str(w.message)]
        self.assertEqual(len(msgs), 1)
        for token in ('bowl', '/tip', 'deck_plane'):
            self.assertIn(token, msgs[0])
            self.assertTrue(any(token in name for name in u.unmirrored_colliders), (token, u.unmirrored_colliders))

    def test_wiping_and_peeling_reject_unsupported_tools_cuda(self):
        from ars.base.contracts.scene.config import SceneConfig
        from ars.world.scene.compiler import compile_scene

        counter = dict(name='counter', position=[0, 0, 0.05], half_extents=[0.2, 0.2, 0.05], density=1000.0)
        for label, extra, tool_name in [
            ('water', dict(particles=[dict(name='water', material='water', spacing_m=0.015, fill=dict(volume_ml=30., region=[[-0.05, -0.05, 0.11], [0.05, 0.05, 0.18]]))]), 'water'),
            ('sand', dict(particles=[dict(name='sand', material='sand', spacing_m=0.02, fill=dict(volume_ml=30., region=[[-0.05, -0.05, 0.11], [0.05, 0.05, 0.18]]))], particle_options=dict(min_rtf=0.001)), 'sand'),
            ('cargo', dict(cloth_uipc=dict(
                cloths=[dict(name='towel', position=[-.05, -.05, .12], size=[.1, .1], cells=[4, 4])],
                cargo=[dict(name='parcel', position=[0, 0, .18], mass=.1, half_extents=[.01]*3,
                            radius=.002, color=[1, 0, 0])])), 'parcel'),
        ]:
            with self.subTest(wiping=label):
                raw = dict(
                    schema_version=1, solver='mujoco', control_hz=120, substeps=4, ground_height=0.0,
                    bodies=[counter],
                    contaminated_surfaces=[dict(name='top', shape='counter', tools=[dict(body=tool_name, **{'class': 'cloth'})])],
                    **extra,
                )
                with self.assertRaisesRegex(ValueError, f"unsupported tool {tool_name!r}"):
                    compile_scene(SceneConfig.from_dict(raw), device=DEVICE, use_cuda_graph=False, cache=self.ctx.cache)

        apple = dict(name='apple', position=[0, 0, 0.1], half_extents=[0.04, 0.04, 0.04], density=900.0)
        for label, extra, blade_body in [
            ('water', dict(particles=[dict(name='water', material='water', spacing_m=0.015, fill=dict(volume_ml=20., region=[[0.2, 0, 0.1], [0.25, 0.05, 0.15]]))]), 'water'),
            ('rag', dict(one_way={}, cloths=[dict(name='rag', position=[0.2, 0, 0.2], size=[0.1, 0.1], cells=[4, 4], areal_density=0.2, particle_radius=0.002, tri_ke=100., tri_ka=100., tri_kd=0.1, edge_ke=1., edge_kd=0.01)]), 'rag'),
        ]:
            with self.subTest(peeling=label):
                raw = dict(
                    schema_version=1, solver='mujoco', control_hz=120, substeps=4, ground_height=0.0,
                    bodies=[apple],
                    peeling=dict(name='apple_peel', body='apple', radii=[0.04, 0.04, 0.04],
                                 blade=dict(body=blade_body, edge=[[0, -0.02, 0], [0, 0.02, 0]], feed=[1, 0, 0], half_thickness=0.001)),
                    **extra,
                )
                with self.assertRaisesRegex(ValueError, blade_body):
                    compile_scene(SceneConfig.from_dict(raw), device=DEVICE, use_cuda_graph=False, cache=self.ctx.cache)


if __name__ == '__main__':
    unittest.main()
