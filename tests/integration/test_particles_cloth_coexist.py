"""CUDA integration tests for particles (PBF liquids + surface_fluids + MPM granular) + cloth_uipc coexistence.

Verifies:
1. Combined milk-pour (PBF + 2D surface_fluid latte heart) and drawstring bag in a bin (cloth_uipc Bag + cargo) in
   one CUDA execution without implicit LiquidShell: both pour metrics (heart_iou, symmetry, volume, spill) and bag
   closure/hoist metrics (closed width, cargo retention, bin clearance, zero intersections, fork load) pass,
   mid-run checkpoint/restore is exact and reproduces surface_fluids bit-identically, and the bag's first replayed
   step stays within libuipc's replay noise (libuipc is not run-to-run deterministic; numbers in _uipc_replay.py)
   and its 30-step replay stays within the drift the solver had before a moving proxy loosened it,
   and recording replay + Nyx renders smooth continuous milk, live crema texture, and Loop-subdivided nylon bag.
2. One-way particle-cloth contact (no silent pass-through): both PBF milk and MPM sand dropped onto a cloth_uipc
   sheet with liquid_shell=None are physically caught/deflected above the cloth.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from ars.base.contracts.physics.effects import effect
from ars.base.project.loading import load_project
from ars.base.records.state import validate_state
from ars.base.tasks.definition import Goal, load_task
from ars.base.tasks.goals import GoalEvaluator
from ars.world.assets.shapes import bags
from ars.world.assets.build.pack import write_pack
from ars.world.physics.probes.cloth.intersection import intersected_triangles
from ars.world.physics.core.render_export import RecordedPoses
from ars.world.scene.compiler import compile_scene

from _uipc_replay import (REPLAY_HORIZON_MAX_M, REPLAYS, checkpoint_differences, replay_bound, replay_spread,
                          restore_differences, uipc_state)

ROOT = Path(__file__).resolve().parents[2]
LATTE_DIR = ROOT / 'examples' / 'fluids-granular' / 'latte-art'
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')

BIN_X = 0.48
BIN_Y = 0.0
BIN_INNER_X = 0.145
BIN_INNER_Y = 0.205
BIN_WALL = 0.012
BIN_H = 0.20


def _import_pour():
    p = str(LATTE_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)
    import pour
    return pour


def _build_picker_pack(out: Path):
    source = out / 'source'
    shutil.rmtree(source, ignore_errors=True)
    rig = source / 'picker'
    rig.mkdir(parents=True, exist_ok=True)
    z = 0.273
    back, tip = 0.250, 0.108
    lift_range = '-0.18 0.79'
    (rig / 'model.xml').write_text(f"""<mujoco model="picker">
    <worldbody><body name="rail">
      <joint name="travel" type="slide" axis="1 0 0" range="-.3 1.5"/>
      <geom type="box" size=".038 .03 .04" pos="0 0 .91" mass="1" rgba=".13 .16 .2 1"/>
      <body name="fork" pos="0 0 {z}">
        <joint name="lift" type="slide" axis="0 0 1" range="{lift_range}"/>
        <frame quat="1 0 0 0">
          <geom type="box" size=".011 .012 .29" pos="{back} 0 .28" mass=".4" rgba=".36 .4 .5 1"/>
          <geom type="box" size="{abs(back - tip) / 2 + .002} .005 .005" pos="{(back + tip) / 2} 0 0" mass=".25" rgba=".9 .58 .09 1"/>
          <geom type="box" size=".005 .006 .037" pos="{tip} 0 .032" mass=".05" rgba=".9 .58 .09 1"/>
        </frame>
      </body>
    </body></worldbody>
    <actuator>
      <position name="x" joint="travel" kp="3000" kv="135" ctrlrange="-.3 1.5"/>
      <position name="z" joint="lift" kp="4000" kv="98" ctrlrange="{lift_range}"/>
    </actuator><keyframe><key name="home" qpos="0 0" ctrl="0 0"/></keyframe></mujoco>""", encoding='utf-8')
    for args in (['init', '-q'], ['add', '.'], ['-c', 'user.name=test', '-c', 'user.email=ars@example.invalid',
                                               'commit', '-qm', 'picker']):
        subprocess.run(['git', '-C', str(source), *args], check=True)
    write_pack(out, 'picker', 'picker/model.xml')
    folder = out / 'packs' / 'picker'
    semantics = folder / 'semantics.json'
    semantics.write_text('{"home":"home"}', encoding='utf-8')
    manifest = folder / 'manifest.json'
    manifest.write_text(json.dumps(dict(
        json.loads(manifest.read_text(encoding='utf-8')),
        semantics_sha256=hashlib.sha256(semantics.read_bytes()).hexdigest(),
    )), encoding='utf-8')
    return dict(name='picker', pack=str(manifest), source_root=str(source),
                position=[BIN_X, BIN_Y, 0.0], quaternion=[0.0, 0.0, 0.0, 1.0])


def build_combined_scene(root: Path):
    """Build one scene combining latte-art milk pour + surface_fluid with a drawstring bag in a bin."""
    latte_raw = json.loads((LATTE_DIR / 'scene.json').read_text(encoding='utf-8'))
    latte_rig = dict(latte_raw['robots'][0])
    latte_rig['pack'] = str((LATTE_DIR / latte_rig['pack']).resolve())
    latte_rig['source_root'] = str(LATTE_DIR.resolve())
    picker_rig = _build_picker_pack(root)

    # 4-wall open-top bin around the drawstring bag.
    half_y = BIN_INNER_Y + BIN_WALL
    wall_x = BIN_INNER_X + 0.5 * BIN_WALL
    wall_y = BIN_INNER_Y + 0.5 * BIN_WALL
    statics = [
        dict(name='bin_left', kind='box', position=[BIN_X - wall_x, BIN_Y, 0.5 * BIN_H],
             half_extents=[0.5 * BIN_WALL, half_y, 0.5 * BIN_H]),
        dict(name='bin_right', kind='box', position=[BIN_X + wall_x, BIN_Y, 0.5 * BIN_H],
             half_extents=[0.5 * BIN_WALL, half_y, 0.5 * BIN_H]),
        dict(name='bin_front', kind='box', position=[BIN_X, BIN_Y - wall_y, 0.5 * BIN_H],
             half_extents=[BIN_INNER_X, 0.5 * BIN_WALL, 0.5 * BIN_H]),
        dict(name='bin_back', kind='box', position=[BIN_X, BIN_Y + wall_y, 0.5 * BIN_H],
             half_extents=[BIN_INNER_X, 0.5 * BIN_WALL, 0.5 * BIN_H]),
    ]

    items = [
        dict(name=f'parcel{i}', position=[BIN_X + dx, BIN_Y + dy, 0.156], mass=0.21,
             half_extents=[0.028, 0.028, 0.032], radius=0.008, color=color)
        for i, (dx, dy, color) in enumerate([
            (-0.035, -0.029, [1.0, 0.35, 0.05]),
            (0.035, -0.029, [0.63, 0.12, 0.19]),
            (0.0, 0.037, [0.95, 0.76, 0.19]),
        ])
    ]
    bag = dict(kind='bag', name='bag', handles='drawstring', radius=0.115, film='nylon',
               position=[BIN_X, BIN_Y, 0.003])

    raw = dict(
        schema_version=1,
        solver='mujoco',
        control_hz=60,
        substeps=4,
        contact_gap=0.0,
        bodies=[],
        statics=statics,
        robots=[latte_rig, picker_rig],
        particles=latte_raw['particles'],
        particle_options=dict(latte_raw['particle_options'], min_rtf=0.001),
        cloth_uipc=dict(
            cloths=[bag],
            cargo=items,
            tolerance='tight',
            d_hat=0.00022,
            cloth_friction=0.02,
            colliders=[
                dict(body='picker/fork', friction=0.25),
                dict(body='world', friction=0.25),
            ],
        ),
    )
    scene_path = root / 'scene.json'
    scene_path.write_text(json.dumps(raw, indent=2), encoding='utf-8')
    return scene_path


def _payload_vertical_speed(cloth):
    masses = {spec.name: spec.mass for spec, _ in cloth.extension('bags').cargo}
    start = sum(cloth.counts)
    momentum = 0.0
    for name, count, _, _ in cloth.extras:
        if name in masses:
            momentum += masses[name] * cloth.velocities[start:start + count, 2].mean()
        start += count
    return float(momentum / sum(masses.values()))


def _drive_combined(execution, step, pour, layer, cloth):
    t = step / 60.0
    # 1. Latte art heart pour (left station)
    z_surf_w = pour.CUP_FLOOR_Z + (layer._host_scalars[layer.S_Z_SURF] - layer.profile.floor)
    spout_xyz, pitch = pour.trajectory_heart(t, z_surf_w)
    execution.robots.set_actuator_controls('rig', pour.controls_for_spout(spout_xyz, pitch))

    # 2. Drawstring bag cinch + hoist out of bin + lateral carry (right station)
    def ramp(a, b):
        return float(0.5 - 0.5 * np.cos(np.pi * np.clip((t - a) / (b - a), 0.0, 1.0)))

    z = 0.40 * ramp(0.05, 0.65) + 0.34 * ramp(0.55, 1.35)
    if 0.65 <= t < 4.5 and cloth.extension('bags').cargo:
        gain = 0.065 * (ramp(0.65, 1.0) - ramp(4.0, 4.5))
        z -= gain * _payload_vertical_speed(cloth)
    x = 0.32 * ramp(1.6, 3.6)
    execution.robots.set_actuator_controls('picker', dict(x=x, z=z))
    execution.step()


def _cargo_intersections(u, hulls):
    triangles = u.cloth_positions('bag')[u.rest_geometry('bag')[0]]
    hits = 0
    for (spec, (slot, _, _)), planes in zip(u.extension('bags').cargo, hulls):
        transform = np.asarray(u.scene.geometries().find(slot)[0].geometry().transforms().view())[0]
        local = (triangles - transform[:3, 3]) @ np.linalg.inv(transform[:3, :3]).T
        nearby = ((local.min(1) < spec.half_extents) & (local.max(1) > -np.array(spec.half_extents))).all(1)
        hits += len(intersected_triangles(local[nearby], planes))
    return hits


def _look_at(eye, target, up=(0.0, 0.0, 1.0)):
    eye, target, up = (np.asarray(v, dtype=np.float64) for v in (eye, target, up))
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    m = np.eye(4, dtype=np.float64)
    m[:3, 0] = right
    m[:3, 1] = down
    m[:3, 2] = fwd
    m[:3, 3] = eye
    return m


def _pinhole(width, height, fov_deg, eye, target, spp=8):
    fy = 0.5 * height / np.tan(np.radians(0.5 * fov_deg))
    return dict(
        width=width, height=height,
        intrinsics=dict(fx=float(fy), fy=float(fy), cx=0.5 * (width - 1), cy=0.5 * (height - 1)),
        world_from_optical=_look_at(eye, target),
        options={'spp': spp, 'denoise': True},
    )


def run_demo_and_verify(out_dir: Path, device: str = 'cuda:0', cache: Path | None = None,
                        render_video: bool = False):
    from scipy.spatial import ConvexHull
    from ars.world.render.nyx.renderer import NyxStreamRenderer

    pour = _import_pour()
    task = load_task(LATTE_DIR / 'task.json')
    scene_path = build_combined_scene(out_dir)
    config, _ = load_project(scene_path)
    e = compile_scene(config, device=device, use_cuda_graph=True,
                      checkpoints=False if render_video else 'boundaries',
                      cache=cache or (out_dir / 'cache'))
    u = effect(e, 'cloth_uipc')
    sf_sys = effect(e, 'surface_fluid').render()
    layer = sf_sys.layers[0]
    items = [c.name for c in config.cloth_uipc.cargo]
    hulls = [ConvexHull(v).equations for _, (_, v, _) in u.extension('bags').cargo]
    latte_eval = GoalEvaluator(task.goal)
    closed_eval = GoalEvaluator(Goal.parse(bags.closed('bag', 0.019)))

    renderer = None
    video_frames = []
    recorded_samples = []
    if render_video:
        renderer = NyxStreamRenderer(e, out_dir / 'nyx', id='nyx_fast', mode='FastPathTracer',
                                     anti_aliasing='MSAA_2X', appearance=pour.cafe_appearance())
    wide_view = _pinhole(1280 if render_video else 320, 720 if render_video else 200, 44.0,
                         eye=(0.34, -1.08, 0.62), target=(0.30, 0.0, 0.22),
                         spp=32 if render_video else 8)
    cup_view = _pinhole(512, 512, 34.0, eye=(0.0, -0.02, 0.28), target=(0.0, 0.0, 0.06), spp=32)

    bag_rows = []
    intersections = 0
    cp_metrics = {}
    try:
        assert u.extension('liquid') is None, 'LiquidShell must not bind implicitly'
        assert u.shell_collider is not None, 'One-way ShellCollider must bind for coexistence'
        assert e.captured, f'Expected CUDA graph capture: {e.capture_error}'

        for step in range(330):
            _drive_combined(e, step, pour, layer, u)
            snap = e.snapshot()
            if step in (0, 150, 329):
                validate_state(snap)
                recorded_samples.append(snap)
            latte_eval(snap)
            row = dict(snap['cloth_uipc']['bags']['bag'])
            fork_w = next((f for k, (f, _) in u.body_wrenches().items() if k.endswith('/fork')), np.zeros(3))
            row['load_N'] = -float(fork_w[2])
            row['min_z'] = float(u.cloth_positions('bag')[:, 2].min())
            bag_rows.append(row)
            if step % 10 == 0:
                intersections += _cargo_intersections(u, hulls)
            if step == 150 and not render_video:
                cp = e.capture_checkpoint()
                captured = uipc_state(e, u)
                # Reference advance 150 -> 180
                _drive_combined(e, 150, pour, layer, u)
                bag_first = u.positions.copy()
                bag_straight = [bag_first]
                for k in range(151, 180):
                    _drive_combined(e, k, pour, layer, u)
                    bag_straight.append(u.positions.copy())
                foam_ref = layer.foam.numpy().copy()
                crema_ref = layer.crema.numpy().copy()
                u_ref = layer.u.numpy().copy()
                flags_ref = e.model.particle_flags.numpy().copy()
                # Restore (exact) and replay 150 -> 180: surface_fluids bit-identical
                e.restore_checkpoint(cp)
                restore_diffs = restore_differences(e, u, captured)
                recapture_diffs = checkpoint_differences(e.capture_checkpoint(), cp)
                _drive_combined(e, 150, pour, layer, u)
                replays = [u.positions.copy()]
                horizon = float(np.abs(replays[0] - bag_first).max())
                for k in range(151, 180):
                    _drive_combined(e, k, pour, layer, u)
                    horizon = max(horizon, float(np.abs(u.positions - bag_straight[k - 150]).max()))
                cp_metrics = dict(
                    foam_exact=bool(np.array_equal(layer.foam.numpy(), foam_ref)),
                    crema_exact=bool(np.array_equal(layer.crema.numpy(), crema_ref)),
                    vel_exact=bool(np.array_equal(layer.u.numpy(), u_ref)),
                    flags_exact=bool(np.array_equal(e.model.particle_flags.numpy(), flags_ref)),
                )
                # More restored replays of step 150: libuipc's replay noise of this state (not run-to-run deterministic)
                for _ in range(REPLAYS - 1):
                    e.restore_checkpoint(cp)
                    restore_diffs += restore_differences(e, u, captured)
                    _drive_combined(e, 150, pour, layer, u)
                    replays.append(u.positions.copy())
                error, noise = replay_spread(bag_first, replays)
                cp_metrics.update(restore_differences=restore_diffs, recapture_differences=recapture_diffs,
                                  bag_first_step_err_m=error, bag_replay_noise_m=noise,
                                  bag_30_step_divergence_m=horizon)
                # Restore back to step 150 so main loop continues cleanly to 330
                e.restore_checkpoint(cp)
            if renderer is not None and (step % 2 == 0 or step == 329):
                frame = np.asarray(renderer.capture(e.state_0, wide_view)[0]['color'])
                video_frames.append((step, frame))

        final_snap = e.snapshot()
        captured_during_sim = bool(e.captured) and (e.steps_replayed >= 330)
        latte_res = latte_eval(final_snap)
        closed_res = closed_eval(final_snap)

        # Verify RecordedPoses updates both particle_q and effect_q and renders cleanly in Nyx
        poses = RecordedPoses(e)
        poses.set(recorded_samples[-1]['body_q'], recorded_samples[-1]['particle_q'],
                  effect_q=recorded_samples[-1]['effect_q'])
        replay_renderer = renderer or NyxStreamRenderer(e, out_dir / 'nyx_replay', id='nyx_fast', mode='FastPathTracer',
                                                        anti_aliasing='MSAA_2X', appearance=pour.cafe_appearance())
        replay_img = np.asarray(replay_renderer.capture(poses.state, wide_view)[0]['color'])
        if renderer is None:
            replay_renderer.close()

        if render_video and video_frames:
            import av
            from PIL import Image
            mp4_path = out_dir / 'particles-cloth-coexist.mp4'
            with av.open(str(mp4_path), 'w') as container:
                stream = container.add_stream('libx264', rate=30)
                h, w = video_frames[0][1].shape[:2]
                stream.width, stream.height, stream.pix_fmt = w, h, 'yuv420p'
                for _, rgb in video_frames:
                    pkt = stream.encode(av.VideoFrame.from_ndarray(rgb, format='rgb24'))
                    if pkt:
                        container.mux(pkt)
                for pkt in stream.encode(None):
                    container.mux(pkt)
            for idx in (0, len(video_frames) // 3, 2 * len(video_frames) // 3, len(video_frames) - 1):
                st, rgb = video_frames[idx]
                Image.fromarray(rgb).save(out_dir / f'keyframe_{st:03d}.png')
            cup_rgb = np.asarray(renderer.capture(e.state_0, cup_view)[0]['color'])
            Image.fromarray(cup_rgb).save(out_dir / 'keyframe_cup_top.png')

        return dict(
            captured=captured_during_sim,
            health=final_snap.get('run_health', {}),
            surface_fluid=final_snap['surface_fluids']['latte'],
            milk_volumes_ml=final_snap['particle_regions']['milk']['volumes_ml'],
            latte_goal_success=bool(latte_res.success),
            bag_closed_success=bool(closed_res.success),
            bag_final_width_m=float(bag_rows[-1]['width']),
            bag_min_width_m=float(min(r['width'] for r in bag_rows)),
            bag_max_min_z_m=float(max(r['min_z'] for r in bag_rows)),
            bag_retained_min=int(min(len(r['inside']) for r in bag_rows)),
            bag_load_mean_N=float(np.mean([r['load_N'] for r in bag_rows[90:240]])),
            bag_intersections=int(intersections),
            checkpoint=cp_metrics,
            replay_rgb_mean=float(replay_img.mean()),
            replay_rgb_std=float(replay_img.std()),
            has_effect_q=all('effect_q' in s for s in recorded_samples),
        )
    finally:
        if renderer is not None:
            renderer.close()
        e.close()


@unittest.skipUnless(DEVICE.startswith('cuda') and importlib.util.find_spec('uipc'), 'CUDA and pyuipc required')
class ParticlesClothCoexistIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        cls._cache = Path(os.environ.get('ARS_CACHE_ROOT', str(Path(cls._tmp.name) / 'cache')))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_milk_pour_and_drawstring_bag_coexist(self):
        out = Path(self._tmp.name) / 'combined'
        out.mkdir(parents=True, exist_ok=True)
        res = run_demo_and_verify(out, device=DEVICE, cache=self._cache, render_video=False)

        self.assertTrue(res['captured'])
        self.assertEqual(res['health'].get('nonfinite', 0), 0)
        self.assertEqual(res['health'].get('particle_pass_through', 0), 0)

        # Latte art pour metrics (matching test_surface_fluid.py)
        sf = res['surface_fluid']
        self.assertGreaterEqual(sf['heart_iou'], 0.60)
        self.assertGreaterEqual(sf['symmetry'], 0.85)
        self.assertGreaterEqual(sf['volume_ml'], 180.0)
        self.assertLessEqual(sf['volume_ml'], 200.0)
        self.assertLessEqual(res['milk_volumes_ml']['spilled'], 2.0)
        self.assertTrue(res['latte_goal_success'])

        # Drawstring bag cinch & lift metrics (matching test_bag_carry.py)
        self.assertTrue(res['bag_closed_success'])
        self.assertLess(res['bag_final_width_m'], 0.02)
        self.assertEqual(res['bag_retained_min'], 3)
        self.assertGreater(res['bag_max_min_z_m'], BIN_H)
        self.assertEqual(res['bag_intersections'], 0)
        self.assertGreater(res['bag_load_mean_N'], 5.0)

        # Checkpoint/restore fidelity
        cp = res['checkpoint']
        self.assertTrue(cp['foam_exact'])
        self.assertTrue(cp['crema_exact'])
        self.assertTrue(cp['vel_exact'])
        self.assertTrue(cp['flags_exact'])
        self.assertEqual(cp['restore_differences'], [])
        self.assertEqual(cp['recapture_differences'], [])
        print(f"PARTICLES_CLOTH_CKPT bag_first_step_err={cp['bag_first_step_err_m']:.3e} "
              f"replay_noise={cp['bag_replay_noise_m']:.3e} 30_step_divergence={cp['bag_30_step_divergence_m']:.3e}",
              flush=True)
        self.assertLessEqual(cp['bag_first_step_err_m'], replay_bound(cp['bag_replay_noise_m']))
        self.assertLessEqual(cp['bag_30_step_divergence_m'], REPLAY_HORIZON_MAX_M)

        # Recording replay + Nyx render check
        self.assertTrue(res['has_effect_q'])
        self.assertGreater(res['replay_rgb_mean'], 5.0)
        self.assertGreater(res['replay_rgb_std'], 5.0)

    def test_particles_collide_with_cloth_no_passthrough(self):
        """Both PBF milk and MPM sand dropped onto a suspended cloth_uipc sheet (liquid_shell=None) are caught."""
        out = Path(self._tmp.name) / 'contact'
        out.mkdir(parents=True, exist_ok=True)
        cloth = dict(
            name='trampoline', position=[-0.15, -0.15, 0.25], size=[0.30, 0.30], cells=[12, 12],
            sets=[
                dict(name='e0', axis=0, lower=0.0, upper=0.01),
                dict(name='e1', axis=0, lower=0.29, upper=0.30),
            ],
            fixed_sets=['e0', 'e1'],
        )
        raw = dict(
            schema_version=1,
            solver='mujoco',
            control_hz=60,
            substeps=4,
            bodies=[],
            particles=[
                dict(name='milk', material='milk', spacing_m=0.006,
                     fill=dict(volume_ml=12.0, region=[[-0.07, -0.02, 0.29], [-0.02, 0.02, 0.34]])),
                dict(name='sand', material='sand', spacing_m=0.006,
                     fill=dict(volume_ml=12.0, region=[[0.02, -0.02, 0.29], [0.07, 0.02, 0.34]])),
            ],
            particle_options=dict(min_rtf=0.001),
            cloth_uipc=dict(cloths=[cloth], tolerance='fast'),
        )
        path = out / 'scene.json'
        path.write_text(json.dumps(raw), encoding='utf-8')
        config, _ = load_project(path)
        e = compile_scene(config, device=DEVICE, use_cuda_graph=True, checkpoints=False, cache=self._cache)
        try:
            u = effect(e, 'cloth_uipc')
            self.assertIsNone(u.extension('liquid'))
            self.assertIsNotNone(u.shell_collider)
            for _ in range(36):
                e.step()
            q = e.state_0.particle_q.numpy()
            cloth_z_min = float(u.cloth_positions('trampoline')[:, 2].min())
            spans = {name: (a, b) for name, a, b in e.particle_spans}
            milk_z = q[spans['milk'][0]:spans['milk'][1], 2]
            sand_z = q[spans['sand'][0]:spans['sand'][1], 2]
            # Without one-way ShellCollider, free fall over 0.6 s would drop particles > 1.7 m to the ground (z ~ 0).
            self.assertGreater(float(np.percentile(milk_z, 5)), cloth_z_min - 0.02, 'PBF milk passed through cloth')
            self.assertGreater(float(np.percentile(sand_z, 5)), cloth_z_min - 0.02, 'MPM sand passed through cloth')
        finally:
            e.close()


if __name__ == '__main__':
    if '--video' in sys.argv:
        idx = sys.argv.index('--video')
        out = Path(sys.argv[idx + 1])
        out.mkdir(parents=True, exist_ok=True)
        res = run_demo_and_verify(out, device=os.environ.get('ARS_TEST_DEVICE', 'cuda:0'),
                                  cache=Path(os.environ.get('ARS_CACHE_ROOT', out / 'cache')), render_video=True)
        print(json.dumps(res, indent=2))
    else:
        unittest.main()

