"""Ray-traced smoke test of ``area`` lights (base.contracts.render.appearance.area_light_mesh): a 1 m square panel 1 m above
the ground, otherwise dark (no key light, no environment, tone mapper Off). Facing down (the default) it lights the
ground under it; turned to face up, the one-sided panel leaves the ground at the ambient sky level. nyx_fast always;
ovrtx_fast with the experimental OVRTX opt-in (ARS_RENDER_OVRTX=1). Each render runs in its own process; skipped
without CUDA."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

SKIP, SIZE = 3, 96
FACING = {'down': [0., 0., 0., 1.], 'up': [1., 0., 0., 0.]}  # quaternion xyzw; up = turned half a turn about X


def render(renderer, facing, folder):
    """Child process: print the mean linear value of the ground patch under the panel; exit SKIP when unavailable."""
    folder = Path(folder)
    light = dict(type='area', position=[0., 0., 1.], size=1., color=[1., 1., 1.], intensity_lm=200.,
                 quaternion=FACING[facing])
    profile = dict(schema='ars.render-appearance.v2', key_light=False, lights=[light],
                   view=dict(tone_mapper='Off', exposure_ev=0.))
    (folder / 'appearance.json').write_text(json.dumps(profile))
    os.environ['ARS_RENDER_APPEARANCE'] = str(folder / 'appearance.json')
    from ars.world.render import registry
    spec = registry.renderers().get(renderer)
    if spec is None:
        sys.exit(SKIP)
    from ars.base.records.artifacts import checked_root
    from ars.base.contracts.scene.config import SceneConfig
    from ars.world.scene.compiler import compile_scene
    import warp as wp
    if not wp.is_cuda_available():
        sys.exit(SKIP)
    config = SceneConfig.from_dict({'schema_version': 1, 'solver': 'mujoco', 'ground_height': 0.,
                                    'bodies': [{'name': 'marker', 'position': [5., 5., .01], 'half_extents': [.01, .01, .01]}]})
    ex = compile_scene(config, device='cuda:0', use_cuda_graph=False, cache=checked_root((folder / 'cache').resolve()))
    if spec.availability(ex):
        sys.exit(SKIP)
    backend = spec.create(ex, folder / 'work')
    forward = np.array([0., 3., -2.]) / math.sqrt(13.)  # from (0, -3, 2) at the ground under the panel
    optical = np.eye(4)
    optical[:3, 0], optical[:3, 2], optical[:3, 3] = (1., 0., 0.), forward, (0., -3., 2.)
    optical[:3, 1] = np.cross(forward, (1., 0., 0.))
    f = SIZE / 2 / math.tan(math.radians(30.))
    view = dict(width=SIZE, height=SIZE, intrinsics=dict(fx=f, fy=f, cx=(SIZE - 1) / 2, cy=(SIZE - 1) / 2),
                world_from_optical=optical.tolist(), options={o.name: o.default for o in spec.options})
    try:
        for _ in range(8):  # let temporal accumulation / denoising settle
            img = np.asarray(backend.capture(ex.state_0, view)[0]["color"], dtype=np.float64)[..., :3] / 255.
    finally:
        backend.close()
    patch = img[SIZE // 2 - 8:SIZE // 2 + 8, SIZE // 2 - 8:SIZE // 2 + 8]
    lin = np.where(patch <= .04045, patch / 12.92, ((patch + .055) / 1.055) ** 2.4)
    print('RESULT ' + json.dumps(float(lin.mean())), flush=True)



def _to_linear(img):
    return np.where(img <= .04045, img / 12.92, ((img + .055) / 1.055) ** 2.4)


def render_hidden_suite(renderer, folder):
    """Child process: measure wall/floor RGB across hidden & visible area-light configs in one compiled scene."""
    folder = Path(folder)
    from ars.world.render import registry
    spec = registry.renderers().get(renderer)
    if spec is None:
        sys.exit(SKIP)
    from ars.base.records.artifacts import checked_root
    from ars.base.contracts.scene.config import SceneConfig
    from ars.world.scene.compiler import compile_scene
    import warp as wp
    if not wp.is_cuda_available():
        sys.exit(SKIP)
    config = SceneConfig.from_dict({
        'schema_version': 1, 'solver': 'mujoco', 'ground_height': 0.,
        'statics': [{'name': 'wall', 'kind': 'box', 'position': [0., 2., 1.], 'half_extents': [3., .05, 1.5]}],
        'bodies': [{'name': 'marker', 'position': [5., 5., .01], 'half_extents': [.01, .01, .01]}],
    })
    ex = compile_scene(config, device='cuda:0', use_cuda_graph=False, cache=checked_root((folder / 'cache').resolve()))
    if spec.availability(ex):
        sys.exit(SKIP)
    size = 80
    eye = np.array([0., -2.2, 1.0], dtype=np.float64)
    tgt = np.array([0., 2.0, 0.55], dtype=np.float64)
    fwd = tgt - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0., 0., 1.]))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    optical = np.eye(4)
    optical[:3, 0], optical[:3, 1], optical[:3, 2], optical[:3, 3] = right, down, fwd, eye
    f = size / 2 / math.tan(math.radians(30.))
    opts = {o.name: o.default for o in spec.options}
    opts['spp'] = 16
    opts['denoise'] = False
    view = dict(width=size, height=size, intrinsics=dict(fx=f, fy=f, cx=(size - 1) / 2, cy=(size - 1) / 2),
                world_from_optical=optical.tolist(), options=opts)
    mats = [
        {'shapes': 'ground', 'base_color': [0.45, 0.45, 0.45], 'roughness': 0.9},
        {'shapes': 'wall*', 'base_color': [0.78, 0.14, 0.10], 'roughness': 0.9},
    ]
    dim_dir = dict(type='directional', direction=[0., 0.8, -0.6], color=[1., 1., 1.], intensity_lux=2.0)
    strong_dir = dict(type='directional', direction=[0., 0.9, -0.4], color=[1., 1., 1.], intensity_lux=6.0)
    # Local -Z of quaternion [-s, 0, 0, s] is (0, -1, 0) (facing camera); [s, 0, 0, s] is (0, +1, 0) (facing wall).
    s = math.sqrt(0.5)
    q_to_cam = [-s, 0., 0., s]
    q_to_wall = [s, 0., 0., s]
    panel_base = dict(type='area', position=[0., 0., 0.9], size=1.4, size_y=1.1, color=[1., 1., 1.], intensity_lm=250.0)
    cases = {
        'no_light': [dim_dir],
        'front_hidden': [dim_dir, {**panel_base, 'quaternion': q_to_cam, 'camera_visible': False}],
        'back_hidden': [dim_dir, {**panel_base, 'quaternion': q_to_wall, 'camera_visible': False}],
        'front_visible': [dim_dir, {**panel_base, 'quaternion': q_to_cam, 'camera_visible': True}],
        'back_visible': [dim_dir, {**panel_base, 'quaternion': q_to_wall, 'camera_visible': True}],
        'shadow_none': [strong_dir],
        'shadow_hidden': [strong_dir, {**panel_base, 'quaternion': q_to_wall, 'intensity_lm': 0.0, 'camera_visible': False}],
    }
    results = {}
    for name, lights in cases.items():
        profile = dict(schema='ars.render-appearance.v2', key_light=False, lights=lights, materials=mats,
                       view=dict(tone_mapper='Off', exposure_ev=-1.0))
        app_path = folder / f'appearance-{name}.json'
        app_path.write_text(json.dumps(profile))
        os.environ['ARS_RENDER_APPEARANCE'] = str(app_path)
        backend = spec.create(ex, folder / f'work-{name}')
        try:
            img = np.asarray(backend.capture(ex.state_0, view)[0]['color'], dtype=np.float64)[..., :3] / 255.
            notes = sorted({f for f, _ in getattr(backend, 'notes', {})})
        finally:
            backend.close()
        lin = _to_linear(img)
        wall_rgb = lin[26:38, 34:46].mean(axis=(0, 1)).tolist()
        floor_lum = float(lin[64:74, 34:46].mean())
        results[name] = {'wall_rgb': wall_rgb, 'floor_lum': floor_lum, 'notes': notes}
    print('RESULT ' + json.dumps(results), flush=True)

def opted_in():
    from ars.world.render import ovrtx
    return ovrtx.opted_in(os.environ)


class AreaLightRender(unittest.TestCase):
    def ground(self, renderer, facing):
        with tempfile.TemporaryDirectory(prefix='area-light-', dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            run = subprocess.run([sys.executable, '-B', __file__, renderer, facing, tmp], capture_output=True, text=True,
                                 timeout=1200)
        if run.returncode == SKIP:
            self.skipTest(f'{renderer} unavailable')
        self.assertEqual(run.returncode, 0, run.stderr[-4000:])
        return json.loads(next(line for line in run.stdout.splitlines() if line.startswith('RESULT '))[7:])

    def check(self, renderer):
        down, up = self.ground(renderer, 'down'), self.ground(renderer, 'up')
        self.assertGreater(down, .05, f'{renderer}: the ground under a downward panel stays dark ({down:.4f})')
        self.assertGreater(down, 4 * up, f'{renderer}: a one-sided panel facing up still lights the ground '
                                         f'(down {down:.4f}, up {up:.4f})')

    def test_nyx_fast(self):
        self.check('nyx_fast')

    def test_nyx_camera_invisible_area_light(self):
        with tempfile.TemporaryDirectory(prefix='area-hidden-', dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            run = subprocess.run([sys.executable, '-B', __file__, '--hidden', 'nyx_reference', tmp],
                                 capture_output=True, text=True, timeout=1200)
        if run.returncode == SKIP:
            self.skipTest('nyx_reference unavailable')
        self.assertEqual(run.returncode, 0, run.stderr[-4000:])
        res = json.loads(next(line for line in run.stdout.splitlines() if line.startswith('RESULT '))[7:])

        nl_wall = res['no_light']['wall_rgb']
        nl_floor = res['no_light']['floor_lum']
        self.assertGreater(nl_wall[0], 2.5 * nl_wall[1], f'baseline wall should be red: {nl_wall}')

        # 1. Front-facing camera_visible=False: wall behind panel stays unobstructed red (no white slab),
        #    while floor on the emitting side is lit much brighter than baseline.
        fh_wall = res['front_hidden']['wall_rgb']
        fh_floor = res['front_hidden']['floor_lum']
        self.assertGreater(fh_wall[0], 2.5 * fh_wall[1], f'front_hidden wall lost red chromaticity: {fh_wall}')
        for c in range(3):
            self.assertAlmostEqual(fh_wall[c], nl_wall[c], delta=0.06,
                                   msg=f'front_hidden wall differs from no-light: {fh_wall} vs {nl_wall}')
        fv_floor = res['front_visible']['floor_lum']
        self.assertAlmostEqual(fh_floor, fv_floor, delta=0.15 * fv_floor,
                               msg=f'front_hidden floor lighting diverged from visible emitter ({fh_floor:.4f} vs {fv_floor:.4f})')
        self.assertGreater(fh_floor, 2.0 * nl_floor,
                           f'front_hidden did not light the floor ({fh_floor:.4f} vs {nl_floor:.4f})')
        self.assertNotIn('area.camera_visible', res['front_hidden']['notes'])

        # 2. Back-facing camera_visible=False: back face is also invisible (no black slab) and lights the wall behind.
        bh_wall = res['back_hidden']['wall_rgb']
        self.assertGreater(bh_wall[0], 1.5 * nl_wall[0],
                           f'back_hidden wall should be lit, not blocked by a black slab: {bh_wall} vs {nl_wall}')
        self.assertGreater(bh_wall[0], 2.5 * bh_wall[1], f'back_hidden wall lost red chromaticity: {bh_wall}')

        # 3. camera_visible=True regression: front face shows bright neutral emitter; back face blocks wall.
        fv_wall = res['front_visible']['wall_rgb']
        self.assertGreater(min(fv_wall), 0.5, f'front_visible emitter should be bright: {fv_wall}')
        self.assertGreater(fv_wall[1] / max(fv_wall[0], 1e-6), 0.85, f'front_visible should be white: {fv_wall}')
        bv_wall = res['back_visible']['wall_rgb']
        self.assertLess(bv_wall[0], 0.5 * nl_wall[0], f'back_visible should occlude wall: {bv_wall} vs {nl_wall}')

        # 4. Shadows unchanged: hidden panel casts no shadow from a directional light behind it.
        sn_wall = res['shadow_none']['wall_rgb']
        sh_wall = res['shadow_hidden']['wall_rgb']
        for c in range(3):
            self.assertAlmostEqual(sh_wall[c], sn_wall[c], delta=0.03,
                                   msg=f'hidden panel cast a shadow on the wall: {sh_wall} vs {sn_wall}')

    @unittest.skipUnless(opted_in(), 'OVRTX installed and not switched off (ARS_RENDER_OVRTX=0)')
    def test_ovrtx_fast(self):
        self.check('ovrtx_fast')


if __name__ == '__main__':
    if len(sys.argv) >= 2 and sys.argv[1] == '--hidden':
        render_hidden_suite(*sys.argv[2:4])
    else:
        render(*sys.argv[1:4])
