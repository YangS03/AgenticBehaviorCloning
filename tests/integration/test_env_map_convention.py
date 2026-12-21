"""Render-level environment-map convention check (base.contracts.world_frame) for the GPU renderer backends.

A synthetic lat-long map (white zenith cap, dark nadir cap, eight hue sectors centred on u = k/8 between them) is
drawn by each backend from cameras along the world axes with rotation_deg = 135; the colour class at the image
centre and at points 34 deg off it must be the one ``world_frame.env_uv`` predicts (up/down, azimuth, handedness and
rotation sense at once). Protects capability 6.11 (environment maps) and the shared world-frame convention
(RULE generic-conventions). nyx_fast runs on the cuda lane (ARS_TEST_DEVICE=cuda:*); ovrtx_fast also needs the
experimental OVRTX opt-in (ARS_RENDER_OVRTX=1). Each backend renders in its own process."""
import colorsys
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

CAP_DEG, ROTATION, SIZE, FOV, OFF_DEG = 50., 135., 128, 90., 34.
SKIP = 3


def panorama(w=512, h=256):
    elev = 90. - 180. * (np.arange(h) + .5) / h
    k = np.floor((np.arange(w) + .5) / w * 8 + .5).astype(int) % 8
    img = np.array([colorsys.hsv_to_rgb(j / 8., 1., 1.) for j in range(8)], np.float32)[k][None].repeat(h, axis=0)
    img[elev > CAP_DEG], img[elev < -CAP_DEG] = 1., .12
    return img


def write_hdr(path, img):
    """Radiance RGBE with run-length scanlines made of literal runs only."""
    h, w, _ = img.shape
    m = img.max(axis=2)
    e = np.where(m > 1e-32, np.ceil(np.log2(np.maximum(m, 1e-32)) + 1e-9), -128).astype(np.int32)
    rgbe = np.zeros((h, w, 4), np.uint8)
    rgbe[..., :3] = np.clip(img * np.where(m > 1e-32, 256. / np.exp2(e), 0.)[..., None], 0, 255).astype(np.uint8)
    rgbe[..., 3] = np.where(m > 1e-32, e + 128, 0).astype(np.uint8)
    out = bytearray(f'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n'.encode())
    for y in range(h):
        out += bytes([2, 2, w >> 8, w & 255])
        for c in range(4):
            row = rgbe[y, :, c].tobytes()
            for i in range(0, w, 128):
                out += bytes([len(row[i:i + 128])]) + row[i:i + 128]
    Path(path).write_bytes(bytes(out))


def optical(forward, right):
    m = np.eye(4)
    m[:3, 0], m[:3, 2] = right, forward
    m[:3, 1] = np.cross(forward, right)
    return m


VIEWS = {'px': optical((1, 0, 0), (0, -1, 0)), 'py': optical((0, 1, 0), (1, 0, 0)), 'nx': optical((-1, 0, 0), (0, 1, 0)),
         'ny': optical((0, -1, 0), (-1, 0, 0)), 'up': optical((0, 0, 1), (0, 1, 0)), 'down': optical((0, 0, -1), (0, 1, 0))}


def intrinsics():
    f = SIZE / 2 / math.tan(math.radians(FOV) / 2)
    return dict(fx=f, fy=f, cx=(SIZE - 1) / 2, cy=(SIZE - 1) / 2)


def samples():
    """(name, pixel x, pixel y) checked in every view."""
    k, off = intrinsics(), intrinsics()['fx'] * math.tan(math.radians(OFF_DEG))
    c = k['cx']
    return [('c', c, c), ('l', c - off, c), ('r', c + off, c), ('t', c, c - off), ('b', c, c + off)]


def expected(view, x, y):
    from ars.base.contracts.world_frame import env_uv
    k = intrinsics()
    d = VIEWS[view][:3, :3] @ [(x - k['cx']) / k['fx'], (y - k['cy']) / k['fy'], 1.]
    u, v = env_uv(d, ROTATION)
    if v < (90. - CAP_DEG) / 180.:
        return 'top'
    if v > (90. + CAP_DEG) / 180.:
        return 'bottom'
    return f'u{int(math.floor(u * 8 + .5)) % 8}'


def classify(rgb8):
    c = np.asarray(rgb8, float) / 255.
    lin = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    h, s, v = colorsys.rgb_to_hsv(*lin)
    if s < .25:
        return 'top' if v > .3 else 'bottom'
    return f'u{int(math.floor(h * 8 + .5)) % 8}'


def render(renderer, folder):
    """Child process: render every view, print {view: {sample: class}} as JSON; exit SKIP when unavailable."""
    folder = Path(folder)
    write_hdr(folder / 'synthetic.hdr', panorama())
    profile = dict(schema='ars.render-appearance.v2', key_light=False, view=dict(tone_mapper='Off', exposure_ev=0.),
                   environment=dict(hdr=str(folder / 'synthetic.hdr'), multiplier=1., rotation_deg=ROTATION))
    (folder / 'appearance.json').write_text(json.dumps(profile))
    os.environ['ARS_RENDER_APPEARANCE'] = str(folder / 'appearance.json')
    from ars.world.render import registry
    from ars.world.render.capture import capture, finish
    spec = registry.renderers().get(renderer)
    if spec is None:
        sys.exit(SKIP)
    from ars.base.records.artifacts import checked_root
    from ars.base.contracts.scene.config import SceneConfig
    from ars.world.scene.compiler import compile_scene
    import warp as wp
    if not wp.is_cuda_available():
        sys.exit(SKIP)
    config = SceneConfig.from_dict({'schema_version': 1, 'solver': 'mujoco', 'ground_height': -1000.,
                                    'bodies': [{'name': 'marker', 'position': [0., 0., -500.], 'half_extents': [.01, .01, .01]}]})
    ex = compile_scene(config, device='cuda:0', use_cuda_graph=False, cache=checked_root((folder / 'cache').resolve()))
    if spec.availability(ex):
        sys.exit(SKIP)
    backend = spec.create(ex, folder / 'work')
    backend.shapes = [s for s in backend.shapes if s.label != 'ground']  # only the environment in view
    options = {o.name: o.default for o in spec.options}
    out = {}
    try:
        for name, matrix in VIEWS.items():
            view = dict(width=SIZE, height=SIZE, intrinsics=intrinsics(), world_from_optical=matrix.tolist(), options=options)
            for _ in range(8):  # let temporal accumulation / denoising settle
                img = np.asarray(finish(backend, capture(backend, ex.state_0, view)))[..., :3]
            out[name] = {key: classify(np.median(img[int(y) - 2:int(y) + 3, int(x) - 2:int(x) + 3].reshape(-1, 3), axis=0))
                         for key, x, y in samples()}
    finally:
        backend.close()
    print('RESULT ' + json.dumps(out), flush=True)


def opted_in():
    from ars.world.render import ovrtx
    return ovrtx.opted_in(os.environ)


@unittest.skipUnless(os.environ.get('ARS_TEST_DEVICE', 'cpu').startswith('cuda'),
                     'GPU renderers: runs on the cuda lane (ARS_TEST_DEVICE=cuda:0)')
class EnvMapConvention(unittest.TestCase):
    def check(self, renderer):
        with tempfile.TemporaryDirectory(prefix='env-convention-', dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            run = subprocess.run([sys.executable, '-B', __file__, renderer, tmp], capture_output=True, text=True, timeout=1200)
        if run.returncode == SKIP:
            self.skipTest(f'{renderer} unavailable')
        self.assertEqual(run.returncode, 0, run.stderr[-4000:])
        got = json.loads(next(line for line in run.stdout.splitlines() if line.startswith('RESULT '))[7:])
        want = {view: {key: expected(view, x, y) for key, x, y in samples()} for view in VIEWS}
        self.assertEqual(got, want)

    def test_nyx_fast(self):
        self.check('nyx_fast')

    @unittest.skipUnless(opted_in(), 'OVRTX installed and not switched off (ARS_RENDER_OVRTX=0)')
    def test_ovrtx_fast(self):
        self.check('ovrtx_fast')


if __name__ == '__main__':
    render(*sys.argv[1:3])
