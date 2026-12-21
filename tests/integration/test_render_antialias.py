"""3 mm capsule continuity using the investigation's box/ground contrast metric."""
from contextlib import nullcontext
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import subprocess
import sys
from types import SimpleNamespace
import unittest

import numpy as np

from ars.world.render.registry import renderers

FIXTURE = Path(__file__).resolve().parents[1] / 'fixtures/render_antialias.json'
# The investigation's look (one 3 lux key light, Reinhard, plain floor). Without a profile the renderers draw the
# default stage (Neutral, 8 + 2 lux, a checker on shapes labelled 'ground'), which the thresholds were not set on.
LOOK = FIXTURE.with_name('render_antialias_look.json')
RENDER_ENV = dict(os.environ, ARS_RENDER_OVRTX='1', ARS_RENDER_APPEARANCE=str(LOOK))


def scene(device):
    import newton
    import warp as wp
    data = json.loads(FIXTURE.read_text())
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(density=0, has_shape_collision=False)
    for shape in data['shapes']:
        builder.add_shape(body=-1, type=getattr(newton.GeoType, shape['kind']), scale=shape['scale'],
                          xform=wp.transform(shape['pos'], wp.quat(*shape['quat'])), cfg=cfg,
                          color=shape['color'], label=shape['label'])
    model = builder.finalize(device=device)
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    execution = SimpleNamespace(model=model, model_bindings=(), render_materials={}, render_srgb=(), generation=0, read_state=lambda: nullcontext(state))
    return execution, state, data['view'], data


def continuity(rgb, data):
    gray = np.asarray(rgb, float).mean(axis=2)
    a, b = np.asarray(data['edge_pixels'])
    tangent = (b - a) / np.linalg.norm(b - a)
    normal = np.array([-tangent[1], tangent[0]])
    y, x = np.mgrid[:data['view']['height'], :data['view']['width']]
    q = np.stack([x, y], axis=-1) - a
    along, distance = q @ tangent, q @ normal
    span = (along > 6) & (along < np.linalg.norm(b - a) - 6)
    low = np.median(gray[span & (distance > 3) & (distance < 6)])
    high = np.median(gray[span & (distance < -3) & (distance > -6)])
    s, t = np.asarray(data['stem_pixels'])
    ys = np.arange(int(t[1]) + 5, int(s[1]) - 4)
    xs = t[0] + (ys - t[1]) * (s[0] - t[0]) / (s[1] - t[1])
    visible = []
    longest = gap = 0
    for xx, yy in zip(xs, ys):
        ix = int(round(xx))
        background = np.median(np.r_[gray[yy, ix-6:ix-3], gray[yy, ix+4:ix+7]])
        foreground = gray[yy, ix-1:ix+2].min()
        good = (background - foreground) / (high - low) >= .10
        visible.append(good)
        gap = 0 if good else gap + 1
        longest = max(longest, gap)
    return float(np.mean(visible)), longest


class AntiAliasing(unittest.TestCase):
    def test_thin_bar_continuity(self):
        if importlib.util.find_spec('newton') is None:
            self.skipTest('Newton unavailable')
        import warp as wp
        device = 'cuda:0' if wp.is_cuda_available() else 'cpu'
        execution, state, view, data = scene(device)
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as folder:
            for name, spec in renderers(RENDER_ENV).items():
                with self.subTest(renderer=name):
                    reason = spec.availability(execution)
                    if reason:
                        self.skipTest(reason)
                    result = subprocess.run([sys.executable, '-B', __file__, name, folder], capture_output=True, text=True,
                                            env=RENDER_ENV)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    fraction, gap = json.loads(result.stdout.splitlines()[-1])
                    print(f'{name}: visible={fraction:.3f}, gap={gap}px', flush=True)
                    self.assertGreaterEqual(fraction, .95)
                    self.assertLessEqual(gap, 1)


if __name__ == '__main__':
    # Nyx's SDK globals require a fresh process for each renderer instance.
    import warp as wp
    name, folder = sys.argv[1:]
    execution, state, view, data = scene('cuda:0' if wp.is_cuda_available() else 'cpu')
    spec = renderers(RENDER_ENV)[name]
    options = {'supersample_2x': True} if name == 'newton_warp' else {}
    current = dict(view, renderer=name, options=spec.resolve_options(options))
    backend = spec.create(execution, Path(folder))
    try:
        for _ in range(6):
            rgb = backend.finish(backend.capture(state, current))[0]['color']
        result = continuity(rgb, data)
    finally:
        backend.close()
    print(json.dumps(result), flush=True)
