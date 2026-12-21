"""Rendered fisheye pictures against the lens model: spheres and a straight rod across a 200 degree field of view."""
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from ars.base.contracts.render.camera import Camera
from ars.base.contracts.render.lens import radius
from ars.world.render.fisheye.projection import unproject
from ars.world.render.registry import renderers

RENDER_ENV = dict(os.environ, ARS_RENDER_OVRTX='1',
                  ARS_RENDER_APPEARANCE=str(Path(__file__).resolve().parents[1] / 'fixtures/render_antialias_look.json'))
FOV, K = 200., [.03, -.006, .001, 0.]
FOCAL = 250. / radius(math.radians(FOV) / 2, K)
EYE = np.array([.3, -.2, 1.5])
AXES = np.array([[.6, 0., .8], [-.8, 0., .6], [0., -1., 0.]])  # optical axes (columns) in the world: a level camera
CAMERA = Camera.from_dict(dict(id='eye', model='fisheye', width=560, height=480, intrinsics=dict(fx=FOCAL, fy=1.02 * FOCAL, cx=270., cy=244.),
                               lens=dict(k=K, fov_deg=FOV), mount=dict(kind='world', position=EYE.tolist(), quaternion=[0., 0., 0., 1.])))
ROD = np.array([[-6., .5, .7], [6., .5, .7]]), .02  # end points (optical frame) and radius (m): 82 degrees off the axis at both ends


def balls():
    """(centre in the optical frame, radius) of spheres from the axis to 1.5 degrees inside the rim."""
    out = [(np.array([0., 0., 2.]), .03)]
    for ring, theta in enumerate((20., 42., 47., 65., 88., 93., 98.5)):
        for step in range(8):
            phi, reach = 2 * math.pi * (step + .37 * ring) / 8, 1.5 + .2 * step
            t = math.radians(theta)
            centre = reach * np.array([math.sin(t) * math.cos(phi), math.sin(t) * math.sin(phi), math.cos(t)])
            out.append((centre, .016 * reach))
    return out


def scene(device):
    import newton
    import warp as wp
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(density=0, has_shape_collision=False)
    for i, (centre, size) in enumerate(balls()):
        builder.add_shape_sphere(-1, xform=wp.transform(EYE + AXES @ centre, wp.quat_identity()), radius=size, cfg=cfg,
                                 color=(.8, .02, .02), label=f'ball_{i}')
    ends, size = ROD
    along = AXES @ (ends[1] - ends[0])
    turn = wp.quat_between_vectors(wp.vec3(0., 0., 1.), wp.normalize(wp.vec3(*along)))
    builder.add_shape_capsule(-1, xform=wp.transform(EYE + AXES @ ends.mean(axis=0), turn), radius=size,
                              half_height=float(np.linalg.norm(along)) / 2, cfg=cfg, color=(.02, .7, .02), label='rod')
    model = builder.finalize(device=device)
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    return SimpleNamespace(model=model, model_bindings=(), render_materials={}, render_srgb=(), generation=0,
                           read_state=lambda: nullcontext(state)), state


def picture(name, device, workdir, frames=1):
    execution, state = scene(device)
    spec = renderers(RENDER_ENV)[name]
    if reason := spec.availability(execution):
        return reason
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = AXES, EYE
    backend = spec.create(execution, workdir)
    try:
        for _ in range(frames):
            image = backend.finish(backend.capture(state, dict(CAMERA.view(), world_from_optical=pose, options=spec.resolve_options({}))))[0]['color']
    finally:
        backend.close()
    return image


def errors(image):
    """Largest distance (px) of a ball's drawn centre from the predicted one, and the largest distance (px) of a drawn
    rod pixel from the predicted band, with the share of the band that is drawn."""
    image = image.astype(float)
    v, u = np.indices(image.shape[:2])
    rays, inside = unproject(CAMERA.view(), np.stack([u.ravel(), v.ravel()], axis=-1))
    assert (image.reshape(-1, 3)[~inside & (np.abs(np.hypot((u - 270.).ravel(), (v - 244.).ravel() / 1.02) - 250.) > 1.5)] == 0).all()
    ends, size = ROD
    normal = np.cross(rays, (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0]))
    gap = np.abs(normal @ ends[0]) / np.linalg.norm(normal, axis=-1)       # of the ray from the rod's axis
    ahead = rays @ np.array([0., .5, .7]) > 0.
    rod = (inside & ahead & (gap <= size)).reshape(u.shape)
    red = image[..., 0] - image[..., 1:].max(axis=-1)
    worst, count = 0., 0
    for centre, size in balls():
        angle = np.arccos(np.clip(rays @ centre / np.linalg.norm(centre), -1., 1.)).reshape(u.shape)
        limit = math.asin(size / np.linalg.norm(centre))
        want, near = angle <= limit, angle <= 2.5 * limit
        if not want.any() or near[0].any() or near[-1].any() or (rod & near).any():
            continue  # cut by the edge of the picture, or against the rod
        weight = np.where(near, np.clip(red, 0., None), 0.)
        weight = np.minimum(weight, .5 * np.median(red[want]))  # shading does not pull the centre
        count += 1
        assert weight.sum() > 0, f'ball at {centre} is not drawn'
        drawn = np.array([(weight * u).sum(), (weight * v).sum()]) / weight.sum()
        worst = max(worst, float(np.hypot(*(drawn - [u[want].mean(), v[want].mean()]))))
    green = image[..., 1] - image[..., [0, 2]].max(axis=-1)
    drawn = green > .5 * np.median(green[rod])
    gaps = [np.hypot(*(np.argwhere(rod) - p).T).min() for p in np.argwhere(drawn)]
    return dict(balls=count, ball_px=worst, rod_px=float(max(gaps)), rod_drawn=float(drawn[rod].mean()))


class FisheyeRender(unittest.TestCase):
    def check(self, image):
        found = errors(image)
        print(found, flush=True)
        self.assertGreater(found['balls'], 35)
        self.assertLess(found['ball_px'], .5)
        self.assertLessEqual(found['rod_px'], 1.)
        self.assertGreater(found['rod_drawn'], .9)

    def test_newton_warp_on_the_cpu(self):
        self.check(picture('newton_warp', 'cpu', None))

    def test_every_renderer_on_cuda(self):
        import warp as wp
        if not wp.is_cuda_available():
            self.skipTest('CUDA_REQUIRED')
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as folder:
            for name in renderers(RENDER_ENV):  # a fresh process each: the SDK globals of Nyx outlive a renderer
                with self.subTest(renderer=name):
                    done = subprocess.run([sys.executable, '-B', __file__, name, folder], capture_output=True, text=True, env=RENDER_ENV)
                    self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                    if reason := json.loads(done.stdout.splitlines()[-1]):
                        self.skipTest(reason)
                    self.check(np.load(Path(folder) / f'{name}.npy'))


if __name__ == '__main__':
    name, folder = sys.argv[1:]
    image = picture(name, 'cuda:0', Path(folder), frames=3)
    if not isinstance(image, str):
        np.save(Path(folder) / f'{name}.npy', image)
    print(json.dumps(image if isinstance(image, str) else None), flush=True)
