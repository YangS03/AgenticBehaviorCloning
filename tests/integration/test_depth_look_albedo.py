"""Simulated depth and LiDAR take a surface's albedo from its look: Newton's own ground colour is near black, and an object's
shape colour can differ from the colour its look gives it. A D435 looks at the floor (2 m away, 60 degrees incidence)
and down on a box; a VLP-16 and a Mid-360 scan the floor near and far. Cloth, soft bodies and grains take theirs the same
way, whichever engine owns
them: a D435 looks down on two of them at a time on a table. Clear water returns nothing, milk does."""
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DARK, GREY, BLACK = (.03, .03, .03), (.6, .6, .6), (.02, .02, .02)  # sRGB shape colour; linear look colours
# The small tile inside the box is a textured primitive: a texture on a shape that has no mesh.
BOX = f"""<mujoco model="box"><asset><texture name="t" type="2d" file="dark.png"/><material name="t" texture="t"/></asset>
<worldbody><body name="base">
  <geom name="box" type="box" size=".5 .5 .1" rgba="{' '.join(map(str, DARK))} 1"/>
  <geom name="tile" type="box" size=".1 .1 .05" material="t"/>
</body></worldbody></mujoco>"""
FLOOR = np.array([[0., -np.cos(np.pi / 3), np.sin(np.pi / 3)], [-1., 0., 0.],
                  [0., -np.sin(np.pi / 3), -np.cos(np.pi / 3)]])  # optical axes in the world: 60 degrees from down
DOWN = np.diag([1., -1., -1.])


def write_scene(root):
    from PIL import Image
    from ars.agent_workflows_verified.scene_tools import lib
    from ars.world.assets.build.pack import SOURCE
    (root / 'box').mkdir()
    for path in ('dark.png', 'box/dark.png'):
        Image.new('RGB', (4, 4), (20, 20, 20)).save(root / path)
    (root / 'box/box.xml').write_text(BOX, encoding='ascii')
    lib.write_pack(root, 'box', 'box/box.xml', source=SOURCE)
    scene = dict(schema_version=1, solver='mujoco', control_hz=50, substeps=2, solver_iterations=10, ground_height=0.,
                 bodies=[], objects=[dict(name='box', pack='packs/box/manifest.json', pack_sha256='0' * 64, source_root='.',
                                          position=[-3, 0, .1], quaternion=[0, 0, 0, 1])])
    (root / 'scene.json').write_text(json.dumps(scene), encoding='utf-8')
    lib.refresh_scene_hashes(root / 'scene.json')
    return root / 'scene.json'


def write_look(root, name, material):
    folder = root / 'evidence/look'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f'{name}.json').write_text(json.dumps(dict(
        schema='scene-recon.look.v2', object=name, materials=dict(m=dict(source='test', **material)),
        assign=[dict(geoms='*', material='m')])), encoding='utf-8')


def camera(name, position, axes):
    from scipy.spatial.transform import Rotation
    spec = json.loads((REPO / 'content/robots/sensors/intel-realsense-d435/sensor.json').read_bytes())
    fx = next(m for m in spec['streams']['depth']['modes'] if (m['width'], m['height']) == (848, 480))['intrinsics']['fx']
    return dict(id=name, model='pinhole', width=212, height=120, depth_model='sensor',
                intrinsics=dict(fx=fx / 4, fy=fx / 4, cx=105.5, cy=59.5),
                mount=dict(kind='world', position=position, quaternion=Rotation.from_matrix(axes).as_quat().tolist()),
                sensor=dict(pack='content/robots/sensors/intel-realsense-d435', stream='depth', mode=[848, 480],
                            level='designed'))


def soft_scene(root, **changes):
    """A table 0.68 m below the camera."""
    from ars.base.project.loading import load_project
    (root / 'scene.json').write_text(json.dumps(dict(
        dict(schema_version=1, solver='mujoco', control_hz=50, substeps=4, bodies=[], ground_height=0., statics=[dict(
            name='table', kind='box', position=[0, 0, .2], half_extents=[.4, .4, .02], friction=.8)]), **changes)),
        encoding='utf-8')
    return load_project(root / 'scene.json')[0]


def grains(name, material, x):
    return dict(name=name, material=material, spacing_m=.01,
                fill=dict(region=[[x - .05, -.05, .225], [x + .05, .05, .28]], volume_ml=300.))


class DepthLookAlbedo(unittest.TestCase):
    def check(self, device):
        from ars.base.contracts.render.look import read_scene_looks
        from ars.base.project.loading import load_project
        from ars.world.render.observation import capture_many
        from ars.world.scene.compiler import compile_scene
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            root, shots = Path(tmp), iter(range(9))
            context = SimpleNamespace(path=root, temporary=root, identity=dict)
            execution = compile_scene(load_project(write_scene(root))[0], device=device, use_cuda_graph=False,
                                      cache=root / 'cache')
            rig = dict(schema='ars.camera-rig.v1', cameras=[camera('floor', [0., 0., 1.], FLOOR),
                                                            camera('box', [-3., 0., 1.2], DOWN)])

            def valid(**materials):
                """Share of each view's centre with a depth, under these looks ({object: material})."""
                for name, material in materials.items():
                    write_look(root, name, material)
                looks = read_scene_looks(root, materials)
                self.assertEqual(set(looks), set(materials))
                with mock.patch.object(execution, 'config', replace(execution.config, looks=looks or None)):
                    cameras = capture_many(execution, context, rig, next(shots))[0]['cameras']
                images = {name: {k: np.load(root / f['file'])['depth'] for k, f in row['files'].items() if k != 'rgb'}
                          for name, row in cameras.items()}
                centre = np.s_[50:70, 90:122]
                self.assertAlmostEqual(float(np.median(images['floor']['depth_ideal'][centre])), 2., delta=.05)
                return {name: float((image['depth'][centre] > 0).mean()) for name, image in images.items()}
            try:
                bare = valid()
                self.assertGreater(bare['floor'], .6)  # the default stage's white checker
                self.assertLess(bare['box'], .1)  # no look: the dark shape colour
                grey = valid(ground=dict(base_color=GREY), box=dict(base_color=GREY))
                self.assertGreater(min(grey.values()), .6)
                black = valid(ground=dict(base_color=BLACK), box=dict(base_color=[.004] * 3))
                self.assertLess(max(black.values()), .1)
                textured = valid(ground=dict(base_color=GREY, base_color_texture=dict(
                    path='dark.png', projection='planar_xy', size=[1., 1.])))
                self.assertLess(textured['floor'], .1)  # a look's texture darkens its colour
            finally:
                execution.close()

    def test_cpu(self):
        self.check('cpu')

    def test_cuda(self):
        import warp as wp
        if not wp.get_cuda_device_count():
            self.skipTest('CUDA')
        self.check('cuda:0')

    def seen(self, device, black=None, **changes):
        """Share of the pixels on the left and on the right object with a depth, ``black`` made black by an
        appearance profile (looks name rigid shapes only)."""
        from ars.world.render.observation import capture_many
        from ars.world.scene.compiler import compile_scene
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            root = Path(tmp)
            execution = compile_scene(soft_scene(root, **changes), device=device, use_cuda_graph=False,
                                      cache=root / 'cache')
            try:
                materials = [dict(shapes=black, base_color=[.001] * 3)] if black else []
                (root / 'profile.json').write_text(json.dumps(dict(schema='ars.render-appearance.v2',
                                                                   materials=materials)), encoding='utf-8')
                rig = dict(schema='ars.camera-rig.v1', cameras=[camera('top', [0., 0., .9], DOWN)])
                with mock.patch.dict(os.environ, ARS_RENDER_APPEARANCE=str(root / 'profile.json')):
                    row = capture_many(execution, SimpleNamespace(path=root, temporary=root, identity=dict), rig,
                                       0)[0]['cameras']['top']
                ideal, depth = (np.load(root / row['files'][k]['file'])['depth'] for k in ('depth_ideal', 'depth'))
            finally:
                execution.close()
        above, shares = ideal < .677, []
        for half in (np.s_[:, :106], np.s_[:, 106:]):
            self.assertGreater(above[half].sum(), 100)
            shares.append(float((depth[half][above[half]] > 0).mean()))
        return shares

    def check_soft(self, device):
        """A towel (left) and a sponge (right), then the towel black."""
        scene = dict(solver='vbd', soft_contact=dict(ke=1000., kd=10., friction=.3), cloths=[dict(
            name='towel', position=[-.22, -.1, .23], size=[.2, .2], cells=[10, 10], areal_density=.3, tri_ke=100.,
            tri_ka=100., tri_kd=.01, edge_ke=1e-4, edge_kd=1e-3, particle_radius=.002)], softs=[dict(
                name='sponge', position=[.12, 0, .225], size=[.09, .05, .035], cells=[9, 5, 4], density=60.,
                young=2e4, poisson=.25, stiffness_damping=.005, particle_radius=.002)])
        towel, sponge = self.seen(device, **scene)
        self.assertGreater(min(towel, sponge), .6)
        towel, sponge = self.seen(device, 'towel', **scene)
        self.assertLess(towel, .1)
        self.assertGreater(sponge, .6)

    def test_soft_cpu(self):
        self.check_soft('cpu')

    def test_soft_cuda(self):
        import warp as wp
        if not wp.get_cuda_device_count():
            self.skipTest('CUDA')
        self.check_soft('cuda:0')

    UIPC = dict(bodies=[dict(name='table', position=[0, 0, .2], half_extents=[.4, .4, .02])], statics=[], cloth_uipc=dict(
        cloths=[dict(name='towel', position=[-.22, -.1, .23], size=[.2, .2], cells=[10, 10])],
        soft_substrates=[dict(name='block', position=[.12, 0, .25], size=[.12, .12, .04])],
        colliders=[dict(body='table', friction=.5)]))

    def uipc(self):
        import warp as wp
        if not wp.get_cuda_device_count() or importlib.util.find_spec('uipc') is None:
            self.skipTest('CUDA and pyuipc')

    def test_effect_owned_surfaces(self):
        """A towel (left) and a soft block (right) that live outside the Newton state."""
        self.uipc()
        self.assertGreater(min(self.seen('cuda:0', **self.UIPC)), .6)
        towel, block = self.seen('cuda:0', 'towel', **self.UIPC)
        self.assertLess(towel, .1)
        self.assertGreater(block, .6)

    def test_effect_owned_surfaces_lidar(self):
        """A VLP-16 looking down returns from the towel where it lies after each step, brighter than from a black one;
        looking changes no physics."""
        self.uipc()
        from ars.world.render.registry import segment_renderer
        from ars.world.render.scene import particle_reflectance, render_scene, shape_reflectance
        from ars.world.scene.compiler import compile_scene
        spec = json.loads((REPO / 'content/robots/sensors/velodyne-vlp-16/sensor.json').read_bytes())
        pose = np.eye(4)
        pose[:3] = [[0, 0, 1, -.12], [0, 1, 0, 0], [-1, 0, 0, 1.5]]
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            root, tones = Path(tmp), {}
            for black in (None, 'towel'):
                materials = [dict(shapes=black, base_color=[.001] * 3)] if black else []
                (root / 'profile.json').write_text(json.dumps(dict(schema='ars.render-appearance.v2',
                                                                   materials=materials)), encoding='utf-8')
                execution = compile_scene(soft_scene(root, **self.UIPC), device='cuda:0', use_cuda_graph=False,
                                          cache=root / 'cache')
                try:
                    with mock.patch.dict(os.environ, ARS_RENDER_APPEARANCE=str(root / 'profile.json')):
                        description, renderer = render_scene(execution), segment_renderer(execution)
                        albedos = (shape_reflectance(execution, description, 'cpu'),
                                   particle_reflectance(execution, description, renderer.extra_rows))
                    towel, = (e for e in execution.effects if e.info.name == 'cloth_uipc')

                    def physics():
                        with execution.read_state() as state:
                            return (state.body_q.numpy().tobytes(), towel.cloth_positions('towel').tobytes(),
                                    towel.render()['vertices'].numpy().tobytes())
                    for frame in range(3):
                        execution.step()
                        before = physics()
                        with execution.read_state() as state:
                            scan = renderer.lidar_scan(state, spec, 'lidar', pose, frame, *albedos)
                        self.assertEqual(before, physics())
                        hit = scan['direction'] @ pose[:3, :3].T * scan['range_ideal'][:, None] + pose[:3, 3]
                        on = (scan['shape'] < 0) & (scan['range_ideal'] > 0) & (np.abs(hit[:, 0] + .12) < .08)
                        self.assertGreater(on.sum(), 20)
                        height = towel.cloth_positions('towel')[:, 2]
                        self.assertTrue((np.abs(hit[on, 2] - np.median(height)) < .005).all(), (hit[on, 2], height))
                    tones[black] = float(np.median(scan['reflectivity'][on]))
                    renderer.close()
                finally:
                    execution.close()
        self.assertGreater(tones[None], 10 * tones['towel'])

    def test_grains_and_liquids(self):
        import warp as wp
        if not wp.get_cuda_device_count():
            self.skipTest('CUDA')
        sand, rice = self.seen('cuda:0', 'rice', particles=[
            grains('sand', 'sand', -.12), grains('rice', 'rice_repose', .12)])
        self.assertGreater(sand, .6)
        self.assertLess(rice, .1)
        water, milk = self.seen('cuda:0', particles=[
            grains('water', 'water', -.12), grains('milk', 'milk', .12)])
        self.assertEqual(water, 0.)
        self.assertGreater(milk, .6)

    def test_lidar(self):
        """The floor's returns follow its look through each pack's own range curve: near, grey and black both return;
        far away, only grey does."""
        import torch
        import warp as wp
        from ars.base.contracts.render.look import read_scene_looks
        from ars.base.contracts.robots.lidar import lidar_model
        from ars.base.project.loading import load_project
        from ars.world.render.newton_warp.lidar import NewtonLidar
        from ars.world.render.scene import render_scene, shape_reflectance
        from ars.world.render.sensor.depth import shape_albedo
        from ars.world.render.sensor.lidar import LidarModel
        from ars.world.scene.compiler import compile_scene
        if not wp.get_cuda_device_count():
            self.skipTest('CUDA')
        half = np.pi / 8
        # Far away the sub-rays of one beam meet the floor too far apart to merge, so that view traces one ray per beam.
        views = dict(near=([5., 0., 1.5, 0., np.sin(half), 0., np.cos(half)], 1., 5., {}),  # pitched 45 degrees down
                     far=([5., 0., 3., 0., 0., 0., 1.], 22., 35., dict(beam_samples=1)))
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            root = Path(tmp)
            execution = compile_scene(load_project(write_scene(root))[0], device='cuda:0', use_cuda_graph=False,
                                      cache=root / 'cache')
            try:
                description = render_scene(execution)
                colors = wp.to_torch(execution.model.shape_color)
                ground, = (s.index for s in description.shapes if s.label == 'ground')
                share = {}
                for tone, value in dict(grey=GREY, black=BLACK).items():
                    write_look(root, 'ground', dict(base_color=value))
                    looks = read_scene_looks(root, ['ground'])
                    with mock.patch.object(execution, 'config', replace(execution.config, looks=looks)):
                        albedo = shape_albedo(colors, shape_reflectance(execution, description, colors.device))
                    self.assertAlmostEqual(float(albedo[ground]), value[0], delta=1e-4)
                    for pack in ('velodyne-vlp-16', 'livox-mid-360'):
                        spec = json.loads((REPO / 'content/robots/sensors' / pack / 'sensor.json').read_bytes())
                        scan, model = lidar_model(spec, 'lidar')
                        for view, (pose, low, high, changes) in views.items():
                            lidar = NewtonLidar(execution.model, scan, dict(model, **changes), albedo=albedo)
                            out = lidar.scan(execution.state_0, torch.tensor([pose], device='cuda'))
                            ideal = out['range_ideal'][0]
                            floor = (out['shape'][0] == ground) & (ideal > low) & (ideal < high)
                            self.assertGreater(int(floor.sum()), 500)
                            seen = float((out['range'][0][floor] > 0).float().mean())
                            curve = LidarModel(lidar.lidar_model, np.ones(1)).detection_probability(
                                ideal[floor], value[0] * pose[2] / ideal[floor])
                            self.assertAlmostEqual(seen, float(curve.mean()), delta=.03)
                            share[tone, view, pack[:4]] = seen
            finally:
                execution.close()
        for (tone, view, _), seen in share.items():
            if tone == 'black' and view == 'far':
                self.assertLess(seen, .1)
            else:
                self.assertGreater(seen, .9)


if __name__ == '__main__':
    unittest.main()
