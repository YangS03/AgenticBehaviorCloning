"""Designated RGB includes particles in the projected fill region."""
import json
import os
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from ars.base.project.loading import load_project
from ars.base.records.artifacts import RunContext
from ars.world.render.observation import KeptRenderer, capture_designated
from ars.world.render.registry import RENDERERS
from ars.world.scene.compiler import compile_scene
from test_multicamera_observation import HEAD, camera_rig


class DesignatedParticles(unittest.TestCase):
    def test_visible_particle_sets(self):
        ctx = RunContext.create(task_id='designated-particles', candidate_commit=HEAD)
        camera = camera_rig()['cameras'][0]
        camera['mount']['position'] = [0, 0, .4]
        value = dict(schema_version=1, solver='mujoco', bodies=[dict(name='box', position=[1, 0, .1],
                     half_extents=[.05]*3)], camera_rig=dict(schema='ars.camera-rig.v1', cameras=[camera]))
        scene = ctx.temporary / 'scene.json'
        for sequence, material in enumerate((None, 'water', 'sand')):
            with self.subTest(material=material):
                if material:
                    value.update(particles=[dict(name='fill', material=material, spacing_m=.01,
                        fill=dict(region=[[-.04,-.04,.1],[.04,.04,.15]], volume_ml=100.))])
                scene.write_text(json.dumps(value))
                execution = compile_scene(load_project(scene)[0], device=os.getenv('ARS_CAMERA_TEST_DEVICE','cpu'),
                                          use_cuda_graph=False, cache=ctx.cache)
                try:
                    data, _ = capture_designated(execution, ctx, ['fixed'], sequence, 'test')
                    with Image.open(ctx.path / data['cameras'][0]['image']['file']) as image:
                        rgb = np.asarray(image).copy()
                    if material:
                        self.assertGreater(np.count_nonzero(np.any(rgb[8:24,16:32] != empty[8:24,16:32], axis=2)), 20)
                    else:
                        empty = rgb
                finally:
                    execution.close()

    def test_evaluation_keeps_one_renderer_and_draws_all_cameras_in_one_call(self):
        """Nyx builds its scene for a set of cameras, so a capture must not rebuild it per camera or per call."""
        built, calls, closed = [], [], []

        class Fake:
            def render(self, state, views, outputs):
                calls.append(len(views))
                return [dict(color=np.full((view['height'], view['width'], 3), 40*n, np.uint8)) for n, view in enumerate(views)]
            def finish(self, job): return job
            def close(self): closed.append(self)

        ctx = RunContext.create(task_id='designated-kept', candidate_commit=HEAD)
        first = camera_rig()['cameras'][0]
        value = dict(schema_version=1, solver='mujoco', bodies=[dict(name='box', position=[1, 0, .1], half_extents=[.05]*3)],
                     camera_rig=dict(schema='ars.camera-rig.v1', cameras=[first, dict(first, id='other')]))
        scene = ctx.temporary / 'scene.json'
        scene.write_text(json.dumps(value))
        execution = compile_scene(load_project(scene)[0], device='cpu', use_cuda_graph=False, cache=ctx.cache)
        spec = mock.Mock(wraps=RENDERERS['newton_warp'], capabilities=mock.Mock(max_views_per_call=0))
        spec.create = lambda *_: built.append(Fake()) or built[-1]
        spec.availability, spec.view_issue, spec.resolve_options = lambda _: None, lambda _: None, dict
        try:
            with mock.patch.dict(RENDERERS, newton_warp=spec):
                kept = KeptRenderer()
                for sequence in range(2):
                    capture_designated(execution, ctx, ['fixed', 'other'], sequence, 'test', kept=kept)
                self.assertEqual((len(built), calls, closed), (1, [2, 2], []))
                capture_designated(execution, ctx, ['fixed'], 2, 'test', kept=kept)
                self.assertEqual((len(built), closed), (2, built[:1]))
                kept.close()
                capture_designated(execution, ctx, ['fixed'], 3, 'test')
                self.assertEqual(closed, built)
        finally:
            execution.close()

