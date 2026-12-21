"""Moving a clear shell across the camera should preserve the background through the sheet."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ars.base.contracts.physics.effects import effect
from ars.base.contracts.scene.config import SceneConfig
from ars.world.render.registry import renderers
from ars.world.render.scene import render_scene
from ars.world.scene.compiler import compile_scene


@unittest.skipUnless(os.environ.get('ARS_TEST_DEVICE', 'cpu').startswith('cuda'), 'CUDA required')
class FilmTransmission(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        fixture = Path(__file__).resolve().parents[1]/'fixtures/film-transmission/scene.json'
        scene = SceneConfig.from_dict(json.loads(fixture.read_text()))
        self.execution = compile_scene(scene, device='cuda:0', use_cuda_graph=False, cache=Path(os.environ.get('ARS_CACHE_ROOT', self.root/'cache')), warmup=False)
        self.addCleanup(self.execution.close)

    def test_exported_material(self):
        mat = dict(render_scene(self.execution).surface_materials).get('lid', {})
        self.assertGreater(mat.get('transmission', 0.), 0.)
        self.assertGreater(mat['ior'], 1.)

    def test_moving_film_temporal_error(self):
        profile = self.root/'appearance.json'
        # An index-matched, fully transmitting interface has straight-through radiance at every angle.
        profile.write_text(json.dumps(dict(schema='ars.render-appearance.v2', materials=[
            dict(shapes='lid', ior=1., thickness=.0002, transmission=1., base_color=[.01,.01,.01])])))
        spec = renderers()['nyx_fast']
        with patch.dict(os.environ, ARS_RENDER_APPEARANCE=str(profile)):
            renderer = spec.create(self.execution, self.root/'render')
        self.addCleanup(renderer.close)
        view = dict(width=96, height=96, intrinsics=dict(fx=200., fy=200., cx=47.5, cy=47.5),
                    world_from_optical=[[1,0,0,0],[0,-1,0,0],[0,0,-1,.52],[0,0,0,1]])
        vertices = effect(self.execution, 'cloth_uipc').render()['vertices']
        rest = vertices.numpy()
        poses = [rest + [x,0.,0.] for x in (-.035,.035,-.035,.035)]
        def sequence(spp, reference):
            frames = []
            for pose in poses:
                # Removing an index-matched sheet gives an independent high-spp optical reference.
                vertices.assign((pose + [1. if reference else 0.,0.,0.]).astype('f'))
                with self.execution.read_state() as state:
                    rgb = renderer.capture(state, dict(view, options=dict(spp=spp, denoise=True)))[0]['color']
                frames.append(rgb[29:67,12:83,:3] @ [.2126,.7152,.0722])
            return np.diff(frames, axis=0)
        error = np.abs(sequence(24, False) - sequence(192, True)).mean()
        print(f'Film-region temporal error: {error:.3f} luma codes')
        self.assertLess(error, 3., f'film temporal error {error:.3f} luma codes')
