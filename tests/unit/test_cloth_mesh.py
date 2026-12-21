"""Mesh identity, garment boundary and malformed-geometry checks."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from ars.base.contracts.scene.geometry import MeshSource
from ars.base.contracts.scene.config import SceneConfig
from ars.world.assets.geometry.mesh import read_surface


class MeshTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def source(self, vertices, faces, **changes):
        import numpy as np
        path=self.root/'surface.npz'
        np.savez(path, vertices=np.asarray(vertices,dtype=float), faces=np.asarray(faces))
        return MeshSource(**{**dict(root=str(self.root),path=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),license='CC0-1.0'),**changes})

    def test_identity_scale_and_closed_handle(self):
        source=self.source([[0,0,0],[1,0,0],[0,1,0]],[[0,1,2]],scale=.5)
        vertices,faces=read_surface(source)
        self.assertEqual(vertices.tolist(),[[0,0,0],[.5,0,0],[0,.5,0]])
        (self.root/'surface.npz').rename(self.root/'renamed.npz')
        self.assertEqual(faces.tolist(),[[0,1,2]])

    def test_invalid_geometry(self):
        cases=[([[0,0,0],[1,0,0],[0,1,0]],[[0,1,3]]),
               ([[0,0,0],[1,0,0],[2,0,0]],[[0,1,2]]),
               ([[0,0,0],[1,0,0],[0,1,0]],[[0,1,2],[2,1,0]]),
               ([[0,0,0],[1,0,0],[0,1,0],[2,2,2]],[[0,1,2]]),
               ([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],[[0,1,2],[0,1,3]]),
               ([[0,0,0],[1,0,0],[0,float('nan'),0]],[[0,1,2]])]
        for vertices,faces in cases:
            with self.subTest(faces=faces):
                source=self.source(vertices,faces)
                with self.assertRaises(ValueError):read_surface(source)

    def test_bad_hash_and_escape(self):
        source=self.source([[0,0,0],[1,0,0],[0,1,0]],[[0,1,2]],sha256='0'*64)
        with self.assertRaises(ValueError):read_surface(source)
        source=self.source([[0,0,0],[1,0,0],[0,1,0]],[[0,1,2]],path='../surface.npz')
        with self.assertRaises(ValueError):read_surface(source)

    def test_mesh_defaults_and_grid_conflict(self):
        source=self.source([[0,0,0],[1,0,0],[0,1,0]],[[0,1,2]])
        from dataclasses import asdict
        cloth=dict(name='mesh',position=[0,0,1],surface=asdict(source),areal_density=.5,
                   particle_radius=.001,tri_ke=100.,tri_ka=100.,tri_kd=.01,edge_ke=.1,edge_kd=.001)
        scene=SceneConfig.from_dict(dict(schema_version=1,bodies=[],solver='vbd',cloths=[cloth]))
        self.assertFalse(scene.cloths[0].zero_rest_angle)
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(scene.to_dict()))).sha256,scene.sha256)
        cloth['size']=[1.,1.]
        with self.assertRaises(ValueError):SceneConfig.from_dict(dict(schema_version=1,bodies=[],solver='vbd',cloths=[cloth]))

    def test_scaling_does_not_scale_material_thickness(self):
        import numpy as np
        from ars.world.assets.shapes.shell import prism_slab
        source=self.source([[0,0,0],[1,0,0],[0,1,0]],[[0,1,2]],scale=2.)
        vertices,faces=read_surface(source)
        slab,tets=prism_slab(vertices,faces,.002)
        self.assertTrue(np.allclose(np.linalg.norm(slab[3:]-slab[:3],axis=1),.002,rtol=0,atol=1e-12))
        self.assertEqual(vertices[1,0],2.)
