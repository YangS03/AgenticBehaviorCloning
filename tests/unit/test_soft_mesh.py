"""Reject unsafe/invalid volume inputs and preserve the legacy soft configuration."""
import hashlib,json,os,tempfile,unittest
from pathlib import Path
from ars.world.assets.geometry.mesh import read_volume
from ars.base.contracts.scene.geometry import MeshSource
from ars.base.contracts.scene.config import SceneConfig


class VolumeTests(unittest.TestCase):
    def test_volume_geometry_and_identity(self):
        import numpy as np
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as folder:
            p=Path(folder)/'mesh.npz'
            vertices=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],dtype=float)
            for tets,valid in [([[0,1,2,3]],True),([[0,2,1,3]],False),([[0,1,2,2]],False),([[0,1,2,4]],False),([[0,1,2,3],[0,1,2,3]],False)]:
                np.savez(p,vertices=vertices,tets=np.array(tets,dtype=np.int32))
                source=MeshSource(root=folder,path=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),license='CC0-1.0',scale=.5)
                if valid:
                    q,_=read_volume(source);self.assertEqual(q[1,0],.5)
                else:
                    with self.assertRaises(ValueError):read_volume(source)
            np.savez(p,vertices=np.r_[vertices,vertices+3],tets=np.array([[0,1,2,3],[4,5,6,7]]))
            source=MeshSource(root=folder,path=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),license='CC0-1.0')
            with self.assertRaises(ValueError):read_volume(source)
            np.savez(p,vertices=vertices,tets=np.array([[0,1,2,3]]),extra=np.array([1]))
            with self.assertRaises(ValueError):read_volume(source)

    def test_explicit_volume_excludes_grid(self):
        source=dict(root=str(Path(os.environ['ARS_TEST_TMP']).resolve()),path='tet.npz',sha256='1'*64,license='CC0-1.0')
        soft=dict(name='volume',position=[0,0,1],volume=source,density=60.,young=20000.,poisson=.25,stiffness_damping=.005,particle_radius=.003)
        config=SceneConfig.from_dict(dict(schema_version=1,bodies=[],solver='vbd',softs=[soft]))
        self.assertIsNone(config.softs[0].size)
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))).sha256,config.sha256)
        soft['size']=[1,1,1]
        with self.assertRaises(ValueError):SceneConfig.from_dict(dict(schema_version=1,bodies=[],solver='vbd',softs=[soft]))
