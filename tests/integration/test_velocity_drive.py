"""A force-limited velocity actuator on free and friction-loaded hinges."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from ars.base.contracts.scene.config import SceneConfig
from ars.world.scene.compiler import compile_scene


class VelocityDriveTest(unittest.TestCase):
    def test_speed_and_stall(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'rig').mkdir()
            (root / 'rig/model.xml').write_text("""<mujoco model="rig"><worldbody><body name="base"><geom type="sphere" size=".01"/>
                <body name="rotor" pos="0 0 .05"><joint name="axis" type="hinge" axis="0 0 1"/>
                <geom type="cylinder" size=".05 .02" mass=".2"/></body>
                </body></worldbody></mujoco>""")
            (root / 'semantics.json').write_bytes(b'{}')
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps(dict(schema_version=2, id='rig', source='agent', entry='rig/model.xml',
                                                semantics='semantics.json', semantics_sha256=hashlib.sha256(b'{}').hexdigest())))
            obj = dict(pack=str(manifest), pack_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(), source_root=str(root))
            objects = [dict(obj, name=name, position=[x, 0, .2]) for name, x in [('free', 0), ('loaded', .2)]]
            drives = [dict(joint=o['name'] + '/axis', mode='velocity', speed=4, kv=.2, force_limit=.1) for o in objects]
            hold = dict(id='load', type='friction_hold', joint='loaded/axis', hold_force=.2)
            config = SceneConfig.from_dict(dict(schema_version=1, solver='mujoco', bodies=[], objects=objects,
                                                control_hz=50, substeps=4, behavior=dict(drives=drives, mechanisms=[hold])))
            ex = compile_scene(config, device='cpu', use_cuda_graph=False, cache=Path(os.environ.get('ARS_CACHE_ROOT', root / 'cache')))
            try:
                ex.step(50)
                free, loaded = ex.snapshot()['joint_qd']
                self.assertAlmostEqual(free, 4., delta=.2)
                self.assertAlmostEqual(loaded, 0., delta=.01)
            finally:
                ex.close()
