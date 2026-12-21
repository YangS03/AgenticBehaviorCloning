import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ars.world.scene.native_scene import native_scene


class NativePackPlacementTest(unittest.TestCase):
    def test_two_free_instances_with_child_home(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pack = root / 'pack'
            pack.mkdir()
            (pack / 'model.xml').write_text("""
                <mujoco><worldbody><body name="root"><freejoint name="base"/>
                <geom size=".1"/><body name="lid"><joint name="lid_joint"/><geom size=".02"/>
                </body></body></worldbody><keyframe><key name="home" qpos="0 0 0 1 0 0 0 .4"/>
                </keyframe></mujoco>""")
            semantics = pack / 'semantics.json'
            semantics.write_text('{"home":"home"}')
            manifest = pack / 'manifest.json'
            manifest.write_text(json.dumps(dict(schema_version=2, id='pack', source='agent',
                entry='pack/model.xml', semantics='semantics.json',
                semantics_sha256=hashlib.sha256(semantics.read_bytes()).hexdigest())))
            objects = [dict(name=f'obj{i}', position=[i, 0, 1], quaternion=[0, 0, 1, 0],
                            source_root=folder, pack=str(manifest),
                            pack_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()) for i in (1, 2)]
            scene = root / 'scene.json'
            scene.write_text(json.dumps(dict(schema_version=1, solver='mujoco', control_hz=100,
                                            substeps=2, bodies=[], objects=objects)))
            native = native_scene(scene, cache=root / 'cache')
            for obj in objects:
                body = native.data.body(obj['name'] + '/root')
                np.testing.assert_allclose(body.xpos, obj['position'])
                np.testing.assert_allclose(body.xquat, [0, 0, 0, 1])
                self.assertAlmostEqual(native.data.joint(obj['name'] + '/lid_joint').qpos[0], .4)
