"""Each site binds to its own site shape: a geom may carry the same name (MJCF keeps the two namespaces apart), and a
site name may be a '/'-suffix of another (MJCF attach prefixes, e.g. `mark` and `link/mark`)."""
from pathlib import Path
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
import newton
from ars.world.robots.library.authoring import publish
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

XML = '''<mujoco model="finger"><option timestep=".002"/>
<worldbody><site name="mark"/><body name="base"><geom name="base" type="box" size=".02 .02 .02"/>
<body name="link" pos="0 0 .05"><joint name="hinge" type="hinge" axis="1 0 0"/>
<geom name="tip" type="capsule" size=".005 .02"/><site name="tip" pos="0 0 .02"/><site name="link/mark"/></body></body></worldbody>
<actuator><position name="drive" joint="hinge" kp="5" ctrlrange="-1 1"/></actuator>
<keyframe><key name="home"/></keyframe></mujoco>'''


class SiteBinding(unittest.TestCase):
    def test_sites_bind_to_their_own_site_shapes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pack = publish(root / 'pack', 'finger', ET.fromstring(XML),
                           {'home': 'home', 'tcp': {'body': 'link', 'position': [0, 0, .02]},
                            'channels': {'finger': {'actuators': ['drive'], 'kind': 'hand', 'meaning': 'hinge target rad'}}}, {})
            manifest = Path(pack['manifest'])
            scene = dict(schema_version=1, solver='mujoco', control_hz=100, substeps=2, contact_gap=0, ground_height=-1,
                         bodies=[], robots=[dict(name='finger', pack=str(manifest),
                                                 source_root=str(manifest.parent), position=[0, 0, .5])])
            path = root / 'scene.json'; path.write_text(json.dumps(scene), encoding='utf-8')
            engine = compile_scene(load_project(path)[0], device='cpu', use_cuda_graph=False, cache=root / 'cache')
            try:
                binding = next(b for b in engine.model_bindings if b.instance == 'finger')
                flags, bodies = engine.model.shape_flags.numpy(), engine.model.shape_body.numpy()
                labels = list(engine.model.body_label)
                for name in ('tip', 'mark', 'link/mark'):
                    self.assertTrue(flags[binding.sites[name]] & int(newton.ShapeFlags.SITE), name)
                self.assertLess(bodies[binding.sites['mark']], 0)
                self.assertTrue(labels[bodies[binding.sites['link/mark']]].endswith('/link'))
            finally:
                engine.close()


if __name__ == '__main__':
    unittest.main()
