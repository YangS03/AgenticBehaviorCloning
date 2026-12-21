"""A spring turns a pre-engaged nut on a fixed bottle neck under gravity."""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

import mujoco
import warp as wp

from ars.base.contracts.scene.config import SceneConfig
from ars.world.robots.importers.mjcf import parse
from ars.world.scene.compiler import compile_scene

LEAD = 0.005
NUT = """<mujoco model="bottle">
  <compiler angle="radian"/>
  <worldbody>
    <body name="carriage" pos="0 0 .12">
      <inertial mass=".01" pos="0 0 0" diaginertia=".00001 .00001 .00001"/>
      <joint name="axial" type="slide" axis="0 0 1" damping=".05"/>
      <body name="nut">
        <joint name="turn" axis="0 0 1" damping=".004" stiffness=".025" springref="{angle}"/>
        <geom name="nutgeom" type="cylinder" size=".014 .006" mass=".045"/>
      </body>
    </body>
  </worldbody>
  <equality><joint name="feed" joint1="{first}" joint2="{second}" polycoef="0 {ratio} 0 0 0"/></equality>
  <actuator><motor name="drive" joint="turn" ctrlrange="-1 1"/></actuator>
  <keyframe><key name="home"/></keyframe>
</mujoco>"""


class ScrewTravelTest(unittest.TestCase):
    def check_travel(self, device):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            semantics = root / 'semantics.json'
            semantics.write_text('{"home":"home"}')
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps(dict(schema_version=2, id='bottle', source='agent', entry='bottle/nut.xml',
                                                semantics=semantics.name, overrides=[],
                                                semantics_sha256=hashlib.sha256(semantics.read_bytes()).hexdigest())))
            robot = dict(name='bottle', pack=str(manifest), source_root=folder, position=[0, 0, 0],
                         pack_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
            path = root / 'bottle/nut.xml'
            path.parent.mkdir()
            for first, second, ratio in [('axial', 'turn', LEAD / math.tau), ('turn', 'axial', math.tau / LEAD)]:
                for turns in (-1, 1):
                    with self.subTest(first=first, turns=turns):
                        path.write_text(NUT.format(first=first, second=second, ratio=ratio, angle=turns * math.tau))
                        if device == 'native':
                            xml = parse(path, {}, dict(home='home')).native['xml']
                            model = mujoco.MjModel.from_xml_string(xml)
                            model.opt.timestep = 1 / 480
                            data = mujoco.MjData(model)
                            mujoco.mj_step(model, data, nstep=1920)
                            travel, angle = data.qpos
                        else:
                            cfg = SceneConfig.from_dict(dict(schema_version=1, solver='mujoco', control_hz=60,
                                                             substeps=8, bodies=[], model_robots=[robot]))
                            ex = compile_scene(cfg, device=device, use_cuda_graph=device != 'cpu', cache=root / 'cache')
                            try:
                                for _ in range(240):
                                    ex.step()
                                travel, angle = ex.state_0.joint_q.numpy()
                            finally:
                                ex.close()
                        self.assertAlmostEqual(angle / math.tau, turns, delta=.004)
                        self.assertAlmostEqual(travel, LEAD * angle / math.tau, delta=2e-6)

    def test_native(self):
        self.check_travel('native')

    def test_cpu(self):
        self.check_travel('cpu')

    def test_cuda(self):
        if not wp.is_cuda_available():
            self.skipTest('CUDA unavailable')
        self.check_travel('cuda:0')
