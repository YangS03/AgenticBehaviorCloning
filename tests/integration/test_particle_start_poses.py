"""Particle solvers take their colliders from the scene's start poses, so the first substep sweeps no jump."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
RIG = '''<mujoco model="rig">
  <compiler angle="radian" fusestatic="false"/>
  <default><geom type="box" density="950"/></default>
  <worldbody>
    <body name="cup" pos="0 0 .02">
      <joint name="pivot" type="hinge" axis="0 0 1" damping=".02"/>
      <geom pos="0 0 -.0025" size=".028 .028 .0025"/>
      <geom pos="-.0255 0 .0425" size=".0025 .028 .0425"/>
      <geom pos=".0255 0 .0425" size=".0025 .028 .0425"/>
      <geom pos="0 .0255 .0425" size=".023 .0025 .0425"/>
      <geom pos="0 -.0255 .0425" size=".023 .0025 .0425"/>
    </body>
    <body name="arm" pos=".4 0 .1">
      <joint name="swing" type="hinge" axis="0 0 1" damping=".02"/>
      <geom pos=".1 0 0" size=".1 .01 .01"/>
    </body>
  </worldbody>
  <actuator><position name="swing" joint="swing" kp="5" kv=".5"/></actuator>
  <keyframe><key name="home"/></keyframe>
</mujoco>'''


class StartPoses(unittest.TestCase):
    def test_colliders_start_at_the_initial_joints(self):
        tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name) / 'pack'
        (folder / 'rig').mkdir(parents=True)
        (folder / 'rig/model.xml').write_text(RIG)
        semantics = folder / 'semantics.json'
        semantics.write_text('{"home": "home"}\n')
        manifest = folder / 'manifest.json'
        manifest.write_text(json.dumps(dict(
            schema_version=2, id='rig', source='agent', entry='rig/model.xml', semantics='semantics.json',
            semantics_sha256=hashlib.sha256(semantics.read_bytes()).hexdigest(), overrides=[])))
        robot = dict(name='rig', pack=str(manifest), source_root=str(folder), initial_joints=dict(swing=1.2))
        for material, spacing, volume in (('water', .005, 40), ('sand', .006, 40)):
            with self.subTest(material=material):
                path = Path(tmp.name) / f'{material}.json'
                path.write_text(json.dumps(dict(
                    schema_version=1, solver='mujoco', bodies=[], control_hz=60, substeps=2, contact_gap=0., robots=[robot],
                    particles=[dict(name='fill', material=material, spacing_m=spacing,
                                    fill=dict(container='rig/cup', volume_ml=volume))],
                    particle_options=dict(min_rtf=.001))))
                execution = compile_scene(load_project(path)[0], device=DEVICE, use_cuda_graph=False,
                                          cache=Path(os.environ.get('ARS_CACHE_ROOT', tmp.name)), warmup=False)
                try:
                    start = execution.state_0.body_q.numpy()
                    self.assertGreater(np.abs(start - execution.model.body_q.numpy()).max(), .1)
                    np.testing.assert_allclose(execution.solver.pbf.body_q_sub.numpy(), start, atol=1e-7)
                    if material == 'water':
                        shapes = execution.model.shape_body.numpy()[execution.solver.pbf.ids.numpy()]
                        arm = next(i for i, label in enumerate(execution.model.body_label) if label.endswith('arm'))
                        k = int(np.flatnonzero(shapes == arm)[0])
                        centre = start[arm, :3] + .1*np.array([np.cos(1.2), np.sin(1.2), 0.])
                        np.testing.assert_allclose(execution.solver.pbf.world.numpy()[k, :3], centre, atol=1e-5)
                finally:
                    execution.close()


if __name__ == '__main__':
    unittest.main()
