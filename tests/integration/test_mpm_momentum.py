"""A servo tray carries dough through a 10 mm lift in 0.1 s."""
import json
import os
from pathlib import Path
import tempfile
import unittest

from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
from test_particles_two_way import G, body_index, pack

TRAY = '''
<mujoco model="tray"><compiler fusestatic="false"/><worldbody>
  <body name="carriage" pos="0 0 .03" gravcomp="1"><joint name="lift" type="slide" axis="0 0 1" damping="1"/>
    <geom name="tray" type="box" size=".02 .02 .002" mass=".12"/></body></worldbody>
  <actuator><position name="lift" joint="lift" kp="2400.0" kv="30.0"/></actuator>
  <keyframe><key name="home"/></keyframe></mujoco>'''


@unittest.skipUnless(os.environ.get('ARS_TEST_DEVICE', '').startswith('cuda'), 'CUDA MPM')
class TrayMomentum(unittest.TestCase):
    def test_tray_reaction_balances_dough_momentum(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            folder = Path(tmp)
            particles = [dict(name='dough', material='dough', spacing_m=.002,
                              fill=dict(region=[[-.01, -.01, .0325], [.01, .01, .0425]], volume_ml=4.))]
            path = folder / 'scene.json'
            path.write_text(json.dumps(dict(schema_version=1, solver='mujoco', control_hz=60, substeps=4,
                                            bodies=[], contact_gap=0., robots=[pack(folder, 'tray', TRAY)],
                                            particles=particles, particle_options=dict(coupling='two_way',
                                                                                      min_rtf=.0001))))
            scene, _ = load_project(path)
            e = compile_scene(scene, device=os.environ['ARS_TEST_DEVICE'], use_cuda_graph=False,
                              cache=Path(os.environ.get('ARS_CACHE_ROOT', folder)))
            try:
                tray = body_index(e, 'carriage')
                mass = e.model.particle_mass.numpy().astype(float)
                residuals = []
                momentum = mass @ e.state_0.particle_qd.numpy()[:, 2]

                def record(state, dt):
                    nonlocal momentum
                    next_p = mass @ state.particle_qd.numpy()[:, 2]
                    reaction = -float(e.solver.feed.array.numpy()[tray, 2])
                    residuals.append(reaction - mass.sum()*G - (next_p - momentum)/dt)
                    momentum = next_p

                e._after_substep_hooks += (record,)
                for frame in range(30):
                    u = min(1., max(0., (frame - 10) / 6))
                    e.robots.set_actuator_controls('rig', {'lift': .01 * u**2 * (3 - 2*u)})
                    e.step()
                self.assertLess(max(map(abs, residuals)), 2e-5)

                # Starting the same tray in motion engages Newton's particle projection.
                e.reset()
                momentum = mass @ e.state_0.particle_qd.numpy()[:, 2]
                residuals.clear()
                e.state_0.joint_qd.assign([1.])
                e.robots.set_actuator_controls('rig', {'lift': .01})
                e.step()
                self.assertLess(max(map(abs, residuals)), 2e-5)
            finally:
                e.close()
