"""Two-way MPM contact force at two rigid step lengths (dt and dt/2): a servo-held plate presses a dough block.

The plate rides a stiff, damped position servo on a vertical slide (gravity-compensated) and is driven 6 mm into a
2.4 cm dough block over 0.4 s at 240 and 480 Hz. The press force the dough returns through the wrench feed must not
depend on the step length. It did, through two errors that both shrink only with dt: the coupled particle solve
predicted the plate's response with M^-1 instead of the rigid integrator's step matrix (a servo looked 1.5-2x too
mobile, by a factor that changes with dt), and dough solves stopped unconverged at 50 rheology iterations. Measured on
the base code: mid-press force 0.51 N at 240 Hz against 0.89 N at 480 Hz (1.03 N at 960 Hz)."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
from test_particles_two_way import body_index, pack

PLATE = '''<mujoco model="press"><compiler fusestatic="false"/><worldbody>
  <body name="carriage" pos="0 0 .015" gravcomp="1"><joint name="press" type="slide" axis="0 0 1" damping="1"/>
    <geom name="plate" type="box" size=".006 .006 .002" mass=".12"/></body></worldbody>
  <actuator><position name="press" joint="press" kp="2400" kv="30"/></actuator>
  <keyframe><key name="home"/></keyframe></mujoco>'''


def press(folder, substeps):
    """Feed force (N, upward on the plate) per 60 Hz frame while the plate target ramps 6 mm down over frames 4-28."""
    particles = [dict(name='dough', material='dough', spacing_m=.002,
                      fill=dict(region=[[-.012, -.012, 0.], [.012, .012, .0125]], volume_ml=6.))]
    path = folder / f'press-{substeps}.json'
    path.write_text(json.dumps(dict(schema_version=1, solver='mujoco', control_hz=60, substeps=substeps, bodies=[],
                                    contact_gap=0., robots=[pack(folder, f'press-{substeps}', PLATE)],
                                    particles=particles, particle_options=dict(coupling='two_way', min_rtf=.0001))))
    scene, _ = load_project(path)
    e = compile_scene(scene, device=os.environ.get('ARS_TEST_DEVICE', 'cpu'), use_cuda_graph=False,
                      cache=Path(os.environ.get('ARS_CACHE_ROOT', folder)))
    try:
        plate = body_index(e, 'carriage')
        forces = []
        for i in range(30):
            e.robots.set_actuator_controls('rig', {'press': -.006 * min(1., max(0., (i - 4) / 24))})
            e.step()
            forces.append(float(e.solver.feed.array.numpy()[plate, 2]))
        return np.array(forces)
    finally:
        e.close()


class CouplingTimestep(unittest.TestCase):
    def test_press_force_does_not_depend_on_the_step_length(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            coarse, fine = press(Path(tmp), 4), press(Path(tmp), 8)
        mid = slice(14, 18)  # the plate is 2-3 mm into the dough
        row = dict(mid_N=[float(coarse[mid].mean()), float(fine[mid].mean())],
                   peak_N=[float(coarse.max()), float(fine.max())])
        print(json.dumps(row))
        # The dough yields under the plate (about 1.5 N at 2 kPa), so the peak is set by the material; dt vs dt/2
        # measured 0.1 % (peak) and 4 % (mid-press) after the fix, 47 % and 43 % before.
        self.assertGreater(fine.max(), 1.)
        np.testing.assert_allclose(*row['peak_N'], rtol=.03)
        np.testing.assert_allclose(*row['mid_N'], rtol=.1)


if __name__ == '__main__':
    unittest.main()
