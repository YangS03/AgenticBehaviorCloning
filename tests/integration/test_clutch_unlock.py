"""Off-axis fingertip couple with a contact-supported free core."""
from dataclasses import replace
import hashlib
import os
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ars.base.contracts.scene.layer_clutch import FACES, LETTERS
from ars.base.project.loading import load_project
from ars.base.records.artifacts import artifact_home
from ars.world.scene.compiler import compile_scene
from test_layer_clutch import DRIVER, EXAMPLE


class ClutchUnlock(unittest.TestCase):
    def compile(self, scene):
        cache = Path(os.environ.get('ARS_CACHE_ROOT') or artifact_home()['path']/'cache')
        ex = compile_scene(scene, device=os.environ.get('ARS_TEST_DEVICE', 'cpu'), use_cuda_graph=False, cache=cache)
        self.addCleanup(ex.close)
        return ex

    def test_oblique_fingertip_turns(self):
        scene, _ = load_project(EXAMPLE/'free-scene.json')
        clutch, = scene.behavior.layer_clutches
        clutch = replace(clutch, capture_angle=.10, unlock_cone=.50, detent_torque=.35*clutch.detent_torque,
                         friction_torque=.35*clutch.friction_torque, damping=.35*clutch.damping)
        behavior = replace(scene.behavior, layer_clutches=(clutch,), script=None, state=())
        grips = tuple(replace(scene.bodies[-1], name=f'grip{i}', half_extents=(.024,.003,.015))
                      for i in range(4))
        scene = replace(scene, bodies=scene.bodies+grips, behavior=behavior, gravity=0)
        ex = self.compile(scene)
        names = ['pad0','pad1',*(pad.name for pad in grips)]
        core = ex.model.body_label.index(clutch.core)
        pieces = [ex.model.body_label.index(name) for name in clutch.cubies]
        center = DRIVER['CENTER']
        offsets = ex.state_0.body_q.numpy()[pieces,:3]-center
        expected = Rotation.identity(len(pieces)).as_matrix()
        for face, sense in [('U',-1),('R',-1),('U',1)]:
            normal, right, down = np.array(FACES[LETTERS.index(face)])
            moving = Rotation.from_matrix(expected).apply(offsets) @ normal > .01
            expected[moving] = Rotation.from_rotvec(sense*np.pi/2*normal).as_matrix() @ expected[moving]
            holds = []
            for side, edge in ((right,down),(down,right)):
                orientation = Rotation.from_matrix(np.column_stack((side,edge,np.cross(side,edge))))
                for sign in (-1,1):
                    holds.append(np.r_[center-.010*normal+sign*.0308*edge, orientation.as_quat()])
            peak_core_angle = 0.
            for i in range(200):
                rotation = Rotation.from_rotvec(sense*3*i/scene.control_hz*normal)
                arm = rotation.apply(.020*right+sense*.031*down)
                # Stagger the two fingertips along the normal to introduce a transverse moment.
                stroke = arm+.005*normal
                hub = center+.019*normal
                if i >= 129:
                    hub = hub+.3
                tips = [np.r_[hub+sign*stroke,rotation.as_quat()] for sign in (1,-1)]
                spin = sense*3*normal if i < 129 else np.zeros(3)
                twists = [np.r_[np.cross(spin,sign*arm),spin] for sign in (1,-1)]
                DRIVER['place_pads'](ex,tips+holds,twists+[np.zeros(6)]*len(holds),names)
                ex.step()
                pose = ex.state_0.body_q.numpy()
                frame = Rotation.from_quat(pose[core,3:])
                peak_core_angle = max(peak_core_angle,frame.magnitude())
            states = ex.object_states()
            self.assertEqual(states['cube.face'], -1)
            actual = frame.inv()*Rotation.from_quat(pose[pieces,3:])
            error = (Rotation.from_matrix(expected).inv()*actual).magnitude()
            self.assertLess(np.degrees(error.max()), 1., face)
            self.assertLess(np.degrees(peak_core_angle), 1., face)

    def test_torque_dip_near_cam_peak(self):
        scene, _ = load_project(EXAMPLE/'free-scene.json')
        path = Path(__file__).resolve().parents[1]/'fixtures/clutch_pulse.py'
        script = replace(scene.behavior.script, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         params={})
        clutch, = scene.behavior.layer_clutches
        for capture, cone in ((.36,None),(.60,None),(.10,.50)):
            with self.subTest(capture=capture, cone=cone):
                spec = replace(clutch, capture_angle=capture, unlock_cone=cone)
                behavior = replace(scene.behavior, script=script, state=(), layer_clutches=(spec,))
                ex = self.compile(replace(scene, gravity=0, bodies=scene.bodies[:-2], behavior=behavior))
                ex.step(6)
                before = ex.object_states()['cube.angle']
                ex.step()
                after = ex.object_states()['cube.angle']
                if capture == .36:
                    self.assertEqual((before,after), (0.,0.))
                elif cone is None:
                    self.assertGreater(before, np.pi/8)
                    self.assertLess(abs(after), .01)
                else:
                    self.assertGreater(min(before,after), np.pi/8)
                    ex.step(33)
                    states = ex.object_states()
                    self.assertEqual(states['cube.face'], -1)
                    self.assertEqual(sum(states[f'cube.cubie_{i}'] != i for i in range(26)), 8)
