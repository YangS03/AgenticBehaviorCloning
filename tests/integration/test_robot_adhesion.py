"""Independent suction channels survive shape updates, reset and scene reload."""
from pathlib import Path
import json
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
import mujoco
import newton
import numpy as np
from ars.world.robots.library.authoring import publish
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')

XML = '''<mujoco model="suction"><option timestep=".002"/>
<worldbody><geom name="ceiling" type="box" pos="0 0 .52" size=".1 .1 .02"/>
<geom name="unrelated" type="box" pos="2 0 0" size=".01 .01 .01" contype="2" conaffinity="2" margin=".007" gap=".007"/>
<body name="box" pos="0 0 .4895"><freejoint name="root"/><geom name="boxg" type="box" size=".02 .02 .01" mass=".1" margin=".002" gap=".002"/></body></worldbody>
<actuator><adhesion name="vacuum" body="box" gain="5" ctrlrange="0 1"/></actuator>
<keyframe><key name="home"/></keyframe></mujoco>'''


class AdhesionInstances(unittest.TestCase):
    def test_two_instances_hold_and_vent(self):
        native = mujoco.MjModel.from_xml_string(XML)
        native.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        native.opt.impratio = 10
        native.geom_solref[:] = (.004, 1.)
        native.geom_solimp[:] = (.95, .99, .001, .5, 2.)
        data = mujoco.MjData(native); data.ctrl[0] = 1
        for _ in range(1500): mujoco.mj_step(native, data)
        expected = data.qpos[:3].copy()
        targets = np.array([expected, expected + [.4,0,0]])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pack = publish(root/'pack', 'cup', ET.fromstring(XML),
                           {'home':'home','tcp':{'body':'box','position':[0,0,.01]},'channels':{'gripper':{'actuators':['vacuum'], 'kind':'suction',
                            'meaning':'0 vent / 1 vacuum', 'contact_radius_m':.02}}}, {})
            manifest = Path(pack['manifest'])
            scene = dict(schema_version=1, solver='mujoco', control_hz=250, substeps=2,
                         contact_gap=0, ground_height=-10, bodies=[], robots=[
                             dict(name=name, pack=str(manifest),
                                  source_root=str(manifest.parent), position=[x,0,0])
                             for name,x in [('left',0.),('right',.4)]])
            path = root/'scene.json'; path.write_text(json.dumps(scene), encoding='utf-8')
            device = DEVICE
            for reload in range(2):
                e = compile_scene(load_project(path)[0], device=device, use_cuda_graph=device!='cpu', cache=root/'cache', checkpoints=True)
                if reload: e.restore_checkpoint(saved)
                np.testing.assert_array_equal(e.model.mujoco.actuator_trnid.numpy()[:,0],[0,1])
                for reset in range(2 if reload == 0 else 1):
                    with self.subTest(device=device, reload=reload, reset=reset):
                        if reset: e.reset()
                        e.solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
                        m = e.solver.mj_model
                        e.control.mujoco.ctrl.assign(np.array([1.,1.],np.float32))
                        for restored in range(2):
                            if restored: e.restore_checkpoint(saved)
                            if device != 'cpu':
                                import mujoco_warp
                                self.assertFalse(e.solver.mjw_model.opt.disableflags & mujoco_warp.DisableBit.MULTICCD)
                                self.assertTrue(e.solver.mjw_model.opt.disableflags & mujoco_warp.DisableBit.NATIVECCD)
                            margins = m.geom_margin if device == 'cpu' else e.solver.mjw_model.geom_margin.numpy()[0]
                            cup = np.isin(m.geom_bodyid, m.actuator_trnid[m.actuator_trntype == 5, 0])
                            authored = e.model.shape_margin.numpy()[e.solver.mjc_geom_to_newton_shape.numpy()[0]]
                            np.testing.assert_array_equal(m.geom_type[cup], int(mujoco.mjtGeom.mjGEOM_SPHERE))
                            np.testing.assert_array_equal(margins[cup], authored[cup])
                            # Newton 1.9 passes every authored margin through (1.7 zeroed them for CCD).
                            np.testing.assert_array_equal(margins, authored)
                            e.step(750)
                            with e.read_state() as state:
                                positions = state.body_q.numpy()[:,:3]
                            self.assertLess(float(np.linalg.norm(positions-targets,axis=1).max()),.001)
                            saved = e.capture_checkpoint()
                            e.control.mujoco.ctrl.assign(np.array([1.,0.],np.float32))
                            e.step(125)
                            with e.read_state() as state:
                                positions = state.body_q.numpy()[:,:3]
                            self.assertLess(float(np.linalg.norm(positions[0]-expected)),.001)
                            self.assertGreater(expected[2]-positions[1,2],.1)
                e.close()
