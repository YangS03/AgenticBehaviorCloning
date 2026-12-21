"""Compiled adhesion shortcut equivalence."""
from pathlib import Path
import tempfile
import unittest
import mujoco
import numpy as np
from ars.world.robots.importers.mjcf import parse


class AdhesionDerivation(unittest.TestCase):
    def test_compiled_actuator_equivalence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cup.xml'
            path.write_text('''<mujoco><default><adhesion gain="12.5" ctrlrange="0 1" forcerange="0 9"/></default>
<worldbody><body name="cup"><freejoint name="root"/><geom type="box" size=".02 .02 .01" mass=".1"/></body></worldbody>
<actuator><adhesion name="vacuum" body="cup"/></actuator><keyframe><key name="home"/></keyframe></mujoco>''')
            before = mujoco.MjModel.from_xml_path(str(path))
            ir = parse(path, {}, {'home': 'home'})
            after = mujoco.MjModel.from_xml_string(ir.native['xml'])
            for name in dir(before):
                if name.startswith('actuator_') and isinstance(getattr(before, name), np.ndarray):
                    np.testing.assert_array_equal(getattr(before, name), getattr(after, name), err_msg=name)
            self.assertNotIn('<adhesion name=', ir.native['xml'])
            self.assertFalse([c for c in ir.capabilities if c['newton'] == 'UNSUPPORTED'])

    def test_suction_patch_preserves_recessed_housing(self):
        from types import SimpleNamespace
        import newton
        import warp as wp
        from ars.world.robots.adapters.newton import _suction_colliders
        child = SimpleNamespace(
            body_q=[wp.transform_identity()], shape_body=[0]*4,
            shape_label=['cup/tcp', 'cup/housing', 'cup/pad1', 'cup/pad2'],
            shape_type=[newton.GeoType.SPHERE, newton.GeoType.BOX, newton.GeoType.BOX, newton.GeoType.CYLINDER],
            shape_flags=[0]+[newton.ShapeFlags.COLLIDE_SHAPES]*3,
            shape_scale=[wp.vec3(0.), wp.vec3(.03,.03,.005), wp.vec3(.02,.02,.001), wp.vec3(.02,.001,0.)],
            shape_transform=[wp.transform_identity()]+[wp.transform(wp.vec3(0.,0.,z), wp.quat_identity())
                                                       for z in (.004998,.009,.0089995)],
            custom_attributes={name:SimpleNamespace(values=values) for name,values in {
                'mujoco:actuator_label':['vacuum'], 'mujoco:actuator_trntype':[4],
                'mujoco:actuator_trnid':[(0,-1)]}.items()})
        ir = SimpleNamespace(semantics={'tcp':{'site':'tcp'}, 'channels':{'gripper':{
            'kind':'suction','actuators':['vacuum'],'contact_radius_m':.02}}})
        housing = (child.shape_transform[1], child.shape_scale[1])
        _suction_colliders(child, ir)
        self.assertEqual(child.shape_type[1:], [newton.GeoType.BOX, newton.GeoType.SPHERE, newton.GeoType.SPHERE])
        np.testing.assert_array_equal(child.shape_transform[1], housing[0])
        np.testing.assert_array_equal(child.shape_scale[1], housing[1])
        for i, front in [(2,.01),(3,.0099995)]:
            self.assertAlmostEqual(child.shape_transform[i][2]+child.shape_scale[i][0],front,places=7)
