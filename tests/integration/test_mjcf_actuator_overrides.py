"""Actuator overrides must reach both native MJCF and the Newton solver."""
from pathlib import Path
import tempfile
import unittest

import mujoco
import newton
import numpy as np

from ars.world.robots.importers.mjcf import parse


class ActuatorOverrideTests(unittest.TestCase):
    def check_override(self, actuator, field, value, defaults=''):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            xml = ('<mujoco>' + defaults + '<worldbody><body><joint name="hinge" range="-1 1"/>'
                   '<geom type="sphere" size=".1" mass="1"/></body></worldbody><actuator>' + actuator + '</actuator></mujoco>')
            source = root / 'model.xml'
            source.write_text(xml, encoding='utf-8')
            spec = mujoco.MjSpec.from_file(str(source))
            setattr(spec.actuator('drive'), field, value)
            expected = spec.compile()
            ir = parse(source, {}, {}, [dict(kind='actuator', name='drive', field=field, value=value, reason='test explicit override')])
            resolved = root / 'resolved.xml'
            resolved.write_text(ir.native['xml'], encoding='utf-8')
            native = mujoco.MjModel.from_xml_path(str(resolved))
            fields = ('gainprm', 'biasprm', 'dynprm', 'gear', 'ctrlrange', 'forcerange', 'gaintype', 'biastype', 'dyntype', 'ctrllimited', 'forcelimited', 'actlimited')
            for name in fields:
                np.testing.assert_array_equal(getattr(native, 'actuator_' + name), getattr(expected, 'actuator_' + name))
            self.assertEqual(source.read_text(encoding='utf-8'), xml)
            builder = newton.ModelBuilder()
            newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
            builder.add_mjcf(str(resolved), ctrl_direct=True, parse_mujoco_options=False, collapse_fixed_joints=False)
            model = builder.finalize(device='cpu')
            solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=True)
            for name in fields:
                np.testing.assert_allclose(getattr(solver.mj_model, 'actuator_' + name), getattr(expected, 'actuator_' + name), rtol=1e-6, atol=1e-7)

    def test_position_feedforward_bias(self):
        self.check_override('<position name="drive" joint="hinge" kp="10" kv="2"/>',
                            'biasprm', [3.123456789012345, -10, -2, 0, 0, 0, 0, 0, 0, 0])

    def test_inherited_position_gain_preserves_limits(self):
        self.check_override('<position name="drive" joint="hinge" class="servo"/>',
                            'gainprm', [17.123456789012345, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                            '<default><default class="servo"><position kp="12.123456789012345" kv="2.123456789012345" ctrlrange="-.4 .6" forcerange="-8 9" gear="2"/></default></default>')

    def test_general_bias_override(self):
        self.check_override('<general name="drive" joint="hinge" biastype="affine" gainprm="10" biasprm="0 -10 -2"/>',
                            'biasprm', [2, -10, -2, 0, 0, 0, 0, 0, 0, 0])


if __name__ == '__main__':
    unittest.main(verbosity=2)
