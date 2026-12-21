"""Mobile chassis composition without physics: merged solver options, mask-only collision filters, check severity and
single-base faces. The composed-robot physics (tipping, stretch, mount seating) is in
tests/integration/test_mobile_composition_physics.py and test_mobile_composition_bimanual_space.py."""
import os
from pathlib import Path
import tempfile
import unittest


class ChassisCompositionTests(unittest.TestCase):
    def test_merged_options_keep_every_part_validated(self):
        from types import SimpleNamespace
        from ars.base.contracts.scene.solver import DEFAULT_MUJOCO_OPTIONS
        from ars.world.robots.parts.compose import part_options, support_options
        def part(option, step=None):
            properties = {} if step is None else dict(verified_timestep_s=dict(value=step, source='test', level='measured'))
            prepared = SimpleNamespace(ir=SimpleNamespace(native=dict(xml=f'<mujoco>{option}</mujoco>'), joints=[{}]))
            return part_options(prepared, dict(properties=properties), 'test part')
        base = part('<option timestep=".0005" integrator="implicitfast" cone="elliptic" impratio="1" />', .0025)
        arm = part('<option impratio="4" noslip_iterations="3" timestep=".002" />', .00125)
        options, sources = support_options(dict(chassis=base, arm=arm), 100.)
        # The step is the finer verified one; an MJCF timestep is neither a requirement nor read.
        self.assertEqual((options['impratio'], options['noslip_iterations'], options['timestep']), (4., 3, .00125))
        self.assertEqual((options['cone'], options['integrator']), ('elliptic', 'implicitfast'))
        self.assertEqual(sources['impratio'], dict(arm='declared'))
        self.assertEqual(sources['timestep'], dict(arm='declared'))
        with self.assertRaisesRegex(ValueError, 'test part has no verified physics timestep'):
            part('<option timestep=".0005" />')
        # An undeclared option is the ARS scene default the part was validated with, not MuJoCo's impratio 1.
        options, sources = support_options(dict(chassis=base, arm=part('', .0025)), 100.)
        self.assertEqual(options['impratio'], DEFAULT_MUJOCO_OPTIONS['impratio'])
        self.assertEqual(sources['impratio'], dict(arm='default'))
        options, sources = support_options(dict(chassis=base, arm=arm), 100., required=dict(arm[0], impratio=20.))
        self.assertEqual((options['impratio'], sources['impratio']), (20., dict(scene='declared')))

    def test_mask_only_filters_become_excludes(self):
        import xml.etree.ElementTree as ET
        import mujoco
        from ars.world.robots.parts.compose import mask_excludes
        repo = Path(__file__).resolve().parents[2]
        # The PowerBot caster wheels sit 120 mm inside the chassis box; only contype=0 keeps them apart.
        path = repo / 'content/robots/mobile_bases/adept-powerbot/adept-powerbot/model.xml'
        root = ET.parse(path).getroot()
        pairs = mask_excludes(root, mujoco.MjModel.from_xml_path(str(path)))
        self.assertIn(('chassis', 'rear0'), pairs)
        self.assertIn(('chassis', 'rear1'), pairs)
        self.assertNotIn(('chassis', 'drive0'), pairs)  # parent and child: MuJoCo filters them anyway
        root.find('compiler').set('meshdir', str(path.parent / 'assets'))  # from_xml_string has no base dir
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        self.assertEqual(model.nexclude, len(pairs))
        self.assertEqual(mask_excludes(root, model), [])
        arm = repo / 'third_party/mujoco_menagerie/robotstudio_so101/so101.xml'
        self.assertEqual(mask_excludes(ET.parse(arm).getroot(), mujoco.MjModel.from_xml_path(str(arm))), [])

    def test_check_severity(self):
        from ars.world.robots.parts.checks import describe, severity
        health = dict(finite=True, fault=None, overflow=dict(events=0), penetration_m=0., self_collision=dict(max_depth_m=0.))
        drift = dict(displacement_m=.0019, rotation_deg=.1)
        hold = dict(check='arm.hold', passed=False, measurements=dict(home=drift, stretched=drift, **health))
        self.assertEqual(severity(hold), 'record')
        self.assertIn('home drift 1.90 mm', describe(hold))
        self.assertEqual(severity(dict(check='arm.hold.support_settle', passed=False, displacement_m=.01, rotation_deg=2.3)), 'record')
        sag = dict(hold, measurements=dict(hold['measurements'], static_sag=dict(passed=False)))
        self.assertEqual(severity(sag), 'warning')
        no_pose = dict(hold, measurements=dict(home=drift, **health))
        self.assertEqual(severity(no_pose), 'warning')
        self.assertIn('no stretched pose found', describe(no_pose))
        diverged = dict(hold, measurements=dict(hold['measurements'], finite=False))
        self.assertEqual(severity(diverged), 'blocking')
        penetrating = dict(hold, measurements=dict(hold['measurements'], penetration_m=.01))
        self.assertEqual(severity(penetrating), 'blocking')
        drive = dict(check='drive.straight.vx', value=.042, unit='m/s', threshold=.005, passed=False, measured=.158, target=.2)
        self.assertEqual(severity(drive), 'warning')
        self.assertIn('measured 0.158 m/s for the commanded 0.2 m/s', describe(drive))
        for check in ('tipping.edge_3', 'tipping.extended.edge_0.pose', 'stance_hold.home.trunk', 'drive.turn.wheel_load'):
            self.assertEqual(severity(dict(check=check, passed=False)), 'warning', check)
        self.assertEqual(severity(dict(check='so101.so101.grasp', passed=False, measurements=dict(health))), 'blocking')
        self.assertEqual(severity(dict(check='home_contact.a|b', passed=False)), 'blocking')
        unmeasured = dict(check='so101.so101.grasp', passed=False, unmeasured=True, reason='not measured: no grasp_objects')
        self.assertEqual(severity(unmeasured), 'warning')
        self.assertEqual(describe(unmeasured), 'so101.so101.grasp: not measured: no grasp_objects')

    def test_single_base_faces_unchanged(self):
        import numpy as np
        from ars.world.robots.parts.compose import compiled, prepare_pack
        from ars.world.robots.parts.faces import derive_base
        repo = Path(__file__).resolve().parents[2]
        expected = {'ur10e': ('base', [0., 0., -1.8036506177487865e-09], [0., 0., 1., 0.]),
                    'agilex-piper': ('base_link', [0., 0., -2.1241410991246212e-09], [0., 0., 0., 1.]),
                    'franka-panda': ('link0', [0., 0., -2.8501892512799998e-09], [0., 0., 0., 1.]),
                    'trossen-vx300s': ('base_link', [0., 0., -8.634010867369923e-10], [0., 0., 0., 1.])}
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            for name, (body, position, quaternion) in expected.items():
                prepared = prepare_pack(next((repo / 'content/robots').rglob(f'{name}/manifest.json')).parent, source_root=repo / 'third_party/mujoco_menagerie',
                                        cache_root=Path(tmp), reference_assets=True)
                face = derive_base(compiled(prepared))
                self.assertEqual(face['body'], body, name)
                np.testing.assert_allclose(face['position'], position, rtol=0, atol=1e-9, err_msg=name)
                np.testing.assert_allclose(face['quaternion'], quaternion, rtol=0, atol=1e-9, err_msg=name)
