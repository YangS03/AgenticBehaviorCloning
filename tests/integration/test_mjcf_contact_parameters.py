"""Keep the authoritative MJCF contact vectors through the actual Newton importer."""
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import mujoco
import newton
import numpy as np

from ars.world.robots.importers.mjcf import parse, IMPORTER_VERSION


class ContactParameterTests(unittest.TestCase):
    def check_model(self, xml, extra=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, content in (extra or {}).items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(content, encoding="utf-8")
            source = root / "model.xml"
            source.write_text(xml, encoding="utf-8")
            before = {p: p.read_bytes() for p in root.rglob("*.xml")}
            authority = mujoco.MjModel.from_xml_path(str(source))
            ir = parse(source, {}, {})
            self.assertEqual(ir.native["importer_version"], IMPORTER_VERSION)
            target = root / "resolved.xml"
            target.write_text(ir.native["xml"], encoding="utf-8")
            resolved = mujoco.MjModel.from_xml_path(str(target))
            for field in ("geom_solref", "geom_solimp", "geom_pos", "geom_size", "body_mass", "body_inertia"):
                np.testing.assert_array_equal(getattr(authority, field), getattr(resolved, field), err_msg=field)
            for path, contents in before.items():
                self.assertEqual(path.read_bytes(), contents)
            builder = newton.ModelBuilder()
            newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
            builder.add_mjcf(str(target), parse_mujoco_options=False, ctrl_direct=True,
                             collapse_fixed_joints=False, ignore_inertial_definitions=False)
            # All fixture shapes are collision geometry; no visuals/sites are removed.
            for name, expected in (("solref", authority.geom_solref), ("solimp", authority.geom_solimp)):
                actual = builder.custom_attributes["mujoco:" + ("geom_solimp" if name == "solimp" else name)].values
                if isinstance(actual, dict):
                    actual = [actual[i] for i in range(len(expected))]
                names = [mujoco.mj_id2name(authority, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(authority.ngeom)]
                if all(names):
                    indices = []
                    for geom in names:
                        matches = [i for i, label in enumerate(builder.shape_label) if label == geom or label.endswith("/" + geom)]
                        self.assertEqual(len(matches), 1, geom)
                        indices.append(matches[0])
                    actual = [actual[i] for i in indices]
                np.testing.assert_array_equal(np.asarray(actual, dtype=np.float32), expected.astype(np.float32))
            return ir

    def test_partial_vector_uses_mujoco_default(self):
        self.check_model('<mujoco><worldbody><body><joint/><geom size=".1" solref=".01" solimp=".8 .9"/></body></worldbody></mujoco>')

    def test_nested_default_and_childclass(self):
        self.check_model('''<mujoco><default><geom solref=".02 3" solimp=".7 .9 .002 .4 3"/>
          <default class="inner"><geom solref=".015" solimp=".8"/></default></default>
          <worldbody><body childclass="inner"><joint/>
          <geom size=".1" solref=".01"/><geom size=".05" pos="0 0 .3"/>
          </body></worldbody></mujoco>''')

    def test_full_vectors_remain_exact(self):
        self.check_model('<mujoco><worldbody><body><joint/><geom size=".123456789123456" solref=".013456789123456 1.87654321987654" solimp=".83 .97 .004 .37 2.4"/></body></worldbody></mujoco>')

    def test_explicit_zero_is_not_repaired(self):
        self.check_model('<mujoco><worldbody><body><joint/><geom size=".1" solref=".01 0"/></body></worldbody></mujoco>')

    def test_negative_direct_format_remains_exact(self):
        self.check_model('<mujoco><worldbody><body><joint/><geom size=".1" solref="-1000 -10"/></body></worldbody></mujoco>')

    def test_nested_frames_and_multiple_worldbody_sections(self):
        self.check_model('''<mujoco><default><geom solref=".02 2"/></default>
          <worldbody><frame pos=".1 .2 .3"><geom name="frame_geom_1" size=".1" solref=".01"/>
          <body name="a"><joint/><frame quat="0 1 0 0"><geom name="frame_geom_2" size=".05" solref=".03"/>
          <body name="b"><joint/><frame pos="0 0 .2"><geom name="frame_geom_3" size=".04" solref=".04"/></frame></body>
          <geom name="frame_geom_4" size=".03" solref=".05"/></frame></body></frame></worldbody>
          <worldbody><geom name="frame_geom_5" size=".02" solref=".06"/></worldbody></mujoco>''')

    def test_include_and_same_body_reordering(self):
        ir = self.check_model('''<mujoco><include file="defaults.xml"/><worldbody>
          <body name="a" childclass="contact"><joint/>
          <geom size=".1" solref=".01"/><body name="b"><joint/>
          <include file="parts/geometry.xml"/></body>
          <geom size=".03" pos=".4 0 0" solref=".03"/>
          </body></worldbody></mujoco>''', {
            'defaults.xml': '<mujocoinclude><default><default class="contact"><geom solref=".02 2"/></default></default></mujocoinclude>',
            'parts/geometry.xml': '<mujocoinclude><geom size=".04" solref=".04 4"/></mujocoinclude>',
        })
        self.assertFalse(ET.fromstring(ir.native['xml']).findall('.//include'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
