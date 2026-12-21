"""package:// references resolve inside vendored trees and packs, URDFs that use them import with their meshes, and no
robot pack carries a host path of the machine that generated it."""
import hashlib
import json
from pathlib import Path
import re
import struct
import tempfile
import unittest

import mujoco

from ars.world.robots.library.authoring import import_urdf
from ars.base.contracts.robots.packages import PackageIndex, package_reference
from ars.world.robots.manager import RobotManager

REPO = Path(__file__).resolve().parents[2]
# A closed tetrahedron as binary STL, 0.1 m legs.
_V = [(0, 0, 0), (.1, 0, 0), (0, .1, 0), (0, 0, .1)]
STL = bytes(80) + struct.pack('<I', 4) + b''.join(struct.pack('<12fH', 0, 0, 0, *(c for i in f for c in _V[i]), 0)
                                                  for f in [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)])


def stl(tag):
    """The same mesh with another header byte: different file content."""
    return bytes([tag]) + STL[1:]
URDF = '''<robot name="vendored">
<link name="base"><visual><geometry><mesh filename="{base}"/></geometry></visual></link>
<link name="tip"><inertial><mass value="1"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
<collision><geometry><mesh filename="{tip}"/></geometry></collision></link>
<joint name="axis" type="revolute"><parent link="base"/><child link="tip"/><axis xyz="0 0 1"/>
<limit lower="-1" upper="1" effort="0" velocity="1"/></joint>
</robot>'''
# A generator host path: drive-letter or POSIX absolute path of an agent work directory or checkout.
HOST = re.compile(r'[A-Za-z]:(?:\\\\|\\|/)(?:tmp|files|Users|agenticReal2Sim_agents)\b|/(?:data|home)/[a-z]')


def write(root, files):
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode())


class PackageReferenceTests(unittest.TestCase):
    def test_lookup_rules(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write(root, {
                'ws/src/arm_pkg/package.xml': '<package><name>arm_description</name></package>',
                'ws/src/arm_pkg/meshes/a.stl': STL,
                'grip_description/meshes/g.stl': stl(1),
                'checkout/urdf_repo/piper/meshes/p.stl': stl(2),
                'stored/mesh_x.stl': stl(3),
                'one/meshes/twin.stl': b'1', 'two/meshes/twin.stl': b'2',
            })
            recorded = {'vendor_description/meshes/v.stl': hashlib.sha256(stl(3)).hexdigest()}
            index = PackageIndex(root, recorded)
            name = lambda ref: index.resolve(ref).relative_to(root.resolve()).as_posix()
            self.assertEqual(name('package://arm_description/meshes/a.stl'), 'ws/src/arm_pkg/meshes/a.stl')
            self.assertEqual(name('package://grip_description/meshes/g.stl'), 'grip_description/meshes/g.stl')
            # The repository checkout sits under another name: the trailing piper/meshes/p.stl still names one file.
            self.assertEqual(name('package://piper_description/urdf_repo_renamed/piper/meshes/p.stl'),
                             'checkout/urdf_repo/piper/meshes/p.stl')
            self.assertEqual(name('package://vendor_description/meshes/v.stl'), 'stored/mesh_x.stl')
            self.assertEqual(name('file://package://grip_description/meshes/g.stl'), 'grip_description/meshes/g.stl')
            self.assertEqual(name('$(find grip_description)/meshes/g.stl'), 'grip_description/meshes/g.stl')
            self.assertIsNone(package_reference('meshes/g.stl'))
            with self.assertRaisesRegex(ValueError, 'ambiguous'):
                index.resolve('package://other/meshes/twin.stl')
            with self.assertRaisesRegex(ValueError, 'names no file'):
                index.resolve('package://arm_description/meshes/absent.dae')
            with self.assertRaisesRegex(ValueError, 'malformed'):
                index.resolve('package://arm_description/../a.stl')

    def test_vendored_urdf_imports_with_its_meshes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'agx_arm_urdf'  # checkout name differs from the package name the URDF uses
            write(source, {'arm/meshes/base.stl': STL, 'arm/meshes/tip.stl': stl(1),
                           'arm/urdf/arm.urdf': URDF.format(base='package://agx_arm_description/agx_arm_urdf/arm/meshes/base.stl',
                                                            tip='package://agx_arm_description/agx_arm_urdf/arm/meshes/tip.stl')})
            result = import_urdf(source, root / 'pack', name='arm', entry='arm/urdf/arm.urdf')
            self.assertEqual(len(list((root / 'pack/arm/meshes').glob('*.stl'))), 2)
            prepared = RobotManager(root / 'pack', root / 'cache').prepare(result['manifest'])
            model = mujoco.MjModel.from_xml_path(str(prepared.xml))
            self.assertEqual(model.nmesh, 2)
            self.assertEqual(model.actuator_ctrllimited[0], 0)  # effort="0" = no effort limit

    def test_collada_visual_requires_parts_and_collision_uses_stl(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'src'
            files = {'m/base.dae': '<COLLADA/>', 'm/tip.stl': stl(1),
                     'm/arm.urdf': URDF.format(base='package://p/m/base.dae', tip='package://p/m/tip.stl')}
            write(source, files)
            with self.assertRaisesRegex(ValueError, r'convert_dae.*base\.dae\.stl'):
                import_urdf(source, root / 'refused', name='arm', entry='m/arm.urdf')
            write(source, {'m/base.dae.stl': STL})
            with self.assertRaisesRegex(ValueError, r'convert_dae.*base\.dae\.parts\.json'):
                import_urdf(source, root / 'no-parts', name='arm', entry='m/arm.urdf')
            write(source, {'m/arm.urdf': URDF.format(base='package://p/m/tip.stl', tip='package://p/m/base.dae')})
            result = import_urdf(source, root / 'pack', name='arm', entry='m/arm.urdf')
            self.assertEqual(sorted(p.suffix for p in (root / 'pack/arm/meshes').iterdir()), ['.stl', '.stl'])
            prepared = RobotManager(root / 'pack', root / 'cache').prepare(result['manifest'])
            self.assertEqual(mujoco.MjModel.from_xml_path(str(prepared.xml)).nmesh, 2)

    def test_generator_host_mesh_path_resolves_by_its_trailing_part(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'src'
            write(source, {'dyn_description/meshes/g.stl': STL, 'dyn_description/meshes/h.stl': stl(1),
                           'arm.urdf': URDF.format(base='file:///opt/ws/install/dyn_description/share/dyn_description/meshes/g.stl',
                                                   tip='dyn_description/meshes/h.stl')})
            import_urdf(source, root / 'pack', name='arm', entry='arm.urdf')
            self.assertEqual(len(list((root / 'pack/arm/meshes').glob('*.stl'))), 2)

    def test_pack_source_urdf_imports_from_content_addressed_meshes(self):
        # elite-cs66 keeps its upstream URDF; the meshes it names are stored as mesh_<sha256> and recorded in provenance.
        pack = REPO / 'content/robots/arms/elite-cs66'
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            result = import_urdf(pack, root / 'pack', name='cs66', entry='elite-cs66/source.urdf')
            self.assertEqual(len(list((root / 'pack/cs66/meshes').glob('*.stl'))), 7)
            prepared = RobotManager(root / 'pack', root / 'cache').prepare(result['manifest'])
            self.assertGreater(mujoco.MjModel.from_xml_path(str(prepared.xml)).nmesh, 0)

    def test_robot_packs_carry_no_host_paths(self):
        """Every pack provenance and every text file a scene import copies (the entry folder) is host-independent."""
        problems = []
        manifests = sorted((REPO / 'content/robots').rglob('manifest.json'))
        self.assertGreater(len(manifests), 100)
        for manifest in manifests:
            pack = manifest.parent
            entry = json.loads(manifest.read_bytes()).get('entry')
            files = [pack / 'provenance.json'] + (sorted((pack / Path(entry).parts[0]).rglob('*')) if entry else [])
            for path in files:
                if path.is_file() and path.suffix.lower() in {'.json', '.urdf', '.xacro', '.xml', '.md', '.txt', '.yaml'}:
                    hit = HOST.search(path.read_text(encoding='utf-8', errors='replace'))
                    if hit:
                        problems.append(f'{path.relative_to(REPO).as_posix()}: {hit.group(0)}')
        self.assertEqual(problems, [])


if __name__ == '__main__':
    unittest.main()
