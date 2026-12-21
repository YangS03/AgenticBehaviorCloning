import json
from pathlib import Path
import tempfile
import unittest

from ars.world.robots.library.authoring import import_urdf
from ars.world.robots.manager import RobotManager
from ars.world.robots.parts.timestep import as_composed, judge

URDF = '''<robot name="tiny">
<link name="base"><visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual></link>
<link name="tip"><inertial><mass value="1.5"/><inertia ixx="0.01" iyy="0.02" izz="0.02" ixy="0" ixz="0" iyz="0"/></inertial><collision><geometry><box size="0.02 0.02 0.1"/></geometry></collision></link>
<joint name="axis" type="revolute"><parent link="base"/><child link="tip"/><origin xyz="0 0 0.25"/><axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="2" velocity="1"/></joint>
</robot>'''


def rows(**checks):
    return [dict(check=name, passed=passed) for name, passed in checks.items()]


class JudgeTests(unittest.TestCase):
    def test_coarsest_step_passing_with_every_finer_one(self):
        verified, verdicts, preexisting, non_monotonic = judge({
            .0005: rows(hold=True, sweep=False), .001: rows(hold=True, sweep=True), .0025: rows(hold=False, sweep=True),
            .005: rows(hold=True, sweep=True)})
        self.assertEqual((verified, preexisting, non_monotonic), (.001, ['sweep'], True))
        self.assertEqual(verdicts[.0025], ['hold'])

    def test_no_reference_check_gives_no_step(self):
        self.assertEqual(judge({.0005: rows(hold=False), .001: rows(hold=True)})[0], None)
        self.assertEqual(judge({.0005: rows(hold=True), .001: rows(hold=True)})[::3], (.001, False))


class AsComposedTests(unittest.TestCase):
    """The checklist runs a part as every composition runs it: with its declared controller gravity compensation."""
    def setUp(self):
        folder = tempfile.TemporaryDirectory(); self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / 'input').mkdir(); (self.root / 'input/tiny.urdf').write_text(URDF)
        self.pack = self.root / 'packs/arm'
        import_urdf(self.root / 'input', self.pack, name='arm')
        (self.root / 'reference').mkdir(); (self.root / 'reference/notes.txt').write_text('pinned upstream file')
        provenance = json.loads((self.pack / 'provenance.json').read_text())
        provenance['references'] = [{'path': '../../reference', 'files': {}}]
        (self.pack / 'provenance.json').write_text(json.dumps(provenance))

    def gravcomp(self, manifest):
        ir = RobotManager(self.pack, self.root / 'cache').prepare(manifest, reference_assets=True).ir
        return next(b['gravcomp'] for b in ir.bodies if b['name'] == 'tip')

    def compose(self, declared):
        part = {'schema': 'ars.robot-part.v1', 'pack': 'arm', 'roles': ['arm'], 'ports': [], 'properties': {},
                'exposes': {'channels': [], 'tcp_frames': []}, 'tags': {'ars:vendor': 'test'}, 'labels': []}
        if declared is not None:
            part['properties']['controller.gravity_compensation'] = {'value': declared, 'source': 'synthetic', 'level': 'inferred'}
        (self.pack / 'part.json').write_text(json.dumps(part))
        return as_composed(self.pack, self.root / 'staged', source_root=self.root, cache=self.root / 'cache')[0]

    def test_declared_gravity_compensation_is_applied_to_a_copy(self):
        staged = self.compose(True)
        self.assertEqual(staged, self.root / 'staged/manifest.json')
        self.assertEqual((self.gravcomp(staged), self.gravcomp(self.pack / 'manifest.json')), (1.0, 0.0))
        reference = json.loads((staged.parent / 'provenance.json').read_text())['references'][0]['path']
        self.assertEqual((staged.parent / reference).resolve(), (self.root / 'reference').resolve())
        self.assertEqual(json.loads((self.pack / 'manifest.json').read_text()).get('overrides', []), [])

    def test_other_parts_run_unchanged(self):
        self.assertEqual(self.compose(None), self.pack / 'manifest.json')
        self.assertEqual(self.compose(False), self.pack / 'manifest.json')
        self.assertFalse((self.root / 'staged').exists())


if __name__ == '__main__':
    unittest.main()
