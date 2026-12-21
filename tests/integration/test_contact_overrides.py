"""contact_overrides: an object's own contact parameters that a higher-priority robot geom replaces (MuJoCo priority)."""
import json
import os
from pathlib import Path
import unittest

from ars.base.records.artifacts import RunContext
from ars.world.assets.sources import digest
from ars.world.physics.probes.inspection import contact_overrides
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
BOOK = ('<mujoco model="book"><worldbody><body name="book" pos="0 0 .3"><freejoint name="book_free"/><geom name="cover" '
        'type="box" size=".05 .015 .1" mass=".3" condim="4" friction=".9 .02 .0001" solref=".02 1"/></body></worldbody></mujoco>')


class ContactOverrides(unittest.TestCase):
    def test_2f85_pads_override_the_book(self):
        ctx = RunContext.create(task_id='contact-overrides', candidate_commit='0' * 40)
        pack = ROOT / 'content/robots/grippers/robotiq-2f85'
        obj = ctx.temporary / 'object'
        (obj / 'book').mkdir(parents=True)
        (obj / 'book/model.xml').write_text(BOOK)
        (obj / 'semantics.json').write_text('{}')
        (obj / 'provenance.json').write_text(json.dumps(dict(schema='ars.robot-provenance.v1',
                                                             files={'book/model.xml': digest(obj / 'book/model.xml')})))
        (obj / 'manifest.json').write_text(json.dumps(dict(schema_version=2, id='book', source='local_robot', entry='book/model.xml',
                                                           semantics='semantics.json', semantics_sha256=digest(obj / 'semantics.json'))))
        entry = lambda name, root: dict(name=name, pack=str(root / 'manifest.json'),
                                        source_root=str(root), position=[0, 0, 0])
        scene = dict(schema_version=1, solver='mujoco', control_hz=50, substeps=4, solver_iterations=50, contact_gap=0, bodies=[],
                     ground_height=-1, robots=[entry('grip', pack)], objects=[dict(entry('book', obj), pack_sha256=digest(obj / 'manifest.json'))])
        (ctx.temporary / 'scene.json').write_text(json.dumps(scene))
        execution = compile_scene(load_project(ctx.temporary / 'scene.json')[0], device=DEVICE, use_cuda_graph=False, cache=ctx.cache)
        rows = [r for r in contact_overrides(execution) if r['shape'].startswith('book/')]
        self.assertEqual({r['shape'] for r in rows}, {'book/book/worldbody/book/cover'})
        self.assertEqual({tuple(r['applied']['friction']) for r in rows}, {(0.7, 0.005, 0.0001), (0.6, 0.005, 0.0001)})
        for row in rows:
            self.assertEqual((row['own']['condim'], row['own']['friction']), (4, [0.9, 0.02, 0.0001]))
            self.assertEqual((row['applied']['condim'], row['applied']['solref']), (4, [0.004, 1.0]))
            self.assertTrue(row['by'] and all(b.startswith('grip/') and b.endswith('(priority 1)') for b in row['by']), row['by'])


if __name__ == '__main__':
    unittest.main()
