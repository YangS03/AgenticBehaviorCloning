"""Editor scene description maps EX-S1 passive objects to entities (they have no robot bindings)."""
import json
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fixtures'))
import ex_s1_fixtures as fx

from ars.base.records.artifacts import RunContext
from ars.base.project.loading import load_project
from ars.app.runtime.session.visual import describe
from ars.world.scene.compiler import compile_scene

DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')


class VisualObjects(unittest.TestCase):
    def test_objects_are_described_as_entities(self):
        ctx = RunContext.create(task_id='visual-objects', candidate_commit='0' * 40)
        fixture = fx.build(ctx.temporary / 'fx')
        scene = ctx.temporary / 'scene.json'
        scene.write_text(json.dumps(fx.scene(objects=[fx.instance(fixture, 'free-box', 'crate', (.4, .2, .1)),
                                                      fx.instance(fixture, 'mesh-wedge', 'wedge', (.5, -.2, .1))])))
        execution = compile_scene(load_project(scene)[0], device=DEVICE, use_cuda_graph=False, cache=ctx.cache)
        self.addCleanup(execution.close)
        result = describe(execution)
        entities = {s['entity_id'] for s in result['shapes']}
        self.assertTrue({'crate', 'wedge'} <= entities, entities)
        crate = [s for s in result['shapes'] if s['entity_id'] == 'crate']
        self.assertEqual({s['link_id'] for s in crate}, {'free_box/worldbody/box'})
        self.assertFalse([u for u in result['unsupported'] if u['reason'] == 'entity ownership not mapped'], result['unsupported'])
        self.assertEqual(result['control_dt_s'], 1. / execution.config.control_hz)
        # Agent placement boxes: every published non-plane shape has a shape-local AABB (meshes from their vertices).
        from ars.front.agent_terminal.tools.core import WorkerBridge, shape_box
        reader = WorkerBridge(None, None)
        for shape in result['shapes']:
            box = shape_box(shape, lambda key: reader.vertices(result['assets'].get(key)))
            if shape['type'] != 'PLANE':
                self.assertIsNotNone(box, shape['type'])
                self.assertTrue(all(lo <= hi for lo, hi in zip(*box)), (shape['type'], box))


if __name__ == '__main__':
    unittest.main()
