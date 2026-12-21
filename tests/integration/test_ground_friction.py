"""A hinge normal to the floor does not load a tangent panel against it."""
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.rules import resolve
from ars.world.scene.compiler import compile_scene

FIXTURES = Path(__file__).resolve().parents[1] / 'fixtures'
sys.path.insert(0, str(FIXTURES))
import ex_s1_fixtures as fx


class GroundFriction(unittest.TestCase):
    def test_tangent_hinge_follows_clear_hinge(self):
        ctx = RunContext.create(task_id='ground-friction', candidate_commit='0' * 40)
        xml = """<mujoco model="door_model"><compiler angle="radian"/><worldbody><body name="panel" pos="0 0 .15">
          <joint name="hinge" type="hinge" axis="0 0 -1" range="-2 2" stiffness=".3" springref=".9" damping=".05"/>
          <geom name="leaf" type="box" pos=".12 0 0" size=".12 .005 .15" mass=".4"/>
        </body></worldbody></mujoco>"""
        entry = 'panel/model.xml'
        with patch.dict(fx.MODELS, {entry: xml}), patch.dict(fx.PACKS, {'panel': (entry, {})}):
            fixture = fx.build(ctx.temporary)
        config = fx.scene(objects=[fx.instance(fixture, 'panel', 'tangent'),
                                   fx.instance(fixture, 'panel', 'clear', position=(1., 0., .000001))])
        config.update(ground_height=0., contact_gap=0., control_hz=100, substeps=4)
        device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
        e = compile_scene(SceneConfig.from_dict(config), device=device, use_cuda_graph=device != 'cpu', cache=ctx.cache)
        self.addCleanup(e.close)
        starts = e.model.joint_q_start.numpy()
        index = [int(starts[resolve(e.model.joint_label, name + '/hinge')]) for name in ('tangent', 'clear')]
        metrics = json.loads((FIXTURES / 'physics_tabletop/acceptance.json').read_text())['metrics']
        tolerance_mm = next(m['threshold'] for m in metrics if (m['scenario'], m['metric']) == ('rest', 'drift_mm'))
        for _ in range(20):
            e.step(10)
            a, b = e.state_0.joint_q.numpy()[index]
            edge_drift_mm = 2 * 240 * abs(np.sin((a - b) / 2))
            self.assertLess(edge_drift_mm, tolerance_mm)


if __name__ == '__main__':
    unittest.main()
