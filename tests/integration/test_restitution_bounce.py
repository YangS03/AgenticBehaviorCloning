"""Restitution acceptance: boxes and a model object dropped from 0.3 m rebound to e^2 of the drop height, on the ground
and on a table top whose MJCF contact wins by MuJoCo priority (as the standard tabletop scenes author it).

Thresholds: the rebound COR sqrt(rebound height / drop height) is within COR_TOLERANCE of the declared restitution e
(the phase of the impact inside a substep spreads it by up to about 0.1 at low e; ars.world.physics.core.assembly
RESTITUTION_OMEGA_DT), the rebound grows with e, and a box without restitution (the default, critically damped contact)
rebounds less than NO_BOUNCE of the drop height. Runs on ARS_TEST_DEVICE (cpu by default; cuda: MuJoCo-Warp).
"""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.rules import resolve
from ars.world.physics.core.assembly import restitution_solref
from ars.world.scene.compiler import compile_scene

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fixtures'))
import ex_s1_fixtures as fx

DROP = .3               # m, lowest point above the support
COR_TOLERANCE = .1      # |measured COR - declared restitution|
NO_BOUNCE = .01         # rebound / drop height without restitution
BOXES = {'plain': None, 'e3': .3, 'e6': .6, 'e9': .9}
OBJECT_RESTITUTION = .6
HALF = .04
TABLE_TOP = .5          # m, top face of the priority table
# A fixed table top with the standard tabletop's priority contact (examples/sensing-render/renderer_tests/franka_tabletop.py
# TABLE_SOLREF / TABLE_SOLIMP): at equal priority it would mix with the dropped geoms; at priority 1 it decides them.
TABLE = """<mujoco model="priority_table">
  <worldbody>
    <body name="table">
      <geom name="top" type="box" pos="0 0 -0.02" size="0.9 0.3 0.02" priority="1" solref="0.01 2"
            solimp="0.99 0.999 0.001" friction="0.8 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>
"""


class RestitutionBounce(unittest.TestCase):
    def drop(self, support):
        """Drop the BOXES and the crate object DROP above the support (0: the ground); returns their rebound / drop
        heights and the compiled engine."""
        ctx = RunContext.create(task_id='restitution-bounce', candidate_commit='0' * 40)
        table = 'priority_table/table.xml'
        with patch.dict(fx.MODELS, {table: TABLE}), patch.dict(fx.PACKS, {'priority-table': (table, {})}):
            fixture = fx.build(ctx.temporary)
        bodies = [dict(name=name, position=[.3 * i, 0., support + DROP + HALF], half_extents=[HALF] * 3,
                       **({} if e is None else {'restitution': e})) for i, (name, e) in enumerate(BOXES.items())]
        # free_box: body at 0.05 above the instance, half height 0.03.
        crate = fx.instance(fixture, 'free-box', 'crate', position=(1.2, 0., support + DROP - .02))
        objects = [{**crate, 'restitution': OBJECT_RESTITUTION}]
        if support:
            objects.append(fx.instance(fixture, 'priority-table', 'table', position=(.6, 0., support)))
        config = SceneConfig.from_dict(dict(schema_version=1, solver='mujoco', bodies=bodies, objects=objects))
        bottoms = {**{name: HALF for name in BOXES}, 'crate': .03}
        device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
        e = compile_scene(config, device=device, use_cuda_graph=False, cache=ctx.cache)
        self.addCleanup(e.close)
        index = {name: resolve(e.model.body_label, 'crate/box' if name == 'crate' else name) for name in bottoms}
        heights, rising = {n: [] for n in index}, {n: [] for n in index}
        for _ in range(60):  # 1.2 s: the first contact, the rebound and its apex
            e.step(1)
            q, qd = e.state_0.body_q.numpy(), e.state_0.body_qd.numpy()
            for name, b in index.items():
                heights[name].append(q[b, 2] - support - bottoms[name])
                rising[name].append(qd[b, 2] > 0)
        measured = {}
        for name in index:
            h, up = np.array(heights[name]), np.array(rising[name])
            self.assertTrue(up.any() or BOXES.get(name) is None, name)
            first = int(np.argmax(up)) if up.any() else len(h) - 1
            measured[name] = max(float(h[first:].max()), 0.) / DROP
        print(f'support at {support} m: rebound height / drop:', {k: round(v, 4) for k, v in measured.items()},
              'COR:', {k: round(v ** .5, 3) for k, v in measured.items()})
        return measured, config, e

    def check(self, measured):
        self.assertLess(measured['plain'], NO_BOUNCE)
        for name, cor in (*((n, v) for n, v in BOXES.items() if v is not None), ('crate', OBJECT_RESTITUTION)):
            self.assertLess(abs(measured[name] ** .5 - cor), COR_TOLERANCE, (name, measured[name]))
        self.assertLess(measured['e3'], measured['e6'])
        self.assertLess(measured['e6'], measured['e9'])

    def test_rebound_height_matches_cor(self):
        measured, _, e = self.drop(0.)
        self.check(measured)
        self.assertEqual(e.solver.mj_model.npair, 0)  # no outranking geom: no explicit pairs

    def test_rebound_on_priority_support_matches_cor(self):
        measured, config, e = self.drop(TABLE_TOP)
        self.check(measured)
        # One explicit pair per restitution shape and the table top (none for the plain box), with the table's contact
        # parameters (it outranks them) and the restitution solref.
        m, w = e.solver.mj_model, e.solver.mjw_model  # runtime values: MuJoCo-Warp's model on both backends, world 0
        pair = {k: getattr(w, 'pair_' + k).numpy()[0] for k in ('solref', 'solimp', 'friction', 'margin')}
        geom = {k: getattr(w, 'geom_' + k).numpy()[0] for k in ('solimp', 'friction', 'margin')}
        (top,) = np.flatnonzero(m.geom_priority == 1)
        self.assertEqual(m.npair, 4)
        declared = {**{n: v for n, v in BOXES.items() if v is not None}, 'crate': OBJECT_RESTITUTION}
        expected = sorted(list(restitution_solref(v, config)) for v in declared.values())
        np.testing.assert_allclose(sorted(pair['solref'].tolist()), expected, rtol=1e-5)
        for j in range(m.npair):
            self.assertIn(top, (m.pair_geom1[j], m.pair_geom2[j]))
            other = m.pair_geom1[j] + m.pair_geom2[j] - top
            np.testing.assert_allclose(pair['solimp'][j], geom['solimp'][top])
            np.testing.assert_allclose(pair['friction'][j], geom['friction'][top][[0, 0, 1, 2, 2]])
            self.assertEqual(m.pair_dim[j], m.geom_condim[top])
            self.assertAlmostEqual(pair['margin'][j], geom['margin'][top] + geom['margin'][other], places=6)


if __name__ == '__main__':
    unittest.main()
