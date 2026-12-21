"""A cloth wiper cleans a stain by particle contact (capability 3.1.1 with 3.2.1.1): closed 2F-85 pads press an FBA towel
onto a stained table and drag it; the stain's only declared tool is the towel, so every removed bit came through the
soft-contact path (world/physics/effects/common/wiping/wiping.py SoftContacts). No pin, weld or attachment: contact only."""
import os
import unittest

import numpy as np

from ars.base.contracts.physics.effects import effect
from ars.base.records.artifacts import RunContext
from ars.world.physics.probes.inspection import body_geometry, geometry_extent, read_penetration
from ars.world.render.scene import single_surface_world
from _physics_cloth import measure

# The drag lane on the table top, in the top box's frame (box centre at world x .55, y 0; top face at +.025).
LANE = [[-.17, -.07, .024], [.11, .01, .026]]
# cart_z is up-positive. `press` puts the pad bottoms on the towel top (fixture drag scenario, ~0.3 N through the towel);
# 4 mm deeper makes the position servo push ~7 N through the towel into the table, a light hand-wiping load. The cloth
# tool's min_load (0.1 N) is per contact sample, i.e. per towel particle, so the fixture's 0.3 N (max 0.02 N per
# particle) never wipes; at -4 mm the pressed particles carry ~0.1-0.5 N each.
SQUEEZE = -.004


def wipe_scene(root):
    robot = measure.carriage(root/'rig')
    support = measure.table(root/'table', half=(.3, .25, .025), friction=.1)
    support['position'] = [.55, 0, -.55]
    raw = measure.scene([support], [measure.cloth([.39, -.06, .204], [.06, .06], [12, 12])])
    raw.update(robots=[robot], substeps=8, contaminated_surfaces=[dict(
        name='top', shape='table/top', region=LANE, tools=[dict(body='towel', **{'class': 'cloth'})])])
    return raw


class ClothWipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        context = RunContext.create(task_id='cloth-wipe', candidate_commit='0'*40)
        cls.e = measure.compile_at(context.temporary, wipe_scene(context.temporary),
                                   os.environ.get('ARS_TEST_DEVICE', 'cuda:0'), context.cache)

    @classmethod
    def tearDownClass(cls):
        cls.e.close()

    def move(self, x, z):
        self.e.robots.set_actuator_controls('arm', dict(cart_x=x, cart_z=z, fingers_actuator=255.))
        self.e.step()

    def test_1_cloth_is_the_only_tool(self):
        wiping = effect(self.e, 'wiping')
        self.assertEqual([t for tools in wiping.tools.values() for t in tools], [])  # no rigid tool
        self.assertTrue(any(wiping.soft_tools.values()))
        self.assertIsNotNone(wiping.soft)
        self.assertIsNone(wiping.soft.reason)

    def test_2_designated_cameras_and_penetration_work_with_cloth(self):
        self.assertIsNone(single_surface_world(self.e))
        with self.e.read_state() as state:
            rows = read_penetration(self.e, state)['rows']
        print(f'CLOTH_WIPE read_penetration rows {len(rows)}', flush=True)
        self.assertIsInstance(rows, list)

    def test_3_dragged_towel_wipes_the_lane(self):
        e = self.e
        surface = lambda: effect(e, 'wiping').read()['surfaces'][0]['remaining']
        for _ in range(60):
            self.move(0., 0.)
        pads = [i for i, label in enumerate(e.model.body_label) if label.endswith(('/left_pad', '/right_pad'))]
        geometry = body_geometry(e, pads)
        bottom = min(-geometry_extent(geometry[i], e.state_0.body_q.numpy()[i], [0, 0, -1]) for i in pads)
        press = .2075 - bottom + SQUEEZE
        for height in np.linspace(0., press, 60):
            self.move(0., float(height))
        for _ in range(30):
            self.move(0., press)
        before = surface()
        start = e.state_0.particle_q.numpy()[:, 0].mean()
        for x in np.linspace(0., .2, 241):
            self.move(float(x), press)
        after = surface()
        lowest = e.state_0.particle_q.numpy()[:, 2].min()
        moved = e.state_0.particle_q.numpy()[:, 0].mean() - start
        print(f'CLOTH_WIPE remaining {before:.4f} -> {after:.4f}, towel moved {moved:.4f} m, lowest particle z {lowest:.4f} m (table top .2)', flush=True)
        self.assertGreater(moved, .1)
        self.assertGreater(lowest, .2)  # squeezed, not pushed through the table top
        self.assertLess(after, before - .2)


if __name__ == '__main__':
    unittest.main()
