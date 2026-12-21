"""Scene overlap live-pose rules (ars.world.robots.ik.overlap) on plain MuJoCo models: robot geoms resting on static
geometry at the robot's lowest level (a ground plane or a floor of many static tiles) are support, not collision, on the
TCP-joint path and the base sweep; a link that hits a static is still reported; a free body touching only the robot is
carried with the body holding it (its robot contacts are not collisions, its scene contacts are)."""
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np

from ars.world.robots.ik.overlap import BaseSweep, SceneOverlap

# A wheeled base (free joint) whose wheel sinks 1 mm into the floor, an arm on a slide joint, and a table ahead of it.
XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 .1"/>
    <geom name="table" type="box" pos=".6 0 .5" size=".1 .3 .05"/>
    <body name="robot/base" pos="0 0 .049">
      <freejoint/>
      <geom name="wheel" type="sphere" size=".05"/>
      <body name="robot/arm" pos="0 0 .45">
        <joint name="reach" type="slide" axis="1 0 0" range="0 1"/>
        <geom name="link" type="capsule" fromto="0 0 0 .3 0 0" size=".02"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

# The same robot with a payload pinched between two pads at the arm tip, on a floor of four static tiles and no plane;
# a wall at x = 1.2 and a 3 cm step at y = .8.
TILES = "".join(f'<geom name="tile{i}" type="box" pos="{x} {y} -.01" size=".25 .25 .01"/>'
                for i, (x, y) in enumerate([(-.25, -.25), (.25, -.25), (-.25, .25), (.25, .25)]))
CARRY = f"""
<mujoco>
  <worldbody>
    {TILES}
    <geom name="wall" type="box" pos="1.2 0 .5" size=".05 1 .5"/>
    <geom name="step" type="box" pos="0 .8 .015" size=".3 .1 .015"/>
    <body name="robot/base" pos="0 0 .049">
      <freejoint/>
      <geom name="wheel" type="sphere" size=".05"/>
      <body name="robot/arm" pos="0 0 .45">
        <joint name="reach" type="slide" axis="1 0 0" range="0 1"/>
        <geom name="link" type="capsule" fromto="0 0 0 .3 0 0" size=".02"/>
        <geom name="pad_l" type="box" pos=".33 .0395 0" size=".02 .01 .02"/>
        <geom name="pad_r" type="box" pos=".33 -.0395 0" size=".02 .01 .02"/>
      </body>
    </body>
    <body name="payload" pos=".33 0 .499">
      <freejoint/>
      <geom name="tube" type="box" size=".02 .03 .02"/>
    </body>
  </worldbody>
</mujoco>
"""


def built(cls, xml, joints):
    """A SceneOverlap/BaseSweep on a plain model whose own data is the live state."""
    m = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(m)
    mujoco.mj_forward(m, data)
    scene = cls.__new__(cls)
    scene.rigid, scene.data = SimpleNamespace(mj_model=m), data
    scene.address = np.array([m.jnt_qposadr[m.joint(j).id] for j in joints], dtype=int)
    scene.names = [m.geom(g).name for g in range(m.ngeom)]
    scene.own = np.array([m.body(m.geom_bodyid[g]).name.startswith('robot/') for g in range(m.ngeom)])
    scene.robot, scene.support, scene.carried = scene.own.copy(), {}, []
    scene.rests = scene.own & (m.geom_bodyid != m.body('robot/arm').id)  # what the slide joint does not move
    scene.sync = lambda data: None   # the live state is the model's own data
    return scene


def overlap(xml=XML):
    return built(SceneOverlap, xml, ['reach'])


def sweep(xml=CARRY):
    scene = built(BaseSweep, xml, [])
    m = scene.rigid.mj_model
    scene.planar, scene.free, scene.start = False, m.jnt_qposadr[m.joint(0).id], np.zeros(3)
    scene.q0, scene.rests = scene.data.qpos.copy(), scene.own.copy()
    scene._live_state()
    return scene


class GroundRest(unittest.TestCase):
    def test_resting_wheel_is_support(self):
        scene = overlap()
        pairs, path = scene.check([.1], [0.])
        self.assertEqual(pairs, [])
        self.assertEqual(path['pairs'], [])
        self.assertIsNone(path['first_at'])
        self.assertEqual(list(scene.support), [scene.names.index('wheel')])
        self.assertEqual(scene.check_curve(np.array([[.05], [.1]]), np.array([0.])), [])

    def test_arm_into_table_is_still_a_collision(self):
        scene = overlap()
        pairs, path = scene.check([.45], [0.])
        self.assertEqual([(r['link'], r['body']) for r in pairs], [('link', 'table')])
        self.assertGreater(path['first_at'], 0)
        rows = scene.check_curve(np.array([[.1], [.45]]), np.array([0.]))
        self.assertEqual([(r['link'], r['body']) for r in rows], [('link', 'table')])


class GroupedFloorAndCarriedPayload(unittest.TestCase):
    def hits(self, scene, x, y=0.):
        return sorted({(row['a'], row['b']) for row in scene.at(np.array([x, y, 0.]))})

    def test_base_sweep_rolls_over_floor_tiles_with_a_held_payload(self):
        scene = sweep()
        self.assertEqual(list(scene.support), [scene.names.index('wheel')])
        self.assertEqual(len(scene.carried), 1)
        for x in np.linspace(0., .4, 9):   # the wheel crosses from tile to tile; the pads keep pinching the tube
            self.assertEqual(self.hits(scene, x), [], x)
        self.assertEqual(scene.live(), [])

    def test_wall_step_and_payload_collisions_are_still_reported(self):
        scene = sweep()
        self.assertIn(('wheel', 'step'), self.hits(scene, 0., .72))    # a 3 cm step is above the floor level
        self.assertIn(('tube', 'wall'), self.hits(scene, .82))          # the carried tube reaches the wall first
        self.assertIn(('link', 'wall'), self.hits(scene, .9))

    def test_payload_moves_with_the_arm(self):
        scene = built(SceneOverlap, CARRY, ['reach'])
        pairs, path = scene.check([.3], [0.])
        self.assertEqual(path['pairs'], [])
        pairs, _ = scene.check([.85], [0.])    # the tube's far face passes the wall face at x = 1.15
        self.assertIn(('tube', 'wall'), [(r['link'], r['body']) for r in pairs])

    def test_body_also_touching_the_scene_is_not_carried(self):
        # The same tube resting on the floor tiles against the wheel: an obstacle, not a load.
        scene = sweep(CARRY.replace('<body name="payload" pos=".33 0 .499">', '<body name="payload" pos="0 .07 .019">'))
        self.assertEqual(scene.carried, [])
        self.assertIn(('wheel', 'tube'), self.hits(scene, 0.))


# C4-mobile-sofa: the floor is a scene object with a free joint (walls on the same body), the wheel rests on its top with
# the float32 noise MuJoCo reports there (dist -1.49e-8 m), a box obstacle stands free on that floor ahead of the robot.
FREE_FLOOR = """
<mujoco>
  <worldbody>
    <geom name="ground" type="plane" pos="0 0 -.05" size="5 5 .1"/>
    <body name="robot/base" pos="0 0 .0498999851">
      <freejoint/>
      <geom name="hub1" type="sphere" size=".05"/>
      <body name="robot/arm" pos="0 0 .4">
        <joint name="reach" type="slide" axis="1 0 0" range="0 1"/>
        <geom name="arm" type="capsule" fromto="0 0 0 .3 0 0" size=".02"/>
      </body>
    </body>
    <body name="tile_floor/tile_floor" pos="0 0 -.0251">
      <freejoint/>
      <geom name="tiles" type="box" size="3 2 .025"/>
      <geom name="wall" type="box" pos=".6 0 .225" size=".05 .5 .2"/>
    </body>
    <body name="crate/crate" pos="0 .6 .0499">
      <freejoint/>
      <geom name="crate" type="box" size=".1 .1 .05"/>
    </body>
  </worldbody>
</mujoco>
"""


class FreeFloorBody(unittest.TestCase):
    """A robot resting on a floor object that has its own free joint: the contacts it rests on at the live pose are
    support (as on static floors), every other contact, moving or live, still counts at any depth."""

    def test_resting_on_a_free_floor_does_not_block(self):
        scene = sweep(FREE_FLOOR)
        m = scene.rigid.mj_model
        raw = [float(-c.dist) for c in scene.data.contact
               if {scene.names[int(c.geom[0])], scene.names[int(c.geom[1])]} == {'hub1', 'tiles'}]
        self.assertTrue(raw and 0 < max(raw) < 1e-6, raw)   # the numerical-noise penetration of the C4 run
        self.assertEqual(list(scene.support), [scene.names.index('hub1')])
        self.assertEqual(scene.floor, {int(m.body_rootid[m.body('tile_floor/tile_floor').id])})
        for x in np.linspace(0., .4, 9):
            self.assertEqual(scene.at(np.array([x, 0., 0.])), [], x)
        self.assertEqual(scene.live(), [])

    def test_wall_and_obstacle_on_the_free_floor_still_block(self):
        scene = sweep(FREE_FLOOR)
        planned = scene.at(np.array([.5005, 0., 0.]))   # the wheel 0.5 mm into the wall on the floor body
        self.assertIn(('hub1', 'wall'), [(r['a'], r['b']) for r in planned])
        self.assertLess(min(r['depth_m'] for r in planned if r['b'] == 'wall'), 1e-3)
        self.assertIn(('hub1', 'crate'), [(r['a'], r['b']) for r in scene.at(np.array([0., .4505, 0.]))])
        # Live: the base is pushed 0.5 mm into the crate by physics (no planned sweep involved).
        adr = scene.free
        scene.data.qpos[adr + 1] = .4505
        mujoco.mj_kinematics(scene.rigid.mj_model, scene.data)
        self.assertIn(('hub1', 'crate'), [(r['a'], r['b']) for r in scene.live()])

    def test_arm_link_half_a_millimetre_into_a_table_is_reported(self):
        # The TCP-joint check (IK, waypoint segments) keeps reporting any penetration, however shallow.
        scene = overlap(XML.replace('pos=".6 0 .5"', 'pos=".2 0 .5685"'))   # table bottom .5185, link top .519
        pairs, path = scene.check([0.], [0.])
        self.assertEqual([(r['link'], r['body']) for r in pairs], [('link', 'table')])
        self.assertAlmostEqual(pairs[0]['depth_m'], 5e-4, places=6)


class FixedFloorObject(unittest.TestCase):
    """C4-mobile-sofa as compiled: a scene object without joints (tile_floor, walls on the same body) is a mocap weld
    root in the solver's model, not welded to the world; a second fixed object (threshold) continues the floor."""
    XML = FREE_FLOOR.replace('<body name="tile_floor/tile_floor" pos="0 0 -.0251">\n      <freejoint/>',
                             '<body name="tile_floor/tile_floor" pos="0 0 -.0251" mocap="true">').replace(
        '<body name="crate/crate"', '<body name="threshold/threshold" pos="0 -2.25 -.0251" mocap="true">'
        '<geom name="sill" type="box" size="3 .25 .025"/></body>\n    <body name="crate/crate"')

    def test_fixed_floor_object_is_support_and_its_wall_is_not(self):
        scene = sweep(self.XML)
        m = scene.rigid.mj_model
        self.assertGreaterEqual(m.body_mocapid[m.body('tile_floor/tile_floor').id], 0)
        self.assertEqual(list(scene.support), [scene.names.index('hub1')])
        self.assertEqual(scene.at(np.zeros(3)), [])
        self.assertEqual(scene.live(), [])
        self.assertEqual(scene.at(np.array([0., -2.1, 0.])), [])     # rolls onto the next fixed object
        self.assertIn(('hub1', 'wall'), [(r['a'], r['b']) for r in scene.at(np.array([.5005, 0., 0.]))])


def full_forward_pairs(scene):
    d, m = scene.data, scene.rigid.mj_model
    mujoco.mj_fwdPosition(m, d)
    rows = []
    for c in d.contact:
        a, b = map(int, c.geom)
        if scene.robot[a] == scene.robot[b] or c.dist >= 0:
            continue
        if not scene.robot[a]:
            a, b = b, a
        if not scene._is_support(a, b, c.pos[2]):
            rows.append(dict(a=scene.names[a], b=scene.names[b], depth_m=float(-c.dist)))
    return rows


class PairsMatchFullForward(unittest.TestCase):
    """base_move reads BaseSweep.pairs every control step. Kinematics + collision only, with the robot-vs-scene
    penetrations selected in numpy, gives the same rows in the same order as the full mj_fwdPosition and a loop over
    every contact."""

    def test_same_rows_on_planned_and_live_poses(self):
        for xml in (CARRY, FREE_FLOOR, FixedFloorObject.XML):
            scene = sweep(xml)
            compared = 0
            for x in np.linspace(-.2, 1., 25):
                for y in (-2.1, 0., .4505, .72):
                    for yaw in (0., .7):
                        rows = scene.at(np.array([x, y, yaw]))
                        self.assertEqual(rows, full_forward_pairs(scene), (x, y, yaw))
                        compared += bool(rows)
            self.assertGreater(compared, 10)   # the grid reaches walls, steps, obstacles and payload hits
            scene.data.qpos[scene.free + 1] = .4505
            self.assertEqual(scene.live(), full_forward_pairs(scene))


if __name__ == '__main__':
    unittest.main()
