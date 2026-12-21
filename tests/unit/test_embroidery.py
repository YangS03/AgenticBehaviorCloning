"""Embroidery on the libuipc cloth, CPU parts: scene contract, fabric puncture topology, stitch records and the stitch
goal (no libuipc needed; tests/integration/test_embroidery.py runs the physics on CUDA)."""
import json
import math
import unittest

import numpy as np

from ars.base.contracts.scene.cloth_uipc import FABRICS, ClothUipcConfig
from ars.base.contracts.scene.stitches import STITCH_METRICS
from ars.base.contracts.scene.config import SceneConfig
from ars.base.tasks.definition import Goal
from ars.base.tasks.goals import GoalEvaluator
from ars.world.assets.shapes.shell import disk_mesh, open_edge_vertices
from ars.world.physics.backends.uipc.fabric import Fabric
from ars.world.physics.effects.uipc import embroidery as emb, slits

HOOPED = dict(name='linen', position=[0, 0, .1], radius=.04, edge=.003, fabric='linen', hoop='hoop', pretension=.015,
              pierce_force=.35, pattern=[[-.02, 0.], [.02, 0.]])
NEEDLE = dict(name='needle', position=[0, 0, .14], quaternion=[1., 0., 0., 0.])
THREAD = dict(name='floss', needle='needle', length=.1, direction=[-1., 0., 0.])


LENGTH = 2.6e-3         # slit length for the .76 mm thread


def scene(**cloth_uipc):
    raw = dict(cloths=[HOOPED], needles=[NEEDLE], threads=[THREAD], colliders=[dict(body='finger', friction=.8)])
    return dict(schema_version=1, solver='mujoco', bodies=[], cloth_uipc={**raw, **cloth_uipc})


def flat_fabric(radius=.02, edge=.002):
    vertices, faces = disk_mesh(radius, edge)
    clamped = open_edge_vertices(faces, len(vertices))
    return Fabric([0., 0., 0.], np.eye(3)[:, :2], np.zeros(2), .985, vertices[:, :2], vertices, faces, clamped)


def hooped_disk():
    """The embroidery-hoop example's fabric: a 45 mm disk of 3 mm edges."""
    vertices, faces = disk_mesh(.045, .003)
    return Fabric([0., 0., 0.], np.eye(3)[:, :2], np.zeros(2), .985, vertices[:, :2], vertices, faces,
                  open_edge_vertices(faces, len(vertices)))


def open_loops(faces):
    """The closed vertex loops of open edges; fails when two loops share a vertex."""
    edges = {(int(a), int(b)) for f in faces for a, b in zip(f, np.roll(f, -1))}
    free = [e for e in edges if e[::-1] not in edges]
    after = dict(free)
    assert len(after) == len(free), 'open edges meet in one vertex'
    loops = []
    while after:
        v = next(iter(after))
        loops.append([])
        while v in after:
            loops[-1].append(v)
            v = after.pop(v)
    return loops


def pieces(faces, count):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    a, b = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    return connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(count, count)), directed=False)[0]


def openings(fabric):
    loops = slits.slit_loops(fabric)
    return [dict(cloth='linen', hole=h['id'], design=h['design'], loop=fabric.x[loops[h['id']]]) for h in fabric.holes]


def thread_through(fabric, punctures):
    """A thread from the needle to its free end that runs through the holes in order, 1 mm off the fabric between."""
    points = [[fabric.holes[punctures[0]['hole'] - 1]['design'][0] - .002, 0., .02 * (-1 if punctures[0]['side'] == 'up' else 1)]]
    for p in punctures:
        z = 1e-3 if p['side'] == 'up' else -1e-3
        points += [[*p['design'], -z], [*p['design'], z]]
    return np.array(points[::-1])


def puncture(fabric, point, side):
    face, bary, _ = emb.closest_on_mesh([*point, 0.], fabric.x, fabric.faces)
    reuse = slits.nearest_hole(fabric, point, 1.5e-3)
    hole = reuse if reuse is not None else slits.pierce(fabric, face, bary, 1.03e-3, 1.07e-3, LENGTH)
    return dict(hole=hole['id'], side=side, design=list(hole['design']), cloth='linen')


class ContractTest(unittest.TestCase):
    def test_round_trip_and_defaults(self):
        config = SceneConfig.from_dict(scene())
        uipc = config.cloth_uipc
        self.assertTrue(uipc.embroidery)
        self.assertEqual(uipc.tolerance, 'stitch')
        cloth = uipc.cloths[0]
        self.assertEqual(cloth.stretch_stiffness, FABRICS['linen']['stretch_stiffness'])
        self.assertTrue(cloth.pierceable)
        self.assertEqual(uipc.threads[0].segments, 50)
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))), config)
        plain = SceneConfig.from_dict(dict(scene(), cloth_uipc=dict(cloths=[dict(name='towel', position=[0, 0, .8],
                                                                                    size=[.4, .4], cells=[8, 8],
                                                                                    fabric='cotton')])))
        self.assertFalse(plain.cloth_uipc.embroidery)
        self.assertEqual(plain.cloth_uipc.tolerance, 'tight')

    def test_refusals(self):
        bad = [
            (dict(threads=[dict(THREAD, needle='pin')]), 'unknown needle'),
            (dict(threads=[THREAD, dict(THREAD, name='floss2')]), 'one thread per needle'),
            (dict(cloths=[dict(HOOPED, pierce_force=None)]), 'pierce_force'),
            (dict(cloths=[dict(HOOPED, hoop=None)]), 'pretension needs a hoop'),
            (dict(cloths=[dict(HOOPED, pretension=.3)]), 'pretension'),
            (dict(cloths=[dict(HOOPED, pattern=[[0., 0.]])]), 'pattern'),
            (dict(cloths=[dict(HOOPED, edge=.03)]), 'edge'),
            (dict(cloths=[dict(HOOPED, fabric='silk')]), 'fabric'),
            (dict(colliders=[dict(body='hoop')]), 'hoop body'),
            (dict(threads=[dict(THREAD, knot=1e-3)]), 'knot'),
            (dict(needles=[NEEDLE, dict(NEEDLE)]), 'duplicate'),
        ]
        for change, message in bad:
            with self.subTest(message):
                with self.assertRaisesRegex(ValueError, message):
                    SceneConfig.from_dict(scene(**change))
        with self.assertRaisesRegex(ValueError, 'duplicate entity'):
            SceneConfig.from_dict(dict(scene(), bodies=[dict(name='needle', position=[0, 0, 0], half_extents=[.01] * 3)]))


class FabricTest(unittest.TestCase):
    def test_disk_mesh_is_a_disk(self):
        vertices, faces = disk_mesh(.02, .002)
        self.assertLessEqual(float(np.linalg.norm(vertices[:, :2], axis=1).max()), .02 + 1e-9)
        corners = vertices[faces]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        self.assertTrue((normals[:, 2] > 0).all(), 'faces wind counter-clockwise (front is +Z)')
        area = .5 * normals[:, 2].sum()
        self.assertAlmostEqual(area / (math.pi * .02 ** 2), 1., delta=.03)

    def test_thread_tube_faces_outward(self):
        line = np.array([[0., 0., 0.], [1., 0., 0.], [2., .5, 0.]])
        corners = emb.tube_vertices(line, .1, 6)[emb.tube_faces(3, 6)]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        nearest = line[[np.linalg.norm(line - c, axis=1).argmin() for c in corners.mean(axis=1)]]
        self.assertTrue((np.einsum('ij,ij->i', normals, corners.mean(axis=1) - nearest) > 0).all())

    def test_pierce_parts_the_fibres_without_removing_faces(self):
        fabric = flat_fabric()
        area = lambda f: .5 * np.cross(f.rest[f.faces[:, 1]] - f.rest[f.faces[:, 0]],
                                       f.rest[f.faces[:, 2]] - f.rest[f.faces[:, 0]])[:, 2].sum()
        before, count = area(fabric), len(fabric.x)
        clamped = fabric.clamped.sum()
        hole = puncture(fabric, [.0013, .0004], 'down')
        self.assertEqual(hole['hole'], 1)
        self.assertGreater(len(fabric.x), count)
        self.assertEqual(fabric.clamped.sum(), clamped, 'the rim stays clamped, no new clamped vertex inside')
        # The rest area is unchanged up to the slit: fibres part, nothing is cut out.
        self.assertAlmostEqual(area(fabric), before, delta=.01 * before)
        a, b = fabric.holes[0]['lips']
        # The rest slit is the requested 1.03 mm unless the fan around the hit has less room (then hole['gap']).
        gap = float(np.linalg.norm(fabric.rest[a] - fabric.rest[b]))
        self.assertAlmostEqual(gap, fabric.holes[0]['gap'], places=12)
        self.assertTrue(6.4e-4 < gap <= 1.03e-3 + 1e-12, gap)
        self.assertGreater(float(np.linalg.norm(fabric.x[a] - fabric.x[b])), 6.4e-4)
        self.assertTrue(np.allclose(fabric.design[a], fabric.design[b]), 'the two lips are the same fabric point')
        used = np.unique(fabric.faces)
        self.assertEqual(len(used), len(fabric.x), 'every vertex is used by a face')
        # A second puncture within reuse_radius goes through the same hole.
        again = puncture(fabric, [.0016, .0002], 'up')
        self.assertEqual(again['hole'], 1)
        self.assertEqual(len(fabric.holes), 1)

    def test_nearby_slits_keep_clear_of_their_neighbours(self):
        # Two holes 4.3 mm apart on a 3 mm mesh: the second refinement overlaps the first. A lip that came closer than
        # the cloth thickness to a face it does not belong to made libuipc refuse the rebuilt world.
        fabric = hooped_disk()
        for point in ((-.008, 0.), (-.0037, 0.)):
            puncture(fabric, point, 'down')
        for hole in fabric.holes:
            for lip in hole['lips']:
                others = np.flatnonzero(~(fabric.faces == lip).any(axis=1))
                _, _, distance = emb.closest_on_mesh(fabric.x[lip], fabric.x, fabric.faces[others])
                self.assertGreater(distance, 2e-4, f'lip {lip} of hole {hole["id"]}')

    def test_slits_along_a_running_stitch_open_their_full_gap(self):
        # Holes 4 mm apart on a 3 mm mesh: a slit narrower than the needle plus two contact distances grips the needle
        # (it then cannot be pulled through), so each slit must still get the gap it was asked for.
        fabric = hooped_disk()
        for k, x in enumerate((-.008, -.004, 0., .004, .008, .012)):
            puncture(fabric, (x, 0.), 'up' if k % 2 == 0 else 'down')
        for hole in fabric.holes:
            self.assertGreater(hole['gap'], .97 * 1.03e-3, f'hole {hole["id"]}')
            # Later punctures leave the rest gap of the earlier slits alone.
            a, b = hole['lips']
            self.assertAlmostEqual(float(np.linalg.norm(fabric.rest[a] - fabric.rest[b])), hole['gap'], places=9)

    def test_slits_stay_apart(self):
        # Slits that shared a vertex joined into one long cut, and the thread slid sideways out of its stitches.
        for spacing in (.004, .003, .0022):
            with self.subTest(spacing=spacing):
                fabric = hooped_disk()
                points = [(-.008 + spacing * k, 2e-4 * (-1) ** k) for k in range(6)]
                for point in points:
                    puncture(fabric, point, 'up')
                self.assertLess(len(fabric.x) - fabric.base_count, 6 * 8, 'vertices added by six punctures')
                loops = open_loops(fabric.faces)
                self.assertEqual(len(loops), 1 + 6, 'the rim and one loop per slit')
                self.assertEqual({frozenset(v) for v in slits.slit_loops(fabric).values()},
                                 {frozenset(l) for l in loops if not fabric.boundary[l].all()})
                for hole, loop in zip(fabric.holes, slits.slit_loops(fabric).values()):
                    self.assertLessEqual(float(np.ptp(fabric.design[loop, 0])), LENGTH / .985 + 1e-9)
                    if spacing == .004:
                        self.assertAlmostEqual(hole['length'], LENGTH)
                normals = np.cross(*(fabric.rest[fabric.faces[:, k]] - fabric.rest[fabric.faces[:, 0]] for k in (1, 2)))
                self.assertGreater(float(normals[:, 2].min()), 0., 'no face folds')

    def test_slit_is_as_long_as_the_tool_needs(self):
        for width in (4e-4, 8e-4):
            length, gap = slits.slit_size(width, 1.5e-4)
            # The largest circle in the open slit (a lozenge of that length and gap) clears the tool.
            self.assertAlmostEqual(length * gap / math.hypot(length, gap), width + 3e-4, delta=.01 * width)
            self.assertLess(length, 3 * (width + 3e-4))
        self.assertGreater(slits.slit_size(8e-4, 1.5e-4, .003)[0], .005, 'a wide gap needs a longer slit')

    def test_cut_fabric_stays_in_two_pieces(self):
        # A cloth cut on purpose along a line separates; punctures beside the cut neither sew it up nor open into it.
        vertices, faces = disk_mesh(.045, .003)
        above = vertices[faces][:, :, 1].mean(axis=1) > 0
        seam = np.intersect1d(faces[above], faces[~above])
        twin = np.arange(len(vertices))
        twin[seam] = len(vertices) + np.arange(len(seam))
        faces = faces.copy()
        faces[~above] = twin[faces[~above]]
        vertices = np.vstack([vertices, vertices[seam]])
        fabric = Fabric([0., 0., 0.], np.eye(3)[:, :2], np.zeros(2), .985, vertices[:, :2], vertices, faces,
                        open_edge_vertices(faces, len(vertices)))
        self.assertEqual(pieces(fabric.faces, len(fabric.x)), 2)
        for x in (-.008, 0., .008):
            puncture(fabric, (x, .0045), 'up')
        self.assertEqual(pieces(fabric.faces, len(fabric.x)), 2)
        self.assertEqual(len(open_loops(fabric.faces)), 2 + 3, 'the rim of each piece and three slits')

    def test_closest_on_mesh(self):
        vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        faces = np.array([[0, 1, 2]])
        face, bary, distance = emb.closest_on_mesh([.25, .25, .5], vertices, faces)
        self.assertEqual(face, 0)
        np.testing.assert_allclose(bary, [.5, .25, .25])
        self.assertAlmostEqual(distance, .5)
        _, bary, distance = emb.closest_on_mesh([2., 0., 0.], vertices, faces)
        np.testing.assert_allclose(bary, [0., 1., 0.], atol=1e-12)
        self.assertAlmostEqual(distance, 1.)


class StitchRecordTest(unittest.TestCase):
    PATTERN = ((-.01, 0.), (.01, 0.))

    def sew(self, points, sides):
        fabric = flat_fabric()
        punctures = [puncture(fabric, p, s) for p, s in zip(points, sides)]
        passes = emb.thread_passes(thread_through(fabric, punctures), openings(fabric))
        self.assertEqual([(p['hole'], p['side']) for p in passes], [(p['hole'], p['side']) for p in punctures])
        return emb.stitch_record(punctures, passes, self.PATTERN, 1e-3)

    def test_slipped_stitch_does_not_count(self):
        fabric = hooped_disk()
        punctures = [puncture(fabric, (-.008 + .004 * k, 0.), 'up' if k % 2 == 0 else 'down') for k in range(6)]
        record = lambda thread: emb.stitch_record(punctures, emb.thread_passes(thread, openings(fabric)), self.PATTERN)[0]
        whole = record(thread_through(fabric, punctures))
        self.assertEqual((whole['count'], whole['back_count'], whole['punctures']), (3, 2, 6))
        # The thread slipped out of holes 3 to 6 and lies behind the fabric: only the first stitch is left.
        slipped = record(np.vstack([[[.012, 0., -.003]], thread_through(fabric, punctures[:2])]))
        self.assertEqual((slipped['count'], slipped['back_count'], slipped['punctures']), (1, 0, 6))
        # The needle is through the last hole but the thread is not yet: that stitch is not made.
        self.assertEqual(record(thread_through(fabric, punctures[:5]))['count'], 2)
        # A loop pushed through a hole and back is no pass.
        x, y = punctures[1]['design']
        loop = np.array([[x + d, y, z] for d, z in ((-2e-4, .002), (-1e-4, -.002), (1e-4, -.002), (2e-4, .002))])
        self.assertEqual(emb.thread_passes(loop, openings(fabric)), [])

    def test_running_stitch(self):
        points = [(-.008, 0.), (-.004, 0.), (0., 0.), (.004, .0002), (.008, .003)]
        metrics, stitches = self.sew(points, ['up', 'down', 'up', 'down', 'up'])
        self.assertEqual(set(metrics), set(STITCH_METRICS))
        self.assertEqual((metrics['count'], metrics['back_count'], metrics['punctures']), (2, 2, 5))
        self.assertEqual((metrics['on_line'], metrics['off_line'], metrics['shared_holes']), (2, 1, 0))
        self.assertAlmostEqual(metrics['length_min'], .004, delta=2e-4)
        self.assertAlmostEqual(metrics['coverage'], .4, delta=.02)
        self.assertEqual([s['face'] for s in stitches], ['front', 'back', 'front', 'back'])

    def test_back_stitch_reuses_holes(self):
        # Up at 1, back down at 0, up at 2, back down at 1 (the previous stitch's hole), up at 3, back down at 2.
        x = [-.006, -.002, .002, .006]
        order = [(1, 'up'), (0, 'down'), (2, 'up'), (1, 'down'), (3, 'up'), (2, 'down')]
        metrics, _ = self.sew([(x[i], 0.) for i, _ in order], [s for _, s in order])
        self.assertEqual(metrics['count'], 3)
        self.assertEqual(metrics['shared_holes'], 2)
        self.assertEqual(metrics['off_line'], 0)
        self.assertAlmostEqual(metrics['coverage'], .6, delta=.02)

    def test_taut_thread(self):
        fabric = flat_fabric()
        punctures = [puncture(fabric, p, s) for p, s in (((-.004, 0.), 'up'), ((.004, 0.), 'down'))]
        holes = {o['hole']: o['loop'].mean(axis=0) for o in openings(fabric)}
        below, above = [0., 0., -.01], [0., 0., 1e-5]
        straight = np.array([holes[2] + below, holes[2] + above, holes[1] + above, holes[1] + below])
        sagging = np.insert(straight, 2, [0., 0., .006], axis=0)
        # The thread runs from the needle eye (last puncture first) to its knotted end.
        taut, _ = emb.stitch_record(punctures, emb.thread_passes(straight, openings(fabric)), self.PATTERN)
        loose, _ = emb.stitch_record(punctures, emb.thread_passes(sagging, openings(fabric)), self.PATTERN)
        self.assertGreater(taut['taut_min'], .99)
        self.assertLess(loose['taut_min'], .7)


class StitchGoalTest(unittest.TestCase):
    def test_parse_check_and_evaluate(self):
        raw = dict(kind='all', of=[dict(kind='stitch', subject='floss/count', lower=3, upper=10),
                                   dict(kind='stitch', subject='floss/off_line', lower=0, upper=0)])
        goal = Goal.parse(raw)
        self.assertEqual(goal.to_dict(), raw)
        config = SceneConfig.from_dict(scene())
        self.assertEqual(goal.check(config, joint_types=()), [])
        bad = Goal.parse(dict(kind='stitch', subject='floss/knots', lower=0, upper=1))
        self.assertIn('unknown thread or stitch metric', bad.check(config, joint_types=())[0])
        evaluate = GoalEvaluator(goal)
        state = lambda count, off: dict(time_s=0., embroidery=dict(threads=dict(floss=dict(count=count, off_line=off))))
        self.assertTrue(evaluate(state(4, 0)).success)
        self.assertFalse(evaluate(state(2, 0)).success)
        self.assertFalse(evaluate(state(4, 1)).success)


if __name__ == '__main__':
    unittest.main()
