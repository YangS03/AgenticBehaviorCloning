"""Collision fidelity loop (ars.world.assets.collision.fidelity): the COL-02 style deviation, the strategy ladder and its time
cap, the internal record beside the pack, given pieces on import, and stored library pieces."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import trimesh

from ars.world.assets.collision import convex, fidelity
from ars.world.assets.library import records as library
from ars.world.assets.build import pack


def vessel(sections=64):
    """An open cup as one closed surface: a 5 mm wall of radius 40 mm, 90 mm tall, on a 6 mm floor."""
    import numpy as np
    profile = np.array([[0, -0.045], [0.04, -0.045], [0.04, 0.045], [0.035, 0.045], [0.035, -0.039], [0, -0.039]])
    return trimesh.creation.revolve(profile, sections=sections)


def _stalls(options):  # module level: a spawned child imports it
    import time
    time.sleep(60)


def _box_pieces(options):
    return [trimesh.creation.box(extents=[options['size']] * 3)]


def loose_boxes(count):
    """`count` separate 5 cm boxes at uneven spacing (distinct join costs)."""
    return trimesh.util.concatenate([trimesh.creation.box(extents=[0.05] * 3).apply_translation(
        [0.1 * k + 0.013 * (k % 3), 0.11 * (k % 4), 0]) for k in range(count)])


def hulls_every_step(mesh, budget):
    """The former hulls(): every pair priced again at every join (O(N^3)), the reference result."""
    import numpy as np
    pieces = [part.convex_hull for part in convex.components(mesh)]
    while len(pieces) > budget:
        joints = []
        for i in range(len(pieces)):
            for j in range(i + 1, len(pieces)):
                joint = trimesh.convex.convex_hull(np.vstack((pieces[i].vertices, pieces[j].vertices)))
                joints.append((joint.volume - pieces[i].volume - pieces[j].volume, i, j, joint))
        _, i, j, joint = min(joints, key=lambda row: row[0])
        pieces = [p for k, p in enumerate(pieces) if k not in (i, j)] + [joint]
    return pieces


class Deviation(unittest.TestCase):
    def test_target_is_two_millimetres_or_one_percent_of_the_diagonal(self):
        self.assertAlmostEqual(fidelity.target(trimesh.creation.box(extents=[0.1] * 3)), 0.002)
        self.assertAlmostEqual(fidelity.target(trimesh.creation.box(extents=[1, 1, 1])), 0.01 * 3 ** 0.5)

    def test_offset_hull_is_measured(self):
        box = trimesh.creation.box(extents=[0.1] * 3)
        same = fidelity.deviation(box, [box.copy()])['max_m']
        fat = fidelity.deviation(box, [trimesh.creation.box(extents=[0.11] * 3)])['max_m']
        self.assertLess(same, 0.002)  # sampling noise only (2 mm spacing)
        self.assertGreater(fat, 0.005)
        self.assertLess(fat, 0.0087 + 0.002)  # the corners sit sqrt(3) * 5 mm out

    def test_only_the_exposed_collider_surface_counts(self):
        """Two overlapping halves of a bar: their inner faces lie inside the other half and are not compared."""
        bar = trimesh.creation.box(extents=[0.2, 0.1, 0.1])
        halves = [trimesh.creation.box(extents=[0.12, 0.1, 0.1]).apply_translation([x, 0, 0]) for x in (-0.04, 0.04)]
        self.assertLess(fidelity.deviation(bar, halves)['max_m'], 0.0025)

    def test_hull_of_a_cup_misses_its_cavity(self):
        cup = vessel()
        measured = fidelity.deviation(cup, [cup.convex_hull])
        self.assertGreater(measured['max_m'], 0.03)
        self.assertEqual(len(measured['piece_m']), 1)


class Loop(unittest.TestCase):
    def test_a_convex_part_stops_at_the_first_strategy(self):
        box = trimesh.creation.box(extents=[0.1] * 3)
        calls = []
        pieces, record = fidelity.fit(box, lambda options: calls.append(options) or [box.convex_hull], dict(pack.COACD), 64)
        self.assertEqual((len(calls), len(pieces), record['strategy'], record['within_target']), (0, 1, 'hulls', True))
        self.assertEqual([a['strategy'] for a in record['attempts']], ['hulls'])
        self.assertEqual(record['schema'], fidelity.SCHEMA)

    def test_cheap_strategies_run_before_coacd(self):
        self.assertEqual(fidelity.STRATEGIES[:4], ('hulls', 'shell grid', 'spatial refinement', 'coacd'))
        cup = vessel()
        calls = []
        pieces, record = fidelity.fit(cup, lambda options: calls.append(options) or [cup.convex_hull], dict(pack.COACD), 64)
        self.assertEqual([a['strategy'] for a in record['attempts']], ['hulls', 'shell grid'])
        self.assertEqual((record['strategy'], record['within_target'], calls), ('shell grid', True, []))

    def test_loose_parts_get_one_hull_each_within_the_budget(self):
        boxes = [trimesh.creation.box(extents=[0.1] * 3).apply_translation([x, 0, 0]) for x in (0, 0.3, 1.0)]
        three = trimesh.util.concatenate(boxes)
        self.assertEqual(len(fidelity.hulls(three, 64)), 3)
        two = fidelity.hulls(three, 2)  # the two nearest boxes share a hull
        self.assertEqual(sorted(round(p.extents[0], 3) for p in two), [0.1, 0.4])
        self.assertEqual(len(fidelity.hulls(three, 1)), 1)
        pieces, record = fidelity.fit(three, lambda options: [], dict(pack.COACD), 64)
        self.assertEqual((record['strategy'], len(pieces), record['within_target']), ('hulls', 3, True))

    def test_hulls_price_each_pair_once(self):
        """Regression: hulls() used to re-price every pair at each join (N=50 parts to 16: 30 s). Now the first round
        prices N(N-1)/2 pairs and a join only the new piece against the rest; the result is the same."""
        reference = loose_boxes(12)
        self.assertEqual(sorted(round(p.volume, 9) for p in fidelity.hulls(reference, 4)),
                         sorted(round(p.volume, 9) for p in hulls_every_step(reference, 4)))
        n, budget = 50, 16
        with patch.object(fidelity, '_joint', wraps=fidelity._joint) as joint:
            pieces = fidelity.hulls(loose_boxes(n), budget)
        self.assertEqual(len(pieces), budget)
        self.assertLessEqual(joint.call_count, n * (n - 1) // 2 + (n - budget) * n)

    def test_hulls_yield_at_their_time_budget(self):
        """hulls() past its share of the time cap stops (TimeoutError) and the loop goes on with the next strategy."""
        import time
        many = loose_boxes(30)
        with self.assertRaises(TimeoutError):
            fidelity.hulls(many, 4, deadline=time.monotonic() - 1)
        self.assertEqual(len(fidelity.hulls(many, 64, deadline=time.monotonic() - 1)), 30)  # nothing to join
        with patch.object(fidelity, 'HULLS_TIME_FRACTION', 0.0):
            pieces, record = fidelity.fit(many, lambda options: [many.convex_hull], dict(pack.COACD), 4,
                                          strategies=('hulls', 'coacd'))
        self.assertIn('TimeoutError', record['attempts'][0]['error'])
        self.assertEqual((record['strategy'], len(pieces)), ('coacd', 1))

    def test_watertight_options_only_for_one_closed_body(self):
        """Regression: a multi-part mesh sent whole (split=False) is watertight by trimesh's test, yet the closed-
        part options (no preprocessing) made CoACD on it slower: they apply to one closed body only."""
        two = trimesh.util.concatenate([trimesh.creation.box(extents=[0.1] * 3).apply_translation([x, 0, 0])
                                        for x in (0, 0.3)])
        self.assertTrue(two.is_watertight)
        calls = []
        with patch.object(convex, 'decompose', side_effect=lambda part, **options: calls.append(options) or [part.convex_hull]):
            convex.decompose_parts(two, split=False, watertight={'preprocess_mode': 'off'}, threshold=.05)
            convex.decompose_parts(vessel(), split=False, watertight={'preprocess_mode': 'off'}, threshold=.05)
        self.assertEqual(calls, [{'threshold': .05}, {'threshold': .05, 'preprocess_mode': 'off'}])

    def test_a_poor_fit_escalates_and_keeps_the_closest(self):
        cup = vessel()
        pieces, record = fidelity.fit(cup, lambda options: [cup.convex_hull], dict(pack.COACD), 64,
                                      strategies=('coacd', 'shell grid'))
        coacd, grid = record['attempts']
        self.assertEqual((coacd['strategy'], grid['strategy'], record['strategy']), ('coacd', 'shell grid', 'shell grid'))
        self.assertLess(grid['deviation_m'], coacd['deviation_m'])
        self.assertEqual(record['fit_deviation_m'], grid['deviation_m'])  # judged before sealing
        self.assertEqual((record['sealed_from'], record['pieces']), (grid['pieces'], len(pieces)))
        self.assertLessEqual(len(pieces), grid['pieces'])

    def test_time_cap_skips_later_strategies_but_not_the_first(self):
        cup = vessel()
        pieces, record = fidelity.fit(cup, lambda options: [cup.convex_hull], dict(pack.COACD), 64, time_cap=0)
        self.assertEqual(record['strategy'], 'hulls')
        self.assertEqual([a.get('skipped') for a in record['attempts'][1:]], ['time cap'] * (len(fidelity.STRATEGIES) - 1))

    def test_a_later_coacd_run_is_killed_at_the_cap_without_fork(self):
        """Windows has no fork: the run is spawned (a picklable decompose) and still killed at the deadline."""
        import time
        fork = getattr(os, 'fork', None)
        if fork is not None:
            del os.fork
        try:
            began = time.monotonic()
            with self.assertRaises(TimeoutError):
                fidelity._bounded(_stalls, {}, began + 3)
            self.assertLess(time.monotonic() - began, 20)
            pieces = fidelity._bounded(_box_pieces, {'size': 0.2}, time.monotonic() + 60)
            self.assertEqual([round(float(p.extents[0]), 3) for p in pieces], [0.2])
        finally:
            if fork is not None:
                os.fork = fork

    def test_one_hull_is_not_sent_to_coacd(self):
        import sys
        cup = vessel()
        with patch.dict(sys.modules, {'coacd': None}):  # importing coacd would fail
            pieces = convex.decompose(cup, max_hulls=1)
        self.assertEqual(len(pieces), 1)
        self.assertAlmostEqual(pieces[0].volume, cup.convex_hull.volume)

    def test_failing_strategies_are_recorded(self):
        box = trimesh.creation.box(extents=[0.1] * 3)
        with self.assertRaisesRegex(ValueError, 'no collision strategy'):
            fidelity.fit(box, lambda options: [], dict(pack.COACD), 64, strategies=('coacd', 'coacd finer'))

    def test_ladder_stays_within_the_budget(self):
        for name, options in fidelity.coacd_ladder(dict(pack.COACD), 20):
            self.assertLessEqual(options['max_pieces'], 20, name)
            self.assertLessEqual(options['threshold'], pack.COACD['threshold'], name)


class Overlay(unittest.TestCase):
    def test_occluded_silhouette_is_not_applicable(self):
        import numpy as np
        from ars.world.render.geometry_check import silhouette_iou
        visual = np.full((40, 40), -1)
        visual[10:30, 10:30] = 1
        collision = visual.copy()
        collision[10:30, 30:31] = 1  # the collider one pixel wider on one side
        self.assertAlmostEqual(silhouette_iou(visual, collision, 1), 400 / 420)
        held = visual.copy()
        held[5:35, 5:25] = 2  # the gripper pad's visual hides most of the body; its collider render does not
        self.assertIsNone(silhouette_iou(held, collision, 1))
        both = held, collision.copy()
        both[1][5:35, 5:25] = 2  # hidden in both renders: the visible strip is compared
        self.assertAlmostEqual(silhouette_iou(*both, 1), 100 / 120)
        self.assertEqual(silhouette_iou(visual[:2, :2], collision[:2, :2], 1), 'empty')

    def test_offset_collider_is_flagged_by_surface_deviation(self):
        """Box IoU barely moves for a collider a few millimetres fatter; the surface deviation sees it."""
        from types import SimpleNamespace
        from ars.world.render import geometry_check
        box = trimesh.creation.box(extents=[0.08, 0.08, 0.1])
        fat = trimesh.creation.box(extents=[0.092, 0.092, 0.112])
        with patch.object(geometry_check, '_shape_surface', side_effect=lambda scene, shape, convex: shape.mesh):
            shown, colliders = [SimpleNamespace(mesh=box)], [SimpleNamespace(mesh=fat)]
            deviation = geometry_check.surface_deviation(None, shown, colliders)
        self.assertGreater(deviation, geometry_check.LIMITS['surface_deviation_max_m'])


class Packs(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        self.env = patch.dict(os.environ, {'ARS_CACHE_ROOT': str(self.temp / 'cache')})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.temp, ignore_errors=True)

    def staged(self, mesh):
        folder = self.temp / 'staged'
        folder.mkdir(exist_ok=True)
        (folder / 'part.obj').write_text(convex.obj_text(mesh), encoding='ascii')
        return folder

    def test_fidelity_record_is_internal(self):
        report = pack.build(self.temp / 'out', 'block', {'kind': 'mesh', 'dir': str(self.staged(trimesh.creation.box()))})
        record = json.loads((self.temp / 'out/block.collision-fidelity.json').read_text(encoding='utf-8'))
        self.assertEqual((record['schema'], record['name'], record['within_target']), (fidelity.SCHEMA, 'block', True))
        self.assertNotIn('block.collision-fidelity.json', report['files'])
        self.assertNotIn('fidelity', report['collision'])
        self.assertNotIn('deviation', json.dumps(pack.collision_guidance(report['collision'])))
        self.assertEqual((report['collision']['mode'], report['collision']['strategy']), ('fitted', 'hulls'))

    def test_more_parts_than_coacd_pieces_skip_the_finer_coacd_runs(self):
        """Regression: with more loose parts than max_pieces CoACD takes the whole mesh, and the finer runs (one
        CoACD run per part) would cost minutes: they are left out; the cache identity follows."""
        asked = []

        def fit(mesh, decompose, coacd, budget, strategies=None, **_):
            asked.append(strategies)
            return [mesh.convex_hull], dict(schema=fidelity.SCHEMA, strategy='hulls')
        with patch.object(fidelity, 'fit', side_effect=fit):
            for count in (4, 5):
                pack._collision([self.staged(loose_boxes(count)) / 'part.obj'], 1, 'coacd', dict(pack.COACD, max_pieces=4))
        self.assertEqual(asked, [fidelity.STRATEGIES, tuple(s for s in fidelity.STRATEGIES if s not in ('coacd finer', 'coacd finest'))])

    def test_cache_hit_skips_the_loose_part_split(self):
        """Regression: loose parts are split once after the cache lookup, and the fit reuses them."""
        path = self.staged(loose_boxes(3)) / 'part.obj'
        with patch.object(convex, 'components', wraps=convex.components) as split:
            first, _ = pack._collision([path], 1, 'coacd', dict(pack.COACD))
            self.assertEqual(split.call_count, 1)
            second, info = pack._collision([path], 1, 'coacd', dict(pack.COACD))
        self.assertEqual((split.call_count, info['cache_hit'], len(second)), (1, True, len(first)))

    def test_given_pieces_are_the_import_collision(self):
        source = self.temp / 'model.obj'
        source.write_text(convex.obj_text(trimesh.creation.box(extents=[0.2, 0.1, 0.1])), encoding='ascii')
        pieces = self.temp / 'pieces'
        pieces.mkdir()
        for k, x in enumerate((-0.05, 0.05)):
            (pieces / f'piece_{k}.obj').write_text(convex.obj_text(
                trimesh.creation.box(extents=[0.1, 0.1, 0.1]).apply_translation([x, 0, 0])), encoding='ascii')
        with patch('ars.world.assets.build.pack._collision', side_effect=AssertionError('decomposed')):
            report = pack.build(self.temp / 'out', 'bar', {'kind': 'import', 'file': str(source), 'pieces': str(pieces)})
        self.assertEqual((report['collision']['mode'], report['collision']['pieces']), ('given', 2))
        self.assertFalse((self.temp / 'out/bar.collision-fidelity.json').exists())
        with self.assertRaisesRegex(pack.PackError, 'pieces is the collision'):
            pack.build(self.temp / 'again', 'bar', {'kind': 'import', 'file': str(source), 'pieces': str(pieces),
                                                    'collision': 'hull'})

    def test_stored_pieces_of_a_record_pack(self):
        one = ('<mujoco><asset><mesh name="a" file="a.obj"/><mesh name="v" file="v.obj"/></asset><worldbody>'
               '<body name="part0"><freejoint/><geom type="mesh" mesh="v" group="1"/><geom type="mesh" mesh="a" group="3"/>'
               '</body></worldbody></mujoco>')
        self.assertEqual(library.stored_pieces(one), ['a.obj'])
        self.assertIsNone(library.stored_pieces(one.replace('<body name="part0"', '<body name="part0" pos="0 0 1"')))
        self.assertIsNone(library.stored_pieces(one.replace('</body></worldbody>', '<body name="lid"/></body></worldbody>')))
        self.assertIsNone(library.stored_pieces(one.replace('mesh="a" group="3"', 'mesh="a" group="3" pos="0 0 1"')))

    def test_weld_merges_uv_seam_vertices_to_restore_watertightness(self):
        """Unwelded UV/normal-split meshes report open bodies; weld() merges coincident vertices losslessly."""
        import numpy as np
        box = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
        # Duplicate every triangle's vertices so every face is disconnected (like an unwelded GLB).
        unwelded = trimesh.Trimesh(vertices=box.vertices[box.faces].reshape(-1, 3),
                                   faces=np.arange(len(box.faces) * 3).reshape(-1, 3), process=False)
        self.assertFalse(unwelded.is_watertight)
        welded = convex.weld(unwelded)
        self.assertTrue(welded.is_watertight)
        self.assertEqual(len(convex.components(welded)), 1)

    def test_opening_probes_reject_sealed_fit_and_keep_vessel_open(self):
        """Opening probes detect a mug/cup cavity and reject a fit that seals it even if its deviation is lower."""
        cup = vessel()
        goal = fidelity.target(cup)
        probes = fidelity.build_opening_probes(cup, goal)
        self.assertGreater(len(probes), 10)
        self.assertTrue(fidelity.check_openings([cup.convex_hull], probes)['sealed'])
        pieces, record = fidelity.fit(cup, lambda options: [cup.convex_hull], dict(pack.COACD), 64)
        self.assertFalse(record['openings']['sealed'])
        self.assertLessEqual(record['openings']['blocked_fraction'], fidelity.OPENING_SEAL_THRESHOLD)

    def test_small_prop_piece_budget_caps_clutter_unless_explicit(self):
        """Small low-concavity props (e.g. 6 cm mushrooms) get a tight piece cap to avoid contact blow-up."""
        import numpy as np
        # Small 5.5 cm slightly indented mushroom-like cap+stem
        cap = trimesh.creation.icosphere(subdivisions=2, radius=0.020).apply_translation([0, 0, 0.012])
        stem = trimesh.creation.cylinder(radius=0.009, height=0.024, sections=16)
        prop = trimesh.util.concatenate([cap, stem])
        self.assertLess(float(np.linalg.norm(prop.extents)), fidelity.SMALL_PROP_DIAG_M)
        pieces, rec = fidelity.fit(prop, lambda options: [prop.convex_hull], dict(pack.COACD), 64,
                                   explicit_budget=False)
        self.assertLessEqual(len(pieces), 12)
        self.assertLessEqual(rec['budget'], 12)

    def test_never_worse_keeps_previous_baseline_pieces(self):
        """When baseline_pieces already preserves an opening or is tighter than a new fit, fit() keeps previous."""
        cup = vessel()
        good, _ = fidelity.fit(cup, lambda options: [cup.convex_hull], dict(pack.COACD), 64,
                               strategies=('shell grid',))
        # Force a bad fit that only tries a sealing single hull; never-worse must keep `good`.
        kept, rec = fidelity.fit(cup, lambda options: [cup.convex_hull], dict(pack.COACD), 64,
                                 strategies=('coacd',), baseline_pieces=good)
        self.assertTrue(rec.get('kept_previous'))
        self.assertEqual(rec['strategy'], 'previous')
        self.assertEqual(len(kept), len(good))

    def test_deterministic_for_fixed_seed(self):
        """Two cold runs with the same seed produce bit-identical pieces."""
        import numpy as np
        cup = vessel()
        p1, r1 = fidelity.fit(cup, lambda options: [cup.convex_hull], dict(pack.COACD), 64)
        p2, r2 = fidelity.fit(cup, lambda options: [cup.convex_hull], dict(pack.COACD), 64)
        self.assertEqual((len(p1), r1['strategy']), (len(p2), r2['strategy']))
        for a, b in zip(p1, p2):
            np.testing.assert_allclose(a.vertices, b.vertices, atol=1e-12)

    def test_canonical_cache_reuses_translated_and_scaled_meshes_and_skips_load(self):
        """Identical mesh translated or uniformly scaled hits the canonical cache; same file skips trimesh.load."""
        cup = vessel()
        f1 = self.temp / 'cup1.obj'
        f2 = self.temp / 'cup2_shifted.obj'
        f1.write_text(convex.obj_text(cup), encoding='ascii')
        f2.write_text(convex.obj_text(cup.copy().apply_translation([0.5, -0.3, 0.2])), encoding='ascii')
        p1, info1 = pack._collision([f1], 1.0, 'coacd', dict(pack.COACD))
        self.assertFalse(info1['cache_hit'])
        # Shifted copy at different file path hits Level-2 canonical geometry cache!
        p2, info2 = pack._collision([f2], 1.0, 'coacd', dict(pack.COACD))
        self.assertTrue(info2['cache_hit'])
        self.assertEqual(len(p1), len(p2))
        # Repeat hit on f1 hits Level-1 file-digest cache without even calling trimesh.load!
        with patch.object(trimesh, 'load', side_effect=AssertionError('should not reload on file cache hit')):
            p3, info3 = pack._collision([f1], 1.0, 'coacd', dict(pack.COACD))
        self.assertTrue(info3['cache_hit'])
        self.assertEqual(len(p1), len(p3))


    def test_scaled_fit_does_not_overwrite_original_file_cache_or_canonical_record(self):
        """Fitting a 30 mm cube at 5x must never overwrite the 1x canonical record or corrupt 1x file lookups."""
        import numpy as np
        from ars.world.assets.collision import convex_cache as cc
        f = self.temp / 'cube30.obj'
        cube = trimesh.creation.box(extents=[0.03, 0.03, 0.03])
        f.write_text(convex.obj_text(cube), encoding='ascii')
        p1, i1 = pack._collision([f], 1.0, 'coacd', dict(pack.COACD))
        p5, i5 = pack._collision([f], 5.0, 'coacd', dict(pack.COACD))
        p5_hit, i5_hit = pack._collision([f], 5.0, 'coacd', dict(pack.COACD))
        p1_hit, i1_hit = pack._collision([f], 1.0, 'coacd', dict(pack.COACD))
        self.assertTrue(i5_hit['cache_hit'])
        self.assertTrue(i1_hit['cache_hit'])
        np.testing.assert_allclose(p1_hit[0].extents, [0.03, 0.03, 0.03], atol=1e-4)
        np.testing.assert_allclose(p5_hit[0].extents, [0.15, 0.15, 0.15], atol=1e-4)
        self.assertAlmostEqual(i1_hit['fidelity']['target_m'], 0.002, places=6)
        self.assertEqual(i1_hit['fidelity']['budget'], 6)
        self.assertAlmostEqual(i5_hit['fidelity']['target_m'], fidelity.target(cube.copy().apply_scale(5.0)), places=6)
        self.assertEqual(i5_hit['fidelity']['budget'], 64)
        # Direct immutable pin test: storing a second fit at 4x under the same canon_key cannot mutate 1x.
        base = cc.cache_identity_base(dict(pack.COACD), 0, 64, False)
        ih = cc.fit_identity_hash(base)
        key, center, diag = cc.canonical_geometry_key(cube, base)
        fk = cc.file_cache_key([f], 1.0, base)
        fid1 = cc.convex_cache_store(key, center, diag, [cube], dict(mode='fitted', strategy='hulls'),
                                     dict(deviation_m=0.0005, target_m=0.002, budget=6, openings=dict(sealed=False)),
                                     identity_base=base, identity_hash=ih)
        cc.file_cache_store(fk, key, fid1, center, diag, scale=1.0, identity_hash=ih, target_m=0.002, eff_budget=6)
        big = cube.copy().apply_scale(4.0)
        k2, c2, d2 = cc.canonical_geometry_key(big, base)
        self.assertEqual(k2, key)
        cc.convex_cache_store(k2, c2, d2, [big, big], dict(mode='fitted', strategy='hulls'),
                              dict(deviation_m=0.001, target_m=0.0021, budget=64, openings=dict(sealed=False)),
                              identity_base=base, identity_hash=ih)
        resolved, rinfo = cc.file_cache_lookup(fk, identity_base=base, scale=1.0)
        self.assertEqual(len(resolved), 1)
        self.assertEqual(rinfo['fidelity']['budget'], 6)

    def test_shared_cache_validates_scale_budget_and_refit_settings(self):
        """Both file and canonical lookups validate scale, budget, and refit settings on shared read-through caches."""
        from ars.world.assets.collision import convex_cache as cc
        shared = self.temp / 'shared_cache'
        local = self.temp / 'local_cache'
        f = self.temp / 'box_shared.obj'
        box = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
        f.write_text(convex.obj_text(box), encoding='ascii')
        with patch.dict(os.environ, {'ARS_ASSET_CACHE_ROOT': str(shared)}):
            p1, i1 = pack._collision([f], 1.0, 'coacd', dict(pack.COACD))
            self.assertFalse(i1['cache_hit'])
            # Store a separate refit-only entry with custom strategies/time_cap
            refit_id = cc.cache_identity_base(dict(pack.COACD), 0, 64, True,
                                               strategies=('shell grid',), time_cap=12.0, goal=0.005)
            rkey, rc, rd = cc.canonical_geometry_key(box, refit_id)
            cc.convex_cache_store(rkey, rc, rd, [box], dict(mode='fitted', strategy='shell grid'),
                                  dict(deviation_m=0.001, target_m=0.005, budget=64, openings=dict(sealed=False)),
                                  identity_base=refit_id)
        with patch.dict(os.environ, {'ARS_ASSET_CACHE_ROOT': str(local), 'ARS_SHARED_ASSET_CACHE_ROOT': str(shared)}):
            # Matching settings hit the shared read-through cache
            p_hit, i_hit = pack._collision([f], 1.0, 'coacd', dict(pack.COACD))
            self.assertTrue(i_hit['cache_hit'])
            self.assertEqual(len(p_hit), len(p1))
            # Mismatched refit settings (different strategies/time_cap/goal) must NOT hit default entry
            miss, _, _, _, _, _ = cc.convex_cache_lookup(box, dict(pack.COACD), 0, 64, False,
                                                         strategies=('shell grid',), time_cap=12.0, goal=0.005)
            self.assertIsNone(miss)
            # Mismatched scale on file_cache_lookup must be rejected
            def_id = cc.cache_identity_base(dict(pack.COACD), 0, 64, False)
            fk = cc.file_cache_key([f], 1.0, def_id)
            self.assertEqual(cc.file_cache_lookup(fk, identity_base=def_id, scale=2.0), (None, None))

    def test_post_seal_within_target_and_openings_status(self):
        """within_target reflects the FINAL post-seal pieces; untested cavities are distinct from open ones."""
        box = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
        _, brec = fidelity.fit(box, lambda options: [box.convex_hull], dict(pack.COACD), 64)
        self.assertEqual(brec['openings']['status'], 'untested')
        self.assertFalse(brec['openings']['tested'])
        self.assertFalse(brec['openings']['sealed'])

        cup = vessel()
        pieces, crec = fidelity.fit(cup, lambda options: [cup.convex_hull], dict(pack.COACD), 64)
        self.assertEqual(crec['openings']['status'], 'open')
        self.assertTrue(crec['openings']['tested'])
        self.assertFalse(crec['openings']['sealed'])
        self.assertEqual(crec['within_target'], crec['deviation_m'] <= crec['target_m'] and not crec['openings']['sealed'])
        # If seal() tries to return pieces with deviation > target_m when fit_m <= target_m, fit() must reject that merge.
        worse_seal = [cup.convex_hull]
        with patch.object(fidelity, 'seal', return_value=worse_seal):
            p_s, r_s = fidelity.fit(cup, lambda options: [cup.convex_hull], dict(pack.COACD), 64)
        self.assertGreater(len(p_s), 1)
        self.assertLessEqual(r_s['deviation_m'], r_s['target_m'])
        self.assertTrue(r_s['within_target'])

    def test_components_keeps_parts_touching_along_nonmanifold_edge(self):
        """Two watertight boxes touching along a shared edge stay separate components (matching trimesh.split)."""
        b1 = trimesh.creation.box(extents=[0.04, 0.04, 0.04])
        b2 = trimesh.creation.box(extents=[0.04, 0.04, 0.04]).apply_translation([0.04, 0.04, 0.0])
        joined = convex.weld(trimesh.util.concatenate([b1, b2]))
        self.assertEqual(len(convex.components(joined)), 2)

    def test_components_preserves_double_sided_small_component_faces(self):
        """A watertight 12-face box plus a 2-face double-sided triangle must keep all 14 faces (no silent drop)."""
        import numpy as np
        box = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
        tri = trimesh.Trimesh(
            vertices=np.array([[0.3, 0.0, 0.0], [0.4, 0.0, 0.0], [0.3, 0.1, 0.0]]),
            faces=np.array([[0, 1, 2], [0, 2, 1]]),
            process=False,
        )
        combined = trimesh.util.concatenate([box, tri])
        parts = convex.components(combined)
        self.assertEqual(sorted(len(part.faces) for part in parts), [2, 12])
        self.assertEqual(sum(len(part.faces) for part in parts), len(combined.faces))

    def test_hollow_small_dish_keeps_full_budget_while_solid_clutter_is_capped(self):
        """Small hollow dishes (< 8 cm with detected cavity) keep full budget so cavities stay faithful."""
        import numpy as np
        # 5.5 cm hollow bowl/dish
        profile = np.array([[0, -0.015], [0.025, -0.015], [0.025, 0.015], [0.022, 0.015], [0.022, -0.012], [0, -0.012]])
        dish = trimesh.creation.revolve(profile, sections=32)
        self.assertLess(float(np.linalg.norm(dish.extents)), fidelity.SMALL_PROP_DIAG_M)
        self.assertEqual(fidelity.effective_budget(dish, 64, False), 64)

    def test_pack_collision_default_path_uses_adaptive_skips_and_async_overlap(self):
        """pack._collision default path enables async CoACD overlap and small-prop budget/ladder skips."""
        import numpy as np
        cap = trimesh.creation.icosphere(subdivisions=2, radius=0.020).apply_translation([0, 0, 0.012])
        stem = trimesh.creation.cylinder(radius=0.009, height=0.024, sections=16)
        prop = trimesh.util.concatenate([cap, stem])
        f = self.temp / 'small_prop.obj'
        f.write_text(convex.obj_text(prop), encoding='ascii')
        spawned = []
        orig_async = fidelity._AsyncChild
        def track_async(decompose, options):
            spawned.append(dict(options))
            return orig_async(decompose, options)
        with patch.object(fidelity, '_AsyncChild', side_effect=track_async):
            pieces, info = pack._collision([f], 1.0, 'coacd', dict(pack.COACD))
        fid = info['fidelity']
        self.assertLessEqual(fid['budget'], 12)
        self.assertLessEqual(len(pieces), fid['budget'])
        # If spatial ran, async CoACD was spawned with budget-clamped max_pieces (<= eff_budget), and finer/finest skipped.
        for opts in spawned:
            self.assertLessEqual(opts['max_pieces'], fid['budget'])
        skipped = {a['strategy']: a.get('skipped') for a in fid['attempts'] if 'skipped' in a}
        for late in ('coacd finer', 'coacd finest'):
            if late in [a['strategy'] for a in fid['attempts']]:
                self.assertEqual(skipped.get(late), 'time cap')

    def test_concurrent_cache_writers_atomic_no_replace(self):
        """Two concurrent writers storing distinct valid fits for the same geometry get distinct content-addressed
        fit_ids, publish atomically without replacing each other, and pinned file refs resolve each fit intact."""
        import json, threading
        from ars.base.records import artifacts
        from ars.world.assets.collision import convex_cache as cc
        cache_dir = self.temp / 'conc-cache'
        cube = trimesh.creation.box(extents=[0.03, 0.03, 0.03])
        half_l = trimesh.creation.box(extents=[0.015, 0.03, 0.03]).apply_translation([-0.0075, 0, 0])
        half_r = trimesh.creation.box(extents=[0.015, 0.03, 0.03]).apply_translation([0.0075, 0, 0])
        identity = cc.cache_identity_base(dict(pack.COACD), 0, 64, False)
        ih = cc.fit_identity_hash(identity)
        key, center, diag = cc.canonical_geometry_key(cube, identity)
        barrier = threading.Barrier(2)
        first_done = threading.Event()
        orig_atomic = artifacts.atomic_json
        results = {}

        def synced_atomic(path, obj, **kw):
            n = len(obj['pieces'])
            barrier.wait(timeout=5.0)
            if n == 2:
                first_done.wait(timeout=5.0)
            orig_atomic(path, obj, **kw)
            if n == 1:
                first_done.set()

        def writer(n, pieces):
            rec = dict(target_m=0.002, budget=6, pieces=len(pieces),
                       deviation_m=fidelity.deviation(cube, pieces)['max_m'])
            results[n] = cc.convex_cache_store(key, center, diag, pieces, dict(mode='fitted'),
                                               rec, identity_base=identity)

        with patch.dict(os.environ, {'ARS_ASSET_CACHE_ROOT': str(cache_dir)}):
            with patch.object(artifacts, 'atomic_json', side_effect=synced_atomic):
                t1 = threading.Thread(target=writer, args=(1, [cube]))
                t2 = threading.Thread(target=writer, args=(2, [half_l, half_r]))
                t1.start(); t2.start()
                t1.join(timeout=10.0); t2.join(timeout=10.0)
            self.assertFalse(t1.is_alive())
            self.assertFalse(t2.is_alive())
            self.assertNotEqual(results[1], results[2])
            stored = list((cache_dir / 'assets' / 'convex' / 'by-canon' / key).glob('*.json'))
            self.assertEqual(sorted(len(json.loads(f.read_text(encoding='utf-8'))['pieces']) for f in stored), [1, 2])
            # Pin two file refs to each distinct fit_id and verify both resolve intact.
            cc.file_cache_store('ref1', key, results[1], center, diag, scale=1.0, identity_hash=ih, target_m=0.002, eff_budget=6)
            cc.file_cache_store('ref2', key, results[2], center, diag, scale=1.0, identity_hash=ih, target_m=0.002, eff_budget=6)
            p1, _ = cc.file_cache_lookup('ref1', identity_base=identity, scale=1.0)
            p2, _ = cc.file_cache_lookup('ref2', identity_base=identity, scale=1.0)
            self.assertEqual(len(p1), 1)
            self.assertEqual(len(p2), 2)

    def test_never_worse_prefers_fewer_pieces_when_both_within_target(self):
        """Policy: when both baseline_pieces and a new fit meet target without sealing, fewer pieces wins."""
        import numpy as np
        cube = trimesh.creation.box(extents=[0.03, 0.03, 0.03])
        half_l = trimesh.creation.box(extents=[0.015, 0.03, 0.03]).apply_translation([-0.0075, 0, 0])
        half_r = trimesh.creation.box(extents=[0.015, 0.03, 0.03]).apply_translation([0.0075, 0, 0])
        # Both 1-piece hull and 2-piece split are well within the 2 mm target; 1-piece must win over 2-piece baseline.
        pieces, rec = fidelity.fit(cube, lambda options: [cube.convex_hull], dict(pack.COACD), 64,
                                   baseline_pieces=[half_l, half_r])
        self.assertEqual(len(pieces), 1)
        self.assertTrue(rec['within_target'])
        self.assertFalse(rec.get('kept_previous', False))
        # Direct unit check of tie-breaking across within-target and over-target regimes.
        self.assertFalse(fidelity._is_worse_than_reference(1, 0.0015, False, 2, 0.0008, False, 0.002))
        self.assertTrue(fidelity._is_worse_than_reference(2, 0.0008, False, 1, 0.0015, False, 0.002))
        self.assertTrue(fidelity._is_worse_than_reference(2, 0.0015, False, 2, 0.0008, False, 0.002))
        self.assertTrue(fidelity._is_worse_than_reference(1, 0.0050, False, 4, 0.0040, False, 0.002))

    def test_shallow_cavity_tray_is_vessel_candidate(self):
        """Wide shallow cavity trays (aspect < 0.40, detected opening probes) still qualify for shell_grid."""
        import numpy as np
        outer = trimesh.creation.box(extents=[0.25, 0.18, 0.04])
        # Build a shallow rectangular tray with a 40 mm wall around a hollow top cavity (no boolean engine needed).
        floor = trimesh.creation.box(extents=[0.25, 0.18, 0.005]).apply_translation([0, 0, -0.0175])
        w1 = trimesh.creation.box(extents=[0.25, 0.006, 0.035]).apply_translation([0, 0.087, 0.0025])
        w2 = trimesh.creation.box(extents=[0.25, 0.006, 0.035]).apply_translation([0, -0.087, 0.0025])
        w3 = trimesh.creation.box(extents=[0.006, 0.168, 0.035]).apply_translation([0.122, 0, 0.0025])
        w4 = trimesh.creation.box(extents=[0.006, 0.168, 0.035]).apply_translation([-0.122, 0, 0.0025])
        tray = convex.weld(trimesh.util.concatenate([floor, w1, w2, w3, w4]))
        probes = fidelity.build_opening_probes(tray, fidelity.target(tray))
        self.assertGreaterEqual(len(probes), 4)
        self.assertTrue(fidelity._is_vessel_candidate(tray, probes))

if __name__ == '__main__':
    unittest.main()
