"""Unit tests for origami / paper-folding capabilities (CPU only, no libuipc required)."""
import json
import math
from pathlib import Path
import unittest

import numpy as np

from ars.base.contracts.render.scene import RenderScene
from ars.base.contracts.scene.cloth_uipc import (
    ClothUipcConfig, PAPER_PRESETS, PlasticBending, ScoredCrease, UipcCloth, paper_material,
)
from ars.base.contracts.scene.config import SceneConfig
from ars.base.tasks.definition import Goal
from ars.base.tasks.goals import GoalEvaluator
from ars.front.agent_terminal.tools.cloth import uipc_cloths
from ars.world.assets.shapes.shell import grid_surface
from ars.world.physics.effects.uipc.crease import (
    apply_scored_creases, detect_creases, dihedral_angles, hinge_topology, layer_counts, sheet_flatness, sheet_readout,
)


def _fold_along_line(verts, origin, direction, angle_rad, *, gap=0.0008):
    """Rigidly fold vertices on the positive-normal side of (origin, direction) by signed `angle_rad` (+ valley, - mountain)."""
    out = np.asarray(verts, dtype=np.float64).copy()
    o = np.asarray(origin, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    d = d / np.linalg.norm(d)
    n_line = np.array([-d[1], d[0]], dtype=np.float64)
    rel_xy = out[:, :2] - o[None, :]
    side = rel_xy @ n_line
    mask = side > 1e-9
    # Rotate selected vertices around 3D axis d passing through [o[0], o[1], z_axis]
    axis = np.array([d[0], d[1], 0.0])
    # Rodrigues rotation by +angle_rad around +d lifts +n_line toward +Z when angle_rad > 0 (valley fold).
    z_base = float(out[:, 2].mean())
    pivot = np.array([o[0], o[1], z_base])
    p = out[mask] - pivot[None, :]
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    # cross(axis, p) for axis=(dx,dy,0), p=(px,py,pz) -> (dy*pz, -dx*pz, dx*py - dy*px).
    # For p = n_line = (-dy, dx, 0), dx*py - dy*px = dx^2 + dy^2 = +1 (+Z)!
    cross = np.cross(axis[None, :], p)
    dot = (p @ axis)[:, None] * axis[None, :]
    rot = p * c + cross * s + dot * (1.0 - c)
    out[mask] = pivot[None, :] + rot + np.array([0.0, 0.0, gap if angle_rad > 0 else -gap])
    return out


class OrigamiContractTests(unittest.TestCase):
    def test_paper_presets_and_gsm_round_trip(self):
        for name in PAPER_PRESETS:
            with self.subTest(preset=name):
                raw = dict(
                    schema_version=1, bodies=[], solver='mujoco',
                    cloth_uipc=dict(cloths=[dict(
                        name='paper', preset=name, position=[0., 0., .75], size=[.2, .2], cells=[16, 16],
                        color=[.8, .15, .12], back_color=[.95, .93, .88],
                        creases=[dict(start=[.1, 0.], end=[.1, .2], width=.012, yield_angle=.06, stiffness_scale=.4)],
                    )]),
                )
                cfg = SceneConfig.from_dict(raw)
                cloth = cfg.cloth_uipc.cloths[0]
                self.assertEqual(cloth.triangulation, 'alternating')
                self.assertIsNotNone(cloth.plastic_bending)
                self.assertEqual(cloth.plastic_bending.mode, 'strain')
                self.assertEqual(cloth.back_color, (.95, .93, .88))
                self.assertEqual(len(cloth.creases), 1)
                self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))), cfg)

        m80 = paper_material(80.)
        m160 = paper_material(160.)
        self.assertAlmostEqual(m80['areal_density'], 0.08)
        self.assertAlmostEqual(m160['areal_density'], 0.16)
        self.assertGreater(m160['bending'], m80['bending'])
        self.assertGreater(m160['stretch_stiffness'], m80['stretch_stiffness'])

        # Explicit override beats preset/gsm
        cloth = UipcCloth.from_dict(dict(
            name='card', preset='paper', gsm=120., position=[0, 0, .75], size=[.2, .2], cells=[12, 12],
            triangulation='union_jack', bending=1e-4,
        ))
        self.assertEqual(cloth.triangulation, 'union_jack')
        self.assertAlmostEqual(cloth.areal_density, 0.12)
        self.assertAlmostEqual(cloth.bending, 1e-4)

    def test_refusals(self):
        base = dict(name='p', position=[0, 0, .75], size=[.2, .2], cells=[8, 8])
        bad = [
            ({**base, 'preset': 'silk'}, 'preset'),
            ({**base, 'gsm': 0}, 'gsm'),
            ({**base, 'triangulation': 'hex'}, 'triangulation'),
            ({**base, 'bending': 0., 'plastic_bending': dict(yield_angle=.13)}, 'positive bending'),
            ({**base, 'plastic_bending': dict(mode='stress')}, 'yield_stress'),
            ({**base, 'plastic_bending': dict(mode='strain', yield_stress=1e-3)}, 'only valid'),
            ({**base, 'creases': [dict(start=[.1, .1], end=[.1, .1])]}, 'distinct'),
            ({**base, 'back_color': [1., 0.]}, 'back_color'),
        ]
        for row, msg in bad:
            with self.subTest(msg=msg):
                with self.assertRaisesRegex(ValueError, msg):
                    ClothUipcConfig.from_dict(dict(cloths=[row]))

    def test_tool_fields_helper(self):
        from pathlib import Path
        cfg, report = uipc_cloths([dict(name='sheet', preset='paper_90gsm', position=[0, 0, .75], size=[.2, .2], cells=[16, 16])],
                                  Path('.'), dict(colliders=[dict(body='table/top', friction=1.5)], tolerance='tight'))
        self.assertEqual(cfg['cloths'][0]['triangulation'], 'alternating')
        self.assertEqual(report['backend'], 'uipc')
        self.assertEqual(report['particles'], 17 * 17)


class OrigamiGeometryAndCreaseProbeTests(unittest.TestCase):
    def test_triangulations_ccw_and_counts(self):
        for tri, exp_v, exp_f in (('default', 25, 32), ('alternating', 25, 32), ('union_jack', 41, 64)):
            with self.subTest(tri=tri):
                v, f = grid_surface((.2, .2), (4, 4), triangulation=tri)
                self.assertEqual((len(v), len(f)), (exp_v, exp_f))
                cross = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
                self.assertTrue(np.all(cross[:, 2] > 0))
                self.assertAlmostEqual(float(cross[:, 2].sum() * 0.5), 0.04, places=10)

    def test_scored_creases_select_aligned_edges_only(self):
        v, f = grid_surface((.2, .2), (10, 10), triangulation='alternating')
        hinges = hinge_topology(f)
        edge_topo = hinges[:, :2]
        sc = ScoredCrease(start=(.1, 0.), end=(.1, .2), width=.01, yield_angle=.04, stiffness_scale=.25)
        stiff, yld = apply_scored_creases(v[:, :2], edge_topo, 4.5e-5, .13, (sc,))
        modified = np.flatnonzero(stiff < 4.5e-5)
        self.assertEqual(len(modified), 10)  # exactly the 10 vertical edges along x = 0.1
        self.assertTrue(np.allclose(stiff[modified], 4.5e-5 * .25))
        self.assertTrue(np.allclose(yld[modified], .04))
        self.assertTrue(np.allclose(yld[stiff >= 4.5e-5], .13))

    def test_dihedral_valley_mountain_signs(self):
        v, f = grid_surface((.2, .2), (10, 10), triangulation='alternating')
        hinges = hinge_topology(f)
        self.assertTrue(np.allclose(dihedral_angles(v, hinges), 0., atol=1e-12))

        for target_deg in (90., 160., -90., -160.):
            folded = _fold_along_line(v, (.1, .1), (0., 1.), math.radians(target_deg), gap=0.)
            th = dihedral_angles(folded, hinges)
            peak = th[np.argmax(np.abs(th))]
            self.assertAlmostEqual(math.degrees(peak), target_deg, delta=1.0)

    def test_readout_flat_half_pleat_diagonal_and_quarter(self):
        # Flat sheet
        v, f = grid_surface((.2, .2), (16, 16), triangulation='alternating')
        hinges = hinge_topology(f)
        flat = sheet_readout(v, v[:, :2], v, f, hinges)
        self.assertEqual((flat['crease_count'], flat['layer_count'], flat['layer_count_max']), (0, 1, 1))
        self.assertAlmostEqual(flat['height_span_m'], 0., places=5)

        # Half fold (valley +170 deg along x = 0.10)
        half_v = _fold_along_line(v, (.1, .1), (0., 1.), math.radians(170.))
        half = sheet_readout(half_v, v[:, :2], v, f, hinges)
        self.assertEqual((half['valley_count'], half['mountain_count']), (1, 0))
        self.assertGreater(half['max_crease_angle_rad'], math.radians(160.))
        self.assertAlmostEqual(half['creases'][0]['rest_origin'][0], 0.10, delta=0.002)
        self.assertEqual(half['layer_count_max'], 2)

        # Valley + mountain pleat (valley at x=0.075, mountain at x=0.125)
        pleat_v = _fold_along_line(v, (.075, .1), (0., 1.), math.radians(120.), gap=0.)
        pleat_v = _fold_along_line(pleat_v, (.125, .1), (0., 1.), math.radians(-120.), gap=0.)
        # Ensure mountain fold bends only the right strip cleanly by folding in rest order:
        p2 = v.copy()
        # Bend x > 0.075 up by +110 deg, then bend x > 0.125 back down by -110 deg (Z-pleat!)
        p2 = _fold_along_line(v, (.075, .1), (0., 1.), math.radians(110.), gap=0.)
        # Pivot around moved line x=0.125
        m_mask = v[:, 0] > .125 + 1e-9
        piv = p2[np.argmin(np.abs(v[:, 0] - .125) + np.abs(v[:, 1] - .1))]
        c, s = math.cos(math.radians(+110.)), math.sin(math.radians(+110.))
        axis = np.array([0., 1., 0.])
        rel = p2[m_mask] - piv[None, :]
        p2[m_mask] = piv[None, :] + rel * c + np.cross(axis[None, :], rel) * s + (rel @ axis)[:, None] * axis[None, :] * (1 - c)
        pleat = sheet_readout(p2, v[:, :2], v, f, hinges)
        self.assertEqual((pleat['valley_count'], pleat['mountain_count']), (1, 1))

        # Diagonal 45 deg fold on union_jack grid
        vu, fu = grid_surface((.2, .2), (12, 12), triangulation='union_jack')
        hu = hinge_topology(fu)
        diag_v = _fold_along_line(vu, (.1, .1), (1., 1.), math.radians(165.))
        diag = sheet_readout(diag_v, vu[:, :2], vu, fu, hu)
        self.assertEqual(diag['valley_count'], 1)
        self.assertGreater(diag['max_crease_angle_rad'], math.radians(155.))
        self.assertEqual(diag['layer_count_max'], 2)

        # Quarter fold: Fold 1 along x=0.10 (+176 deg), then Fold 2 along y=0.10 (+176 deg) -> 4 layers!
        q1 = _fold_along_line(v, (.1, .1), (0., 1.), math.radians(176.), gap=0.0008)
        q2 = _fold_along_line(q1, (.1, .1), (1., 0.), math.radians(176.), gap=0.0020)
        quarter = sheet_readout(q2, v[:, :2], v, f, hinges)
        self.assertEqual(quarter['layer_count_max'], 4)
        self.assertGreaterEqual(quarter['crease_count'], 2)
        self.assertGreater(quarter['max_crease_angle_rad'], math.radians(160.))
        # Verify both x=0.10 and y=0.10 fold lines are detected with < 2 mm error
        origins = [c['rest_origin'] for c in quarter['creases']]
        dirs = [c['rest_direction'] for c in quarter['creases']]
        has_x = any(abs(d[1]) > 0.9 and abs(o[0] - 0.1) < 0.003 for o, d in zip(origins, dirs))
        has_y = any(abs(d[0]) > 0.9 and abs(o[1] - 0.1) < 0.003 for o, d in zip(origins, dirs))
        self.assertTrue(has_x and has_y, quarter['creases'])


class OrigamiGoalEvaluationTests(unittest.TestCase):
    def test_goals_bind_and_evaluate(self):
        cfg = SceneConfig.from_dict(dict(
            schema_version=1, bodies=[], solver='mujoco',
            cloth_uipc=dict(cloths=[dict(name='paper', preset='paper', position=[0, 0, .75], size=[.2, .2], cells=[16, 16])]),
        ))
        goal = Goal.parse(dict(kind='all', of=[
            dict(kind='crease_angle', subject='paper', other='valley', lower=2.1, upper=3.15),
            dict(kind='fold_line_error', subject='paper', points=[[.1, 0., 0.], [.1, .2, 0.]], frame='rest', other='valley', lower=0., upper=.005),
            dict(kind='sheet_layers', subject='paper', stat='max', lower=2, upper=2),
            dict(kind='sheet_flatness', subject='paper', stat='height', lower=0., upper=.015),
        ]))
        goal.bind(cfg)
        self.assertEqual(Goal.parse(goal.to_dict()), goal)

        bad_goal = Goal.parse(dict(kind='crease_angle', subject='missing', lower=1., upper=3.))
        self.assertTrue(bad_goal.check(cfg, joint_types=()))

        v, f = grid_surface((.2, .2), (16, 16), triangulation='alternating')
        hinges = hinge_topology(f)
        ev = GoalEvaluator(goal)
        flat_sample = dict(time_s=0., body_names=[], body_q=[], cloth_uipc=dict(sheets={'paper': sheet_readout(v, v[:, :2], v, f, hinges)}))
        self.assertFalse(ev(flat_sample).success)

        half_v = _fold_along_line(v, (.1, .1), (0., 1.), math.radians(172.), gap=0.0008)
        half_sample = dict(time_s=1., body_names=[], body_q=[], cloth_uipc=dict(sheets={'paper': sheet_readout(half_v, v[:, :2], v, f, hinges)}))
        verdict = ev(half_sample)
        self.assertTrue(verdict.success, verdict.metrics)


class TwoSidedEffectShellRenderTests(unittest.TestCase):
    def test_two_sided_effect_shell_offset_cpu(self):
        import warp as wp
        from ars.world.render.deformables import Surfaces

        v, f = grid_surface((.2, .2), (4, 4), triangulation='alternating')
        n = len(v)
        half = 0.00014
        desc = RenderScene(
            shapes=(), meshes={}, body_labels=(), world_count=1, device='cpu',
            effect_surfaces=(
                ('paper', 0, n, f.astype(np.int32), (.8, .15, .12)),
                ('paper:back', 0, n, np.ascontiguousarray(f[:, ::-1], dtype=np.int32), (.95, .93, .88)),
            ),
            effect_shells=(
                ('paper', v[:, :2], half),
                ('paper:back', v[:, :2], half),
            ),
        )
        surfaces = Surfaces(desc, 'cpu')
        self.assertEqual(surfaces.vertex_count, 2 * n)
        src_v = wp.array(v.astype(np.float32), dtype=wp.vec3, device='cpu')
        out_v = wp.zeros(2 * n, dtype=wp.vec3, device='cpu')
        surfaces.write(None, None, out_v, src_v)
        arr = out_v.numpy()
        # Front shifted +half along +Z, back shifted -half along +Z
        self.assertTrue(np.allclose(arr[:n, 2], +half, atol=1e-6))
        self.assertTrue(np.allclose(arr[n:, 2], -half, atol=1e-6))




class OrigamiStrictGoalAndLumpRejectionTests(unittest.TestCase):
    """Failing-lump test: saggy half-folds and crumpled quarter-lumps must FAIL strict fold goals while real folds PASS."""

    def _scene_cfg(self, size=0.20):
        return SceneConfig.from_dict(dict(
            schema_version=1, bodies=[], solver='mujoco',
            cloth_uipc=dict(cloths=[dict(name='paper', preset='paper_90gsm', position=[0., 0., .75],
                                         size=[size, size], cells=[30, 30])]),
        ))

    def _eval(self, cfg, goal_raw, verts, rest_uv, rest_w, faces, hinges):
        g = Goal.parse(goal_raw)
        g.bind(cfg)
        snap = dict(time_s=1., body_names=[], body_q=[],
                    cloth_uipc=dict(sheets={'paper': sheet_readout(verts, rest_uv, rest_w, faces, hinges)}))
        return GoalEvaluator(g)(snap), snap['cloth_uipc']['sheets']['paper']

    def test_paper_vs_cardstock_calibrated_stiffness(self):
        p80 = PAPER_PRESETS['paper_80gsm']
        p90 = PAPER_PRESETS['paper_90gsm']
        cs = PAPER_PRESETS['cardstock']
        # Cardstock (220 gsm) is ~10x stiffer in bending than 80 gsm copy paper (D ~ t^3).
        self.assertGreater(p90['bending'], p80['bending'])
        self.assertGreater(cs['bending'], 8.0 * p80['bending'])
        self.assertGreater(cs['stretch_stiffness'], 2.0 * p80['stretch_stiffness'])

    def test_strict_goal_leaves_roundtrip_and_refusals(self):
        cfg = self._scene_cfg()
        for raw in (
            dict(kind='fold_alignment', subject='paper', points=[[.1, 0., 0.], [.1, .2, 0.]], stat='max', lower=0., upper=.015),
            dict(kind='fold_alignment', subject='paper', points=[[.1, 0., 0.], [.1, .2, 0.]], stat='mean', lower=0., upper=.010),
            dict(kind='fold_line_error', subject='paper', points=[[.1, 0., 0.], [.1, .2, 0.]], stat='straightness', lower=0., upper=.008),
            dict(kind='sheet_flatness', subject='paper', stat='panel', lower=0., upper=.012),
            dict(kind='sheet_flatness', subject='paper', stat='panel_rms', lower=0., upper=.005),
            dict(kind='sheet_outline', subject='paper', stat='rectangularity', lower=.88, upper=1.),
            dict(kind='sheet_outline', subject='paper', stat='extent', index=0, lower=.18, upper=.22),
            dict(kind='sheet_outline', subject='paper', stat='extent', index=1, lower=.08, upper=.12),
            dict(kind='sheet_outline', subject='paper', stat='aspect', lower=1.8, upper=2.2),
            dict(kind='sheet_outline', subject='paper', stat='coverage', lower=.44, upper=.56),
        ):
            g = Goal.parse(raw)
            g.bind(cfg)
            self.assertEqual(Goal.parse(g.to_dict()), g)
        with self.assertRaisesRegex(ValueError, 'extent'):
            Goal.parse(dict(kind='sheet_outline', subject='paper', stat='rectangularity', index=0, lower=.8, upper=1.))

    def test_saggy_half_fold_and_crumpled_lump_fail_while_real_folds_pass(self):
        import runpy
        scene = Path(__file__).resolve().parents[2] / 'examples/soft-goods/origami/scene.py'
        fold_goals = runpy.run_path(str(scene))['fold_goals']

        size = 0.20
        cfg = self._scene_cfg(size)
        goals = fold_goals(size=size)
        v, f = grid_surface((size, size), (30, 30), triangulation='alternating')
        uv = v[:, :2].copy()
        hinges = hinge_topology(f)

        # 1. Real flat aligned half fold PASSES strict fold1 goal
        half = _fold_along_line(v, (.10, .10), (0., 1.), math.radians(177.), gap=0.0008)
        verdict_h, sh_h = self._eval(cfg, goals['fold1'], half, uv, v, f, hinges)
        self.assertTrue(verdict_h.success, (verdict_h.metrics, sh_h['outline_extents_m'], sh_h['panel_flatness_m']))

        # 2. Saggy, skewed, curled cloth-like half fold FAILS strict fold1 (even though angle > 170 deg and layers_max == 2!)
        saggy = _fold_along_line(v, (.114, .10), (.18, .98), math.radians(176.), gap=0.0008)
        flap = uv[:, 0] > .114
        # Add realistic cloth-like upward curl & wave on the folded flap (~38 mm tall)
        saggy[flap, 2] += 0.038 * ((uv[flap, 0] - .114) / .086) ** 2 + 0.012 * np.sin(25. * uv[flap, 1])
        verdict_sag, sh_sag = self._eval(cfg, goals['fold1'], saggy, uv, v, f, hinges)
        self.assertFalse(verdict_sag.success, verdict_sag.metrics)
        # Confirm it specifically failed alignment, panel flatness, height flatness, and line error!
        self.assertGreater(sh_sag['panel_flatness_m'], 0.015)
        self.assertGreater(sh_sag['height_span_m'], 0.025)
        self.assertFalse(verdict_sag.metrics['goal.1'])  # fold_line_error
        self.assertFalse(verdict_sag.metrics['goal.2'])  # fold_alignment
        self.assertFalse(verdict_sag.metrics['goal.3'])  # panel flatness
        self.assertFalse(verdict_sag.metrics['goal.4'])  # height flatness

        # 3. Real flat aligned quarter fold PASSES strict fold2 goal
        q1 = _fold_along_line(v, (.10, .10), (0., 1.), math.radians(177.), gap=0.0008)
        quarter = _fold_along_line(q1, (.10, .10), (1., 0.), math.radians(177.), gap=0.0020)
        verdict_q, sh_q = self._eval(cfg, goals['fold2'], quarter, uv, v, f, hinges)
        self.assertTrue(verdict_q.success, (verdict_q.metrics, sh_q['outline_extents_m'], sh_q['panel_flatness_m']))

        # 3b. Half-width partial crease (only u < 0.10 folded along v = 0.10) MUST FAIL strict fold2
        partial = q1.copy()
        p_mask = (uv[:, 0] < .10 - 1e-9) & (uv[:, 1] > .10 + 1e-9)
        piv_p = np.array([.05, .10, float(q1[p_mask, 2].mean())])
        ax_p = np.array([1., 0., 0.])
        ca, sa = math.cos(math.radians(177.)), math.sin(math.radians(177.))
        rp = partial[p_mask] - piv_p[None, :]
        partial[p_mask] = piv_p[None, :] + rp * ca + np.cross(ax_p[None, :], rp) * sa + (rp @ ax_p)[:, None] * ax_p[None, :] * (1. - ca)
        verdict_part, _ = self._eval(cfg, goals['fold2'], partial, uv, v, f, hinges)
        self.assertFalse(verdict_part.success, verdict_part.metrics)
        self.assertEqual(verdict_part.metrics['goal.1.value'], 0.0)

        # 4. Crumpled quarter lump (mimics Round-1 fold2_quarter_persist: >165 deg creases + 4-layer patch, 70 mm tall wad)
        #    MUST FAIL strict fold2 goal!
        lump = quarter.copy()
        # Skew the top layer + add large multi-wavelength 3D crumpling (~65 mm tall wad, misaligned corners)
        rng = np.random.default_rng(7)
        top_q = (uv[:, 0] > .10) & (uv[:, 1] > .10)
        lump[top_q, 0] += 0.035
        lump[top_q, 1] -= 0.030
        lump[:, 2] += 0.035 * (1.0 + np.sin(32. * uv[:, 0] + 18. * uv[:, 1]) * np.cos(24. * uv[:, 1]))
        lump[:, 0] += 0.014 * np.sin(28. * uv[:, 1])
        lump[:, 2] += rng.normal(0., 0.003, size=len(lump))
        verdict_lump, sh_lump = self._eval(cfg, goals['fold2'], lump, uv, v, f, hinges)
        self.assertFalse(verdict_lump.success, verdict_lump.metrics)
        self.assertGreater(sh_lump['height_span_m'], 0.040)
        self.assertGreater(sh_lump['panel_flatness_m'], 0.025)
        self.assertFalse(verdict_lump.metrics['goal.4'])  # fold_alignment x
        self.assertFalse(verdict_lump.metrics['goal.6'])  # panel flatness
        self.assertFalse(verdict_lump.metrics['goal.7'])  # height flatness

        # 5. Real flat aligned valley + mountain Z-fold (1/3 valley, 2/3 mountain, 3 layers) PASSES strict zfold goal!
        t1, t2 = size / 3.0, 2.0 * size / 3.0
        # Step 1: valley fold (+177 deg) along u = t1 -> lifts u > t1 over onto u < t1
        z1 = _fold_along_line(v, (t1, .10), (0., -1.), math.radians(177.), gap=0.0008)
        # Step 2: mountain fold (-177 deg in rest normal -> opposite rotation around world x=0, which is u=t2!)
        z2 = z1.copy()
        m_mask = uv[:, 0] > t2 + 1e-9
        piv = np.array([float(z1[np.argmin(np.abs(uv[:, 0] - t2)), 0]), .10, float(z1[m_mask, 2].mean())])
        axis = np.array([0., 1., 0.])
        ang = math.radians(-177.)
        c_a, s_a = math.cos(ang), math.sin(ang)
        rel = z2[m_mask] - piv[None, :]
        z2[m_mask] = piv[None, :] + rel * c_a + np.cross(axis[None, :], rel) * s_a + (rel @ axis)[:, None] * axis[None, :] * (1. - c_a)
        z2[m_mask, 2] += 0.0016
        verdict_z, sh_z = self._eval(cfg, goals['zfold'], z2, uv, v, f, hinges)
        self.assertTrue(verdict_z.success, (verdict_z.metrics, sh_z['creases'], sh_z['outline_extents_m'], sh_z['layer_count']))


if __name__ == '__main__':
    unittest.main()
