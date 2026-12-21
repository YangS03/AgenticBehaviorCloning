"""Unit tests for adhered films: neutral CZM contract, film geometry, contracts, goals, tool, and PHY-07 anti-lid check."""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from ars.base.contracts.physics.cohesive import CohesiveSeam, CohesiveZone
from ars.world.physics.effects.uipc.cohesive import CohesiveState
from ars.base.contracts.scene.behavior import BehaviorConstraint, ObjectBehavior, StateVariable
from ars.base.contracts.scene.cloth_uipc import (
    FILM_METRICS,
    FILM_PRESETS,
    ClothUipcConfig,
    FilmTab,
    FilmTearLine,
    UipcFilm,
    UipcSoftSubstrate,
)
from ars.base.contracts.scene.config import SceneConfig
from ars.base.tasks.definition import Goal
from ars.base.tasks.goals import GoalEvaluator
from ars.world.physics.effects.uipc.film_mesh import build_film_mesh, build_soft_substrate_mesh


class CohesiveContractTest(unittest.TestCase):
    def test_bilinear_damage_monotonic_and_angle_dependent(self):
        zone = CohesiveZone(gc=6.0, sigma_max=4500.0, mode_mix_ratio=2.0)
        anchors = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]])
        normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        areas = np.array([1e-4, 1e-4])
        bonded = np.array([True, True])
        st = CohesiveState(zone, anchors, normals, areas, bonded)

        # Pure normal opening of delta_0 * 1.5 damages vertex 0 more than identical tangential slip on vertex 1
        # because mode_mix_ratio = 2.0 halves the effective shear opening.
        d_probe = zone.delta_0 * 1.5
        pos = anchors.copy()
        pos[0, 2] += d_probe
        pos[1, 0] += d_probe
        _, k_eff, forces, _ = st.step(pos)
        self.assertGreater(st.damage[0], st.damage[1])
        self.assertGreater(k_eff[1], k_eff[0])
        self.assertGreater(float(np.linalg.norm(forces[0])), 0.0)

        # Pulling past delta_f detaches irreversibly; returning toward anchor without readhesion keeps D=1.
        pos[0, 2] = zone.delta_f * 1.5
        st.step(pos)
        self.assertGreaterEqual(st.damage[0], 0.99)
        self.assertAlmostEqual(st.metrics()['peeled_fraction'], 0.5, places=4)
        pos[0, 2] = 0.0
        _, k_eff2, _, _ = st.step(pos)
        self.assertEqual(k_eff2[0], 0.0)

    def test_reversible_readhesion(self):
        zone = CohesiveZone(gc=4.0, sigma_max=3000.0, readhesion_ratio=0.65, readhesion_gap_m=0.002)
        anchors = np.array([[0.0, 0.0, 0.0]])
        normals = np.array([[0.0, 0.0, 1.0]])
        areas = np.array([2e-4])
        st = CohesiveState(zone, anchors, normals, areas, np.array([True]))
        # Peel off completely.
        st.step(np.array([[0.0, 0.0, zone.delta_f * 1.5]]))
        self.assertEqual(st.metrics()['film_detached'], 1.0)
        self.assertEqual(st.metrics()['readhered_area'], 0.0)
        # Press back within gap -> partial re-adhesion restores 65% bond strength.
        _, k_eff, _, _ = st.step(np.array([[0.0, 0.0, 0.0005]]))
        self.assertAlmostEqual(st.damage[0], 0.35, places=6)
        self.assertGreater(k_eff[0], 0.0)
        self.assertAlmostEqual(st.metrics()['readhered_fraction'], 1.0, places=4)
        self.assertAlmostEqual(st.metrics()['readhered_area'], 2e-4, places=7)

    def test_seam_completing_square_and_tearing(self):
        zone = CohesiveZone(gc=10.0, sigma_max=8000.0)
        seam = CohesiveSeam(gc=2.0, sigma_max=2000.0, thickness_m=5e-4)
        anchors = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        areas = np.array([1e-4, 1e-4])
        bonded = np.array([False, True])
        st = CohesiveState(zone, anchors, normals, areas, bonded,
                           seam=seam, seam_pairs=np.array([[0, 1]]), seam_lengths=np.array([0.01]))
        # Small separation keeps seam intact and pulls vertex 0 toward vertex 1.
        pos = np.array([[0.0, 0.0, seam.delta_0 * 0.5], [0.0, 0.0, 0.0]])
        aim, k_eff, _, _ = st.step(pos)
        self.assertGreater(k_eff[0], 0.0)
        np.testing.assert_allclose(aim[0], pos[1], atol=1e-9)
        self.assertEqual(st.metrics()['film_torn'], 0.0)
        # Large separation tears seam completely.
        st.step(np.array([[0.0, 0.0, seam.delta_f * 1.5], [0.0, 0.0, 0.0]]))
        self.assertEqual(st.metrics()['film_torn'], 1.0)
        self.assertAlmostEqual(st.metrics()['torn_fraction'], 1.0, places=5)
        # Checkpoint array round-trip + reset.
        saved = st.state_arrays()
        st.reset()
        self.assertEqual(st.metrics()['film_torn'], 0.0)
        st.restore_arrays(saved)
        self.assertEqual(st.metrics()['film_torn'], 1.0)


class FilmContractAndMeshTest(unittest.TestCase):
    def test_presets_and_behavior_coexistence_round_trip(self):
        for preset in ('foil', 'pe_cling', 'pet_protector'):
            self.assertIn(preset, FILM_PRESETS)
        raw = dict(
            schema_version=1, bodies=[], solver='mujoco',
            behavior=ObjectBehavior(
                state=(StateVariable('cut_count', 0.0),),
                constraints=(BehaviorConstraint(id='c1', type='weld', body1='world', body2='box/b'),),
            ).to_dict(),
            cloth_uipc=dict(
                films=[dict(
                    name='tub_film', host_body='world', position=[0.0, 0.0, 0.8],
                    shape='rectangle', size=[0.14, 0.17], cells=[8, 10], material='pe_cling',
                    adhesion_zone='rim', rim_width=0.015, anchor_edge='-x',
                    tab=dict(side='+x', length=0.025, width=0.03, lift_angle_deg=15.0),
                )],
                soft_substrates=[dict(name='pad', position=[0.0, 0.0, 0.02], size=[0.1, 0.1, 0.04], cells=[4, 4, 2])],
                colliders=[],
            ),
        )
        cfg = SceneConfig.from_dict(raw)
        self.assertIsInstance(cfg.cloth_uipc, ClothUipcConfig)
        self.assertEqual(len(cfg.cloth_uipc.films), 1)
        self.assertEqual(cfg.cloth_uipc.films[0].resolved()['plastic_bending'], False)
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))), cfg)

    def test_film_meshes_and_soft_substrate(self):
        rect = UipcFilm(name='r', host_body='world', position=(0, 0, 0.5), shape='rectangle', size=(0.12, 0.08),
                        cells=(8, 6), material='pe_cling', adhesion_zone='rim', rim_width=0.015, anchor_edge='-x',
                        tab=FilmTab(side='+x', length=0.02, width=0.03, lift_angle_deg=20.0))
        fm = build_film_mesh(rect, default_clearance=0.001)
        self.assertEqual(len(fm.pieces), 1)
        self.assertTrue(np.any(fm.tab_mask))
        self.assertTrue(np.any(fm.bonded_mask))
        self.assertTrue(np.any(fm.anchor_mask))
        self.assertFalse(np.any(fm.tab_mask & fm.bonded_mask))
        self.assertGreater(float(fm.vertices[fm.tab_mask, 2].max()), 0.502)

        disk = UipcFilm(name='d', host_body='world', position=(0, 0, 0.5), shape='disk', radius=0.035,
                        cells=(6, 18), material='foil', adhesion_zone='rim', rim_width=0.010,
                        tab=FilmTab(side='+x', length=0.02, width=0.02),
                        tear_line=FilmTearLine(kind='rim', gc=4.0, sigma_max=3000.0, offset_m=0.009))
        fd = build_film_mesh(disk)
        self.assertEqual(len(fd.pieces), 2)
        self.assertGreater(len(fd.seam_pairs), 6)
        # Coincident 0.000 mm initial seam gap.
        gaps = np.linalg.norm(fd.vertices[fd.seam_pairs[:, 0]] - fd.vertices[fd.seam_pairs[:, 1]], axis=1)
        self.assertLess(float(gaps.max()), 1e-12)

        poly = UipcFilm(name='p', host_body='world', position=(0, 0, 0.5), shape='polygon',
                        outline=((-0.04, -0.03), (0.04, -0.03), (0.05, 0.03), (-0.03, 0.04)), cells=(6, 6))
        fp = build_film_mesh(poly)
        self.assertGreater(len(fp.faces), 4)

        sub = UipcSoftSubstrate(name='pad', position=(0, 0, 0.02), size=(0.08, 0.06, 0.04), cells=(3, 3, 2))
        sv, st, sf, sb = build_soft_substrate_mesh(sub)
        self.assertGreater(len(st), 40)
        self.assertGreater(len(sf), 10)
        self.assertGreater(len(sb), 4)

    def test_film_state_goal_parse_check_and_eval(self):
        scene = SceneConfig.from_dict(dict(
            schema_version=1, bodies=[], solver='mujoco',
            cloth_uipc=dict(films=[dict(name='seal', host_body='world', position=[0, 0, 0.5],
                                        shape='disk', radius=0.03, cells=[4, 12], material='foil')]),
        ))
        for metric in FILM_METRICS:
            g = Goal.parse({'kind': 'film_state', 'subject': 'seal', 'metric': metric, 'lower': 0.5, 'upper': 1.0})
            self.assertEqual(g.check(scene, joint_types=[]), [])
            self.assertEqual(Goal.parse(g.to_dict()), g)
        bad = Goal.parse({'kind': 'film_state', 'subject': 'missing', 'metric': 'peeled_fraction', 'lower': 0.5, 'upper': 1.0})
        self.assertTrue(bad.check(scene, joint_types=[]))
        ev = GoalEvaluator(Goal.parse({'kind': 'film_state', 'subject': 'seal', 'metric': 'peeled_fraction', 'lower': 0.7, 'upper': 1.0}))
        self.assertFalse(ev({'time_s': 0.0, 'film_state': {'seal': {'peeled_fraction': 0.2}}}).success)
        self.assertTrue(ev({'time_s': 1.0, 'film_state': {'seal': {'peeled_fraction': 0.85}}}).success)


class FilmToolAndAntiLidCheckTest(unittest.TestCase):
    def test_tool_node_and_tier(self):
        from ars.front.agent_terminal.backend import tags
        from ars.front.agent_terminal.tools.core import TOOL_NODES, ArsTools
        self.assertEqual(TOOL_NODES['ars_scene_set_films'], '3.2.1.7')
        for tier in (1, 2, 3):
            names = {t['name'] for t in ArsTools.catalogue(tags.access(tier))}
            self.assertEqual('ars_scene_set_films' in names, tier == 1)

    def test_phy07_flags_pi1b_style_rigid_film_lid(self):
        from ars.agent_workflows_verified.checks.ars import _deformation
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tub_dir = root / 'mushroom_tub'
            tub_dir.mkdir()
            # Replicate the exact PI1b rigid lid surrogate: thin foil box + tab + freejoint + tub_seal weld.
            xml = tub_dir / 'mushroom_tub.xml'
            xml.write_text("""<mujoco model="mushroom_tub"><worldbody>
              <body name="mushroom_tub" pos="0 0 0"><geom name="tray" type="box" size="0.07 0.08 0.038"/></body>
              <body name="film" pos="0 0 0.078"><freejoint name="film_free"/>
                <geom name="contact_foil" type="box" size="0.068 0.082 0.0005"/>
                <geom name="contact_tab" type="box" size="0.015 0.012 0.0005"/>
              </body>
            </worldbody></mujoco>""", encoding='utf-8')
            # Even if the builder sets deformation.visible = False, PHY-07 must fail!
            obj = SimpleNamespace(
                name='mushroom_tub', xml=xml,
                sidecar={'deformation': {'visible': False, 'level': 'observed', 'cue': 'pretended rigid'}},
            )
            from ars.agent_workflows_verified.rubric.loader import Rubric
            limits = Rubric().thresholds  # PHY-07 thin-part geometry (thresholds.json)
            ctx = SimpleNamespace(
                objects=[obj], th=lambda item, key: limits[item][key],
                ws=SimpleNamespace(root=root),
                scene={'behavior': {'constraints': [{'id': 'tub_seal', 'type': 'weld',
                                                     'body1': 'mushroom_tub/mushroom_tub', 'body2': 'mushroom_tub/film'}]}},
            )
            verdicts = _deformation(ctx)
            self.assertEqual(len(verdicts), 1)
            self.assertEqual(verdicts[0]['verdict'], 'fail')
            self.assertIn('ars_scene_set_films', verdicts[0]['reason'])

            # Once the film is properly authored in cloth_uipc.films on that host (and rigid film body removed), passes!
            xml_clean = tub_dir / 'clean.xml'
            xml_clean.write_text("""<mujoco model="mushroom_tub"><worldbody>
              <body name="mushroom_tub" pos="0 0 0"><geom name="tray" type="box" size="0.07 0.08 0.038"/></body>
            </worldbody></mujoco>""", encoding='utf-8')
            obj_clean = SimpleNamespace(
                name='mushroom_tub', xml=xml_clean,
                sidecar={'deformation': {'visible': False, 'level': 'observed', 'cue': 'rigid tub; film in cloth_uipc'}},
            )
            ctx_clean = SimpleNamespace(
                objects=[obj_clean], ws=SimpleNamespace(root=root), th=ctx.th,
                scene={'cloth_uipc': {'films': [{'name': 'tub_film', 'host_body': 'mushroom_tub/mushroom_tub'}]}},
            )
            v_clean = _deformation(ctx_clean)
            self.assertEqual(v_clean[0]['verdict'], 'pass')




    def test_double_sided_and_uvs(self):
        import math
        from ars.base.contracts.scene.cloth_uipc import FilmTab, UipcFilm
        from ars.world.physics.effects.uipc.film_mesh import build_film_mesh
        pts = []
        half, r = 0.044, 0.010
        c = half - r
        for cx, cy, a0 in [(c, c, 0.0), (-c, c, 0.5 * math.pi), (-c, -c, math.pi), (c, -c, 1.5 * math.pi)]:
            for k in range(5):
                ang = a0 + 0.5 * math.pi * k / 4
                pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
        film = UipcFilm(
            name='yogurt_seal', host_body='cup/part0', position=(0.0, 0.0, 0.5),
            shape='polygon', outline=tuple(pts), cells=(10, 10),
            material='foil', adhesion_zone='rim', rim_width=0.010,
            tab=FilmTab(side='+x', length=0.025, width=0.028, lift_angle_deg=20.0),
            color=(1.0, 1.0, 1.0), back_color=(0.85, 0.87, 0.90), double_sided=True,
        )
        mesh = build_film_mesh(film)
        self.assertEqual(mesh.uvs.shape, (len(mesh.vertices), 2))
        self.assertGreaterEqual(float(mesh.uvs.min()), 0.0)
        self.assertLessEqual(float(mesh.uvs.max()), 1.0)
        self.assertTrue(film.double_sided)
        self.assertEqual(film.back_color, (0.85, 0.87, 0.90))
        # Rim-only adhesion leaves center vertices unbonded and tab unbonded
        self.assertFalse(bool(mesh.bonded_mask[mesh.tab_mask].any()))
        self.assertGreater(int((~mesh.bonded_mask & ~mesh.tab_mask).sum()), 10)
        self.assertGreater(int(mesh.bonded_mask.sum()), 10)


if __name__ == '__main__':
    unittest.main()
