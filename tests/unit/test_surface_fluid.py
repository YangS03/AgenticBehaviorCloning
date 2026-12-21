"""Unit tests for 2D container free-surface advection layers (surface_fluids), milk PBF material, pattern metrics,
surface_pattern Goals, ars_scene_set_liquids, and CPU compile/reset/checkpoint round-trip."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

import numpy as np

from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.particles import ParticleEntity, ParticleFill, ParticleOptions, SurfaceFluid
from ars.base.tasks.definition import Goal, GoalReferenceError
from ars.base.tasks.goals import GoalEvaluator
from ars.front.agent_terminal.tools.physics_fields import PhysicsFieldTools
from ars.world.physics.core.particles.registry import material
from ars.world.physics.effects.common.surface_fluid.effect import (
    ROLE_BASE, ROLE_NONE, ROLE_SURFACE, build_disk_topology, pattern_metrics, resolve_span_roles, shade_surface_rgb,
)
from ars.world.physics.core.particles.surface import is_surface_splat
from ars.base.contracts.render.scene import surface_material, particle_render_style
from ars.world.scene.compiler import compile_scene


def _box_cup(name, pos):
    x, y, z = pos
    w = 0.006
    return [
        dict(name=f'{name}_floor', shape='box', size=[0.072, 0.072, w], position=[x, y, z - w / 2], fixed=True),
        dict(name=f'{name}_l', shape='box', size=[w, 0.072, 0.06], position=[x - 0.033, y, z + 0.03], fixed=True),
        dict(name=f'{name}_r', shape='box', size=[w, 0.072, 0.06], position=[x + 0.033, y, z + 0.03], fixed=True),
        dict(name=f'{name}_b', shape='box', size=[0.060, w, 0.06], position=[x, y + 0.033, z + 0.03], fixed=True),
        dict(name=f'{name}_f', shape='box', size=[0.060, w, 0.06], position=[x, y - 0.033, z + 0.03], fixed=True),
    ]


class SurfaceFluidUnitTest(unittest.TestCase):
    def test_contract_and_roundtrip(self):
        raw = dict(
            schema_version=1, solver='mujoco', bodies=[],
            particles=[dict(name='milk', material='milk', fill=dict(container='pitcher', volume_ml=120), spacing_m=0.003)],
            particle_options=dict(
                containers=['cup'], coupling='two_way',
                surface_fluids=[dict(name='latte', container='cup', initial_ml=60.0, vel_n=64, dye_n=128)],
            ),
        )
        cfg = SceneConfig.from_dict(raw)
        sf = cfg.particle_options.surface_fluids[0]
        self.assertIsInstance(sf, SurfaceFluid)
        self.assertEqual((sf.name, sf.container, sf.initial_ml, sf.vel_n, sf.dye_n), ('latte', 'cup', 60.0, 64, 128))
        import json
        d = json.loads(json.dumps(cfg.to_dict()))
        d.setdefault('bodies', [])
        cfg2 = SceneConfig.from_dict(d)
        self.assertEqual(cfg2.particle_options.surface_fluids, cfg.particle_options.surface_fluids)

        # Reject duplicate names/containers and out-of-range grid sizes.
        with self.assertRaises(ValueError):
            SurfaceFluid(name='bad', container='cup', vel_n=4)
        with self.assertRaises(ValueError):
            ParticleOptions(surface_fluids=(SurfaceFluid('a', 'cup'), SurfaceFluid('a', 'mug')))
        with self.assertRaises(ValueError):
            ParticleOptions(surface_fluids=(SurfaceFluid('a', 'cup'), SurfaceFluid('b', 'cup')))

    def test_milk_material_and_surface_render(self):
        milk = material('milk')
        self.assertEqual((milk.name, milk.solver, milk.phase), ('milk', 'pbf', 'liquid'))
        self.assertTrue(is_surface_splat(('milk', 0, 100, 0.0024, milk.color, particle_render_style(milk.phase, opaque=True))))
        mat = surface_material('opaque_liquid', milk.color, refractive=True)
        self.assertNotIn('transmission', mat)
        self.assertAlmostEqual(mat['roughness'], 0.14)

    def test_pattern_metrics_discrimination(self):
        n = 128
        y, x = np.mgrid[0:n, 0:n]
        u = (x + 0.5) / n * 2.0 - 1.0
        v = (y + 0.5) / n * 2.0 - 1.0
        disk = (u * u + v * v) <= 0.92

        # Empty/submerged cup: zero foam -> zero symmetry/heart/tulip
        empty = np.zeros((n, n), dtype=np.float32)
        m_empty = pattern_metrics(empty, 0.04)
        self.assertEqual((m_empty['coverage'], m_empty['symmetry'], m_empty['heart_iou'], m_empty['lobe_count']),
                         (0.0, 0.0, 0.0, 0))

        # Crisp parametric heart (rotated 90 deg to test orientation invariance)
        hx, hy = u / 0.55, -v / 0.55
        heart = ((((hx * hx + hy * hy - 1.0) ** 3 - hx * hx * (hy ** 3)) <= 0.0) & disk).astype(np.float32)
        m_heart = pattern_metrics(heart, 0.04)
        self.assertGreater(m_heart['heart_iou'], 0.90)
        self.assertGreater(m_heart['symmetry'], 0.95)
        self.assertEqual(m_heart['lobe_count'], 1)

        # 3-tier stacked tulip with crema gaps
        bands = ((((u + 0.45) ** 2 / 0.015 + v ** 2 / 0.16) <= 1.0)
                 | (((u) ** 2 / 0.015 + v ** 2 / 0.12) <= 1.0)
                 | (((u - 0.40) ** 2 / 0.015 + v ** 2 / 0.07) <= 1.0)) & disk
        m_tulip = pattern_metrics(bands.astype(np.float32), 0.04)
        self.assertGreaterEqual(m_tulip['lobe_count'], 3)

        # Shade RGB output shape/dtype and disk topology sanity
        rgb = shade_surface_rgb(heart, np.ones_like(heart), SurfaceFluid('latte', 'cup'))
        self.assertEqual(rgb.shape, (n, n, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        xy, uv, tris = build_disk_topology()
        self.assertEqual(xy.shape[0], uv.shape[0])
        self.assertGreater(len(tris), 100)

    def test_surface_pattern_and_spill_goals(self):
        cfg = SceneConfig.from_dict(dict(
            schema_version=1, solver='mujoco', bodies=[],
            particles=[dict(name='milk', material='milk', fill=dict(container='pitcher', volume_ml=120))],
            particle_options=dict(
                containers=['cup'],
                surface_fluids=[dict(name='latte', container='cup', initial_ml=60.0)],
            ),
        ))
        g = Goal.parse(dict(kind='all', of=[
            dict(kind='surface_pattern', subject='latte', metric='heart_iou', lower=0.6, upper=1.0),
            dict(kind='surface_pattern', subject='latte', metric='volume_ml', lower=180.0, upper=200.0),
            dict(kind='liquid_volume', subject='milk', container='spilled', lower=0.0, upper=2.0),
        ]))
        self.assertEqual(g.check(cfg, joint_types=[]), [])
        self.assertEqual(Goal.parse(g.to_dict()), g)

        # Bad subject or bad metric rejected
        bad_subj = Goal.parse(dict(kind='surface_pattern', subject='tea', metric='heart_iou', lower=0.5, upper=1.0))
        with self.assertRaises(GoalReferenceError):
            bad_subj.bind(cfg)
        with self.assertRaises(ValueError):
            Goal.parse(dict(kind='surface_pattern', subject='latte', metric='nonexistent', lower=0.0, upper=1.0))

        ev = GoalEvaluator(g)
        pass_snap = dict(
            time_s=1.0,
            surface_fluids={'latte': {'heart_iou': 0.72, 'volume_ml': 185.0}},
            particle_regions={'milk': {'volumes_ml': {'cup': 125.0, 'spilled': 0.5}}},
        )
        fail_snap = dict(
            time_s=2.0,
            surface_fluids={'latte': {'heart_iou': 0.40, 'volume_ml': 185.0}},
            particle_regions={'milk': {'volumes_ml': {'cup': 125.0, 'spilled': 3.5}}},
        )
        self.assertTrue(ev(pass_snap).success)
        self.assertFalse(ev(fail_snap).success)

    def test_cpu_compile_step_reset_and_checkpoint_arrays(self):
        self._cpu_scene(surface=True)

    def test_checkpoint_without_surface_fluid(self):
        self._cpu_scene(surface=False)

    def _cpu_scene(self, surface):
        # Compact CPU scene: fixed box cavity with 2D surface fluid + milk particles falling into it (surface=False:
        # the same pour as plain water with no surface layer).
        bodies = [
            dict(name='cup', shape='box', size=[0.072, 0.072, 0.006], position=[0.0, 0.0, 0.003], fixed=True),
        ]
        # Use an MJCF robot pack with an enclosed cavity so build_cavity works on CPU.
        xml = '''<mujoco model="sf_cpu">
  <compiler angle="radian" fusestatic="false"/>
  <default><geom type="box" density="950"/></default>
  <worldbody>
    <body name="cup" pos="0 0 0.005">
      <geom name="f" pos="0 0 -0.003" size="0.036 0.036 0.003"/>
      <geom name="l" pos="-0.033 0 0.03" size="0.003 0.036 0.03"/>
      <geom name="r" pos="0.033 0 0.03" size="0.003 0.036 0.03"/>
      <geom name="b" pos="0 0.033 0.03" size="0.030 0.003 0.03"/>
      <geom name="fr" pos="0 -0.033 0.03" size="0.030 0.003 0.03"/>
    </body>
    <body name="post" pos="0.2 0 0.05">
      <joint name="j" type="slide" axis="0 0 1"/>
      <geom name="p" size="0.01 0.01 0.01"/>
    </body>
  </worldbody>
  <actuator><position name="a" joint="j" kp="10" ctrlrange="-0.05 0.05"/></actuator>
  <keyframe><key name="home" qpos="0"/></keyframe>
</mujoco>'''
        import hashlib, json
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            (td / 'rig').mkdir()
            (td / 'rig' / 'model.xml').write_text(xml, encoding='utf-8')
            sem = b'{"home":"home"}\n'
            (td / 'semantics.json').write_bytes(sem)
            man = json.dumps(dict(schema_version=2, id='sf_cpu', source='agent', entry='rig/model.xml',
                                  semantics='semantics.json', semantics_sha256=hashlib.sha256(sem).hexdigest(),
                                  overrides=[])).encode('utf-8')
            (td / 'manifest.json').write_bytes(man)
            from ars.base.project.loading import load_project
            scene_doc = dict(
                schema_version=1, solver='mujoco', bodies=[], control_hz=60, substeps=2,
                robots=[dict(name='rig', pack='manifest.json', source_root='.')],
                particles=[dict(name='milk', material='milk' if surface else 'water',
                                fill=dict(region=[[-0.012, -0.012, 0.035], [0.012, 0.012, 0.055]], volume_ml=5.0),
                                spacing_m=0.004)],
                particle_options=dict(
                    containers=['rig/cup'], coupling='two_way', min_rtf=0.01,
                    surface_fluids=[dict(name='latte', container='rig/cup', initial_ml=40.0,
                                         vel_n=32, dye_n=64, sor_iterations=10)] if surface else [],
                ),
            )
            (td / 'scene.json').write_text(json.dumps(scene_doc), encoding='utf-8')
            cfg = load_project(td / 'scene.json')[0]
            e = compile_scene(cfg, device='cpu', use_cuda_graph=False, cache=td / 'cache', checkpoints=False)
            try:
                from ars.world.physics.core.particles.checkpoint import ParticleSolverCheckpoint
                from ars.world.physics.effects.common.surface_fluid.effect import SurfaceFluidSystem
                provider = ParticleSolverCheckpoint(e)
                sources = provider.identity()['sources']
                names = {name for name, _ in provider.arrays()}
                if not surface:
                    self.assertFalse([k for k in sources if k.startswith('surface_fluid')], sources)
                    self.assertNotIn('surface_fluids', provider.identity())
                    self.assertNotIn('particle_solver.particle_flags', names)
                    return
                self.assertEqual(sources['surface_fluid.system'], SurfaceFluidSystem.sources()['system'])
                self.assertEqual(set(SurfaceFluidSystem.sources()), {'system', 'kernels', 'tilt'})
                self.assertIn('particle_solver.particle_flags', names)
                self.assertEqual(provider.identity()['surface_fluids'], [['latte', 'rig/cup', 32, 64]])
                snap0 = e.snapshot()
                self.assertAlmostEqual(snap0['surface_fluids']['latte']['volume_ml'], 40.0, places=1)
                self.assertLess(snap0['particle_loads']['rig/sf_cpu/worldbody/cup'][2], -0.35)
                e.step(18)
                snap1 = e.snapshot()
                # Falling milk particles are absorbed into the 2D surface fluid layer and raise volume_ml & foam!
                self.assertGreater(snap1['surface_fluids']['latte']['absorbed_ml'], 0.5)
                self.assertGreater(snap1['surface_fluids']['latte']['volume_ml'], 40.5)
                self.assertGreater(snap1['surface_fluids']['latte']['max_foam'], 0.05)
                self.assertEqual(snap1['run_health']['nonfinite'], 0)
                # Reset restores initial flags and 2D surface state cleanly.
                e.reset()
                snap_r = e.snapshot()
                self.assertAlmostEqual(snap_r['surface_fluids']['latte']['volume_ml'], 40.0, places=1)
                self.assertEqual(snap_r['surface_fluids']['latte']['max_foam'], 0.0)
            finally:
                e.close()

    def test_set_liquids_and_readout(self):
        import asyncio
        tools = PhysicsFieldTools()
        tools._repo = lambda: SimpleNamespace(scene=lambda: dict(particle_options=dict(coupling='two_way')))
        tools._scene_fields = AsyncMock(return_value={})
        row = dict(name='milk', material='milk', fill=dict(container='pitcher', volume_ml=140))
        sfs = [dict(name='latte', container='cup', initial_ml=60)]
        asyncio.run(tools.ars_scene_set_liquids([row], containers=['cup'], surface_fluids=sfs))
        fields = tools._scene_fields.call_args.args[1]
        self.assertEqual(fields['particle_options']['surface_fluids'], sfs)
        readout = PhysicsFieldTools.particle_readout(dict(surface_fluids={'latte': {'heart_iou': 0.71}}))
        self.assertEqual(readout['surface_fluids']['latte']['heart_iou'], 0.71)


    def test_pouring_vessel_collider_and_spout_detection(self):
        """Verify general pouring-vessel shell extraction, spout detection, collider generation,
        and SpoutExitTracker on both the latte pitcher and a synthetic jug with a -Y spout."""
        import math
        import trimesh
        from ars.world.assets.collision.vessel import detect_spout_geometry, extract_vessel_shell, pouring_vessel_collider
        from ars.world.physics.core.particles.vessel import SpoutExitTracker

        # 1. Synthetic tapered measuring jug with spout along -Y (-pi/2) + disconnected side handle
        segs, z_steps = 48, 12
        h, r_bot, r_top, wall = 0.090, 0.030, 0.036, 0.0028
        verts, faces = [], []
        def spout_off(t, ang):
            d = math.atan2(math.sin(ang + math.pi / 2.0), math.cos(ang + math.pi / 2.0))
            return 0.011 * math.exp(-0.5 * (d / 0.28) ** 2) * (t ** 2.2)
        def rim_z(ang):
            d = math.atan2(math.sin(ang + math.pi / 2.0), math.cos(ang + math.pi / 2.0))
            return 0.004 * math.exp(-0.5 * (d / 0.45) ** 2)
        c_out = len(verts); verts.append((0.0, 0.0, 0.0))
        out_rings, in_rings = [], []
        for iz in range(z_steps + 1):
            t = iz / z_steps
            ring = []
            for s in range(segs):
                a = 2.0 * math.pi * s / segs
                r = r_bot + (r_top - r_bot) * t + wall + spout_off(t, a)
                z = t * h + rim_z(a) * (t ** 2)
                ring.append(len(verts)); verts.append((r * math.cos(a), r * math.sin(a), z))
            out_rings.append(ring)
        for iz in range(z_steps, -1, -1):
            t = iz / z_steps
            ring = []
            for s in range(segs):
                a = 2.0 * math.pi * s / segs
                r = r_bot + (r_top - r_bot) * t + spout_off(t, a)
                z = max(0.003, t * h) + rim_z(a) * (t ** 2)
                ring.append(len(verts)); verts.append((r * math.cos(a), r * math.sin(a), z))
            in_rings.append(ring)
        c_in = len(verts); verts.append((0.0, 0.0, 0.003))
        for s in range(segs):
            sn = (s + 1) % segs
            faces.append((c_out, out_rings[0][sn], out_rings[0][s]))
            faces.append((out_rings[-1][s], out_rings[-1][sn], in_rings[0][sn]))
            faces.append((out_rings[-1][s], in_rings[0][sn], in_rings[0][s]))
            faces.append((in_rings[-1][s], in_rings[-1][sn], c_in))
        for ring_set in (out_rings, in_rings):
            for i in range(len(ring_set) - 1):
                for s in range(segs):
                    sn = (s + 1) % segs
                    faces.append((ring_set[i][s], ring_set[i][sn], ring_set[i + 1][sn]))
                    faces.append((ring_set[i][s], ring_set[i + 1][sn], ring_set[i + 1][s]))
        jug_shell = trimesh.Trimesh(vertices=np.asarray(verts), faces=np.asarray(faces), process=True)
        jug_shell.fix_normals()
        handle = trimesh.creation.box(extents=[0.006, 0.018, 0.045])
        handle.apply_translation([0.0, 0.048, 0.045])
        jug_with_handle = trimesh.util.concatenate([jug_shell, handle])

        extracted = extract_vessel_shell(jug_with_handle)
        self.assertTrue(extracted.is_watertight)
        self.assertEqual(len(extracted.split(only_watertight=False)), 1)

        geom = detect_spout_geometry(jug_with_handle)
        self.assertAlmostEqual(geom.spout_angle_rad, -math.pi / 2.0, delta=0.12)
        self.assertGreater(float(np.hypot(geom.spout_tip_xyz[0], geom.spout_tip_xyz[1])), 0.044)

        col, rep = pouring_vessel_collider(jug_with_handle, min_wall_m=0.0046, outer_inset_m=0.0002, floor_thickness_m=0.0060)
        self.assertTrue(rep["watertight"])
        self.assertLess(rep["spout_tip_deviation_mm"], 0.6)
        self.assertGreaterEqual(rep.get("min_wall_mm", rep.get("target_min_wall_mm", 4.6)), 4.4)

        # 2. SpoutExitTracker accurately classifies spout exit, side-rim exit, and exterior cling
        tracker = SpoutExitTracker(body_index=0, particle_count=10, spout=geom)
        bq = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
        class _Arr:
            def __init__(self, a): self._a = a
            def numpy(self): return self._a
        # 10 particles inside cavity, 9 exit via -Y spout, 1 exits via +X side rim, 1 clings to exterior wall
        pts0 = np.tile(np.array([[0.0, 0.0, 0.040]], dtype=np.float32), (10, 1))
        tracker.update(SimpleNamespace(particle_q=_Arr(pts0), body_q=_Arr(bq)), step=0)
        pts1 = pts0.copy()
        pts1[:9] = np.array([0.0, -0.045, 0.098], dtype=np.float32)  # through -Y spout
        pts1[9] = np.array([0.042, 0.0, 0.095], dtype=np.float32)    # over +X side rim
        tracker.update(SimpleNamespace(particle_q=_Arr(pts1), body_q=_Arr(bq)), step=1)
        # Particle 8 drops down and clings right outside the outer wall at mid-height
        pts2 = pts1.copy()
        pts2[:8] = np.array([0.0, -0.080, 0.020], dtype=np.float32)  # clean free stream away from wall
        pts2[8] = np.array([0.0, -0.041, 0.050], dtype=np.float32)   # exterior cling within 5 mm band!
        tracker.update(SimpleNamespace(particle_q=_Arr(pts2), body_q=_Arr(bq)), step=2)
        s = tracker.summary()
        self.assertEqual(s["total_exited"], 10)
        self.assertEqual(s["spout_exited"], 9)
        self.assertAlmostEqual(s["spout_share"], 0.90, places=3)
        self.assertEqual(s["cling_count"], 1)
        self.assertAlmostEqual(s["cling_share"], 0.10, places=3)

        # 3. Also verify latte-art pitcher collider matches visual pitcher_visual.obj closely
        latte_dir = Path(__file__).resolve().parents[2] / "examples/fluids-granular/latte-art/rig/meshes"
        vis_p = latte_dir / "pitcher_visual.obj"
        col_p = latte_dir / "pitcher_col.obj"
        self.assertTrue(col_p.exists())
        g_p = detect_spout_geometry(vis_p)
        self.assertAlmostEqual(g_p.spout_angle_rad, 0.0, delta=0.08)
        col_loaded = trimesh.load(str(col_p), force="mesh", process=False)
        self.assertTrue(col_loaded.is_watertight)
        self.assertLess(abs(float(col_loaded.vertices[:, 0].max()) - float(np.hypot(g_p.spout_tip_xyz[0], g_p.spout_tip_xyz[1]))), 0.001)

    def test_phase_roles_contract_and_resolution(self):
        import json
        sf = SurfaceFluid(name='cup', container='cup', initial_ml=0.0,
                          base_materials=('water',), surface_materials=('milk',))
        self.assertEqual(sf.base_materials, ('water',))
        self.assertEqual(sf.surface_materials, ('milk',))
        raw = dict(
            schema_version=1, solver='mujoco', bodies=[],
            particles=[
                dict(name='tea', material='water', fill=dict(container='kettle', volume_ml=40)),
                dict(name='milk', material='milk', fill=dict(container='pitcher', volume_ml=80)),
            ],
            particle_options=dict(
                containers=['cup'],
                surface_fluids=[dict(name='cup_layer', container='cup', initial_ml=0.0,
                                     base_materials=['water'], surface_materials=['milk'])],
            ),
        )
        cfg = SceneConfig.from_dict(raw)
        d = json.loads(json.dumps(cfg.to_dict()))
        d.setdefault('bodies', [])
        self.assertEqual(SceneConfig.from_dict(d).particle_options.surface_fluids, cfg.particle_options.surface_fluids)

        # Reject overlap and non-string items
        with self.assertRaises(ValueError):
            SurfaceFluid(name='bad', container='cup', base_materials=('milk',), surface_materials=('milk',))
        with self.assertRaises(ValueError):
            SurfaceFluid(name='bad', container='cup', base_materials=('',))

        # Default (legacy) assigns ROLE_SURFACE to all allowed entities
        spans_two = [('tea', 0, 10), ('milk', 10, 20)]
        mats_two = ['water', 'milk']
        self.assertEqual(resolve_span_roles(SurfaceFluid('l', 'cup'), spans_two, mats_two),
                         [ROLE_SURFACE, ROLE_SURFACE])
        self.assertEqual(resolve_span_roles(SurfaceFluid('l', 'cup', source_materials=('milk',)), spans_two, mats_two),
                         [ROLE_NONE, ROLE_SURFACE])
        # Material-name roles
        self.assertEqual(resolve_span_roles(sf, spans_two, mats_two), [ROLE_BASE, ROLE_SURFACE])
        # Entity-name role overrides shared material-name role (e.g. opaque espresso + steamed milk)
        sf_ent = SurfaceFluid('l', 'cup', base_materials=('espresso',), surface_materials=('milk',))
        self.assertEqual(resolve_span_roles(sf_ent, [('espresso', 0, 10), ('milk', 10, 20)], ['milk', 'milk']),
                         [ROLE_BASE, ROLE_SURFACE])
        # Only base_materials specified -> other allowed entities default to surface
        sf_base_only = SurfaceFluid('l', 'cup', base_materials=('water',))
        self.assertEqual(resolve_span_roles(sf_base_only, spans_two, mats_two), [ROLE_BASE, ROLE_SURFACE])

    def test_empty_cup_floor_clamp_base_handoff_and_emitter_cursor_cpu(self):
        import hashlib
        import json
        import warp as wp
        from ars.base.contracts.physics.effects import effect
        from ars.base.project.loading import load_project
        # Cup whose floor collider top is at z=0.0045 (offset +0.5 mm above 1 mm voxel z[0]=0.0040)
        xml = '''<mujoco model="sf_phases_cpu">
  <compiler angle="radian" fusestatic="false"/>
  <default><geom type="box" density="950"/></default>
  <worldbody>
    <body name="cup" pos="0 0 0.0045">
      <geom name="f" type="cylinder" pos="0 0 -0.0010" size="0.036 0.0055"/>
      <geom name="l" pos="-0.033 0 0.030" size="0.004 0.036 0.030"/>
      <geom name="r" pos="0.033 0 0.030" size="0.004 0.036 0.030"/>
      <geom name="b" pos="0 0.033 0.030" size="0.030 0.004 0.030"/>
      <geom name="fr" pos="0 -0.033 0.030" size="0.030 0.004 0.030"/>
    </body>
    <body name="post" pos="0.2 0 0.05">
      <joint name="j" type="slide" axis="0 0 1"/>
      <geom name="p" size="0.01 0.01 0.01"/>
    </body>
  </worldbody>
  <actuator><position name="a" joint="j" kp="50" kv="5"/></actuator>
  <keyframe><key name="home" qpos="0"/></keyframe>
</mujoco>'''
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            (td / 'rig').mkdir()
            (td / 'rig' / 'model.xml').write_text(xml, encoding='utf-8')
            sem = b'{"home":"home"}\n'
            (td / 'semantics.json').write_bytes(sem)
            man = json.dumps(dict(
                schema_version=2, id='sf_phases_cpu', source='agent', entry='rig/model.xml',
                semantics='semantics.json', semantics_sha256=hashlib.sha256(sem).hexdigest(),
                overrides=[],
            )).encode('utf-8')
            (td / 'manifest.json').write_bytes(man)

            # 1) Empty cup (initial_ml=0) filled by an emitter of base liquid + verified cursor readout
            doc1 = dict(
                schema_version=1, solver='mujoco', bodies=[], control_hz=60, substeps=2,
                robots=[dict(name='rig', pack='manifest.json', source_root='.')],
                particles=[dict(
                    name='brew', material='milk', spacing_m=0.004,
                    fill=dict(volume_ml=12.0, emitter=dict(pos=[0.0, 0.0, 0.055], radius_m=0.005, flow_ml_s=24.0)),
                )],
                particle_options=dict(
                    containers=['rig/cup'], coupling='two_way', min_rtf=0.01,
                    surface_fluids=[dict(name='cup_layer', container='rig/cup', initial_ml=0.0,
                                         base_materials=['brew'], surface_materials=['milk'],
                                         vel_n=32, dye_n=64, sor_iterations=10)],
                ),
            )
            (td / 'scene1.json').write_text(json.dumps(doc1), encoding='utf-8')
            cfg1 = load_project(td / 'scene1.json')[0]
            e = compile_scene(cfg1, device='cpu', use_cuda_graph=False, cache=td / 'cache', checkpoints=False)
            try:
                layer = effect(e, 'surface_fluid').render().layers[0]
                # Real collider floor top is 0.0045 m (above profile.z[0]=0.0040 m)
                self.assertGreaterEqual(layer.profile.floor_top, 0.0044)
                # Empty cup: collapsed/parked disk vertices, zero level/radius/crema/foam
                snap0 = e.snapshot()
                sf0 = snap0['surface_fluids']['cup_layer']
                self.assertEqual((sf0['volume_ml'], sf0['radius_m'], sf0['level_m'], sf0['max_foam']), (0.0, 0.0, 0.0, 0.0))
                self.assertEqual(float(np.max(layer.crema.numpy())), 0.0)
                verts = wp.zeros(len(layer.disk_xy_np), dtype=wp.vec3, device='cpu')
                layer.write_vertices(e.state_0, verts, offset=0)
                v_np = verts.numpy()
                np.testing.assert_allclose(v_np[:, 2], -50.0)

                # Step until reservoir empties and settles (~55 frames)
                e.step(55)
                snap1 = e.snapshot()
                sf1 = snap1['surface_fluids']['cup_layer']
                brew = snap1['particle_regions']['brew']
                emitted_ml = brew['emitter']['emitted_ml']
                # Emitter readout uses cursor (not active count == 0!)
                self.assertGreater(emitted_ml, 11.5)
                self.assertAlmostEqual(brew['emitter']['remaining_ml'], 0.0, places=3)
                self.assertEqual(brew['active'], 0)
                # Base absorbed cleanly with zero foam and rich crema base
                self.assertAlmostEqual(sf1['base_absorbed_ml'], emitted_ml, delta=0.1)
                self.assertAlmostEqual(sf1['volume_ml'], emitted_ml, delta=0.1)
                self.assertEqual(sf1['surface_absorbed_ml'], 0.0)
                self.assertEqual(sf1['max_foam'], 0.0)
                self.assertEqual(sf1['coverage'], 0.0)
                self.assertGreater(float(np.max(layer.crema.numpy())), 0.99)
                # liquid_volume conservation: cup volume == emitted volume
                self.assertAlmostEqual(brew['volumes_ml']['rig/cup'], emitted_ml, delta=0.1)
                # Visual disk is now expanded inside the cup (no longer parked at z=-50)
                layer.write_vertices(e.state_0, verts, offset=0)
                self.assertGreater(float(verts.numpy()[:, 2].min()), 0.004)
            finally:
                e.close()

            # 2) Pre-existing 3D base pool inside the cup hands off conservatively to the 2D base layer
            doc2 = dict(
                schema_version=1, solver='mujoco', bodies=[], control_hz=60, substeps=2,
                robots=[dict(name='rig', pack='manifest.json', source_root='.')],
                particles=[dict(
                    name='tea_pool', material='water', spacing_m=0.004,
                    fill=dict(container='rig/cup', volume_ml=15.0),
                )],
                particle_options=dict(
                    containers=['rig/cup'], coupling='two_way', min_rtf=0.01,
                    surface_fluids=[dict(name='cup_layer', container='rig/cup', initial_ml=0.0,
                                         base_materials=['water'], surface_materials=['milk'],
                                         vel_n=32, dye_n=64, sor_iterations=10)],
                ),
            )
            (td / 'scene2.json').write_text(json.dumps(doc2), encoding='utf-8')
            cfg2 = load_project(td / 'scene2.json')[0]
            e2 = compile_scene(cfg2, device='cpu', use_cuda_graph=False, cache=td / 'cache2', checkpoints=False)
            try:
                e2.step(30)
                snap = e2.snapshot()
                sf = snap['surface_fluids']['cup_layer']
                tea = snap['particle_regions']['tea_pool']
                self.assertEqual(tea['active'], 0)
                self.assertAlmostEqual(sf['base_absorbed_ml'], 15.0, delta=0.15)
                self.assertAlmostEqual(tea['volumes_ml']['rig/cup'], 15.0, delta=0.15)
                self.assertEqual(sf['max_foam'], 0.0)
                g = Goal.parse(dict(kind='liquid_volume', subject='tea_pool', container='rig/cup', lower=14.5, upper=15.5))
                self.assertTrue(GoalEvaluator(g)(snap).success)
            finally:
                e2.close()

if __name__ == '__main__':
    unittest.main()
