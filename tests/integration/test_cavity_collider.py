"""GPU integration tests for general volumetric SDF cavity colliders and OpeningExitTracker
across 4 container geometries (PBF water) and 2 container geometries (MPM rice)."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import trimesh

from ars.base.contracts.scene.config import SceneConfig
from ars.world.assets.collision.vessel import build_cavity_collider
from ars.world.physics.core.particles.vessel import OpeningExitTracker, SpoutExitTracker
from ars.world.scene.compiler import compile_scene

DEVICE = os.environ.get("ARS_TEST_DEVICE", "cuda:0")


def _revolve_shell(
    r_z: list[tuple[float, float]],
    *,
    n_theta: int = 48,
    wall_t: float = 0.002,
    spout_bulge: float = 0.0,
    double_walled: bool = True,
) -> trimesh.Trimesh:
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    n_prof = len(r_z)
    outer_rings = []
    for k, (r0, z0) in enumerate(r_z):
        frac = k / max(1, n_prof - 1)
        pts = []
        for th in thetas:
            r, z = r0, z0
            if spout_bulge > 0.0 and frac > 0.55:
                ang_w = max(0.0, math.cos(th)) ** 6
                h_w = (frac - 0.55) / 0.45
                r += spout_bulge * h_w * ang_w
                z += 0.35 * spout_bulge * h_w * ang_w
            pts.append([r * math.cos(th), r * math.sin(th), z])
        outer_rings.append(pts)
    outer_rings = np.asarray(outer_rings, dtype=np.float64)

    if not double_walled:
        verts = np.vstack([outer_rings.reshape(-1, 3), [[0.0, 0.0, r_z[0][1]]]])
        bot_idx = len(verts) - 1
        faces = []
        for k in range(n_prof - 1):
            for j in range(n_theta):
                jn = (j + 1) % n_theta
                a, b = k * n_theta + j, k * n_theta + jn
                c, d = (k + 1) * n_theta + jn, (k + 1) * n_theta + j
                faces.extend([[a, b, c], [a, c, d]])
        for j in range(n_theta):
            faces.append([bot_idx, (j + 1) % n_theta, j])
        return trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int32), process=False)

    inner_rings = []
    for k, (r0, z0) in enumerate(r_z):
        frac = k / max(1, n_prof - 1)
        pts = []
        for th in thetas:
            r = max(0.004, r0 - wall_t)
            z = max(r_z[0][1] + wall_t, z0)
            if spout_bulge > 0.0 and frac > 0.55:
                ang_w = max(0.0, math.cos(th)) ** 6
                h_w = (frac - 0.55) / 0.45
                r += spout_bulge * h_w * ang_w
                z += 0.35 * spout_bulge * h_w * ang_w
            pts.append([r * math.cos(th), r * math.sin(th), z])
        inner_rings.append(pts)
    inner_rings = np.asarray(inner_rings, dtype=np.float64)

    n_o = n_prof * n_theta
    verts = np.vstack([
        outer_rings.reshape(-1, 3),
        inner_rings.reshape(-1, 3),
        [[0.0, 0.0, r_z[0][1]], [0.0, 0.0, r_z[0][1] + wall_t]],
    ])
    ob_idx, ib_idx = 2 * n_o, 2 * n_o + 1
    faces = []
    for k in range(n_prof - 1):
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            a, b = k * n_theta + j, k * n_theta + jn
            c, d = (k + 1) * n_theta + jn, (k + 1) * n_theta + j
            faces.extend([[a, b, c], [a, c, d]])
            ai, bi = n_o + a, n_o + b
            ci, di = n_o + c, n_o + d
            faces.extend([[ai, ci, bi], [ai, di, ci]])
    top_o, top_i = (n_prof - 1) * n_theta, n_o + (n_prof - 1) * n_theta
    for j in range(n_theta):
        jn = (j + 1) % n_theta
        faces.extend([[top_o + j, top_o + jn, top_i + jn], [top_o + j, top_i + jn, top_i + j]])
        faces.append([ob_idx, jn, j])
        faces.append([ib_idx, n_o + j, n_o + jn])
    return trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int32), process=True)


def _make_pitcher() -> trimesh.Trimesh:
    profile = [(0.042, 0.0), (0.042, 0.03), (0.040, 0.065), (0.041, 0.10)]
    body = _revolve_shell(profile, n_theta=48, wall_t=0.002, spout_bulge=0.012, double_walled=True)
    parts = [body]
    for p0, p1 in (
        ([-0.042, 0.0, 0.082], [-0.068, 0.0, 0.082]),
        ([-0.068, 0.0, 0.082], [-0.068, 0.0, 0.025]),
        ([-0.068, 0.0, 0.025], [-0.042, 0.0, 0.025]),
    ):
        p0, p1 = np.asarray(p0), np.asarray(p1)
        vec = p1 - p0
        length = float(np.linalg.norm(vec))
        box = trimesh.creation.box(extents=[
            length + 0.008 if abs(vec[0]) > 1e-6 else 0.008,
            0.012,
            length + 0.008 if abs(vec[2]) > 1e-6 else 0.008,
        ])
        box.apply_translation(0.5 * (p0 + p1))
        parts.append(box)
    return trimesh.util.concatenate(parts)


def _make_teapot() -> trimesh.Trimesh:
    outer_body = trimesh.creation.cylinder(radius=0.062, height=0.105, sections=48)
    outer_body.apply_translation([0.0, 0.0, 0.0525])
    inner_body = trimesh.creation.cylinder(radius=0.056, height=0.099, sections=48)
    inner_body.apply_translation([0.0, 0.0, 0.0585])

    spout_dir = np.array([0.78, 0.0, 0.625])
    spout_dir /= np.linalg.norm(spout_dir)
    rot_sp = trimesh.geometry.align_vectors([0.0, 0.0, 1.0], spout_dir)
    spout_mid = np.array([0.078, 0.0, 0.068])

    outer_spout = trimesh.creation.cylinder(radius=0.016, height=0.098, sections=32)
    outer_spout.apply_transform(rot_sp)
    outer_spout.apply_translation(spout_mid)

    inner_spout = trimesh.creation.cylinder(radius=0.012, height=0.114, sections=32)
    inner_spout.apply_transform(rot_sp)
    inner_spout.apply_translation(spout_mid)

    lid = trimesh.creation.cylinder(radius=0.058, height=0.010, sections=48)
    lid.apply_translation([0.0, 0.0, 0.124])
    hinge = trimesh.creation.box(extents=[0.014, 0.018, 0.030])
    hinge.apply_translation([-0.056, 0.0, 0.112])

    h_top = trimesh.creation.box(extents=[0.032, 0.014, 0.010])
    h_top.apply_translation([-0.074, 0.0, 0.088])
    h_side = trimesh.creation.box(extents=[0.010, 0.014, 0.064])
    h_side.apply_translation([-0.086, 0.0, 0.060])
    h_bot = trimesh.creation.box(extents=[0.032, 0.014, 0.010])
    h_bot.apply_translation([-0.074, 0.0, 0.032])

    outer_all = trimesh.boolean.union([outer_body, outer_spout, lid, hinge, h_top, h_side, h_bot], engine="manifold")
    inner_all = trimesh.boolean.union([inner_body, inner_spout], engine="manifold")
    return trimesh.boolean.difference([outer_all, inner_all], engine="manifold")


def _make_compartment_box() -> trimesh.Trimesh:
    L, W, H, t = 0.18, 0.14, 0.048, 0.002
    parts = [
        trimesh.creation.box(extents=[L, W, t], transform=trimesh.transformations.translation_matrix([0, 0, t / 2])),
        trimesh.creation.box(extents=[t, W, H], transform=trimesh.transformations.translation_matrix([-L / 2 + t / 2, 0, H / 2])),
        trimesh.creation.box(extents=[t, W, H], transform=trimesh.transformations.translation_matrix([L / 2 - t / 2, 0, H / 2])),
        trimesh.creation.box(extents=[L, t, H], transform=trimesh.transformations.translation_matrix([0, -W / 2 + t / 2, H / 2])),
        trimesh.creation.box(extents=[L, t, H], transform=trimesh.transformations.translation_matrix([0, W / 2 - t / 2, H / 2])),
        trimesh.creation.box(extents=[t, W - t, H], transform=trimesh.transformations.translation_matrix([0, 0, H / 2])),
        trimesh.creation.box(extents=[L - t, t, H], transform=trimesh.transformations.translation_matrix([0, 0, H / 2])),
    ]
    return trimesh.util.concatenate(parts)


def _make_inward_decanter() -> trimesh.Trimesh:
    profile = [
        (0.058, 0.000),
        (0.072, 0.035),
        (0.070, 0.080),
        (0.048, 0.125),
        (0.022, 0.160),
        (0.022, 0.195),
    ]
    return _revolve_shell(profile, n_theta=48, double_walled=False)


def _write_pour_pack(
    pack_dir: Path,
    vis_mesh: trimesh.Trimesh,
    col_mesh: trimesh.Trimesh,
    *,
    vessel_pos: tuple[float, float, float],
    hinge_pos: tuple[float, float, float],
    basin_pos: tuple[float, float, float],
    basin_half: tuple[float, float, float],
    ctrl_max: float,
) -> tuple[Path, str, Path, Path]:
    rig_dir = pack_dir / "rig"
    m_dir = rig_dir / "meshes"
    m_dir.mkdir(parents=True, exist_ok=True)
    vis_path = m_dir / "vis.obj"
    col_path = m_dir / "col.obj"
    vis_mesh.export(vis_path)
    col_mesh.export(col_path)

    bx, by, bz = basin_half
    bw = 0.010
    xml = f"""<mujoco model="cavity_test">
  <compiler angle="radian" fusestatic="false" meshdir="meshes"/>
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <asset>
    <mesh name="vis_mesh" file="vis.obj"/>
    <mesh name="col_mesh" file="col.obj"/>
  </asset>
  <worldbody>
    <geom name="ground" type="plane" size="2 2 0.1"/>
    <body name="vessel" pos="{vessel_pos[0]:.4f} {vessel_pos[1]:.4f} {vessel_pos[2]:.4f}">
      <inertial pos="0 0 0.05" mass="0.35" diaginertia="1e-3 1e-3 1e-3"/>
      <joint name="pivot" type="hinge" pos="{hinge_pos[0]:.4f} {hinge_pos[1]:.4f} {hinge_pos[2]:.4f}" axis="0 1 0" damping="0.3"/>
      <geom name="vessel_vis" type="mesh" mesh="vis_mesh" contype="0" conaffinity="0"/>
      <geom name="vessel_col" type="mesh" mesh="col_mesh" group="3" rgba="0 0 0 0"/>
    </body>
    <body name="receiver" pos="{basin_pos[0]:.4f} {basin_pos[1]:.4f} {basin_pos[2]:.4f}">
      <geom name="basin_floor" type="box" pos="0 0 {bw/2:.4f}" size="{bx:.4f} {by:.4f} {bw/2:.4f}"/>
      <geom name="basin_left" type="box" pos="{-(bx-bw/2):.4f} 0 {bz:.4f}" size="{bw/2:.4f} {by:.4f} {bz:.4f}"/>
      <geom name="basin_right" type="box" pos="{(bx-bw/2):.4f} 0 {bz:.4f}" size="{bw/2:.4f} {by:.4f} {bz:.4f}"/>
      <geom name="basin_back" type="box" pos="0 {(by-bw/2):.4f} {bz:.4f}" size="{bx-bw:.4f} {bw/2:.4f} {bz:.4f}"/>
      <geom name="basin_front" type="box" pos="0 {-(by-bw/2):.4f} {bz:.4f}" size="{bx-bw:.4f} {bw/2:.4f} {bz:.4f}"/>
    </body>
  </worldbody>
  <actuator>
    <position name="tilt" joint="pivot" kp="120" kv="10" ctrlrange="-0.1 {ctrl_max:.3f}"/>
  </actuator>
  <keyframe><key name="home"/></keyframe>
</mujoco>
"""
    (rig_dir / "model.xml").write_text(xml, encoding="utf-8")
    sem_bytes = json.dumps({"home": "home"}).encode("utf-8")
    (pack_dir / "semantics.json").write_bytes(sem_bytes)
    manifest = {
        "schema_version": 2,
        "id": pack_dir.name,
        "source": "agent",
        "entry": "rig/model.xml",
        "semantics": "semantics.json",
        "semantics_sha256": hashlib.sha256(sem_bytes).hexdigest(),
        "overrides": [],
    }
    mf_path = pack_dir / "manifest.json"
    mf_bytes = json.dumps(manifest).encode("utf-8")
    mf_path.write_bytes(mf_bytes)
    return mf_path, hashlib.sha256(mf_bytes).hexdigest(), vis_path, col_path


@unittest.skipUnless(DEVICE.startswith("cuda"), "CUDA required for multi-shape PBF/MPM cavity-collider pouring")
class CavityColliderIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(dir=os.environ.get("ARS_TEST_TMP"))
        cls._root = Path(cls._tmp.name)
        cls._cache = cls._root / "cache"

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _run_pour(
        self,
        case_id: str,
        vis_mesh: trimesh.Trimesh,
        col_mesh: trimesh.Trimesh,
        *,
        material: str,
        volume_ml: float,
        spacing_m: float,
        vessel_pos: tuple[float, float, float],
        hinge_pos: tuple[float, float, float],
        basin_pos: tuple[float, float, float],
        basin_half: tuple[float, float, float],
        tilt_deg: float,
        ramp_s: float = 2.0,
        hold_s: float = 0.8,
        opening_names: dict | None = None,
        check_legacy_spout: bool = False,
    ) -> dict:
        pack_dir = self._root / f"pack_{case_id}"
        tilt_rad = math.radians(tilt_deg)
        mf_path, mf_sha, vis_path, col_path = _write_pour_pack(
            pack_dir, vis_mesh, col_mesh,
            vessel_pos=vessel_pos, hinge_pos=hinge_pos,
            basin_pos=basin_pos, basin_half=basin_half,
            ctrl_max=tilt_rad + 0.2,
        )
        cfg = SceneConfig.from_dict({
            "schema_version": 1,
            "solver": "mujoco",
            "bodies": [],
            "control_hz": 60,
            "substeps": 2,
            "contact_gap": 0.0,
            "model_robots": [
                {"name": "rig", "pack": str(mf_path), "source_root": str(pack_dir), "pack_sha256": mf_sha}
            ],
            "particles": [{
                "name": "mat",
                "material": material,
                "spacing_m": spacing_m,
                "fill": {"container": "rig/vessel", "volume_ml": volume_ml},
            }],
            "particle_options": {
                "containers": ["rig/receiver"],
                "max_speed_mps": 1.4,
                "min_rtf": 0.03,
            },
        })
        e = compile_scene(cfg, device=DEVICE, use_cuda_graph=True, cache=self._cache, checkpoints=False)
        try:
            tracker = OpeningExitTracker.from_mesh(
                e.model, "vessel", col_path, is_solid_collider=True, opening_names=opening_names, device=DEVICE,
            )
            legacy = SpoutExitTracker.from_mesh(e.model, "vessel", vis_path) if check_legacy_spout else None
            tracker.update_with_flags(e.state_0, e.model.particle_flags, 0)
            if legacy is not None:
                legacy.update_with_flags(e.state_0, e.model.particle_flags, 0)

            steps = int(round((0.15 + ramp_s + hold_s) * 60))
            for i in range(steps):
                t_s = i / 60.0
                if t_s < 0.15:
                    ang = 0.0
                elif t_s < 0.15 + ramp_s:
                    u = (t_s - 0.15) / ramp_s
                    ang = tilt_rad * (3.0 * u * u - 2.0 * u * u * u)
                else:
                    ang = tilt_rad
                e.robots.set_actuator_controls("rig", {"tilt": ang})
                e.step()
                tracker.update_with_flags(e.state_0, e.model.particle_flags, i + 1)
                if legacy is not None:
                    legacy.update_with_flags(e.state_0, e.model.particle_flags, i + 1)

            snap = e.snapshot()
            pq = e.state_0.particle_q.numpy()
            out = {
                "pass_through": int(snap["run_health"]["particle_pass_through"]),
                "nonfinite": int(snap["run_health"]["nonfinite"]),
                "below_floor": int((pq[:, 2] < -0.02).sum()),
                "tracker": tracker.summary(),
                "volumes_ml": snap["particle_regions"]["mat"]["volumes_ml"],
            }
            if legacy is not None:
                out["legacy"] = legacy.summary()
            return out
        finally:
            e.close()

    def test_pbf_water_four_shapes_zero_leak_and_expected_openings(self):
        # 1. Spouted pitcher with attached handle
        pitcher_vis = _make_pitcher()
        pitcher_col, _ = build_cavity_collider(pitcher_vis, min_wall_m=0.0046, outer_inset_m=0.0002, device=DEVICE)
        r_p = self._run_pour(
            "pitcher_water", pitcher_vis, pitcher_col,
            material="water", volume_ml=110.0, spacing_m=0.0038,
            vessel_pos=(-0.05, 0.0, 0.14), hinge_pos=(0.050, 0.0, 0.100),
            basin_pos=(0.08, 0.0, 0.0), basin_half=(0.14, 0.13, 0.035),
            tilt_deg=86.0, check_legacy_spout=True,
        )
        self.assertEqual((r_p["pass_through"], r_p["nonfinite"], r_p["below_floor"]), (0, 0, 0))
        self.assertEqual(r_p["tracker"]["wall_leak_count"], 0)
        self.assertGreaterEqual(r_p["tracker"]["total_exited"], 0.40 * r_p["tracker"]["initial_inside"])
        self.assertGreaterEqual(r_p["legacy"]["spout_share"], 0.95)
        self.assertLessEqual(r_p["tracker"]["cling_share"], 0.03)

        # 2. Teapot with hollow tube spout + attached handle + seated lid gap -> pours via spout, NOT lid_gap
        teapot_vis = _make_teapot()
        teapot_col, _ = build_cavity_collider(teapot_vis, min_wall_m=0.0046, min_bore_m=0.012, device=DEVICE)
        r_t = self._run_pour(
            "teapot_water", teapot_vis, teapot_col,
            material="water", volume_ml=170.0, spacing_m=0.0040,
            vessel_pos=(-0.09, 0.0, 0.14), hinge_pos=(0.115, 0.0, 0.098),
            basin_pos=(0.11, 0.0, 0.0), basin_half=(0.15, 0.14, 0.040),
            tilt_deg=64.0, ramp_s=2.2, hold_s=1.0,
            opening_names={"spout": (0.115, 0.0, 0.098), "lid_gap": (0.04, 0.0, 0.112)},
        )
        self.assertEqual((r_t["pass_through"], r_t["nonfinite"], r_t["below_floor"]), (0, 0, 0))
        self.assertEqual(r_t["tracker"]["wall_leak_count"], 0)
        self.assertGreaterEqual(r_t["tracker"]["total_exited"], 0.20 * r_t["tracker"]["initial_inside"])
        ops_t = {o["id"]: o for o in r_t["tracker"]["openings"]}
        self.assertGreaterEqual(ops_t["spout"]["share"], 0.95)
        self.assertLessEqual(ops_t["lid_gap"]["share"], 0.02)

        # 3. Rectangular 2x2 compartmentalized box -> exits across multiple compartment openings, 0 wall leaks
        box_vis = _make_compartment_box()
        box_col, _ = build_cavity_collider(box_vis, min_wall_m=0.0046, device=DEVICE)
        r_b = self._run_pour(
            "box_water", box_vis, box_col,
            material="water", volume_ml=140.0, spacing_m=0.0042,
            vessel_pos=(-0.06, 0.0, 0.14), hinge_pos=(0.090, 0.0, 0.048),
            basin_pos=(0.09, 0.0, 0.0), basin_half=(0.18, 0.16, 0.040),
            tilt_deg=85.0,
        )
        self.assertEqual((r_b["pass_through"], r_b["nonfinite"], r_b["below_floor"]), (0, 0, 0))
        self.assertEqual(r_b["tracker"]["wall_leak_count"], 0)
        self.assertGreaterEqual(r_b["tracker"]["total_exited"], 0.40 * r_b["tracker"]["initial_inside"])
        active_ops = [o for o in r_b["tracker"]["openings"] if o["count"] > 0]
        self.assertGreaterEqual(len(active_ops), 2)

        # 4. Inward-curving non-watertight decanter -> pours cleanly through mouth, 0 wall leaks
        dec_vis = _make_inward_decanter()
        dec_col, _ = build_cavity_collider(dec_vis, min_wall_m=0.0052, device=DEVICE)
        r_d = self._run_pour(
            "decanter_water", dec_vis, dec_col,
            material="water", volume_ml=220.0, spacing_m=0.0042,
            vessel_pos=(-0.10, 0.0, 0.16), hinge_pos=(0.022, 0.0, 0.195),
            basin_pos=(0.12, 0.0, 0.0), basin_half=(0.18, 0.16, 0.045),
            tilt_deg=128.0, ramp_s=2.4, hold_s=1.2,
            opening_names={"mouth": (0.0, 0.0, 0.194)},
        )
        self.assertEqual((r_d["pass_through"], r_d["nonfinite"], r_d["below_floor"]), (0, 0, 0))
        self.assertEqual(r_d["tracker"]["wall_leak_count"], 0)
        self.assertGreaterEqual(r_d["tracker"]["total_exited"], 0.30 * r_d["tracker"]["initial_inside"])
        ops_d = {o["id"]: o for o in r_d["tracker"]["openings"]}
        self.assertGreaterEqual(ops_d["mouth"]["share"], 0.99)

    def test_mpm_rice_two_shapes_zero_leak_and_expected_openings(self):
        # 1. Compartmentalized 2x2 box — MPM rice
        box_vis = _make_compartment_box()
        box_col, _ = build_cavity_collider(box_vis, min_wall_m=0.0046, device=DEVICE)
        r_b = self._run_pour(
            "box_rice", box_vis, box_col,
            material="rice", volume_ml=140.0, spacing_m=0.0044,
            vessel_pos=(-0.06, 0.0, 0.14), hinge_pos=(0.090, 0.0, 0.048),
            basin_pos=(0.09, 0.0, 0.0), basin_half=(0.18, 0.16, 0.040),
            tilt_deg=134.0, ramp_s=2.0, hold_s=1.2,
        )
        self.assertEqual((r_b["pass_through"], r_b["nonfinite"], r_b["below_floor"]), (0, 0, 0))
        self.assertEqual(r_b["tracker"]["wall_leak_count"], 0)
        self.assertGreaterEqual(r_b["tracker"]["total_exited"], 0.45 * r_b["tracker"]["initial_inside"])
        active_ops = [o for o in r_b["tracker"]["openings"] if o["count"] > 0]
        self.assertGreaterEqual(len(active_ops), 2)

        # 2. Spouted pitcher with attached handle — MPM rice
        pitcher_vis = _make_pitcher()
        pitcher_col, _ = build_cavity_collider(pitcher_vis, min_wall_m=0.0046, outer_inset_m=0.0002, device=DEVICE)
        r_p = self._run_pour(
            "pitcher_rice", pitcher_vis, pitcher_col,
            material="rice", volume_ml=110.0, spacing_m=0.0040,
            vessel_pos=(-0.05, 0.0, 0.14), hinge_pos=(0.050, 0.0, 0.100),
            basin_pos=(0.08, 0.0, 0.0), basin_half=(0.14, 0.13, 0.035),
            tilt_deg=130.0, ramp_s=2.0, hold_s=1.2,
        )
        self.assertEqual((r_p["pass_through"], r_p["nonfinite"], r_p["below_floor"]), (0, 0, 0))
        self.assertEqual(r_p["tracker"]["wall_leak_count"], 0)
        self.assertGreaterEqual(r_p["tracker"]["total_exited"], 0.45 * r_p["tracker"]["initial_inside"])
        self.assertLessEqual(r_p["tracker"]["cling_share"], 0.03)


if __name__ == "__main__":
    unittest.main()
