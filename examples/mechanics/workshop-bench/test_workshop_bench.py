"""Unit and integration tests for examples/mechanics/workshop-bench (incl. collision & physical-honesty checks)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from showcase_paths import HOST_PATH
REPO = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _audit_static_geometry(scene_dir: Path, repo_root: Path) -> dict:
    """Compute grounded support gaps (BFS) and visual mesh-vs-mesh penetrations."""
    import mujoco
    import numpy as np
    import trimesh
    from scipy.spatial.transform import Rotation

    def _make_T(pos, rot_mat):
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = rot_mat
        T[:3, 3] = pos
        return T

    def _load_pack(pack_manifest: Path, obj_name: str, obj_pos, obj_quat):
        m = json.loads(pack_manifest.read_text(encoding="utf-8"))
        xml_path = pack_manifest.parent / m.get("entry", "rig/model.xml")
        mj = mujoco.MjModel.from_xml_path(str(xml_path))
        data = mujoco.MjData(mj)
        mujoco.mj_forward(mj, data)
        names = {mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, g) or f"g{g}" for g in range(mj.ngeom)}
        T_obj = _make_T(np.asarray(obj_pos, dtype=np.float64), Rotation.from_quat(obj_quat).as_matrix())
        out = []
        for gid in range(mj.ngeom):
            gn = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"g{gid}"
            if gn.endswith("_col") or f"{gn}_vis" in names:
                continue
            T_w = T_obj @ _make_T(data.geom_xpos[gid], data.geom_xmat[gid].reshape(3, 3))
            gt = mj.geom_type[gid]
            tm = None
            if gt == mujoco.mjtGeom.mjGEOM_MESH:
                mid = mj.geom_dataid[gid]
                va, vn = mj.mesh_vertadr[mid], mj.mesh_vertnum[mid]
                fa, fn = mj.mesh_faceadr[mid], mj.mesh_facenum[mid]
                tm = trimesh.Trimesh(
                    vertices=mj.mesh_vert[va:va + vn].astype(np.float64).copy(),
                    faces=mj.mesh_face[fa:fa + fn].astype(np.int64).copy(),
                    process=False,
                )
            elif gt == mujoco.mjtGeom.mjGEOM_BOX:
                tm = trimesh.creation.box(extents=2.0 * mj.geom_size[gid])
            elif gt == mujoco.mjtGeom.mjGEOM_CYLINDER:
                sz = mj.geom_size[gid]
                tm = trimesh.creation.cylinder(radius=float(sz[0]), height=2.0 * float(sz[1]), sections=20)
            elif gt == mujoco.mjtGeom.mjGEOM_CAPSULE:
                sz = mj.geom_size[gid]
                tm = trimesh.creation.capsule(radius=float(sz[0]), height=2.0 * float(sz[1]))
            elif gt == mujoco.mjtGeom.mjGEOM_SPHERE:
                tm = trimesh.creation.icosphere(radius=float(mj.geom_size[gid][0]), subdivisions=2)
            if tm is not None:
                tm.apply_transform(T_w)
                out.append({"obj": obj_name, "name": gn, "full": f"{obj_name}/{gn}", "mesh": tm, "bounds": tm.bounds.copy()})
        return out

    def _group(g: dict) -> str:
        obj, nm = g["obj"], g["name"]
        if obj == "workshop_walls":
            return "room_walls" if nm.startswith(("brick_", "win_")) else ("peg_board" if nm == "peg_board" else f"wall:{nm}")
        if obj == "workshop_roof":
            if nm.startswith("beam_") or nm in ("corrugated_deck", "steel_column"):
                return "room_roof"
            return f"fluor_{nm.split('_')[-1]}" if nm.startswith("cc0_fluor_") else f"roof:{nm}"
        if obj == "wall_storage":
            return "tool_shelf_unit" if nm.startswith("tool_shelf") else f"storage:{nm}"
        if obj == "workbench":
            if nm in ("wood_top_vis", "bench_frame"):
                return f"bench:{nm}"
            if nm.startswith("tray_"):
                return "cal_tray"
            if nm.startswith("arm_mount_"):
                return "arm_mount"
            return f"wb:{nm}"
        if obj == "underbench_gear":
            if nm.startswith("saw_stand_"):
                return "miter_stand"
            return "broom" if nm.startswith("cc0_broom_") else f"gear:{nm}"
        if obj == "slip_ramp":
            return "slip_ramp"
        if obj == "rigs":
            if nm.startswith("wire_"):
                return "rig_wire"
            if nm.startswith("dyno_") or nm in ("lib_dc_motor", "lib_pid_motor"):
                return "rig_dyno"
            if nm.startswith("winch_") or nm == "lib_winch_fairlead":
                return "rig_winch"
        return g["full"]

    def _tri_in_box(mesh, lo, hi, pad=0.002):
        t = mesh.triangles
        return np.nonzero(np.all((t.max(axis=1) >= lo - pad) & (t.min(axis=1) <= hi + pad), axis=1))[0]

    def _sample_box(mesh, lo, hi, max_pts=400):
        fi = _tri_in_box(mesh, lo, hi)
        if len(fi) == 0:
            return np.zeros((0, 3)), fi
        verts = mesh.vertices[np.unique(mesh.faces[fi])]
        pts = verts[np.all((verts >= lo - 0.002) & (verts <= hi + 0.002), axis=1)]
        sub = mesh.submesh([fi], append=True)
        area = float(sub.area)
        ns = min(max_pts, max(60, int(area / 1e-4)))
        if ns > 0 and area > 1e-9:
            sp, _ = trimesh.sample.sample_surface(sub, ns, seed=42)
            sp = sp[np.all((sp >= lo - 0.002) & (sp <= hi + 0.002), axis=1)]
            pts = np.vstack([pts, sp]) if len(pts) else sp
        if len(pts) > max_pts:
            pts = pts[np.random.default_rng(0).choice(len(pts), max_pts, replace=False)]
        return pts, fi

    def _inside_3axis(mesh, pts):
        if len(pts) == 0:
            return np.zeros(0, dtype=bool)
        inter = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)
        votes = np.zeros(len(pts), dtype=np.int32)
        dirs = np.array([[0.9912, 0.0823, 0.1041], [-0.0715, 0.9934, 0.0897], [0.0951, -0.0811, 0.9922]])
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        for d in dirs:
            _, ir = inter.intersects_id(pts, np.broadcast_to(d, pts.shape), return_locations=False)
            if len(ir):
                votes += np.bincount(ir, minlength=len(pts)) % 2
        return votes >= 2

    def _edge_tri_span(subA, subB):
        e = subA.edges_unique
        p0, p1 = subA.vertices[e[:, 0]], subA.vertices[e[:, 1]]
        tris = subB.triangles
        if len(p0) == 0 or len(tris) == 0:
            return 0.0
        elo, ehi = np.minimum(p0, p1), np.maximum(p0, p1)
        tlo, thi = tris.min(axis=1), tris.max(axis=1)
        try:
            import rtree
            idx = rtree.index.Index(properties=rtree.index.Property(dimension=3))
            for i in range(len(tris)):
                idx.insert(i, tuple(tlo[i]) + tuple(thi[i]))
            cand_fn = lambda ei: list(idx.intersection(tuple(elo[ei]) + tuple(ehi[ei])))
        except Exception:
            cand_fn = lambda ei: np.nonzero(np.all((thi >= elo[ei]) & (tlo <= ehi[ei]), axis=1))[0].tolist()
        hits = []
        for ei in range(len(p0)):
            cands = cand_fn(ei)
            if not cands:
                continue
            d = p1[ei] - p0[ei]
            ct = tris[cands]
            v0 = ct[:, 0, :]
            e1, e2 = ct[:, 1, :] - v0, ct[:, 2, :] - v0
            h = np.cross(d[None, :], e2)
            a = np.einsum("ij,ij->i", e1, h)
            ok = np.abs(a) > 1e-8
            if not np.any(ok):
                continue
            f = np.zeros_like(a)
            f[ok] = 1.0 / a[ok]
            s = p0[ei][None, :] - v0
            u = f * np.einsum("ij,ij->i", s, h)
            ok &= (u >= 0.0) & (u <= 1.0)
            if not np.any(ok):
                continue
            q = np.cross(s, e1)
            v = f * np.einsum("j,ij->i", d, q)
            ok &= (v >= 0.0) & (u + v <= 1.0)
            if not np.any(ok):
                continue
            t = f * np.einsum("ij,ij->i", e2, q)
            ok &= (t > 1e-4) & (t < 1.0 - 1e-4)
            for tv in t[ok]:
                hits.append(p0[ei] + tv * d)
        if not hits:
            return 0.0
        arr = np.asarray(hits, dtype=np.float64)
        return float(np.linalg.norm(arr.max(axis=0) - arr.min(axis=0)))

    def _surf_dist(mA, bA, mB, bB):
        pad = float(np.linalg.norm(np.maximum(0.0, np.maximum(bA[0] - bB[1], bB[0] - bA[1])))) + 0.03
        ptsA, _ = _sample_box(mA, np.maximum(bA[0], bB[0] - pad), np.minimum(bA[1], bB[1] + pad), max_pts=220)
        if len(ptsA) == 0:
            ptsA, _ = trimesh.sample.sample_surface(mA, min(180, max(40, len(mA.faces))), seed=1)
        _, d1, _ = trimesh.proximity.closest_point(mB, ptsA)
        best = float(d1.min())
        if best <= 0.004:
            return best
        ptsB, _ = _sample_box(mB, np.maximum(bB[0], bA[0] - pad), np.minimum(bB[1], bA[1] + pad), max_pts=220)
        if len(ptsB):
            _, d2, _ = trimesh.proximity.closest_point(mA, ptsB)
            best = min(best, float(d2.min()))
        return best

    scene = json.loads((scene_dir / "scene.json").read_text(encoding="utf-8"))
    geoms = []
    for o in scene["objects"]:
        if o["name"] not in ("cal_blocks", "slip_pucks"):
            geoms.extend(_load_pack(scene_dir / o["pack"], o["name"], o["position"], o["quaternion"]))
    for r in scene["robots"]:
        if r["name"] == "rigs":
            for g in _load_pack(scene_dir / r["pack"], "rigs", r["position"], r["quaternion"]):
                if any(k in g["name"] for k in ("plinth", "frame", "post", "gantry", "bush", "collar", "dial", "motor", "fairlead", "winch_pad", "rail")):
                    geoms.append(g)
        elif r["name"] == "arm":
            stl = repo_root / "third_party" / "mujoco_menagerie" / "ufactory_xarm7" / "assets" / "link_base.stl"
            if stl.exists():
                tm = trimesh.load(str(stl), force="mesh", process=False)
                tm.apply_transform(_make_T(np.asarray(r["position"]), Rotation.from_quat(r["quaternion"]).as_matrix()))
                geoms.append({"obj": "arm", "name": "link_base", "full": "arm/link_base", "mesh": tm, "bounds": tm.bounds.copy()})

    by_name = {g["full"]: g for g in geoms}
    groups: dict[str, list[dict]] = {}
    for g in geoms:
        groups.setdefault(_group(g), []).append(g)

    # 1. Mesh-vs-mesh interpenetration across distinct assemblies (> 3 mm)
    overlaps = []
    for i in range(len(geoms)):
        for j in range(i + 1, len(geoms)):
            gA, gB = geoms[i], geoms[j]
            if _group(gA) == _group(gB):
                continue
            lo = np.maximum(gA["bounds"][0], gB["bounds"][0])
            hi = np.minimum(gA["bounds"][1], gB["bounds"][1])
            ov = hi - lo
            if not np.all(ov > 0.001):
                continue
            ptsA, fA = _sample_box(gA["mesh"], lo, hi)
            ptsB, fB = _sample_box(gB["mesh"], lo, hi)
            if len(fA) == 0 or len(fB) == 0:
                continue
            depth = 0.0
            if len(ptsA):
                inB = _inside_3axis(gB["mesh"], ptsA)
                if np.any(inB):
                    depth = max(depth, float(trimesh.proximity.closest_point(gB["mesh"], ptsA[inB])[1].max()))
            if len(ptsB):
                inA = _inside_3axis(gA["mesh"], ptsB)
                if np.any(inA):
                    depth = max(depth, float(trimesh.proximity.closest_point(gA["mesh"], ptsB[inA])[1].max()))
            if depth <= 0.003:
                subA, subB = gA["mesh"].submesh([fA], append=True), gB["mesh"].submesh([fB], append=True)
                span = _edge_tri_span(subA, subB) if len(subA.edges_unique) <= len(subB.edges_unique) else _edge_tri_span(subB, subA)
                if span > 0.003:
                    depth = max(depth, min(span * 0.25, float(ov.min())))
            if depth > 0.003:
                overlaps.append((round(depth * 1000.0, 1), gA["full"], gB["full"]))

    # 2. Grounded support BFS: every assembly must connect to floor(z=0)/walls/roof with gaps <= 5 mm
    grp_bounds = {
        k: (np.min([m["bounds"][0] for m in ms], axis=0), np.max([m["bounds"][1] for m in ms], axis=0))
        for k, ms in groups.items()
    }
    sinking = [(round(float(b[0][2]) * 1000.0, 1), k) for k, b in grp_bounds.items() if b[0][2] < -0.003]
    grounded = {k for k in ("room_walls", "room_roof") if k in groups}
    for k, (lo, _) in grp_bounds.items():
        if lo[2] <= 0.005:
            grounded.add(k)
    queue = deque(grounded)
    unvisited = set(groups.keys()) - grounded
    while queue and unvisited:
        cur = queue.popleft()
        clo, chi = grp_bounds[cur]
        newly = []
        for nxt in list(unvisited):
            nlo, nhi = grp_bounds[nxt]
            if float(np.linalg.norm(np.maximum(0.0, np.maximum(clo - nhi, nlo - chi)))) > 0.0055:
                continue
            touched = False
            for mc in groups[cur]:
                for mn in groups[nxt]:
                    d_box = float(np.linalg.norm(np.maximum(0.0, np.maximum(mc["bounds"][0] - mn["bounds"][1], mn["bounds"][0] - mc["bounds"][1]))))
                    if d_box <= 0.0055 and _surf_dist(mc["mesh"], mc["bounds"], mn["mesh"], mn["bounds"]) <= 0.005:
                        touched = True
                        break
                if touched:
                    break
            if touched:
                newly.append(nxt)
        for nxt in newly:
            unvisited.remove(nxt)
            grounded.add(nxt)
            queue.append(nxt)

    # 3. Bench vise base-plate support & arm mount separation
    vise_pct = None
    vise_z_gap_mm = None
    if "workbench/cc0_bench_vice" in by_name:
        vv = by_name["workbench/cc0_bench_vice"]["mesh"].vertices
        base_v = vv[(vv[:, 2] >= 0.855) & (vv[:, 2] <= 0.875)]
        if len(base_v):
            on_top = (base_v[:, 0] >= -1.25) & (base_v[:, 0] <= 1.15) & (base_v[:, 1] >= -0.08) & (base_v[:, 1] <= 0.68)
            vise_pct = float(on_top.mean() * 100.0)
            vise_z_gap_mm = abs(float(base_v[:, 2].min()) - 0.86) * 1000.0

    arm_mount_gap_mm = None
    arm_tray_sep_mm = None
    if {"arm/link_base", "workbench/arm_mount_plate", "workbench/tray_wood"} <= by_name.keys():
        ab = by_name["arm/link_base"]["bounds"]
        mb = by_name["workbench/arm_mount_plate"]["bounds"]
        tb = by_name["workbench/tray_wood"]["bounds"]
        arm_mount_gap_mm = abs(float(ab[0][2] - mb[1][2])) * 1000.0
        arm_tray_sep_mm = float(mb[0][1] - tb[1][1]) * 1000.0

    return {
        "overlaps_gt_3mm": sorted(overlaps, reverse=True),
        "unsupported": sorted(unvisited),
        "sinking_gt_3mm": sinking,
        "vise_pct": vise_pct,
        "vise_z_gap_mm": vise_z_gap_mm,
        "arm_mount_gap_mm": arm_mount_gap_mm,
        "arm_tray_sep_mm": arm_tray_sep_mm,
    }


class WorkshopBenchTests(unittest.TestCase):
    def test_repo_size_within_cap(self):
        """Committed showcase files must stay <= 0.6 MB and contain no mp4/step/bulk artifacts."""
        files = [p for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
        total = sum(p.stat().st_size for p in files)
        self.assertLessEqual(total, 600_000, f"workshop-bench size {total} exceeds 0.6 MB cap")
        for p in files:
            self.assertNotIn(p.suffix.lower(), {".mp4", ".step", ".stp", ".stl"})
        ref = HERE / "reference.jpg"
        self.assertTrue(ref.is_file(), "missing reference.jpg")
        self.assertLessEqual(ref.stat().st_size, 80_000, "reference.jpg exceeds 80 KB cap")

    def test_procedural_build_and_scene_load(self):
        """build_assets.py generates valid meshes, PBR textures, look v2 files, and a loadable scene.json."""
        from ars.base.contracts.render.look import normalize_look
        from ars.base.project.loading import load_project
        import build_assets

        with tempfile.TemporaryDirectory() as tmp:
            built = build_assets.build_scene(Path(tmp), repo_root=REPO, width=640, height=360, offline=True)
            scene_path = Path(built["scene"])
            app_path = Path(built["appearance"])
            self.assertTrue(scene_path.is_file())
            self.assertTrue(app_path.is_file())
            config, _ = load_project(scene_path)
            self.assertTrue(config.solver_options.sleep)
            self.assertEqual(len(config.bodies), 0)  # blocks & pucks live in mesh-twinned packs
            self.assertEqual(len(config.objects), 8)  # 6 static room/bench/ramp + cal_blocks + slip_pucks
            self.assertEqual(len(config.model_robots), 2)
            self.assertIsNotNone(config.lighting)
            self.assertIsNotNone(config.looks)
            for key in ("ground", "workbench", "cal_blocks", "slip_pucks", "slip_ramp"):
                self.assertIn(key, config.looks)
            look_files = sorted((Path(tmp) / "evidence" / "look").glob("*.json"))
            self.assertEqual(len(look_files), 9)
            for lf in look_files:
                normalize_look(json.loads(lf.read_text(encoding="utf-8")), lf.stem, where=str(lf), scene_root=Path(tmp))
            # Ensure no host-specific paths leak into scene.json
            raw = scene_path.read_text(encoding="utf-8")
            self.assertNotRegex(raw, HOST_PATH)
            self.assertNotIn("F:\\", raw)
            # Physical honesty: no welds or kinematic attachments in any generated MJCF
            for xml_path in (Path(tmp) / "packs").rglob("model.xml"):
                xml_txt = xml_path.read_text(encoding="utf-8").lower()
                self.assertNotIn("<weld", xml_txt, f"forbidden weld found in {xml_path}")

    def test_static_props_supported_and_no_interpenetration(self):
        """Every visible static prop must touch a grounded support (<=5 mm) with zero mesh overlap (>3 mm)."""
        try:
            import mujoco  # noqa: F401
            import trimesh  # noqa: F401
        except Exception:
            self.skipTest("mujoco and trimesh required for static geometry audit")
        import build_assets

        with tempfile.TemporaryDirectory() as tmp:
            built = build_assets.build_scene(Path(tmp), repo_root=REPO, width=640, height=360, offline=True)
            if not built["use_blender"]:
                self.skipTest("Blender meshes not cached or available in offline fallback")
            audit = _audit_static_geometry(Path(tmp), REPO)

        self.assertEqual(audit["unsupported"], [], f"Floating static assemblies (>5 mm): {audit['unsupported']}")
        self.assertEqual(audit["sinking_gt_3mm"], [], f"Props sinking into floor (>3 mm): {audit['sinking_gt_3mm']}")
        self.assertEqual(audit["overlaps_gt_3mm"], [], f"Visual mesh overlaps (>3 mm): {audit['overlaps_gt_3mm']}")
        if audit["vise_pct"] is not None:
            self.assertGreaterEqual(audit["vise_pct"], 95.0, f"Vise base unsupported: {audit['vise_pct']:.1f}%")
            self.assertLessEqual(audit["vise_z_gap_mm"], 5.0, f"Vise base floats {audit['vise_z_gap_mm']:.1f} mm")
        if audit["arm_mount_gap_mm"] is not None:
            self.assertLessEqual(audit["arm_mount_gap_mm"], 2.0, f"Arm floats off mount: {audit['arm_mount_gap_mm']:.1f} mm")
            self.assertGreaterEqual(audit["arm_tray_sep_mm"], 40.0, f"Arm mount too close to tray: {audit['arm_tray_sep_mm']:.1f} mm")

    def test_collider_geoms_hidden_from_visual_render(self):
        """Every *_col collider paired with a visual mesh must use MJCF group >= 3 to prevent z-fighting."""
        try:
            import mujoco
        except Exception:
            self.skipTest("mujoco required to inspect MJCF geom groups")
        import build_assets

        with tempfile.TemporaryDirectory() as tmp:
            build_assets.build_scene(Path(tmp), repo_root=REPO, width=640, height=360, offline=True)
            leaked = []
            for xml_path in sorted((Path(tmp) / "packs").glob("*/rig/model.xml")):
                mj = mujoco.MjModel.from_xml_path(str(xml_path))
                for gid in range(mj.ngeom):
                    gn = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                    if gn.endswith("_col") and int(mj.geom_group[gid]) < 3:
                        leaked.append(f"{xml_path.parents[1].name}/{gn} (group={int(mj.geom_group[gid])})")
        self.assertEqual(leaked, [], f"Collider geoms exposed to visual renderer (missing group=3): {leaked}")

    def test_perf_hook_contract(self):
        """perf.py exposes the WP5 PERF_SPEC and prepare() contract."""
        import perf

        self.assertIn("renderer", perf.PERF_SPEC)
        self.assertLessEqual(perf.PERF_SPEC["sim_seconds"], 60.0)
        self.assertTrue(callable(perf.prepare))
        self.assertTrue(callable(perf.step_action))

    def test_baseline_json_valid(self):
        """baseline.json records deterministic perf, mechanics, and physical-honesty metrics."""
        baseline = HERE / "baseline.json"
        if not baseline.is_file():
            self.skipTest("baseline.json not yet written")
        data = json.loads(baseline.read_text(encoding="utf-8"))
        for key in ("load_s", "step_mean_ms", "render_ref_ms_per_frame", "peak_vram_mb"):
            self.assertIn(key, data["perf"])
            self.assertGreater(data["perf"][key], 0.0)
        honesty = data.get("physical_honesty")
        if honesty is not None:
            self.assertEqual(honesty["arm_scene_or_self_collisions"], 0)
            self.assertFalse(honesty["welds_or_kinematic_scripting"])
            self.assertGreater(honesty["arm_block_contacts"]["readings"], 0)
            self.assertGreater(honesty["arm_block_contacts"]["peak_normal_force_N"], 0.5)
            self.assertGreater(honesty["press_wire_contacts"]["readings"], 0)

    def test_physical_honesty_and_collision_free_cuda(self):
        """Run full 11.5 s CUDA episode and verify zero robot collisions, real contacts, and smooth motion."""
        try:
            import warp as wp
            if not wp.is_cuda_available():
                self.skipTest("CUDA device required for sleeping-blocks MuJoCo-Warp test")
        except Exception:
            self.skipTest("Warp CUDA unavailable")
        if not (REPO / "third_party" / "mujoco_menagerie" / "ufactory_xarm7").is_dir():
            self.skipTest("mujoco_menagerie submodule not initialized")

        import build_assets
        import run as wb_run

        with tempfile.TemporaryDirectory() as tmp:
            rep = wb_run.run(Path(tmp), device="cuda:0", render=None, offline=True)

        hon = rep["physical_honesty"]
        self.assertEqual(hon["arm_scene_or_self_collisions"], 0, f"Arm collisions detected: {hon['arm_collision_samples']}")
        self.assertLess(hon["arm_max_link_y_m"], 0.70, "Arm link approached back brick wall (y=0.72)")
        self.assertGreater(hon["arm_min_nonbase_z_m"], build_assets.BENCH_Z + 0.01, "Arm link grazed workbench")
        self.assertFalse(hon["welds_or_kinematic_scripting"])
        # Real contact causes block wake-up and wire bending
        self.assertGreaterEqual(hon["arm_block_contacts"]["readings"], 5)
        self.assertGreater(hon["arm_block_contacts"]["peak_normal_force_N"], 0.5)
        self.assertGreaterEqual(hon["arm_block_contacts"]["blocks_displaced_gt_1cm"], 2)
        self.assertGreaterEqual(hon["press_wire_contacts"]["readings"], 20)
        self.assertGreater(hon["press_wire_contacts"]["peak_normal_force_N"], 0.5)
        self.assertGreater(hon["puck_ramp_contacts"]["stick"], 0)
        self.assertGreater(hon["puck_ramp_contacts"]["slide"], 0)
        # Smooth C2 motion
        self.assertLess(hon["arm_smoothness"]["p95_joint_vel_rad_s"], 2.0)
        self.assertLess(hon["arm_smoothness"]["p95_joint_acc_rad_s2"], 8.0)
        # All 5 mechanics invariants hold
        mech = rep["mechanics"]
        self.assertLess(mech["sleeping"]["min_awake_before_strike"], mech["sleeping"]["ntree_total"])
        self.assertLess(mech["sleeping"]["final_awake"], mech["sleeping"]["ntree_total"] - 5)
        self.assertGreaterEqual(mech["sleeping"]["max_awake_during_strike"], mech["sleeping"]["min_awake_before_strike"])
        self.assertLess(mech["slip_sensing"]["slide"]["mean_error_vs_analytic_mps"], 0.06)
        self.assertLess(mech["plasticity"]["rest_error_max_deg"], 0.5)
        self.assertAlmostEqual(mech["dc_motor_vs_pid"]["dc_final_deg"], mech["dc_motor_vs_pid"]["dc_analytic_stall_deg"], delta=1.0)
        self.assertLess(abs(mech["dc_motor_vs_pid"]["pid_error_deg"]), 0.5)
        self.assertGreater(mech["winch"]["peak_lift_m"], 0.28)
        self.assertLess(mech["winch"]["slack_max_abs_force_N"], 0.1)


if __name__ == "__main__":
    unittest.main()
