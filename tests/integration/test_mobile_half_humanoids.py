"""Acceptance checks for all 10 wheeled mobile half-humanoid whole-body packs,
their 10 bare-wrist (`-nohand`) variants, 11 stock end-effector part packs, and
`ars robots compose-tree` composition equivalence and interchangeability.
"""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np

from ars.base.contracts.robots.parts import validate_part
from ars.world.robots.drives.checklist import skid_motion
from ars.world.robots.drives.live import Drive
from ars.world.robots.manager import RobotManager
from ars.world.robots.parts.compose import compose_tree

from ars.world.robots.parts.registry import part_files

REPO = Path(__file__).resolve().parents[2]

PART_PATHS = {p.parent.name: str(p.parent.relative_to(REPO)) for p in part_files(REPO)}

PACKS = {
    "tianji-gento-skye-v4": {
        "base_mode": None,
        "expected_mass_kg": 224.70,
        "mass_tol_kg": 1.0,
        "expected_nu": 29,
        "min_straight_vx": 0.17,
        "min_turn_wz": 0.34,
        "min_strafe_vy": 0.17,
        "stock_ee": ("tianji-gento-gripper", "tianji-gento-gripper"),
        "max_stock_tcp_mm": 1.0,
    },
    "sharpa-d01-w": {
        "base_mode": None,
        "expected_mass_kg": 106.49,
        "mass_tol_kg": 1.0,
        "expected_nu": 74,
        "min_straight_vx": 0.18,
        "min_turn_wz": 0.36,
        "min_strafe_vy": 0.18,
        "stock_ee": ("sharpa-d01-hand-left", "sharpa-d01-hand-right"),
        "max_stock_tcp_mm": 1.0,
    },
    "galbot-one-golf": {
        "base_mode": "dynamic_planar",
        "expected_mass_kg": 95.41,
        "mass_tol_kg": 1.0,
        "expected_nu": 26,
        "min_straight_vx": 0.18,
        "min_turn_wz": 0.36,
        "min_strafe_vy": 0.18,
        "stock_ee": ("galbot-one-gripper", "galbot-one-gripper"),
        "max_stock_tcp_mm": 6.0,
    },
    "rainbow-rby1a": {
        "base_mode": None,
        "expected_mass_kg": 128.73,
        "mass_tol_kg": 1.0,
        "expected_nu": 26,
        "min_straight_vx": 0.18,
        "min_turn_wz": 0.36,
        "min_strafe_vy": None,
        "stock_ee": ("rainbow-rby1a-gripper", "rainbow-rby1a-gripper"),
        "max_stock_tcp_mm": 1.0,
    },
    "rainbow-rby1m": {
        "base_mode": None,
        "expected_mass_kg": 137.48,
        "mass_tol_kg": 1.0,
        "expected_nu": 28,
        "min_straight_vx": 0.18,
        "min_turn_wz": 0.36,
        "min_strafe_vy": 0.18,
        "stock_ee": ("rainbow-rby1m-gripper", "rainbow-rby1m-gripper"),
        "max_stock_tcp_mm": 1.0,
    },
    "agibot-g2": {
        "base_mode": None,
        "expected_mass_kg": 191.84,
        "mass_tol_kg": 1.0,
        "expected_nu": 32,
        "min_straight_vx": 0.18,
        "min_turn_wz": 0.36,
        "min_strafe_vy": 0.18,
        "stock_ee": ("agibot-omnipicker", "agibot-omnipicker"),
        "max_stock_tcp_mm": 1.0,
    },
    "robotis-ffw-sg2-whole": {
        "base_mode": None,
        "expected_mass_kg": 94.43,
        "mass_tol_kg": 1.0,
        "expected_nu": 25,
        "min_straight_vx": 0.18,
        "min_turn_wz": 0.36,
        "min_strafe_vy": 0.18,
        "stock_ee": ("robotis-rh-p12-rn", "robotis-rh-p12-rn"),
        "max_stock_tcp_mm": 1.0,
    },
    "galaxea-r1-pro-whole": {
        "base_mode": None,
        "expected_mass_kg": 92.83,
        "mass_tol_kg": 1.0,
        "expected_nu": 26,
        "min_straight_vx": 0.18,
        "min_turn_wz": 0.36,
        "min_strafe_vy": 0.18,
        "stock_ee": ("galaxea-g1z-gripper", "galaxea-g1z-gripper"),
        "max_stock_tcp_mm": 1.0,
    },
    "airbot-mmk2": {
        "base_mode": None,
        "expected_mass_kg": 74.08,
        "mass_tol_kg": 1.0,
        "expected_nu": 19,
        "min_straight_vx": 0.18,
        "min_turn_wz": 0.36,
        "min_strafe_vy": None,
        "stock_ee": ("airbot-g2-gripper", "airbot-g2-gripper"),
        "max_stock_tcp_mm": 1.0,
    },
    "astribot-s1": {
        "base_mode": "dynamic_planar",
        "expected_mass_kg": 53.73,
        "mass_tol_kg": 1.0,
        "expected_nu": 25,
        "min_straight_vx": 0.18,
        "min_turn_wz": 0.36,
        "min_strafe_vy": 0.18,
        "stock_ee": ("astribot-s1-gripper", "astribot-s1-gripper"),
        "max_stock_tcp_mm": 1.0,
    },
}


class MobileHalfHumanoidsAcceptanceTests(unittest.TestCase):
    def _prepare(self, pack_dir: Path, cache_dir: Path, base_mode=None):
        mgr = RobotManager(source_root=pack_dir, cache_root=cache_dir)
        prep = mgr.prepare(pack_dir / "manifest.json", base_mode=base_mode)
        part = validate_part(json.loads((pack_dir / "part.json").read_text(encoding="utf-8")))
        return prep, part

    def test_structure_efforts_and_home_pose(self):
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td)
            for pack_id, spec in PACKS.items():
                with self.subTest(pack=pack_id):
                    prep, _ = self._prepare(REPO / "content/robots/mobile_manipulators" / pack_id, cache, spec["base_mode"])
                    m = mujoco.MjModel.from_xml_path(str(prep.xml))
                    d = mujoco.MjData(m)
                    sem = prep.ir.semantics
                    self.assertAlmostEqual(float(np.sum(m.body_mass)), spec["expected_mass_kg"], delta=spec["mass_tol_kg"])
                    self.assertEqual(m.nu, spec["expected_nu"])
                    for bi in range(1, m.nbody):
                        if m.body_dofnum[bi] > 0 and not m.body(bi).name.startswith("ars_base_"):
                            self.assertGreater(float(m.body_mass[bi]), 0.0)
                            self.assertTrue(np.all(m.body_inertia[bi] > 0.0))
                    for ai in range(m.nu):
                        self.assertTrue(bool(m.actuator_forcelimited[ai]))
                        self.assertGreater(float(np.max(np.abs(m.actuator_forcerange[ai]))), 0.0)
                    mujoco.mj_resetDataKeyframe(m, d, m.key(sem["home"]).id)
                    mujoco.mj_forward(m, d)
                    self.assertEqual(d.ncon, 0)
                    self.assertIn("left", sem["tcp_frames"])
                    self.assertIn("right", sem["tcp_frames"])

    def test_drive_and_cpu_hold(self):
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td)
            for pack_id, spec in PACKS.items():
                with self.subTest(pack=pack_id):
                    prep, part = self._prepare(REPO / "content/robots/mobile_manipulators" / pack_id, cache, spec["base_mode"])
                    xml_text = Path(prep.xml).read_text(encoding="utf-8")
                    floor_xml = Path(prep.xml).parent / f"{pack_id}_floor.xml"
                    floor_xml.write_text(
                        xml_text.replace("<worldbody>", '<worldbody><geom name="floor" type="plane" size="20 20 0.1" condim="3" friction="1 0.005 0.0001"/>', 1),
                        encoding="utf-8",
                    )
                    fm = mujoco.MjModel.from_xml_path(str(floor_xml))
                    vdt = float(part["properties"]["verified_timestep_s"]["value"])
                    fm.opt.timestep = min(vdt, 0.002)
                    coords = {fm.joint(i).name: int(fm.jnt_qposadr[i]) for i in range(fm.njnt)}
                    dofs = {fm.joint(i).name: int(fm.jnt_dofadr[i]) for i in range(fm.njnt)}
                    binding = SimpleNamespace(
                        semantics=prep.ir.semantics,
                        support={**part, "timestep_s": float(fm.opt.timestep)},
                        coordinates=coords,
                        dofs=dofs,
                    )
                    drive = Drive(binding, model=fm)
                    rows = {r["segment"]: r for r in skid_motion(fm, drive, control_hz=100.0)}
                    self.assertGreaterEqual(rows["straight"]["achieved"][0], spec["min_straight_vx"])
                    self.assertGreaterEqual(rows["turn"]["achieved"][2], spec["min_turn_wz"])
                    if spec["min_strafe_vy"] is not None:
                        self.assertGreaterEqual(rows["strafe"]["achieved"][1], spec["min_strafe_vy"])
                    self.assertLessEqual(float(np.linalg.norm(rows["stop"]["achieved"])), 0.02)

    def test_catalog_lists_whole_and_bare_wrist_alike(self):
        cat = json.loads((REPO / "docs/robots/catalog.json").read_text(encoding="utf-8"))
        for pack_id, spec in PACKS.items():
            bare_id = f"{pack_id}-nohand"
            self.assertIn(pack_id, cat)
            self.assertIn(bare_id, cat)
            self.assertEqual(cat[pack_id]["kind"], "whole robot")
            self.assertEqual(cat[bare_id]["kind"], "whole robot")
            bare_part = validate_part(json.loads((REPO / "content/robots/mobile_manipulators" / bare_id / "part.json").read_text(encoding="utf-8")))
            port_ids = {p["id"] for p in bare_part["ports"] if p["direction"] == "provides" and p["kind"] == "mech.flange"}
            self.assertEqual(port_ids, {"left_flange", "right_flange"})
            for ee_id in set(spec["stock_ee"]):
                self.assertIn(ee_id, cat)
                self.assertIn(cat[ee_id]["kind"], ("gripper", "hand"))

    def test_bare_plus_stock_reproduces_original_and_swaps_end_effectors(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache = root / "cache"
            cache.mkdir()
            menagerie = REPO / "third_party/mujoco_menagerie"

            # 1. Verify bare + stock reproduces the original pack for all 10 robots
            for pack_id, spec in PACKS.items():
                with self.subTest(bare_plus_stock=pack_id):
                    bare_id = f"{pack_id}-nohand"
                    ee_l, ee_r = spec["stock_ee"]
                    out_dir = root / f"{pack_id}-stock"
                    compose_tree(
                        {
                            "schema": "ars.robot-composition.v1",
                            "name": f"{pack_id}-stock",
                            "root": {"part": {"pack": f"content/robots/mobile_manipulators/{bare_id}"}, "instance": "body"},
                            "edges": [
                                {
                                    "parent": "body",
                                    "port": "left_flange",
                                    "child_port": "mount",
                                    "child": {"part": {"pack": PART_PATHS[ee_l]}, "instance": "left_ee"},
                                },
                                {
                                    "parent": "body",
                                    "port": "right_flange",
                                    "child_port": "mount",
                                    "child": {"part": {"pack": PART_PATHS[ee_r]}, "instance": "right_ee"},
                                },
                            ],
                        },
                        out_dir,
                        repo=REPO,
                        source_root=menagerie,
                        cache_root=cache,
                        reference_assets=True,
                    )
                    orig_prep, _ = self._prepare(REPO / "content/robots/mobile_manipulators" / pack_id, cache, None)
                    comp_prep = RobotManager(out_dir, cache).prepare(out_dir / "manifest.json")
                    om = mujoco.MjModel.from_xml_path(str(orig_prep.xml))
                    od = mujoco.MjData(om)
                    mujoco.mj_resetDataKeyframe(om, od, 0)
                    mujoco.mj_forward(om, od)
                    cm = mujoco.MjModel.from_xml_path(str(comp_prep.xml))
                    cd = mujoco.MjData(cm)
                    mujoco.mj_resetDataKeyframe(cm, cd, 0)
                    mujoco.mj_forward(cm, cd)

                    self.assertEqual(cm.njnt, om.njnt)
                    self.assertEqual(cm.nu, om.nu)
                    self.assertAlmostEqual(float(np.sum(cm.body_mass)), float(np.sum(om.body_mass)), delta=0.1)
                    o_l = od.site_xpos[om.site(orig_prep.ir.semantics["tcp_frames"]["left"]["site"]).id]
                    o_r = od.site_xpos[om.site(orig_prep.ir.semantics["tcp_frames"]["right"]["site"]).id]
                    c_l = cd.site_xpos[cm.site("left_ee__tcp").id]
                    c_r = cd.site_xpos[cm.site("right_ee__tcp").id]
                    self.assertLessEqual(float(np.linalg.norm(c_l - o_l)) * 1000.0, spec["max_stock_tcp_mm"])
                    self.assertLessEqual(float(np.linalg.norm(c_r - o_r)) * 1000.0, spec["max_stock_tcp_mm"])

            # 2. Verify bare + 2 alternative library end-effectors (parallel gripper + dexterous hands) build & hold
            for alt_name, al, ar in [
                ("robotiq-2f85", "robotiq-2f85", "robotiq-2f85"),
                ("wuji-hand", "wuji-hand-left", "wuji-hand-right"),
            ]:
                with self.subTest(alt_ee=alt_name):
                    out_alt = root / f"rainbow-rby1a-{alt_name}"
                    compose_tree(
                        {
                            "schema": "ars.robot-composition.v1",
                            "name": f"rainbow-rby1a-{alt_name}",
                            "root": {"part": {"pack": "content/robots/mobile_manipulators/rainbow-rby1a-nohand"}, "instance": "body"},
                            "edges": [
                                {
                                    "parent": "body",
                                    "port": "left_flange",
                                    "child_port": "mount",
                                    "child": {"part": {"pack": PART_PATHS[al]}, "instance": "left_ee"},
                                },
                                {
                                    "parent": "body",
                                    "port": "right_flange",
                                    "child_port": "mount",
                                    "child": {"part": {"pack": PART_PATHS[ar]}, "instance": "right_ee"},
                                },
                            ],
                        },
                        out_alt,
                        repo=REPO,
                        source_root=menagerie,
                        cache_root=cache,
                        reference_assets=True,
                    )
                    prep = RobotManager(out_alt, cache).prepare(out_alt / "manifest.json")
                    txt = Path(prep.xml).read_text(encoding="utf-8")
                    f_xml = Path(prep.xml).parent / "hold_floor.xml"
                    f_xml.write_text(txt.replace("<worldbody>", '<worldbody><geom name="floor" type="plane" size="5 5 0.1"/>', 1), encoding="utf-8")
                    m = mujoco.MjModel.from_xml_path(str(f_xml))
                    m.opt.timestep = 0.002
                    d = mujoco.MjData(m)
                    mujoco.mj_resetDataKeyframe(m, d, 0)
                    mujoco.mj_forward(m, d)
                    sids = [m.site(v["site"]).id for v in prep.ir.semantics["tcp_frames"].values()]
                    p0 = [d.site_xpos[s].copy() for s in sids]
                    for _ in range(500):
                        mujoco.mj_step(m, d)
                    drift = max(float(np.linalg.norm(d.site_xpos[s] - p)) for s, p in zip(sids, p0))
                    self.assertLess(drift, 0.005)


    def test_sampler_counts_arms_and_sampled_build_succeeds(self):
        from ars.world.robots.parts import draw
        from ars.world.robots.parts.index import build

        index = build(REPO)
        req = draw.requirements(index, {"support": {"class": "support.mobile_base"}, "arms": 2})
        bare_candidates = []
        for pack_id, spec in PACKS.items():
            whole = f"content/robots/mobile_manipulators/{pack_id}"
            bare = f"content/robots/mobile_manipulators/{pack_id}-nohand"
            wi = draw.identity(index, [whole])
            bi = draw.identity(index, [bare])
            with self.subTest(pack=pack_id):
                self.assertEqual(wi["arm_count"], 2)
                self.assertEqual(len(wi["ee"]), 1)
                self.assertEqual(draw.unmet(wi, req), [])
                self.assertEqual(bi["arm_count"], 2)
                self.assertEqual(bi["ee"], [])
                self.assertEqual(draw.unmet(bi, req), [])
            ee_l, ee_r = spec["stock_ee"]
            pi = draw.identity(index, [bare, PART_PATHS[ee_l]])
            self.assertEqual(pi["arm_count"], 2)
            self.assertTrue(draw.has_end_effector(dict(pair=pi["pair"], identity=pi)))
            bare_candidates.append(
                dict(
                    manifest=f"{bare}+stock",
                    pack_id=pack_id,
                    bare=bare,
                    ee_l=PART_PATHS[ee_l],
                    ee_r=PART_PATHS[ee_r],
                    pair=pi["pair"],
                    identity=pi,
                )
            )

        picked = draw.pick(42, bare_candidates)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache = root / "cache"
            cache.mkdir()
            out_dir = root / f"sampled-{picked['pack_id']}"
            compose_tree(
                {
                    "schema": "ars.robot-composition.v1",
                    "name": f"sampled-{picked['pack_id']}",
                    "root": {"part": {"pack": picked["bare"]}, "instance": "body"},
                    "edges": [
                        {
                            "parent": "body",
                            "port": "left_flange",
                            "child_port": "mount",
                            "child": {"part": {"pack": picked["ee_l"]}, "instance": "left_ee"},
                        },
                        {
                            "parent": "body",
                            "port": "right_flange",
                            "child_port": "mount",
                            "child": {"part": {"pack": picked["ee_r"]}, "instance": "right_ee"},
                        },
                    ],
                },
                out_dir,
                repo=REPO,
                source_root=REPO / "third_party/mujoco_menagerie",
                cache_root=cache,
                reference_assets=True,
            )
            prep = RobotManager(out_dir, cache).prepare(out_dir / "manifest.json")
            m = mujoco.MjModel.from_xml_path(str(prep.xml))
            self.assertEqual(m.nu, PACKS[picked["pack_id"]]["expected_nu"])

if __name__ == "__main__":
    unittest.main()
