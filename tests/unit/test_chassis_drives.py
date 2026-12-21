"""Chassis drive coordinates, force limits, and physical TidyBot++ pilot."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ars.world.robots.drives import ackermann, differential, mecanum, skid, swerve, tracked
from ars.world.robots.drives.dynamic_planar import effort
from ars.world.robots.manager import RobotManager
from ars.base.contracts.robots.parts import validate_part

ROOT = Path(__file__).resolve().parents[2]


class ChassisDrives(unittest.TestCase):
    def test_wheel_rates_and_encoder_odometry(self):
        centres = np.array([[.35, .26], [.35, -.26], [-.35, .26], [-.35, -.26]])
        radii = np.full(4, .08)
        for drive in (differential, skid, tracked):
            with self.subTest(drive=drive.__name__):
                rates = drive.commands([.4, .3, -.2], centres[:, 1], radii)
                np.testing.assert_allclose(drive.odometry(rates, centres[:, 1], radii), [.4, 0, -.2])
        twist = [.12, -.31, .28]
        matrix = mecanum.jacobian(centres, np.zeros(4), np.deg2rad([-45, 45, 45, -45]), radii)
        np.testing.assert_allclose(mecanum.odometry(mecanum.commands(twist, matrix), matrix), twist)
        angles, rates = swerve.commands(twist, centres, radii, np.zeros(4))
        np.testing.assert_allclose(swerve.odometry(rates, angles, centres, radii), twist)
        centres[:, 0] += .35
        for speed in (.2, -.2):
            angles, rates = ackermann.commands((speed, 0, 2), centres, radii, min_radius=1)
            np.testing.assert_allclose(ackermann.odometry(rates, angles, centres, radii), [speed, 0, .2], atol=1e-12)

    def test_planar_chassis_strafe_stop_and_arm_mount(self):
        import mujoco
        for pack_id, mass_kg in (('stanford-tidybot-plus-plus', 34.), ('xlerobot-3omni', 10.205318)):
            with self.subTest(pack=pack_id):
                pack = ROOT / "content/robots/mobile_bases" / pack_id
                part = validate_part(json.loads((pack / "part.json").read_bytes()))
                limits = {key: q["value"] for key, q in {**part["properties"], **part["base"]["actuator_limits"]}.items()}
                polygon = np.array(limits["support_polygon_m"])
                self.assertTrue(np.all(polygon.min(axis=0) < 0))
                self.assertTrue(np.all(polygon.max(axis=0) > 0))
                plate = next(p for p in part["ports"] if p["id"] == "top_plate")
                with tempfile.TemporaryDirectory(dir=os.environ.get("ARS_TEST_TMP")) as tmp:
                    manager = RobotManager(pack, tmp)
                    model = mujoco.MjModel.from_xml_path(str(manager.prepare(pack / "manifest.json", base_mode="dynamic_planar").xml))
                    self.assertAlmostEqual(float(model.body(plate["frame"]["body"]).mass[0]), mass_kg)
                    data = mujoco.MjData(model)
                    dt = model.opt.timestep
                    for target_y in (.2, 0):
                        for _ in range(round(1.0 / dt)):
                            data.ctrl[:] = effort([0, target_y, 0], data.qvel, data.qpos[2], dt,
                                                  model.body_subtreemass[1], limits["inertia_kg_m2"][2], limits, holonomic=True)
                            mujoco.mj_step(model, data)
                        np.testing.assert_allclose(data.qvel, [0, target_y, 0], atol=1e-7)
                    self.assertAlmostEqual(data.qpos[1], .2, places=5)

    def test_dynamic_planar_articulated_schur_inertia(self):
        import mujoco
        from types import SimpleNamespace
        from ars.world.robots.drives.live import Drive

        pack = ROOT / "content/robots/mobile_manipulators/galbot-one-golf"
        part = validate_part(json.loads((pack / "part.json").read_bytes()))
        with tempfile.TemporaryDirectory(dir=os.environ.get("ARS_TEST_TMP")) as tmp:
            mgr = RobotManager(pack, tmp)
            prep = mgr.prepare(pack / "manifest.json", base_mode="dynamic_planar")
            model = mujoco.MjModel.from_xml_path(str(prep.xml))
            model.opt.timestep = 0.005
            coords = {model.joint(i).name: int(model.jnt_qposadr[i]) for i in range(model.njnt)}
            dofs = {model.joint(i).name: int(model.jnt_dofadr[i]) for i in range(model.njnt)}
            drv = Drive(SimpleNamespace(semantics=prep.ir.semantics, support={**part, "timestep_s": 0.005}, coordinates=coords, dofs=dofs), model=model)
            # Articulated upper body decouples at instantaneous base acceleration: Schur eff_inertia < locked inertia
            self.assertLess(drv.eff_inertia, drv.inertia * 0.6)
            data = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model, data, model.key(prep.ir.semantics["home"]).id)
            mujoco.mj_forward(model, data)
            from ars.world.robots.drives.checklist import skid_motion
            # 1) Yaw-rate tracking at 5 ms must track 0.4 rad/s without locked-inertia overshoot (old gain: 0.41155 rad/s)
            txt = Path(prep.xml).read_text(encoding="utf-8")
            fxml = Path(prep.xml).parent / "galbot_floor.xml"
            fxml.write_text(txt.replace("<worldbody>", '<worldbody><geom name="floor" type="plane" size="20 20 0.1" condim="3" friction="1 0.005 0.0001"/>', 1), encoding="utf-8")
            fm = mujoco.MjModel.from_xml_path(str(fxml))
            fm.opt.timestep = 0.005
            rows = {r["segment"]: r for r in skid_motion(fm, drv, control_hz=100.0)}
            self.assertAlmostEqual(float(rows["turn"]["achieved"][2]), 0.4, delta=0.002)
            # 2) Perturbed CPU hold at 5 ms must damp yaw and keep TCP drift <2 mm (old gain oscillates >20 mm)
            data = mujoco.MjData(fm)
            mujoco.mj_resetDataKeyframe(fm, data, fm.key(prep.ir.semantics["home"]).id)
            mujoco.mj_forward(fm, data)
            data.qvel[2] = 0.02
            sids = [fm.site(v["site"]).id for v in prep.ir.semantics["tcp_frames"].values()]
            p0 = [data.site_xpos[s].copy() for s in sids]
            max_tcp_drift = 0.0
            for _ in range(400):
                for act, cmd in drv.apply([0.0, 0.0, 0.0], data.qpos, data.qvel, 0.0, 0.005).items():
                    data.ctrl[fm.actuator(act).id] = cmd
                mujoco.mj_step(fm, data)
                max_tcp_drift = max(max_tcp_drift, max(float(np.linalg.norm(data.site_xpos[s] - p)) for s, p in zip(sids, p0)))
            self.assertLess(max_tcp_drift, 0.002)
            self.assertLess(abs(float(data.qvel[2])), 1e-3)
