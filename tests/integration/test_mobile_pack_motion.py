"""Checklist and flat-ground motion of the imported mobile support packs."""
import json
from pathlib import Path
import unittest

import mujoco
import numpy as np

from ars.base.contracts.robots.parts import validate_part
from ars.world.robots.drives.checklist import segments, skid_motion
from ars.world.robots.importers.mjcf import parse
from ars.world.robots.validation import validate_semantics


PACKS = Path(__file__).resolve().parents[2] / "content/robots/mobile_bases"
TRACKED = {"agilex-bunker-mini-2": (56, 25), "agilex-bunker-pro-2": (225, 120)}


def compiled_pack(pack):
    part = validate_part(json.loads((pack / "part.json").read_bytes()))
    semantics = json.loads((pack / "semantics.json").read_bytes())
    path = pack / json.loads((pack / "manifest.json").read_bytes())["entry"]
    ir = parse(path, {}, semantics)
    validate_semantics(ir)
    spec = mujoco.MjSpec.from_string(ir.native["xml"])
    spec.modelfiledir = str(path.parent)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, .01], rgba=[.58, .56, .54, 1])
    spec.worldbody.add_light(pos=[0, -1, 3], dir=[0, 0, -1])
    return spec.compile(), part


class MobilePackTests(unittest.TestCase):
    def test_tracked_support_and_motion(self):
        for slug, (mass, payload) in TRACKED.items():
            with self.subTest(pack=slug):
                model, part = compiled_pack(PACKS / slug)
                props = part["properties"]
                self.assertAlmostEqual(model.body("chassis").mass[0], mass)
                self.assertEqual(props["mass_kg"]["value"], mass)
                self.assertEqual(props["payload_kg"]["value"], payload)
                self.assertEqual(part["tags"]["ars:class"]["value"], "support.mobile_base")
                ports = {p["id"] for p in part["ports"]}
                self.assertEqual(ports, {"top_plate", "rail_left", "rail_right"})
                self.assertEqual(ports, {z["id"] for z in part["exposes"]["mount_zones"]})
                polygon = np.asarray(props["support_polygon_m"]["value"])
                self.assertEqual(polygon.shape, (4, 2))
                com = model.body("chassis").ipos[:2]
                self.assertTrue(np.all((polygon.min(axis=0) < com) & (com < polygon.max(axis=0))))
                for key in ("max_speed_m_s", "max_accel_m_s2", "max_yaw_rad_s", "max_yaw_accel_rad_s2", "traction_mu"):
                    self.assertGreater(props[key]["value"], 0)
                    self.assertTrue(props[key]["source"])
                for label, command, achieved in segments(model, part):
                    with self.subTest(segment=label):
                        np.testing.assert_allclose(achieved, command, rtol=.05, atol=.002)

DIFFERENTIAL = {"robotnik-rb-theron": (70, 200), "adept-powerbot": (120, 75), "halodi-eve-r3-base": (16.844552479999997, 63.76536576), "turtlebot4-standard": (3.945, 9), "interbotix-locobot-kobuki": (2.9719949999999997, 4.428005), "kobuki-small-battery": (2.4, 5), "irobot-create-3": (2.91, 9), "trossen-slate": (40, 70), "agilex-tracer-v1": (30, 100), "mir-100": (62.5, 100), "mir-250": (97, 250), "agilex-tracer-2": (55, 150), "fetch-freight-100": (68, 100), "pal-pmb2": (40, 100), "nvidia-nova-carter": (49.6, 50), "agilex-tracer-mini": (19.5, 50), "hello-robot-stretch-3-base": (16.104978593449832, 8.395021406550168), "rainbow-rby1a-base": (50, 80), "robotnik-rb1-base": (30, 50), "neobotix-mp-400": (70, 100), "neobotix-mp-500": (70, 80), "omron-ld-60": (62, 60), "omron-ld-90": (62, 90), "clearpath-dingo-d": (12, 20), "adept-pioneer-3dx": (9, 17)}


def wheel_segments(model, part, frame=None, frame_period=.05):
    from ars.world.robots.drives import differential

    data = mujoco.MjData(model)
    dt = model.opt.timestep
    mujoco.mj_step(model, data, nstep=round(.5 / dt))
    props = part["properties"]
    lateral = np.array(props["drive_wheel_centres_m"]["value"])[:, 1]
    radii = np.full(2, props["wheel_radius_m"]["value"])
    contact_ids = [i for i in range(model.ngeom) if model.geom(i).name.startswith("contact")]
    wheels = sorted({model.geom_bodyid[geom] for geom in contact_ids})  # a wheel may touch through several geoms
    contacts = {geom: wheels.index(model.geom_bodyid[geom]) for geom in contact_ids}
    axle = np.mean(props["drive_wheel_centres_m"]["value"], axis=0)
    drive_dof = [model.joint(f"wheel{i}").dofadr[0] for i in range(2)]
    body_id = model.body("chassis").id
    wrench = np.empty(6)
    velocity = np.empty(6)
    for label, target in [("straight", (.2, 0, 0)), ("turn", (0, 0, .4)), ("stop", (0, 0, 0))]:
        data.ctrl[:] = differential.commands(target, lateral, radii)
        samples, encoder = [], []
        minimum = np.full(len(wheels), np.inf)
        for i in range(round(2 / dt)):
            mujoco.mj_step(model, data)
            normal = np.zeros(len(wheels))
            for index, contact in enumerate(data.contact):
                if 0 not in model.geom_bodyid[contact.geom]:
                    continue
                for geom in contact.geom:
                    if geom in contacts:
                        mujoco.mj_contactForce(model, data, index, wrench)
                        normal[contacts[geom]] += wrench[0]
            minimum = np.minimum(minimum, normal)
            if frame and i % round(frame_period / dt) == 0:
                frame(data)
            if i >= round(1 / dt) and i % round(.01 / dt) == 0:
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, body_id, velocity, 1)
                samples.append([velocity[3]-velocity[2]*axle[1], velocity[4]+velocity[2]*axle[0], velocity[2]])
                encoder.append(differential.odometry(data.qvel[drive_dof], lateral, radii))
        yield dict(segment=label, command=target, achieved=np.mean(samples, axis=0).tolist(),
                   odometry=np.mean(encoder, axis=0).tolist(), min_load_N=minimum.tolist())


class DifferentialPackTests(unittest.TestCase):
    def test_support_and_wheel_tracking(self):
        for slug, (mass, payload) in DIFFERENTIAL.items():
            with self.subTest(pack=slug):
                model, part = compiled_pack(PACKS / slug)
                props = part["properties"]
                self.assertAlmostEqual(model.body_subtreemass[model.body("chassis").id], mass)
                self.assertEqual(props["mass_kg"]["value"], mass)
                self.assertEqual(props["payload_kg"]["value"], payload)
                self.assertIn("top_plate", {p["id"] for p in part["ports"]})
                polygon = np.array(props["support_polygon_m"]["value"])
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)
                displacement = data.subtree_com[model.body("chassis").id, :2] - polygon
                edge = np.roll(polygon, -1, axis=0) - polygon
                side = edge[:, 0] * displacement[:, 1] - edge[:, 1] * displacement[:, 0]
                self.assertTrue(np.all(side > 0) or np.all(side < 0))
                for key in ("max_speed_m_s", "max_accel_m_s2", "max_yaw_rad_s", "max_yaw_accel_rad_s2", "traction_mu"):
                    self.assertTrue(props[key]["source"])
                    self.assertGreater(props[key]["value"], 0)
                for row in wheel_segments(model, part):
                    with self.subTest(segment=row["segment"]):
                        self.assertGreater(min(row["min_load_N"]), 0)
                        np.testing.assert_allclose(row["achieved"], row["command"], atol=.005)
                        np.testing.assert_allclose(row["odometry"], row["achieved"], atol=.005)

class OffsetBogieTests(unittest.TestCase):
    def test_hsr_straight_turn_strafe_and_stop(self):
        from test_steered_pack_motion import planar_motion

        model, part = compiled_pack(PACKS / "toyota-hsr-base")
        self.assertAlmostEqual(model.body_subtreemass[model.body("chassis").id], 22.05739)
        self.assertEqual(part["properties"]["wheel_mode"]["value"], "pending")
        self.assertEqual(part["ports"][0]["id"], "top_plate")
        self.assertEqual(len(part["properties"]["support_polygon_m"]["value"]), 4)
        for row in planar_motion(model, part):
            np.testing.assert_allclose(row["achieved"], row["command"], atol=.005)

SKID_PACKS = {
    'husarion-panther': (55, 120, 'physics'),
    'husarion-lynx': (38.8, 65, 'physics'),
    'husarion-rosbot-xl': (3.984, 10, 'physics'),
    'clearpath-husky-a300': (80, 100, 'physics'),
    'clearpath-jackal': (17, 20, 'physics'),
    'clearpath-husky-a200': (50, 75, 'dynamic_planar'),
    'clearpath-warthog': (280, 272, 'physics'),
    'segway-rmp-440-le': (120, 90, 'physics'),
    'robotnik-summit-xl': (45, 20, 'dynamic_planar'),
    'agilex-scout-2': (68, 50, 'physics'),
    'agilex-scout-mini': (20, 10, 'physics'),
    'pioneer-3-at': (12, 12, 'physics'),
    'seekur-jr': (77, 40, 'physics'),
}


class SkidPackTests(unittest.TestCase):
    def test_skid_packs(self):
        from test_steered_pack_motion import load

        for slug, (mass, payload, mode) in SKID_PACKS.items():
            with self.subTest(pack=slug):
                pack = PACKS / slug
                model, part = compiled_pack(pack)
                props = part["properties"]
                self.assertEqual(part["base"]["kind"], mode)
                self.assertAlmostEqual(model.body_subtreemass[model.body("chassis").id], mass)
                self.assertEqual(props["payload_kg"]["value"], payload)
                self.assertIn("top_plate", [port["id"] for port in part["ports"]])
                self.assertEqual(len(props["support_polygon_m"]["value"]), 4)
                for key in ("wheelbase_m", "track_gauge_m", "max_speed_m_s", "max_accel_m_s2",
                            "max_yaw_rad_s", "max_yaw_accel_rad_s2", "traction_mu", "wheel_torque_Nm"):
                    self.assertTrue(props[key]["source"])
                    self.assertGreater(props[key]["value"], 0)
                if mode == "dynamic_planar":
                    self.assertEqual(props["wheel_mode"]["value"], "pending")
                    for label, target, achieved in segments(model, part):
                        with self.subTest(segment=label):
                            np.testing.assert_allclose(achieved, target, atol=.005)
                else:
                    model, _, drive = load(pack)
                    for row in skid_motion(model, drive):
                        with self.subTest(segment=row["segment"]):
                            self.assertGreater(min(row["min_load_N"]), 0)
                            np.testing.assert_allclose(row["achieved"], row["command"], atol=.005)
                            np.testing.assert_allclose(row["odometry"], row["achieved"], atol=.005)


class MobileGeometryTests(unittest.TestCase):

    def test_top_plate_seats_on_mounting_surface(self):
        # Sample the Tracer extrusion crown and the center of the Husky PACS plate.
        for slug, xy in [("agilex-tracer-2", (.122, -.106)), ("clearpath-husky-a300", (0., 0.))]:
            with self.subTest(pack=slug):
                model, part = compiled_pack(PACKS / slug)
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)
                ray = np.array([*xy, 1.])
                hit = np.array([-1], np.int32)
                distance = mujoco.mj_ray(model, data, ray, np.array([0., 0., -1.]),
                                         np.array([1, 1, 1, 0, 0, 0], np.uint8), 1, -1, hit)
                self.assertGreaterEqual(hit[0], 0)
                deck = next(port for port in part["ports"] if port["id"] == "top_plate")
                self.assertAlmostEqual(1. - distance, deck["frame"]["position"][2], delta=.001)

    def test_omron_platform_has_outward_faces(self):
        for slug in ("omron-ld-60", "omron-ld-90"):
            with self.subTest(pack=slug):
                model, _ = compiled_pack(PACKS / slug)
                mesh = model.mesh("platform").id
                start = model.mesh_vertadr[mesh]
                vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]].astype(float)
                start = model.mesh_faceadr[mesh]
                faces = model.mesh_face[start:start + model.mesh_facenum[mesh]]
                a, b, c = vertices[faces].transpose(1, 0, 2)
                signed_volume = np.einsum("ij,ij->", a, np.cross(b, c)) / 6
                self.assertGreater(signed_volume, 0.)
