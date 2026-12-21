"""Sensor bindings (NOTE-sensor-parts §f): body+pose attachments, scene lowering and the collision checks that refuse
a camera the hand would hit."""
import json
from pathlib import Path
import tempfile
import unittest

from scipy.spatial.transform import Rotation

from ars.world.assets.sources import digest
from ars.base.contracts.scene.robots import ModelAttachment
from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.robots.sensor import BINDING_SCHEMA, binding_attachment, validate_binding
from ars.base.project.loading import load_project
from ars.world.robots.manager import RobotManager
from ars.world.robots.parts.sensors.binding import check_request, flange_frame, used_range

ROOT = Path(__file__).resolve().parents[2]
PANDA = ROOT / 'content/robots/arms/franka-panda/manifest.json'
MENAGERIE = ROOT / 'third_party/mujoco_menagerie'
ZED_MINI = ROOT / 'content/robots/sensors/stereolabs-zed-mini'
# DROID wrist ZED Mini (dataset real2sim-droid-panda10): left optical frame in the flange-side end-effector frame,
# xyz Euler (rad). On the Panda this frame is the `hand` body (its origin is the flange); read relative to the TCP
# (0.1034 m further out) the TCP would sit 13 mm in front of the lens instead of 0.11 m.
DROID_WRIST = dict(position=[-0.08236, 0.03287, 0.01595],
                   quaternion=[float(x) for x in Rotation.from_euler('xyz', [-0.3414, 0.02645, -1.49522]).as_quat()],
                   frame='optical')
LOOK_DOWN_HAND = [0., 0., 0., 1.]  # optical +Z along hand +Z (towards the fingers)
_HALF = Rotation.from_euler('z', 180, degrees=True)
BACK_MOUNT = dict(position=[float(x) for x in _HALF.apply(DROID_WRIST['position']) + [0., 0., -0.04]],
                  quaternion=[float(x) for x in (_HALF * Rotation.from_quat(DROID_WRIST['quaternion'])).as_quat()],
                  frame='optical')
NOHAND = ROOT / 'content/robots/arms/franka-panda-nohand/manifest.json'


def request(pose, *, mode='any', body='hand', range=None, attachments=(), **extra):
    return dict(robot=dict(pack=str(PANDA), pack_sha256=digest(PANDA), source_root=str(MENAGERIE), attachments=list(attachments)),
                sensor=dict(pack=str(ZED_MINI / 'manifest.json'), pack_sha256=digest(ZED_MINI / 'manifest.json'), source_root=str(ZED_MINI)),
                id='wrist_cam', mode=mode, body=body, pose=pose, range=range or {}, **extra)


def rows(result):
    return {row['check']: row for row in result['rows']}


class SensorBindingChecksTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.cache = Path(cls.temp.name)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_droid_wrist_zed_mini_passes(self):
        result = check_request(request(DROID_WRIST), self.cache)
        self.assertTrue(result['passed'], result['rows'])
        found = rows(result)
        for check in ('sensor.home_clearance', 'sensor.end_effector_sweep', 'sensor.wrist_sweep'):
            self.assertGreaterEqual(found[check]['value'], 0.)
        self.assertEqual(found['sensor.collision_enabled']['value'], result['sensor_geoms'])
        self.assertGreater(result['sensor_geoms'], 0)
        self.assertAlmostEqual(result['view']['depth_m'], 0.11, delta=0.005)  # the TCP lies 0.11 m ahead of the lens
        same = check_request(request(DROID_WRIST, mode='end_effector', body=None), self.cache)  # Panda TCP body = hand
        self.assertEqual((same['body'], same['position'], same['quaternion']), (result['body'], result['position'], result['quaternion']))

    def test_camera_between_the_fingers_is_refused_by_the_gripper_sweep(self):
        # Clear of the open fingers at home; the closing fingers reach the camera body.
        pose = dict(position=[0., 0., 0.075], quaternion=LOOK_DOWN_HAND, frame='optical')
        result = check_request(request(pose), self.cache)
        found = rows(result)
        self.assertFalse(result['passed'])
        self.assertGreaterEqual(found['sensor.home_clearance']['value'], 0.)
        self.assertLess(found['sensor.end_effector_sweep']['value'], 0.)
        self.assertIn('finger', found['sensor.end_effector_sweep']['formula'])

    def test_range_corners_are_checked(self):
        # The DROID pose passes (test above); 4 cm down the mount Z axis the camera body enters link7.
        result = check_request(request(DROID_WRIST, range={'z': [-0.04, 0.]}), self.cache)
        self.assertFalse(result['passed'])
        home = rows(result)['sensor.home_clearance']
        self.assertLess(home['value'], 0.)
        self.assertIn('range offset [0.0, 0.0, -0.04', home['formula'])
        self.assertIn('link7', home['formula'])

    def test_contact_only_at_a_wrist_range_end_is_a_warning(self):
        result = check_request(request(BACK_MOUNT), self.cache)
        found = rows(result)
        self.assertTrue(result['passed'], result['rows'])
        self.assertGreaterEqual(found['sensor.wrist_sweep']['value'], 0.)
        end = found['sensor.wrist_sweep_range_end']
        self.assertFalse(end['passed'])
        self.assertTrue(end['formula'].startswith('soft: '))
        self.assertIn('joint6=-0.0175', end['formula'])
        self.assertIn('link5', end['formula'])

    def test_contact_inside_the_used_range_is_refused(self):
        # The task drives joint6 down to its low limit: the same contact is now inside the used range.
        result = check_request(request(BACK_MOUNT, joint_ranges={'joint6': [-0.0175, 1.0]}), self.cache)
        found = rows(result)
        self.assertFalse(result['passed'])
        self.assertLess(found['sensor.wrist_sweep']['value'], 0.)
        self.assertIn('used range -0.0175..1', found['sensor.wrist_sweep']['formula'])

    def test_used_range(self):
        self.assertEqual(used_range(-1., 1.), (-.8, .8))
        self.assertEqual(used_range(-1., 1., [.5, -2.]), (-1., .5))  # clipped to the joint limits, either order

    def test_flange_is_the_pack_declared_mount_face(self):
        manager = RobotManager(MENAGERIE, self.cache)
        nohand = manager.prepare(NOHAND, digest(NOHAND))
        frame, source = flange_frame(nohand, NOHAND)
        self.assertEqual(source, 'part.json port flange')
        self.assertTrue({'site', 'body'} & set(frame))
        with self.assertRaisesRegex(ValueError, r"declares no flange.*its sites: \[.*'ars_tcp'\]"):
            check_request(request(dict(DROID_WRIST, relative_to='flange')), self.cache)  # franka-panda declares none
        pose = dict(DROID_WRIST, relative_to='flange')
        arm = dict(pack=str(NOHAND), pack_sha256=digest(NOHAND), source_root=str(MENAGERIE), attachments=[])
        result = check_request(dict(request(pose, mode='end_effector', body=None), robot=arm), self.cache)
        self.assertTrue(result['passed'], result['rows'])
        view = result['view']['end_effectors']
        self.assertEqual([e['tcp'] for e in view], ['default'])
        self.assertEqual(set(view[0]), {'label', 'bbox_px', 'image_fraction', 'enters_from', 'summary', 'tcp', 'tcp_px'})

    def test_end_effector_projection_names_the_entry_side(self):
        view = check_request(request(DROID_WRIST), self.cache)['view']
        (effector,) = view['end_effectors']
        self.assertEqual(effector['tcp_px'], view['tcp_px'])
        self.assertIn('bottom', effector['enters_from'])  # the fingers reach into the image from its lower edge
        self.assertIn('enters from the bottom', effector['summary'])
        self.assertGreater(effector['image_fraction'], 0.)

    def test_unknown_body_and_mode_rules_are_refused(self):
        with self.assertRaisesRegex(ValueError, 'unknown body'):
            check_request(request(DROID_WRIST, body='no_such_link'), self.cache)
        with self.assertRaisesRegex(ValueError, 'TCP body'):
            check_request(request(DROID_WRIST, mode='end_effector', body='link5'), self.cache)

    def test_camera_and_hand_share_the_link(self):
        """The binding adds bodies only: the hand's actuators, joints and TCP stay as prepared."""
        manager = RobotManager(MENAGERIE, self.cache)
        panda = manager.prepare(PANDA, digest(PANDA))
        result = check_request(request(DROID_WRIST), self.cache)
        attachment = ModelAttachment(name='wrist_cam', site='', pack=str(ZED_MINI / 'manifest.json'),
                                     pack_sha256=digest(ZED_MINI / 'manifest.json'), body='hand', position=result['position'],
                                     quaternion=result['quaternion'], source_root=str(ZED_MINI))
        from ars.world.robots.manager import compose_attachment
        composed = compose_attachment(manager, {str(MENAGERIE): manager}, self.cache, panda, attachment)
        names = lambda rows: [row['name'] for row in rows]
        self.assertEqual(names(composed.ir.actuators), names(panda.ir.actuators))
        self.assertEqual(names(composed.ir.joints), names(panda.ir.joints))
        added = [b for b in names(composed.ir.bodies) if b not in names(panda.ir.bodies)]
        self.assertTrue(added and all(b.startswith('wrist_cam__') for b in added))
        self.assertIn('wrist_cam__optical_color_left', names(composed.ir.sites))


class SensorBindingRecordTest(unittest.TestCase):
    def record(self, **changes):
        value = dict(schema=BINDING_SCHEMA, id='wrist_cam', pack='sensors/stereolabs-zed-mini/manifest.json',
                     pack_sha256=digest(ZED_MINI / 'manifest.json'), source_root='sensors/stereolabs-zed-mini',
                     sensor_sha256=digest(ZED_MINI / 'sensor.json'), mode='any', body='hand', position=[0., 0., 0.],
                     quaternion=[0., 0., 0., 1.], provenance=dict(source='test fixture', level='designed'))
        value.update(changes)
        return value

    def test_record_rules(self):
        validate_binding(self.record(range={'z': [-0.01, 0.01]}))
        for bad in (dict(id='a__b'), dict(range={'z': [0.01, 0.02]}), dict(range={'w': [0, 1]}), dict(mode='site'),
                    dict(provenance=dict(source='', level='designed')), dict(quaternion=[0, 0, 0, 2])):
            with self.subTest(bad), self.assertRaises(ValueError):
                validate_binding(self.record(**bad))

    def test_scene_lowers_sensors_to_body_attachments(self):
        with tempfile.TemporaryDirectory() as folder:
            robot = dict(name='arm', pack=str(PANDA), source_root=str(MENAGERIE), attachments=[],
                         position=[0., 0., 0.], quaternion=[0., 0., 0., 1.],
                         sensors=[self.record(pack=str(ZED_MINI / 'manifest.json'), source_root=str(ZED_MINI))])
            path = Path(folder) / 'scene.json'
            path.write_text(json.dumps({'schema_version': 1, 'bodies': [], 'solver': 'mujoco', 'robots': [robot]}), encoding='utf-8')
            config = load_project(path)[0]
        (attachment,) = config.model_robots[0].attachments
        self.assertEqual((attachment.site, attachment.body, attachment.source_root), ('', 'hand', str(ZED_MINI)))
        self.assertEqual(attachment.to_dict()['source_root'], str(ZED_MINI))
        again = SceneConfig.from_dict(json.loads(json.dumps(config.to_dict())))
        self.assertEqual(again.model_robots[0].attachments, config.model_robots[0].attachments)

    def test_site_attachments_keep_their_bytes(self):
        site = ModelAttachment(name='tool', site='attachment_site', pack=str(PANDA), pack_sha256='0' * 64)
        self.assertEqual(site.to_dict(), {'name': 'tool', 'site': 'attachment_site', 'pack': str(PANDA), 'pack_sha256': '0' * 64})
        with self.assertRaises(ValueError):
            ModelAttachment(name='tool', site='attachment_site', pack=str(PANDA), pack_sha256='0' * 64, body='hand')
        with self.assertRaises(ValueError):
            ModelAttachment(name='tool', site='attachment_site', pack=str(PANDA), pack_sha256='0' * 64, position=(0, 0, 0))
        lowered = binding_attachment(self.record(), ROOT)
        self.assertEqual(lowered['site'], '')
        self.assertEqual(ModelAttachment(**lowered).to_dict()['body'], 'hand')


if __name__ == '__main__':
    unittest.main()
