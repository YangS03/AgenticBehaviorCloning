"""robot.urdf, robot.xml and the meshes written by ars.world.robots.exporters.files, read back by MuJoCo's own loaders and compared
with the prepared model they came from: an arm with a hand (three packs) and a mobile manipulator."""
from dataclasses import replace
import getpass
from pathlib import Path
import re
import tempfile
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.robots import ModelRobotInstance
from ars.world.assets.sources import digest
from ars.world.robots.description import prepared_model
from ars.world.robots.exporters import export, robot_files

REPO = Path(__file__).resolve().parents[2]
PACKS = {'Panda + LEAP': 'examples/benchmark/study/hand', 'Panda + Wuji 2': 'examples/benchmark/study/wuji-mounted',
         'Galbot One Golf': 'content/robots/mobile_manipulators/galbot-one-golf'}   # and the kitchen's KUKA + Allegro
READER = {'strippath': 'false', 'fusestatic': 'false', 'boundmass': '1e-12', 'boundinertia': '1e-13'}
FREE, BALL, SLIDE, HINGE = range(4)


def read_urdf(path):
    """The URDF as MuJoCo reads it, with every link kept."""
    root = ET.parse(path).getroot()
    ET.SubElement(ET.SubElement(root, 'mujoco'), 'compiler', READER)
    path = path.with_name('read.urdf')
    path.write_text(ET.tostring(root, encoding='unicode'), encoding='utf-8')
    return mujoco.MjModel.from_xml_path(str(path))


def body_inertia(model, body):
    turn = np.empty(9)
    mujoco.mju_quat2Mat(turn, model.body_iquat[body])
    turn = turn.reshape(3, 3)
    return turn @ np.diag(model.body_inertia[body]) @ turn.T


def compare(truth, copy, poses=20, seed=0):
    """The largest differences of `copy` from `truth`, matched by name."""
    rng, a, b = np.random.default_rng(seed), mujoco.MjData(truth), mujoco.MjData(copy)
    bodies = [(i, copy.body(truth.body(i).name).id) for i in range(1, truth.nbody)]
    joints = [(j, copy.joint(truth.joint(j).name).id) for j in range(truth.njnt) if truth.jnt_type[j] != BALL]
    out = dict(position_m=0., rotation_rad=0.)
    for _ in range(poses):
        a.qpos[:] = truth.qpos0
        for j, k in joints:
            to, at = truth.jnt_qposadr[j], copy.jnt_qposadr[k]
            if truth.jnt_type[j] == FREE:
                q = np.concatenate([rng.uniform(-1, 1, 3), rng.normal(size=4)])
                q[3:] /= np.linalg.norm(q[3:])
                a.qpos[to:to+7] = b.qpos[at:at+7] = q
            else:
                a.qpos[to] = b.qpos[at] = rng.uniform(*(truth.jnt_range[j] if truth.jnt_limited[j] else (-3, 3)))
        mujoco.mj_kinematics(truth, a)
        mujoco.mj_kinematics(copy, b)
        for i, k in bodies:
            turn = np.empty(3)
            mujoco.mju_subQuat(turn, a.xquat[i], b.xquat[k])
            out['position_m'] = max(out['position_m'], np.linalg.norm(a.xpos[i] - b.xpos[k]))
            out['rotation_rad'] = max(out['rotation_rad'], np.linalg.norm(turn))
    out['mass_kg'] = max(abs(truth.body_mass[i] - copy.body_mass[k]) for i, k in bodies if truth.body_mass[i])
    out['total_mass_kg'] = abs(truth.body_mass[1:].sum() - copy.body_mass[1:].sum())
    out['inertia_relative'] = max(np.abs(body_inertia(truth, i) - body_inertia(copy, k)).max()/truth.body_inertia[i].max()
                                  for i, k in bodies if truth.body_mass[i])
    out['centre_of_mass_m'] = max(np.abs(truth.body_ipos[i] - copy.body_ipos[k]).max() for i, k in bodies if truth.body_mass[i])
    assert all(truth.jnt_limited[j] == copy.jnt_limited[k] for j, k in joints)
    out['limits'] = max((np.abs(truth.jnt_range[j] - copy.jnt_range[k]).max() for j, k in joints if truth.jnt_limited[j]), default=0.)
    return {key: float(value) for key, value in out.items()}


def extent(model, geoms):
    """The box around geoms in their body's frame, as [lowest, highest]."""
    points = []
    for g in geoms:
        kind, size, turn = mujoco.mjtGeom(model.geom_type[g]), model.geom_size[g], np.empty(9)
        mujoco.mju_quat2Mat(turn, model.geom_quat[g])
        turn = turn.reshape(3, 3)
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[g]
            local = model.mesh_vert[model.mesh_vertadr[mesh]:][:model.mesh_vertnum[mesh]].astype(float)
            points += [local @ turn.T + model.geom_pos[g]]
            continue
        half = {mujoco.mjtGeom.mjGEOM_SPHERE: lambda: np.full(3, size[0]), mujoco.mjtGeom.mjGEOM_BOX: lambda: np.abs(turn) @ size,
                mujoco.mjtGeom.mjGEOM_CAPSULE: lambda: np.abs(turn[:, 2])*size[1] + size[0],
                mujoco.mjtGeom.mjGEOM_CYLINDER: lambda: np.abs(turn[:, 2])*size[1] + size[0]*np.sqrt(1 - np.clip(turn[:, 2]**2, 0, 1))}[kind]()
        points += [np.array([model.geom_pos[g] - half, model.geom_pos[g] + half])]
    points = np.concatenate(points)
    return np.array([points.min(0), points.max(0)])


def robots(cache):
    """{name: execution} of the four robots, each compiled alone."""
    from ars.base.project.loading import load_project
    from ars.world.scene.compiler import compile_scene

    def alone(robot, rig=None):
        return compile_scene(SceneConfig(bodies=(), solver='mujoco', model_robots=(robot,), camera_rig=rig), device='cpu',
                             use_cuda_graph=False, cache=cache)

    out = {}
    for name, folder in PACKS.items():
        pack = REPO/folder/'manifest.json'
        out[name] = alone(ModelRobotInstance('robot_1', str(pack), digest(pack), str(pack.parent)))
    scene = load_project(REPO/'examples/fluids-granular/kitchen-pour/eval/pot_scene.json')[0]
    own = replace(scene.camera_rig, cameras=tuple(c for c in scene.camera_rig.cameras if c.mount.kind == 'robot_site'))
    out['KUKA + Allegro'] = alone(scene.model_robots[0], own)
    return out


class RobotExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        folder, cls.made = Path(folder.name), {}
        for name, execution in robots(folder/'cache').items():
            instance, xml, ir = prepared_model(execution, execution.config.model_robots[0].name)
            at = folder/re.sub(r'[^A-Za-z0-9]+', '-', name)
            at.mkdir()
            report = robot_files(execution, instance.name, at)
            cls.made[name] = dict(instance=instance, xml=xml, ir=ir, folder=at, report=report, execution=execution,
                                  truth=mujoco.MjModel.from_xml_path(str(xml)))

    def test_urdf_matches_the_compiled_robot(self):
        for name, row in self.made.items():
            with self.subTest(name):
                copy = read_urdf(row['folder']/'robot.urdf')
                off = compare(row['truth'], copy)
                self.assertLess(max(off.values()), 1e-6)
                order = [copy.joint(j).name for j in range(copy.njnt)]
                self.assertEqual(order, [j['name'] for j in row['ir'].joints])

    def test_mjcf_is_the_simulated_robot(self):
        for name, row in self.made.items():
            with self.subTest(name):
                truth, copy = row['truth'], mujoco.MjModel.from_xml_path(str(row['folder']/'robot.xml'))
                self.assertLess(max(compare(truth, copy).values()), 1e-6)
                for key in ('qpos0', 'body_parentid', 'jnt_type', 'jnt_range', 'jnt_stiffness', 'dof_damping', 'dof_armature',
                            'dof_frictionloss', 'site_pos', 'site_quat', 'actuator_trntype', 'actuator_trnid', 'actuator_gear',
                            'actuator_gainprm', 'actuator_biasprm', 'actuator_ctrlrange', 'actuator_forcerange', 'eq_type',
                            'eq_data', 'tendon_range', 'wrap_prm', 'exclude_signature', 'key_qpos'):
                    np.testing.assert_allclose(getattr(copy, key), getattr(truth, key), rtol=1e-6, atol=1e-7, err_msg=key)
                touching = [g for g in range(truth.ngeom) if truth.geom_contype[g] or truth.geom_conaffinity[g]]
                for g in touching:
                    k = copy.geom(truth.geom(g).name).id
                    np.testing.assert_allclose(extent(copy, [k]), extent(truth, [g]), atol=1e-6)
                    np.testing.assert_allclose(copy.geom_friction[k], truth.geom_friction[g])

    def test_collision_shapes(self):
        """Every colliding shape is where the simulator has it: the corners of its bounding box agree in the link frame."""
        for name, row in self.made.items():
            with self.subTest(name):
                truth, copy = row['truth'], read_urdf(row['folder']/'robot.urdf')
                for i in range(truth.nbody):
                    here = [g for g in range(truth.ngeom) if truth.geom_bodyid[g] == i and (truth.geom_contype[g] or truth.geom_conaffinity[g])]
                    k = copy.body(truth.body(i).name).id
                    there = [g for g in range(copy.ngeom) if copy.geom_bodyid[g] == k]
                    self.assertEqual(bool(here), bool(there))
                    if here:
                        np.testing.assert_allclose(extent(copy, there), extent(truth, here), atol=1e-6)

    def test_limits_and_frames(self):
        for name, row in self.made.items():
            with self.subTest(name):
                root, ir = ET.parse(row['folder']/'robot.urdf').getroot(), row['ir']
                declared = {r['joint']: r for r in ir.source.get('actuator_limits', {}).values() if 'joint' in r}
                joints = {j.get('name'): j for j in root.iter('joint')}
                undeclared = row['report']['urdf']['joints'].get('velocity limit undeclared', [])
                header = (row['folder']/'robot.urdf').read_text(encoding='utf-8').split('-->')[0]
                for joint in ir.joints:
                    limit = joints[joint['name']].find('limit')
                    speed = None if limit is None else limit.get('velocity')
                    if joint['name'] in declared:
                        self.assertAlmostEqual(float(speed), declared[joint['name']]['max_speed']['value'])
                    elif joint['type'] in (SLIDE, HINGE):
                        self.assertIsNone(speed)
                        self.assertIn(joint['name'], undeclared)
                        self.assertIn(joint['name'], header)
                for frame in row['report']['urdf']['frames']:
                    self.assertEqual(joints[frame + '_fixed'].get('type'), 'fixed')
        panda = {j.get('name'): j.find('limit') for j in ET.parse(self.made['Panda + LEAP']['folder']/'robot.urdf').getroot().iter('joint')}
        self.assertEqual([float(panda[f'joint{i}'].get('effort')) for i in range(1, 8)], [87]*4 + [12]*3)
        self.assertIn('wrist_d405', self.made['KUKA + Allegro']['report']['urdf']['frames'])

    def test_files_name_nothing_outside_the_robot(self):
        for name, row in self.made.items():
            with self.subTest(name):
                instance = row['instance']
                secrets = [str(REPO), instance.pack, instance.pack_sha256, instance.source_root, str(row['xml'].parent), getpass.getuser(),
                           'third_party', 'manifest']
                files = {p.relative_to(row['folder']).as_posix(): p.read_bytes() for p in row['folder'].rglob('*') if p.is_file()}
                files.pop('read.urdf', None)
                self.assertEqual({p: len(data) for p, data in files.items()}, row['report']['files'])
                named = set()
                for path, data in files.items():
                    text = data.decode('utf-8')
                    for secret in secrets:
                        self.assertNotIn(secret, text, path)
                    self.assertIsNone(re.search(r'[0-9a-f]{32}|[A-Za-z]:[\\/]|\.\./', text), path)
                    if path.startswith('meshes/'):
                        self.assertRegex(text, r'\A(v( [-+.\de]+){3}\n)+(f( \d+){3}\n)+\Z')
                    else:
                        root = ET.fromstring(text)
                        named |= {n.get(k) for n in root.iter() for k in ('file', 'filename') if n.get(k)}
                        self.assertFalse(root.findall('.//material') + root.findall('.//texture') + root.findall('.//custom'))
                self.assertEqual(named, {path for path in files if path.startswith('meshes/')})


class UrdfFormTests(unittest.TestCase):
    """What the four robots do not have: a ball joint, two joints on one body, a joint off the body's origin, a reference
    angle, a nonlinear coupling and a tendon."""
    XML = """<mujoco><worldbody><body name="base"><freejoint name="free"/><geom size=".1" mass="1"/>
      <body name="a" pos=".1 0 .2" quat=".9 .1 .3 .2"><joint name="x" type="slide" axis="1 0 0" pos="0 .1 0"/>
        <joint name="turn" axis="0 1 1" pos=".05 0 .02" ref="20" range="-50 90"/><geom name="cap" type="capsule" size=".02 .1" mass=".3"/>
        <body name="b" pos="0 0 .3" euler="0 90 0"><joint name="hinge" axis="0 0 1" range="-90 90"/><geom size=".02" mass=".2"/>
          <body name="c" pos="0 .1 0"><joint name="ball" type="ball"/><geom size=".02" mass=".1"/></body></body>
        <body name="d" pos="0 .2 0"><joint name="follower" axis="0 0 1"/><geom size=".02" mass=".1"/></body></body></body></worldbody>
      <tendon><fixed name="cord"><joint joint="hinge" coef="2"/><joint joint="follower" coef="1"/></fixed></tendon>
      <equality><joint joint1="follower" joint2="hinge" polycoef=".1 -2 0 0 0"/><joint joint1="x" joint2="turn" polycoef="0 1 1 0 0"/></equality>
      <actuator><motor name="pull" tendon="cord"/><motor name="m" joint="hinge" gear="3" forcerange="-2 2"/></actuator></mujoco>"""

    def test_general_forms(self):
        from ars.world.robots.importers.mjcf import parse
        with tempfile.TemporaryDirectory() as folder:
            source, at = Path(folder)/'model.xml', Path(folder)/'out'
            source.write_text(self.XML, encoding='utf-8')
            ir = parse(source, {}, {})
            at.mkdir()
            source.write_text(ir.native['xml'], encoding='utf-8')
            files, report = export('robot', ir, source)
            for path, data in files.items():
                (at/path).write_bytes(data)
            truth, copy = mujoco.MjModel.from_xml_path(str(source)), read_urdf(at/'robot.urdf')
            self.assertLess(max(compare(truth, copy).values()), 1e-6)
            root = ET.parse(at/'robot.urdf').getroot()
        mimic, limit = root.find('.//mimic'), root.find('joint[@name="hinge"]/limit')
        self.assertEqual((mimic.get('joint'), float(mimic.get('multiplier')), float(mimic.get('offset'))), ('hinge', -2, .1))
        self.assertEqual((limit.get('effort'), limit.get('velocity')), ('6', None))
        self.assertEqual(root.find('joint[@name="follower"]').get('type'), 'continuous')
        self.assertEqual(report['left_out'][:2], ['x follows a function of turn', 'tendon cord = 2*hinge + 1*follower, pulled by actuator pull'])
        self.assertEqual(report['joints']['ball joint, written as fixed'], ['ball'])


if __name__ == '__main__':
    unittest.main()
