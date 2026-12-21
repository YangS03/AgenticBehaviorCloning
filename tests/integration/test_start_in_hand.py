"""A robot that starts holding an object (initial_ctrl): a Franka hand closed on a spatula whose blade rests in a jar.

The grasp is physical (pads on the handle, the gripper actuator commanded closed, no weld): the start state settles
(PHY-02 limits), the robot withdraws the spatula by contact, and the recon PHY-02a hold model keeps the commanded
gripper actuated instead of freezing its fingers. Without initial_ctrl the scene's home input opens the gripper.
Held in the air (blade clear of the jar) the soft grip creeps about 1 mm/s along the hand (soft-contact friction, not
grip force: ctrl 0 is the fully closed input and the tendon force is far below its limit); PHY-02a/b judge such an
object in its holding link's frame (PHY-02.held_displacement_max_m), and an object slipping out still fails."""
import json, os, unittest
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from ars.base.records.artifacts import RunContext
from ars.world.assets.sources import digest
from ars.world.robots.manager import RobotManager

repo = Path(__file__).resolve().parents[2]
SOURCE = repo / 'third_party/mujoco_menagerie'
MANIFEST = repo / 'content/robots/arms/franka-panda/manifest.json'
HALF_T, HALF_L, BLADE = 0.006, 0.06, 0.02   # handle half thickness (closing axis) and half length; blade half height
CLOSED = {'actuator8': 0.0}                  # Franka hand: ctrl 0..255 maps to 0..0.04 m per finger; 0 = closed
SETTLE_S, DRIFT_MAX_M, HELD_MAX_M = 2.0, 0.001, 0.005   # rubric PHY-02 (settle_s, displacement_max_m, held_displacement_max_m)
AIR_GAP = 0.05                               # air-held case: the blade tip this far above the jar floor


def rig(ctx, air=False):
    """(scene.json dict with the spatula in the closed hand and its blade resting in a jar, or AIR_GAP above its floor
    when `air`; where: floor, rim, spatula MJCF)."""
    prepared = RobotManager(SOURCE, ctx.cache).prepare(MANIFEST)
    m = mujoco.MjModel.from_xml_path(str(prepared.xml)); d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key('home').id)
    joints = {f'joint{i}': float(d.qpos[m.joint(f'joint{i}').qposadr[0]]) for i in range(1, 8)}
    joints.update(finger_joint1=HALF_T, finger_joint2=HALF_T)   # pad gap = 2 * finger joint = handle thickness
    for name in ('finger_joint1', 'finger_joint2'):d.qpos[m.joint(name).qposadr[0]] = HALF_T
    mujoco.mj_forward(m, d)
    site = m.site('ars_tcp').id
    tcp, closing = d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3)[:, 1]
    yaw = np.arctan2(closing[1], closing[0])
    centre = tcp - [0, 0, 0.03]
    folder = ctx.temporary / 'spatula'; (folder / 'm').mkdir(parents=True)
    xml = folder / 'm/model.xml'
    xml.write_text(f'<mujoco model="spatula"><worldbody><body name="spatula" pos="{centre[0]} {centre[1]} {centre[2]}" '
                   f'quat="{np.cos(yaw/2)} 0 0 {np.sin(yaw/2)}"><freejoint name="root"/>'
                   f'<geom name="handle" type="box" size="{HALF_T} 0.008 {HALF_L}" mass="0.03" friction="0.8 0.005 0.0001"/>'
                   f'<geom name="blade" type="box" size="0.001 0.012 {BLADE}" pos="0 0 {-HALF_L-BLADE}" mass="0.005" '
                   f'friction="0.8 0.005 0.0001"/></body></worldbody></mujoco>')
    (folder / 'semantics.json').write_text('{}')
    (folder / 'provenance.json').write_text(json.dumps(dict(schema='ars.robot-provenance.v1', files={'m/model.xml': digest(xml)})))
    manifest = folder / 'manifest.json'
    manifest.write_text(json.dumps(dict(schema_version=2, id='spatula', source='local_robot', entry='m/model.xml',
                                        semantics='semantics.json', semantics_sha256=digest(folder / 'semantics.json'))))
    floor = centre[2] - HALF_L - 2 * BLADE - 0.0002 - (AIR_GAP if air else 0)   # the blade tip rests on the jar floor
    inner, wall, t = 0.035, 0.06, 0.004
    statics = [dict(name='stand', kind='box', half_extents=[0.06, 0.06, (floor - 2*t + 1) / 2],
                    position=[tcp[0], tcp[1], (floor - 2*t - 1) / 2], friction=.5),
               dict(name='jar_floor', kind='box', half_extents=[inner+t, inner+t, t], position=[tcp[0], tcp[1], floor - t], friction=.5)]
    for i, (dx, dy, hx, hy) in enumerate([(inner+t, 0, t, inner+t), (-inner-t, 0, t, inner+t), (0, inner+t, inner+t, t), (0, -inner-t, inner+t, t)]):
        statics.append(dict(name=f'jar_wall{i}', kind='box', half_extents=[hx, hy, wall/2],
                            position=[tcp[0]+dx, tcp[1]+dy, floor + wall/2], friction=.5))
    robot = dict(name='arm', pack=str(MANIFEST), source_root=str(SOURCE), position=[0, 0, 0],
                 initial_joints=joints, initial_ctrl=CLOSED)
    scene = dict(schema_version=1, solver='mujoco', control_hz=100, substeps=4, solver_iterations=100, contact_gap=0, bodies=[],
                 ground_height=-1, robots=[robot], statics=statics,
                 objects=[dict(name='spatula', pack=str(manifest), pack_sha256=digest(manifest), source_root=str(folder), position=[0, 0, 0])])
    return scene, dict(floor=floor, rim=floor + wall, spatula=xml)


class StartInHand(unittest.TestCase):
    def test_initial_ctrl_sets_the_scene_keyframe(self):
        ctx = RunContext.create(task_id='start-in-hand', candidate_commit='0'*40)
        manager = RobotManager(SOURCE, ctx.cache)
        joints = dict(finger_joint1=HALF_T, finger_joint2=HALF_T)
        def ctrl(**kw):
            prepared = manager.prepare(MANIFEST, initial_joints=joints, **kw)
            key = next(k for k in prepared.ir.keyframes if k['name'] == prepared.ir.semantics['home'])
            actuator = next(a for a in prepared.ir.actuators if a['name'] == 'actuator8')
            return key['ctrl'][actuator['id']]
        self.assertEqual(ctrl(), 255.0)   # the home input: the hand opens at the start whatever its finger joints
        self.assertEqual(ctrl(initial_ctrl=CLOSED), 0.0)
        with self.assertRaisesRegex(ValueError, 'unknown initial actuator'):
            manager.prepare(MANIFEST, initial_ctrl={'no_such_actuator': 1.0})
        # the scene tool's advisory (ars_scene_set_robots warnings): fingers set closed, gripper input left at home
        from ars.base.contracts.scene.initial_state import unheld_joints
        model = mujoco.MjModel.from_xml_path(str(manager.prepare(MANIFEST).xml))
        self.assertEqual(unheld_joints(model, 'home', joints), {'actuator8': ['finger_joint1', 'finger_joint2']})
        self.assertEqual(unheld_joints(model, 'home', joints, CLOSED), {})
        self.assertEqual(unheld_joints(model, 'home', {'joint4': -2.0}), {})   # an arm servo follows its initial joint
        from ars.base.contracts.scene.initial_state import robot_start_warnings
        row = dict(name='arm', pack=str(MANIFEST), source_root=str(SOURCE), initial_joints=joints)
        self.assertIn('initial_ctrl.actuator8', ' '.join(robot_start_warnings(repo, [row])))
        self.assertEqual(robot_start_warnings(repo, [dict(row, initial_ctrl=CLOSED)]), [])

    @staticmethod
    def world(ctx, scene):
        """The compiled ARS world of `scene` on ARS_TEST_DEVICE, with the tabletop helpers (data, tcp, call)."""
        from ars.app.runtime.session.commands import CommandService
        from ars.base.project.loading import load_project
        from ars.world.robots.tcp import TcpSolver, descriptors
        from ars.world.scene.compiler import compile_scene
        from test_physics_tabletop_acceptance import Tabletop
        path = ctx.temporary / 'scene.json'; path.write_text(json.dumps(scene))
        device = os.environ.get('ARS_TEST_DEVICE', 'cpu')

        class Probe(Tabletop):
            def __init__(self):
                self.e = compile_scene(load_project(path)[0], device=device, use_cuda_graph=False, cache=ctx.cache)
                self.svc = CommandService(self.e, ctx); self.seq = 0; self.mujoco = mujoco; self.m = self.e.solver.mj_model
                self.cuda = not self.e.solver.use_mujoco_cpu; self.md = mujoco.MjData(self.m) if self.cuda else None
                self.overflow = dict(events=0, nacon_max=0, nefc_max=0)
                self.desc = descriptors(self.e)[0]; self.kin = TcpSolver(self.e, 'arm')
        return Probe(), device

    def test_held_start_settles_and_withdraws(self):
        ctx = RunContext.create(task_id='start-in-hand', candidate_commit='0'*40)
        scene, where = rig(ctx)
        s, device = self.world(ctx, scene)
        try:
            body = next(i for i in range(s.m.nbody) if s.m.body(i).name.endswith('spatula'))
            inputs = next(r['inputs'] for r in s.e.snapshot()['model_robots'] if r['instance'] == 'arm')
            self.assertEqual(inputs[s.desc['channels']['gripper']['actuators'][0]], 0.0)
            start = s.data().xpos[body].copy()
            s.e.step(int(SETTLE_S * scene['control_hz']))
            drift = float(np.linalg.norm(s.data().xpos[body] - start))
            tcp0 = np.asarray(s.tcp(), float); held = s.data().xpos[body] - tcp0[:3]
            solved = s.kin.local.read_kinematics('robot_ik', dict(seed=None, target_pose_in_base=[*tcp0[:2], tcp0[2] + 0.15, *tcp0[3:7]]))
            self.assertTrue(solved['within_tolerance'])
            arm, home = s.desc['channels']['arm']['actuators'], s.kin.local.measured_joints()
            for t in np.linspace(0, 1, 151)[1:]:
                s.call('actuators', dict(instance='arm', values={a: float((1-t)*home[j] + t*solved['joints'][j]) for a, j in zip(arm, home)}))
                s.e.step(1)
            s.e.step(100)
            d = s.data(); tcp1 = np.asarray(s.tcp(), float)
            row = dict(device=device, settle_drift_m=drift, rise_m=float(d.xpos[body][2] - start[2]),
                       slip_m=float(np.linalg.norm((d.xpos[body] - tcp1[:3]) - held)), finite=bool(np.isfinite(d.qpos).all()), fault=s.e.fault)
            print('START_IN_HAND ' + json.dumps(row, default=str), flush=True)
            self.assertLess(drift, DRIFT_MAX_M)
            self.assertGreater(row['rise_m'], 0.13)
            self.assertGreater(d.xpos[body][2] - HALF_L - 2*BLADE, where['rim'])   # the blade left the jar
            self.assertLess(row['slip_m'], 0.005)
            self.assertTrue(row['finite']); self.assertIsNone(s.e.fault)
        finally:
            s.svc.close(); s.e.close()

    def test_air_held_start_creeps_with_the_hand(self):
        """No support but the grip: PHY-02b (rest_drift on the settle states) passes it in the holding link's frame, and
        fails it once the gripper opens and it falls out."""
        from ars.agent_workflows_verified.checks.ars import _drift, _holder_prefixes, held_rest, rest_drift
        ctx = RunContext.create(task_id='start-in-hand', candidate_commit='0'*40)
        scene, _ = rig(ctx, air=True)
        s, device = self.world(ctx, scene)
        try:
            m = s.m
            label = lambda b: ('arm/' if 'panda' in m.body(b).name else 'spatula/') + m.body(b).name
            names = [label(b) for b in range(1, m.nbody)]
            def state():
                d = s.data()
                return dict(body_names=names, body_q=[[*d.xpos[b], *d.xquat[b][1:], d.xquat[b][0]] for b in range(1, m.nbody)])
            spatula = next(n for n in names if n.startswith('spatula/'))
            holders = _holder_prefixes(scene)

            def judge(initial, final):
                drift = _drift(initial, final)
                # Measure the grip even when world drift is already below the rest limit.
                held = held_rest(initial, final, [spatula], holders)
                bad, _ = rest_drift(drift, ('arm/',), DRIFT_MAX_M, 0.5, held, HELD_MAX_M)
                return drift[spatula]['displacement_m'], (held.get(spatula) or {}), bad
            start = state()
            s.e.step(int(SETTLE_S * scene['control_hz']))
            world, held, bad = judge(start, state())
            s.call('actuators', dict(instance='arm', values={s.desc['channels']['gripper']['actuators'][0]: 255.0}))
            s.e.step(int(SETTLE_S * scene['control_hz']))
            dropped, _, bad_open = judge(start, state())
            row = dict(device=device, settle_world_m=world, settle_in_hand_m=held.get('displacement_m'), by=held.get('by'),
                       opened_world_m=dropped, finite=bool(np.isfinite(s.data().qpos).all()), fault=s.e.fault)
            print('START_IN_HAND_AIR ' + json.dumps(row, default=str), flush=True)
            self.assertEqual(bad, {})                          # creeping with the hand: passes in the link frame
            self.assertLess(row['settle_in_hand_m'], HELD_MAX_M)
            self.assertTrue(row['by'].startswith('arm/'))
            self.assertIn(spatula, bad_open)                   # slipping out of the opened hand: fails
            self.assertGreater(dropped, 0.02)
            self.assertTrue(row['finite']); self.assertIsNone(s.e.fault)
        finally:
            s.svc.close(); s.e.close()

    def test_recon_hold_keeps_initial_ctrl_actuated(self):
        """PHY-02a's RobotHold: the fingers an initial_ctrl actuator drives are not frozen; the rest of the arm is."""
        from ars.agent_workflows_verified.checks.model import RobotHold, load_spec
        ctx = RunContext.create(task_id='start-in-hand', candidate_commit='0'*40)
        scene, where = rig(ctx)
        item = scene['robots'][0]
        prepared = RobotManager(SOURCE, ctx.cache).prepare(MANIFEST)
        world = mujoco.MjSpec()
        world.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1], pos=[0, 0, -1])
        world.attach(load_spec(prepared.xml), frame=world.worldbody.add_frame(), prefix='arm/')
        world.attach(load_spec(where['spatula']), frame=world.worldbody.add_frame(), prefix='spatula/')
        for box in scene['statics']:
            world.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=box['half_extents'], pos=box['position'])
        rows = {}
        for case, ctrl in (('held', item['initial_ctrl']), ('frozen', {})):
            robot = SimpleNamespace(name='arm', entry=prepared.xml, home='home', initial_joints=item['initial_joints'], initial_ctrl=ctrl)
            mm = world.compile(); d = mujoco.MjData(mm)
            hold = RobotHold(mm, [robot]); hold.start(d); hold.apply(d); mujoco.mj_forward(mm, d)
            body = mm.body('spatula/spatula').id; start = d.xpos[body].copy()
            finger = mm.joint('arm/finger_joint1').qposadr[0]
            for _ in range(int(round(SETTLE_S / mm.opt.timestep))):
                mujoco.mj_step(mm, d); hold.apply(d)
            rows[case] = dict(released=len(hold.released), drift=float(np.linalg.norm(d.xpos[body] - start)), finger=float(d.qpos[finger]))
        print('START_IN_HAND_HOLD ' + json.dumps(rows), flush=True)
        self.assertEqual(rows['held']['released'], 2)       # both fingers (tendon + mimic equality)
        self.assertEqual(rows['frozen']['released'], 0)
        self.assertLess(rows['held']['drift'], DRIFT_MAX_M)
        self.assertLess(rows['held']['finger'], HALF_T)     # squeezing, not frozen at the start opening
        self.assertAlmostEqual(rows['frozen']['finger'], HALF_T, places=6)


if __name__ == '__main__':
    unittest.main()
