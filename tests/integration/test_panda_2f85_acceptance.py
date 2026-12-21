"""Panda/2F-85 physical acceptance through the ARS owner on CPU and CUDA."""
import importlib.util
import json
import os
from pathlib import Path
import threading
import unittest

import mujoco
import newton
import numpy as np
from scipy.spatial.transform import Rotation

from ars.base.records.artifacts import RunContext
from ars.world.assets.sources import digest
from ars.app.runtime.session.bus import SimBus
from ars.base.project.loading import load_project
from ars.world.robots.tcp import TcpSolver
from ars.app.runtime.session.commands import CommandService
from ars.app.runtime.session.worker import _Connection, _Controller, _OwnerLoop
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('tabletop_helpers', Path(__file__).with_name('test_physics_tabletop_acceptance.py'))
tabletop = importlib.util.module_from_spec(spec); spec.loader.exec_module(tabletop)
Tabletop, cuda_available = tabletop.Tabletop, tabletop.cuda_available
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
# PHY-02b: initial-to-final body poses over 200 control steps, no warm-up.
REST_M, REST_DEG = .001, .5
# Nominal 85 mm stroke, 2 mm endpoint tolerance; monotone within 0.1 mm.
OPEN_MM, CLOSED_MM, GAP_TOL_MM = 85., 0., 2.
SLIP_M, PEN_M, HOLD_STEPS = .005, .003, 200
# Whole-robot packs with a built-in gripper (content/robots, Menagerie source): jaw pad geoms for the gap, the palm shape
# for the motion stop, the gripper actuator, the grasp centre in the TCP frame and the test cylinder radius. They run at
# their part's measured `verified_timestep_s` (even substeps of the 100 Hz control period), not the 5 ms of the combos,
# and with MuJoCo native CCD off on CPU as on CUDA (MJWARP_DEFAULT_DISABLE): MuJoCo C 3.15 native CCD gives the Franka
# finger studs (small boxes off the can axis) tangential or flipped normals on the cylinder, hundreds of N that kept the
# fingers shut on release (place error 119 mm); libccd gives the right normals.
BUILTIN = {
    'franka-panda': dict(pads=('/ars_geom_left_finger_4', '/ars_geom_right_finger_5'), palm='/hand/ars_material_geom_64',
                         actuator='actuator8', centre=(0., 0., 0.), radius=.033),
    # One rotating jaw (gripperMover) against the fixed stator: the stator pad top face is z -8.5 mm in link06, the
    # pads' centre x 186 mm; the object centre sits one radius plus 0.5 mm above that face.
    'unitree-z1-gripper': dict(pads=('/link06/link06_geom_7_', '/gripperMover/gripperMover_geom_5_'),
                               palm='/link06/ars_material_geom_19', actuator='motorGripper', centre=(.186, 0., .012), radius=.02),
}


class Stream:
    def mark_dirty(self): pass
    def service(self): pass


class Rig(Tabletop):
    def __init__(self, device, grasp=False, pack_name="franka-panda-robotiq-2f85"):
        self.health_rows = []
        self.ctx = ctx = RunContext.create(task_id='panda-2f85-validation', candidate_commit='0' * 40)
        self.jaco = pack_name == 'kinova-jaco2-j2n6s200'
        self.builtin = BUILTIN.get(pack_name)
        pack = next((ROOT / 'content/robots').glob(f'*/{pack_name}/manifest.json')).parent
        source_root = ROOT / 'third_party/mujoco_menagerie' if self.builtin else pack
        self.centre = np.asarray(self.builtin['centre'] if self.builtin else (0., 0., 0.))
        radius = self.builtin['radius'] if self.builtin else .033
        self.ag95 = pack_name.endswith('dh-ag95')
        self.joint_step = (.00628 if self.jaco else .0122 if pack_name.startswith('kinova-gen3') else .01308 if pack_name.startswith('kuka-iiwa') else .02)
        manifest = pack / 'manifest.json'
        step = json.loads((pack / 'part.json').read_bytes())['properties']['verified_timestep_s']['value'] if self.builtin else .005
        substeps = 2 * int(np.ceil(1 / (100 * step) / 2 - 1e-9))
        scene = dict(schema_version=1, solver='mujoco', control_hz=100, substeps=substeps, solver_iterations=100,
                     contact_gap=0, bodies=[], ground_height=-1,
                     # Pack acceptance at the full datasheet speed (control stack), as the playtest rig: the 2 s
                     # grip windows assume it (the 80 mm Franka Hand needs 0.8 s to close or open).
                     robots=[dict(name='arm', pack=str(manifest), source_root=str(source_root), position=[0, 0, 0],
                                  speed_fraction=1.)])
        if self.builtin:
            scene['solver_options'] = dict(disable=['nativeccd'])
        if grasp:
            source = ctx.temporary / 'object'; source.mkdir()
            (source / 'cylinder').mkdir()
            xml = source / 'cylinder/model.xml'
            xml.write_text('<mujoco model="neutral_object"><worldbody><body name="cylinder" pos=".45 0 .06"><freejoint name="cylinder_root"/>'
                           f'<geom name="can" type="cylinder" size="{radius} .06" mass=".35" friction=".5 .005 .0001"/>'
                           '</body></worldbody></mujoco>')
            (source / 'semantics.json').write_text('{}')
            (source / 'provenance.json').write_text(json.dumps(dict(schema='ars.robot-provenance.v1', files={'cylinder/model.xml': digest(xml)})))
            obj = source / 'manifest.json'
            obj.write_text(json.dumps(dict(schema_version=2, id='test-cylinder', source='local_robot', entry='cylinder/model.xml',
                                          semantics='semantics.json', semantics_sha256=digest(source / 'semantics.json'))))
            scene['objects'] = [dict(name='object', pack=str(obj), pack_sha256=digest(obj), source_root=str(source), position=[0, 0, 0])]
            scene['statics'] = [dict(name='table', kind='box', half_extents=[.35, .35, .025], position=[.5, 0, -.025], friction=.5)]
        path = ctx.temporary / 'scene.json'; path.write_text(json.dumps(scene))
        self.e = compile_scene(load_project(path)[0], device=device, use_cuda_graph=False, cache=ctx.cache)
        self.svc = CommandService(self.e, ctx, realtime=True, recording_policy='operations')
        self.bus = SimBus(); self.controller = _Controller(self.svc, self.bus, 'validation'); self.connection = _Connection()
        self.controller.dispatch(self.connection, {'kind': 'acquire'})
        self.loop = _OwnerLoop(self.bus, self.controller, self.svc, Stream(), threading.Event(), pacing=False)
        self.seq = 0; self.mujoco = mujoco; self.m = self.e.solver.mj_model
        self.cuda = not self.e.solver.use_mujoco_cpu
        self.md = mujoco.MjData(self.m) if self.cuda else None
        self.overflow = dict(events=0, nacon_max=0, nefc_max=0)
        self.body_names = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, i) or '' for i in range(self.m.nbody)]
        self.desc = self.descriptor(); self.kin = TcpSolver(self.e, 'arm')
        names = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, i) or '' for i in range(self.m.ngeom)]
        self.pads = ([next(i for i, n in enumerate(names) if pad in n) for pad in self.builtin['pads']] if self.builtin else
                     [next(i for i, n in enumerate(names) if 'j2n6s200_link_finger_tip_' + side + '_collision_0' in n) for side in ('1', '2')] if self.jaco else [next(i for i, n in enumerate(names) if 'finger' + side + '_finger_tip_link_collision_0' in n) for side in ('1', '2')] if self.ag95 else
                     [next(i for i, n in enumerate(names) if side + '_pad2_' in n) for side in ('right', 'left')])
        self.gripper_actuator = (self.builtin['actuator'] if self.builtin else 'kg2_coupled_actuator' if self.jaco else
                                 'gripper__gripper_finger1_joint_position' if self.ag95 else 'gripper__fingers_actuator')
        self.finite = True; self.pen = 0.; self.pen_pair = ''; self.motion = []
        self.loop.stream.service = self.observe

    def close(self):
        self.svc.close(); self.bus.close(); self.e.close()

    def observe(self):
        d = self.data()
        self.finite &= bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())
        for b1, b2, dist, *_ in self.contacts(d):
            if -dist > self.pen:
                self.pen = -dist; self.pen_pair = self.body_names[b1] + '|' + self.body_names[b2]
        return d

    def settle(self, steps):
        for _ in range(steps): self.step(); self.observe()

    def gap(self):
        d = self.data(); a, b = self.pads
        if self.jaco:
            points = [d.xpos[self.m.geom_bodyid[g]] + d.xmat[self.m.geom_bodyid[g]].reshape(3, 3) @ np.array([.04366, -.00425, 0.]) for g in (a, b)]
            return float(np.linalg.norm(points[0] - points[1])) * 1000
        if self.ag95: return float(mujoco.mj_geomDistance(self.m, d, a, b, 1, None)) * 1000
        delta = d.geom_xpos[b] - d.geom_xpos[a]; axis = delta / np.linalg.norm(delta)
        support = sum(float(np.abs(d.geom_xmat[g].reshape(3, 3).T @ axis) @ self.m.geom_size[g]) for g in (a, b))
        return float(np.linalg.norm(delta) - support) * 1000

    def grip(self, value):
        self.call('actuators', dict(instance='arm', values={self.gripper_actuator: value}))
        self.settle(200)

    def move(self, position, quaternion, steps=150):
        steps = max(steps, 600 if self.jaco else 300 if self.joint_step < .02 else 150)
        position = np.asarray(position) - Rotation.from_quat(quaternion).apply(self.centre)
        solved = self.kin.local.read_kinematics('robot_ik', dict(seed=None, target_pose_in_base=[*position, *quaternion]))
        targets = solved['joints']
        shapes = self.e.model.shape_label
        if self.builtin:
            palm_shape = next(i for i, name in enumerate(shapes) if self.builtin['palm'] in name)
        else:
            palm = 'j2n6s200_link_6' if self.jaco else 'gripper__gripper_base_link' if self.ag95 else 'gripper__base'
            flags = self.e.model.shape_flags.numpy()
            palm_shape = next(i for i, name in enumerate(shapes)
                              if name.rpartition('/')[0].endswith('/' + palm) and flags[i] & newton.ShapeFlags.COLLIDE_SHAPES)
        pair = [palm_shape, next(i for i, n in enumerate(shapes) if n.endswith('/can'))]
        self.seq += 1
        result = self.controller.dispatch(self.connection, dict(kind='command', command=dict(schema='ars.command.v1',
            request_id=f'move-{self.seq}', generation=self.e.generation, name='robot_motion', payload=dict(instance='arm', tcp='default',
            targets=targets, steps=steps, max_step_delta={j: self.joint_step for j in targets}, stop_if=dict(shape_pair=pair, max_force_N=20.)))))
        self.motion.append(dict(status=result['status'], residual=solved['residual'], steps=result['data']['steps_advanced'], reason=result['data']['reason']))
        if result['status'] != 'APPLIED': raise AssertionError(result)
        self.settle(100)


def run(device, pack_name="franka-panda-robotiq-2f85", closed_ctrl=255., quaternion=None, open_ctrl=0.):
    s = Rig(device, pack_name=pack_name)
    try:
        initial = s.snapshot(); s.settle(200); final = s.snapshot()
        indices = [i for i, n in enumerate(s.body_names) if n.startswith('arm_')]
        displacement = np.linalg.norm(final['xpos'][indices] - initial['xpos'][indices], axis=1)
        dots = np.abs(np.sum(final['xquat'][indices] * initial['xquat'][indices], axis=1))
        rot = np.degrees(2 * np.arccos(np.clip(dots, 0, 1)))
        rest = dict(displacement_m=float(displacement.max()), rotation_deg=float(rot.max()),
                    worst_body=s.body_names[indices[int(displacement.argmax())]])
        curve = []
        for ctrl in np.linspace(open_ctrl, closed_ctrl, 9):
            s.grip(float(ctrl)); curve.append([float(ctrl), s.gap()])
        metrics = dict(device=device, rest=rest, curve_ctrl_gap_mm=curve, sweep_finite=s.finite, sweep_penetration_m=s.pen)
        from ars.base.sim.health import grade
        metrics['sweep_health'] = grade(s.health_rows)
        print('REST_SWEEP ' + json.dumps(metrics), flush=True)
    finally: s.close()
    s = Rig(device, grasp=True, pack_name=pack_name)
    try:
        body = next(i for i, n in enumerate(s.body_names) if n.endswith('cylinder'))
        s.grip(open_ctrl); start = s.data().xpos[body].copy()
        quat = quaternion or s.tcp()[3:].tolist()
        s.move([.45, 0, .22], quat)
        s.move([.45, 0, .10], quat)
        phases = dict(approach_tcp=s.tcp().tolist(), approach_object=s.data().xpos[body].tolist())
        s.grip(closed_ctrl)
        phases.update(closed_tcp=s.tcp().tolist(), closed_object=s.data().xpos[body].tolist(), closed_gap_mm=s.gap())
        s.move([.45, 0, .20], quat)
        lifted = s.data().xpos[body].copy()
        phases.update(lift_tcp=s.tcp().tolist(), lifted_object=lifted.tolist())
        def relative():
            tcp = s.tcp()
            return Rotation.from_quat(tcp[3:]).inv().apply(s.data().xpos[body] - tcp[:3])
        held = relative(); slip = 0.; forces = []; actuator_forces = []
        for _ in range(500 if pack_name == "franka-panda" else HOLD_STEPS):
            s.step(); d = s.observe(); slip = max(slip, float(np.linalg.norm(relative() - held)))
            total = 0.; f6 = np.zeros(6)
            for b1, b2, dist, g1, g2, contact in s.contacts(d):
                if body in (b1, b2) and (b1 != 0 and b2 != 0):
                    mujoco.mj_contactForce(s.m, d, contact, f6); total += abs(float(f6[0]))
            forces.append(total); actuator_forces.append(float(d.actuator_force[-1]))
        s.move([.45, 0, .10], quat)
        s.grip(open_ctrl)
        s.move([.45, 0, .22], quat)
        end = s.data().xpos[body].copy()
        metrics['grasp'] = dict(lift_m=float(lifted[2] - start[2]), hold_slip_m=slip,
                               place_error_m=float(np.linalg.norm(end - start)), penetration_m=s.pen, penetration_pair=s.pen_pair,
                               phases=phases, hold_contact_force_N=[min(forces), max(forces)], hold_actuator_force=[min(actuator_forces), max(actuator_forces)],
                               finite=s.finite, overflow=s.overflow, fault=s.e.fault, motions=s.motion)
        metrics['grasp_health'] = grade(s.health_rows)
    finally: s.close()
    return metrics


@unittest.skipIf(DEVICE != 'cpu' and not cuda_available(), 'CUDA unavailable')
class Panda2F85Acceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = run(DEVICE)
        line = json.dumps(cls.metrics, sort_keys=True)
        print('PANDA_2F85_ACCEPTANCE ' + line, flush=True)
        if os.environ.get('ARS_PHYSICS_ACCEPTANCE_OUT'):
            Path(os.environ['ARS_PHYSICS_ACCEPTANCE_OUT']).write_text(line + '\n')

    def test_load_health(self):
        for phase in ('sweep_health', 'grasp_health'):
            self.assertNotIn('JOINT_FAIL', self.metrics[phase]['flags'], self.metrics[phase])
        self.assertTrue(self.metrics['sweep_finite'])
        g = self.metrics['grasp']; self.assertTrue(g['finite']); self.assertIsNone(g['fault'])
        self.assertEqual(g['overflow']['events'], 0)
        self.assertLessEqual(g['penetration_m'], PEN_M)

    def test_sweep(self):
        curve = np.asarray(self.metrics['curve_ctrl_gap_mm'])
        self.assertLessEqual(abs(curve[0, 1] - OPEN_MM), GAP_TOL_MM)
        self.assertLessEqual(abs(curve[-1, 1] - CLOSED_MM), GAP_TOL_MM)
        self.assertTrue(np.all(np.diff(curve[:, 1]) <= .1))

    def test_rest(self):
        self.assertLess(self.metrics['rest']['displacement_m'], REST_M)
        self.assertLess(self.metrics['rest']['rotation_deg'], REST_DEG)

    def test_grasp(self):
        g = self.metrics['grasp']
        self.assertLessEqual(g['hold_slip_m'], SLIP_M)
        self.assertLessEqual(g['place_error_m'], .01)


if __name__ == '__main__': unittest.main()
