"""Industrial gripper stroke and friction-only grasp through the ARS command owner."""
import json
import os
from pathlib import Path
import threading
import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import brentq

from ars.base.records.artifacts import RunContext
from ars.world.assets.sources import digest
from ars.app.runtime.session.bus import SimBus
from ars.base.project.loading import load_project
from ars.world.robots.tcp import TcpSolver, pose
from ars.app.runtime.session.commands import CommandService
from ars.app.runtime.session.worker import _Connection, _Controller, _OwnerLoop
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
CASES = [('universal-robots-ur10e-robotiq-2f140', 140., .08, 'inner_finger_pad'),
         ('ufactory-xarm6-gripper', 84., .06, 'finger')]
# A centred 120 mm cylinder hits the 2F-140 inner knuckles or the xArm palm.
# Use heights that fit the CAD pad compartment, retaining mass/radius and thresholds.


class Stream:
    def mark_dirty(self): pass
    def service(self): pass


class Rig:
    def __init__(self, name, pad, grasp=False, object_height=.12):
        self.ctx = RunContext.create(task_id='hf-industrial-grippers', candidate_commit='0' * 40)
        pack = next((ROOT / 'content/robots').rglob(f'{name}/manifest.json')).parent
        manifest = pack / 'manifest.json'
        self.semantics = json.loads((pack / 'semantics.json').read_text())
        scene = dict(schema_version=1, solver='mujoco', control_hz=100, substeps=2, solver_iterations=100,
                     contact_gap=0, bodies=[], ground_height=-1,
                     robots=[dict(name='arm', pack=str(manifest),
                                  source_root=str(pack), position=[0, 0, 0])])
        if grasp:
            source = self.ctx.temporary / 'object'; (source / 'cylinder').mkdir(parents=True)
            xml = source / 'cylinder/model.xml'
            xml.write_text(f'<mujoco model="neutral_object"><worldbody><body name="cylinder" pos=".45 0 {object_height/2}">'
                           f'<freejoint name="cylinder_root"/><geom name="can" type="cylinder" size=".033 {object_height/2}" '
                           'mass=".35" friction=".5 .005 .0001"/></body></worldbody></mujoco>')
            (source / 'semantics.json').write_text('{}')
            (source / 'provenance.json').write_text(json.dumps(dict(schema='ars.robot-provenance.v1', files={'cylinder/model.xml': digest(xml)})))
            obj = source / 'manifest.json'
            obj.write_text(json.dumps(dict(schema_version=2, id='test-cylinder', source='local_robot', entry='cylinder/model.xml',
                semantics='semantics.json', semantics_sha256=digest(source / 'semantics.json'))))
            scene['objects'] = [dict(name='object', pack=str(obj), pack_sha256=digest(obj), source_root=str(source), position=[0, 0, 0])]
            scene['statics'] = [dict(name='table', kind='box', half_extents=[.35, .35, .025], position=[.5, 0, -.025], friction=.5)]
        path = self.ctx.temporary / 'scene.json'; path.write_text(json.dumps(scene))
        self.e = compile_scene(load_project(path)[0], device=DEVICE, use_cuda_graph=False, cache=self.ctx.cache)
        self.svc = CommandService(self.e, self.ctx, realtime=True, recording_policy='operations')
        self.bus = SimBus(); self.controller = _Controller(self.svc, self.bus, 'validation'); self.connection = _Connection()
        self.controller.dispatch(self.connection, {'kind': 'acquire'})
        self.loop = _OwnerLoop(self.bus, self.controller, self.svc, Stream(), threading.Event(), pacing=False)
        self.loop.stream.service = self.observe
        self.kin = TcpSolver(self.e, 'arm'); self.m = self.e.solver.mj_model
        self.md = mujoco.MjData(self.m); self.seq = 0; self.pen = 0.; self.finite = True
        self.overflow = 0; self.speed = 0.
        names = [self.m.geom(i).name for i in range(self.m.ngeom)]
        self.pads = [next(i for i, n in enumerate(names) if 'gripper__' + s + '_' + pad + '_collision_0' in n) for s in ('left', 'right')]
        self.gripper = self.semantics['channels']['gripper']['actuators'][0]
        self.act = self.m.nu - 1  # Assembly appends the single gripper actuator after the arm.
        self.drive = int(self.m.actuator_trnid[self.act, 0])  # The driven joint; a tendon drive is read through its first joint.
        if self.m.actuator_trntype[self.act] == mujoco.mjtTrn.mjTRN_TENDON:
            self.drive = int(self.m.wrap_objid[self.m.tendon_adr[self.drive]])
        d = self.data(); delta = d.geom_xpos[self.pads[0]] - d.geom_xpos[self.pads[1]]
        self.axis = delta / np.linalg.norm(delta)
        self.pad_local = []
        for side, g in enumerate(self.pads):
            vertices = self.vertices(g)
            world = vertices @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            projection = world @ self.axis
            edge = projection.min() if side == 0 else projection.max()
            face = world[abs(projection - edge) < .0001]
            centre = (face.min(axis=0) + face.max(axis=0)) / 2
            self.pad_local.append(d.geom_xmat[g].reshape(3, 3).T @ (centre - d.geom_xpos[g]))
        self.lift_trace = None
        self.trace_step = 0

    def close(self):
        self.svc.close(); self.bus.close(); self.e.close()

    def data(self):
        if self.e.solver.use_mujoco_cpu:
            d = self.e.solver.mj_data; w = mujoco.mjtWarning
            self.overflow = sum(int(d.warning[k].number) for k in (w.mjWARN_CONTACTFULL, w.mjWARN_CNSTRFULL))
            return d
        import mujoco_warp
        mujoco_warp.get_data_into(self.md, self.m, self.e.solver.mjw_data)
        d = self.e.solver.mjw_data
        self.overflow += int(d.nacon.numpy()[0] > d.naconmax or d.nefc.numpy().max() > d.njmax)
        return self.md

    def step(self, count):
        for _ in range(count):
            self.e.step(1); self.observe()

    def observe(self):
        d = self.data()
        self.finite &= bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())
        self.pen = max(self.pen, max([-float(c.dist) for c in d.contact] + [0]))
        self.speed = max(self.speed, abs(float(d.qvel[self.m.jnt_dofadr[self.drive]])))
        if self.lift_trace is not None:
            self.trace_step += 1
            if self.trace_step % 10 == 0:
                self.lift_trace.append(self.sample())

    def call(self, command, payload):
        self.seq += 1
        result = self.controller.dispatch(self.connection, dict(kind='command', command=dict(schema='ars.command.v1', request_id=f'r{self.seq}', generation=self.e.generation, name=command, payload=payload)))
        if result['status'] != 'APPLIED':
            raise AssertionError(result)
        return result['data']

    def grip(self, value):
        self.call('actuators', dict(instance='arm', values={self.gripper: float(value)})); self.step(300)

    def vertices(self, g):
        if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * self.m.geom_size[g]
        mesh = self.m.geom_dataid[g]; start = self.m.mesh_vertadr[mesh]
        return self.m.mesh_vert[start:start + self.m.mesh_vertnum[mesh]]

    def centres(self, d):
        return np.array([d.geom_xmat[g].reshape(3, 3) @ p + d.geom_xpos[g] for g, p in zip(self.pads, self.pad_local)])

    def gap(self, d=None):
        d = self.data() if d is None else d
        # Pad-face centres coincide when the pads meet; the geom centres stay a pad thickness apart.
        axis = d.geom_xpos[self.pads[0]] - d.geom_xpos[self.pads[1]]; axis /= np.linalg.norm(axis)
        projected = []
        for g in self.pads:
            projected.append((self.vertices(g) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]) @ axis)
        return float(projected[0].min() - projected[1].max()) * 1000

    def grasp_height(self, object_z):
        measured = mujoco.MjData(self.m)
        measured.qpos[:] = self.data().qpos
        joint = self.drive
        def opening(value):
            measured.qpos[self.m.jnt_qposadr[joint]] = value
            for i in range(self.m.neq):
                # Newton 1.9 also adds an inactive world weld per free root (kinematic-body support): joint couplings only.
                if self.m.eq_type[i] != mujoco.mjtEq.mjEQ_JOINT:
                    continue
                target, source = self.m.eq_obj1id[i], self.m.eq_obj2id[i]
                measured.qpos[self.m.jnt_qposadr[target]] = self.m.eq_data[i, 0] + self.m.eq_data[i, 1] * measured.qpos[self.m.jnt_qposadr[source]]
            mujoco.mj_forward(self.m, measured)
            return self.gap(measured) - 66.  # Diameter of the acceptance cylinder.
        contact_q = brentq(opening, *self.m.actuator_ctrlrange[self.act])
        opening(contact_q)
        centre = self.centres(measured).mean(axis=0)
        tcp = np.array(pose(self.e, self.kin.description))
        return float(object_z - (centre[2] - tcp[2])), dict(contact_ctrl_rad=contact_q, pad_centre_minus_tcp_m=(centre - tcp[:3]).tolist())

    def sample(self):
        d = self.data(); tcp = np.array(pose(self.e, self.kin.description))
        centre = self.centres(d).mean(axis=0); obj = d.xpos[self.obj]
        rotation = Rotation.from_quat(tcp[3:]).inv()
        return dict(tcp_z_m=float(tcp[2]), pad_z_m=float(centre[2]), object_z_m=float(obj[2]),
                    object_to_pad_m=rotation.apply(obj - centre).tolist(), object_to_tcp_m=rotation.apply(obj - tcp[:3]).tolist())

    def move(self, z):
        solved = self.kin.local.read_kinematics('robot_ik', dict(seed=None, target_pose_in_base=[.45, 0, z, 1, 0, 0, 0]))
        if not solved['within_tolerance']:
            raise AssertionError(solved)
        targets = solved['joints']
        result = self.call('robot_motion', dict(instance='arm', tcp='default', targets=targets, steps=200,
                                               max_step_delta={j: .02 for j in targets}))
        self.step(100)
        return dict(commanded_tcp_z_m=z, residual=solved['residual'], completed=result['completed'], steps=result['steps_advanced'], tcp=pose(self.e, self.kin.description))


class IndustrialGripperAcceptance(unittest.TestCase):
    metrics = {}

    @classmethod
    def tearDownClass(cls):
        print('INDUSTRIAL_GRIPPERS', json.dumps(cls.metrics), flush=True)
        if os.environ.get('ARS_PHYSICS_ACCEPTANCE_OUT'):
            Path(os.environ['ARS_PHYSICS_ACCEPTANCE_OUT']).write_text(json.dumps(cls.metrics, indent=2) + '\n')

    def test_rest_and_stroke(self):
        for name, stroke, _, pad in CASES:
            with self.subTest(robot=name):
                rig = Rig(name, pad)
                try:
                    d = rig.data(); start = d.xpos.copy(); rotation = d.xquat.copy(); rig.step(200); d = rig.data()
                    dots = abs(np.sum(rotation * d.xquat, axis=1)) / (np.linalg.norm(rotation, axis=1) * np.linalg.norm(d.xquat, axis=1))
                    rest = dict(m=float(np.linalg.norm(d.xpos - start, axis=1).max()), deg=float(np.degrees(2 * np.arccos(np.clip(dots, 0, 1))).max()))
                    curve = []
                    for ctrl in np.linspace(*rig.m.actuator_ctrlrange[rig.act], 9):
                        rig.grip(ctrl); curve.append([float(ctrl), rig.gap()])
                    self.metrics.setdefault(name, {})['rest_sweep'] = dict(rest=rest, curve=curve, penetration_m=rig.pen, peak_drive_rad_s=rig.speed, overflow=rig.overflow, finite=rig.finite, fault=rig.e.fault)
                    self.assertLess(rest['m'], .001); self.assertLess(rest['deg'], .5)
                    self.assertLessEqual(abs(curve[0][1] - stroke), 2.); self.assertLessEqual(abs(curve[-1][1]), 2.)
                    self.assertTrue(all(b[1] - a[1] <= .1 for a, b in zip(curve, curve[1:])))
                    self.assertLessEqual(rig.pen, .003); self.assertTrue(rig.finite); self.assertIsNone(rig.e.fault)
                    self.assertEqual(rig.overflow, 0)
                finally:
                    rig.close()

    def test_friction_grasp(self):
        for name, _, height, pad in CASES:
            with self.subTest(robot=name):
                rig = Rig(name, pad, grasp=True, object_height=height)
                try:
                    obj = next(i for i in range(rig.m.nbody) if rig.m.body(i).name.endswith('cylinder'))
                    rig.obj = obj
                    rig.step(100); initial = rig.data().xpos[obj].copy()
                    motions = [rig.move(.25)]
                    grasp_z, measured_pad = rig.grasp_height(initial[2])
                    motions.append(rig.move(grasp_z))
                    rig.grip(rig.m.actuator_ctrlrange[rig.act, 1])
                    d = rig.data()
                    phases = dict(closed_object=d.xpos[obj].tolist(), closed_pads=d.geom_xpos[rig.pads].tolist(), drive_force_Nm=float(d.actuator_force[rig.act]))
                    phases['measured_pad_centres'] = rig.centres(d).tolist()
                    phases['object_contact_geoms'] = [[rig.m.geom(c.geom[0]).name, rig.m.geom(c.geom[1]).name] for c in d.contact
                        if obj in [rig.m.geom_bodyid[c.geom[0]], rig.m.geom_bodyid[c.geom[1]]]]
                    rig.lift_trace = [rig.sample()]
                    motions.append(rig.move(grasp_z + .1))
                    rig.lift_trace.append(rig.sample())
                    lift_trace = rig.lift_trace; rig.lift_trace = None
                    lifted = rig.data().xpos[obj].copy()
                    def relative():
                        tcp = np.asarray(pose(rig.e, rig.kin.description), float)
                        return Rotation.from_quat(tcp[3:]).inv().apply(rig.data().xpos[obj] - tcp[:3])
                    held = relative(); slip = 0.; forces = []; f6 = np.zeros(6)
                    for _ in range(200):
                        rig.step(1); d = rig.data(); slip = max(slip, float(np.linalg.norm(relative() - held))); force = 0.
                        for i, c in enumerate(d.contact):
                            if obj in [rig.m.geom_bodyid[c.geom[0]], rig.m.geom_bodyid[c.geom[1]]]:
                                mujoco.mj_contactForce(rig.m, d, i, f6); force += abs(float(f6[0]))
                        forces.append(force)
                    motions.append(rig.move(grasp_z)); rig.grip(rig.m.actuator_ctrlrange[rig.act, 0]); motions.append(rig.move(.25))
                    result = dict(lift_m=float(lifted[2] - initial[2]), slip_m=slip, place_error_m=float(np.linalg.norm(rig.data().xpos[obj] - initial)),
                                  penetration_m=rig.pen, contact_force_N=[min(forces), max(forces)], peak_drive_rad_s=rig.speed, overflow=rig.overflow, finite=rig.finite, fault=rig.e.fault, motions=motions, phases=phases,
                                  measured_pad=measured_pad, lift_trace=lift_trace, object_height_m=height,
                                  contact_model=dict(cone=int(rig.m.opt.cone), impratio=float(rig.m.opt.impratio)))
                    self.metrics.setdefault(name, {})['grasp'] = result
                    self.assertGreaterEqual(result['lift_m'], .095); self.assertLessEqual(result['lift_m'], .105)
                    self.assertLessEqual(slip, .005); self.assertLessEqual(result['place_error_m'], .01)
                    self.assertLessEqual(rig.pen, .003); self.assertTrue(rig.finite); self.assertIsNone(rig.e.fault)
                    self.assertEqual(rig.overflow, 0)
                finally:
                    rig.close()


if __name__ == '__main__':
    unittest.main()
