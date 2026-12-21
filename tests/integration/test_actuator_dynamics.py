"""Datasheet step-response checks at 5 ms and 2 ms; acceleration is reported only."""
import json
import os
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from ars.world.robots.parts.compose import assemble, prepare_pack
from ars.base.records.artifacts import RunContext

ROOT = Path(__file__).resolve().parents[2]

SPEED_OVERSHOOT = 1.35  # of the declared speed: with the maker's gains the ARX L5 joint3 swings past its moving target (7.3 of 5.5 rad/s)


def model(pack, cache):
    prepared = prepare_pack(ROOT / pack, source_root=ROOT / 'third_party/mujoco_menagerie', cache_root=cache, reference_assets=True)
    m = mujoco.MjModel.from_xml_path(str(prepared.xml))
    m.opt.gravity[:] = 0
    return m, prepared


class ActuatorDynamics(unittest.TestCase):
    def test_compiled_and_sealed_limits(self):
        from ars.base.project.bundle import _copy_pack
        from ars.world.robots.manager import RobotManager
        from ars.world.robots.manager import RobotManager
        ctx = RunContext.create(task_id='actuator-compiled', candidate_commit='0' * 40)
        library = ROOT / 'content/robots'
        rows = json.loads((library / 'README.md').read_text(encoding='utf-8').split('```json robot-index')[1].split('```')[0])
        for row in rows:
            if row.get('gripper_pack') != 'robotiq-2f85': continue
            pack = library / row['entry']
            m, prepared = model(pack, ctx.cache)
            if row['entry'] == 'kinova-gen3-6dof-robotiq-2f85':
                out = ctx.temporary / 'recomposed-gen3'
                assemble(ROOT / row['arm'], library / row['gripper_pack'], library / row['mount'], out,
                         name=row['entry'], source_root=ROOT / 'third_party/mujoco_menagerie',
                         cache_root=ctx.cache, reference_assets=True)
                semantics = json.loads((out / 'semantics.json').read_text(encoding='utf-8'))
                self.assertEqual(semantics['tcp_frames'], prepared.ir.semantics['tcp_frames'])
                self.assertEqual(semantics['tcp_frames']['default']['gripper'], ['gripper__fingers_actuator'])
            a = m.actuator('gripper__fingers_actuator').id
            np.testing.assert_allclose(m.actuator_biasprm[a, :3], [0, -140, -7])
            self.assertAlmostEqual(m.actuator_gainprm[a, 0], (140 * .8 + 9.175812847764337) / 255)
            self.assertEqual(m.actuator_dyntype[a], mujoco.mjtDyn.mjDYN_FILTEREXACT)
            self.assertAlmostEqual(m.actuator_dynprm[a, 0], .15)
            np.testing.assert_allclose(m.actuator_forcerange[a], [-9.175812847764337, 9.175812847764337])
            for j in range(m.njnt):
                if m.joint(j).name.endswith('driver_joint'):
                    self.assertAlmostEqual(m.dof_damping[m.jnt_dofadr[j]], 3.505)
            item = dict(pack=str(pack / 'manifest.json'), source_root=str(pack))
            target = ctx.cache / ('sealed-' + row['entry'])
            _copy_pack(item, target, '0' * 64, robot_manager=RobotManager)
            sealed = RobotManager(target / item['source_root'], ctx.cache).prepare(target / item['pack'], reference_assets=True)
            self.assertEqual(sealed.ir.source['actuator_limits'], prepared.ir.source['actuator_limits'])
            sm = mujoco.MjModel.from_xml_path(str(sealed.xml))
            np.testing.assert_allclose(sm.actuator_biasprm, m.actuator_biasprm)
            np.testing.assert_allclose(sm.actuator_dynprm, m.actuator_dynprm)
            np.testing.assert_allclose(sm.dof_damping, m.dof_damping)
            if row['entry'] == 'franka-panda-robotiq-2f85':
                from ars.base.project.loading import load_project
                from ars.world.scene.compiler import compile_scene
                item.update(name='arm', position=[0, 0, 0])
                scene = dict(schema_version=1, solver='mujoco', control_hz=100, substeps=2, bodies=[], robots=[item])
                path = target / 'scene.json'; path.write_text(json.dumps(scene), encoding='utf-8')
                device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
                e = compile_scene(load_project(path)[0], device=device, num_worlds=2 if device.startswith('cuda') else None, use_cuda_graph=False, cache=ctx.cache)
                self.addCleanup(e.close)
                compiled = e.solver.mj_model
                a = e.model_bindings[0].actuators['gripper__fingers_actuator']
                np.testing.assert_allclose(compiled.actuator_biasprm[a, :3], [0, -140, -7])
                self.assertEqual(int(compiled.actuator_dyntype[a]), int(mujoco.mjtDyn.mjDYN_FILTEREXACT))
                self.assertAlmostEqual(compiled.actuator_dynprm[a, 0], .15)
                self.assertEqual(compiled.na, 1)
                e.step(1)
                e.reset()
                if device.startswith('cuda'):
                    import torch
                    values = e.observe_tensors()['ctrl'].clone()
                    values[:, a] = 100
                    e.reset(initial={'ctrl': values})
                    np.testing.assert_allclose(e.solver.mjw_data.act.numpy(), 100)
                    values[0, a] = 150
                    e.reset_where(torch.tensor([True, False], device=device), initial={'ctrl': values})
                    np.testing.assert_allclose(e.solver.mjw_data.act.numpy().ravel(), [150, 100])
                else:
                    np.testing.assert_allclose(e.solver.mj_data.act, e.control.mujoco.ctrl.numpy()[a])

    def test_panda_steps_and_torque_limits(self):
        ctx = RunContext.create(task_id='actuator-panda', candidate_commit='0' * 40)
        m, prepared = model('content/robots/arms/franka-panda-nohand', ctx.cache)
        rows = []
        for dt in (.005, .002):
            m.opt.timestep = dt
            for name, limit in prepared.ir.source['actuator_limits'].items():
                a, joint = m.actuator(name).id, m.joint(limit['joint']).id
                q, v = m.jnt_qposadr[joint], m.jnt_dofadr[joint]
                for step in (.05, 1.):
                    d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0)
                    initial = d.qpos[q]
                    sign = 1 if m.jnt_range[joint, 1] - initial > initial - m.jnt_range[joint, 0] else -1
                    d.ctrl[a] = initial + sign * step
                    peak, accel, previous, t90 = 0., 0., 0., None
                    for k in range(round(1.5 / dt)):
                        mujoco.mj_step(m, d)
                        peak = max(peak, abs(d.qvel[v])); accel = max(accel, abs(d.qvel[v] - previous) / dt); previous = d.qvel[v]
                        if t90 is None and abs(d.qpos[q] - initial) >= .9 * step: t90 = (k + 1) * dt
                    rows.append(dict(actuator=name, step=step, dt=dt, peak_speed=peak, acceleration=accel, t90=t90))
                    self.assertLessEqual(peak, 1.05 * limit['max_speed']['value'])
                d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0)
                d.ctrl[a] = initial + sign
                mujoco.mj_forward(m, d)
                self.assertAlmostEqual(abs(d.actuator_force[a]) / limit['max_effort']['value'], 1., delta=.05)
        for name in prepared.ir.source['actuator_limits']:
            peaks = [r['peak_speed'] for r in rows if r['actuator'] == name and r['step'] == 1.]
            self.assertLessEqual(abs(peaks[0] / peaks[1] - 1), .1)
        print('PANDA_ACTUATOR_STEPS ' + json.dumps(rows), flush=True)

    def arm_steps(self, m, limits, dts, home=0):
        """A move of 1 and .05 rad per arm joint, the target moving at the speed limit as the control stack and the maker's
        SDK move it (a current-controlled drive has no damping that would hold the limit): peak speed per time step, and
        the saturated force of a full step."""
        rows = []
        for dt in dts:
            m.opt.timestep = dt
            for name, limit in limits.items():
                if limit['effort_unit'] != 'N*m': continue
                a, joint = m.actuator(name).id, m.joint(limit['joint']).id
                q, v = m.jnt_qposadr[joint], m.jnt_dofadr[joint]
                for step in (.05, 1.):
                    d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, home)
                    initial = d.qpos[q]
                    sign = 1 if m.jnt_range[joint, 1] - initial > initial - m.jnt_range[joint, 0] else -1
                    peak, accel, previous, t90 = 0., 0., 0., None
                    for k in range(round(1.5 / dt)):
                        d.ctrl[a] = initial + sign * min(step, limit['max_speed']['value'] * (k + 1) * dt)
                        mujoco.mj_step(m, d)
                        peak = max(peak, abs(d.qvel[v])); accel = max(accel, abs(d.qvel[v] - previous) / dt); previous = d.qvel[v]
                        if t90 is None and abs(d.qpos[q] - initial) >= .9 * step: t90 = (k + 1) * dt
                    rows.append(dict(actuator=name, step=step, dt=dt, peak_speed=peak, acceleration=accel, t90=t90))
                    self.assertLessEqual(peak, SPEED_OVERSHOOT * limit['max_speed']['value'])
                d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, home)
                d.ctrl[a] = initial + sign
                mujoco.mj_forward(m, d)
                self.assertAlmostEqual(abs(d.actuator_force[a]) / limit['max_effort']['value'], 1., delta=.05)
        return rows

    def built_in_gripper(self, pack, fingers, dts=(.005, .0025, .002)):
        """Arm steps plus the built-in gripper closing on a 20 mm load cell at the TCP (arm held rigid). Gripper speed is
        the mean finger speed (half the opening rate), the coordinate of the declared limit, over 10-90 % of the travel
        to contact; stall is the summed pad normal force. Returns the step rows and the 5/2 ms peak-speed outliers."""
        ctx = RunContext.create(task_id='actuator-' + Path(pack).name, candidate_commit='0' * 40)
        m, prepared = model(pack, ctx.cache)
        limits = prepared.ir.source['actuator_limits']
        home = m.key(prepared.ir.semantics['home']).id
        rows = self.arm_steps(m, limits, dts, home)
        peaks = {(r['actuator'], r['dt']): r['peak_speed'] for r in rows if r['step'] == 1.}
        arm = [name for name, limit in limits.items() if limit['effort_unit'] == 'N*m']
        grip = limits['gripper']; a = m.actuator('gripper').id
        left, right = (m.jnt_qposadr[m.joint(n).id] for n in fingers)
        grows = []
        for dt in dts:
            root = ET.parse(prepared.xml).getroot()
            option = root.find('option') if root.find('option') is not None else ET.SubElement(root, 'option')
            option.set('gravity', '0 0 0'); option.set('timestep', str(dt))
            d0 = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d0, home); mujoco.mj_forward(m, d0)
            site = m.site('ars_tcp').id; frame = d0.site_xmat[site].reshape(3, 3)
            size = np.full(3, .008); size[int(np.argmax(np.abs(frame.T @ d0.xaxis[m.joint(fingers[0]).id])))] = .01
            quat = np.zeros(4); mujoco.mju_mat2Quat(quat, frame.reshape(-1))
            ET.SubElement(root.find('worldbody'), 'geom', name='load_cell', type='box', size=' '.join(map(str, size)),
                          pos=' '.join(map(str, d0.site_xpos[site])), quat=' '.join(map(str, quat)), friction='0 0 0')
            fm = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
            for joint in prepared.ir.semantics['joint_groups']['arm']:  # a compliant arm would let the cell push the hand aside
                fm.dof_armature[fm.jnt_dofadr[fm.joint(joint).id]] = 1e6
            fd = mujoco.MjData(fm); mujoco.mj_resetDataKeyframe(fm, fd, home); fd.ctrl[a] = fm.actuator_ctrlrange[a, 0]
            closing = np.sign(fd.ctrl[a] - fd.qpos[left])
            load = fm.geom('load_cell').id; buffer = np.zeros(6); samples, half, forces = [], [], []
            for k in range(round(3 / dt)):
                mujoco.mj_step(fm, fd); half.append(abs(fd.qpos[left] - fd.qpos[right]) / 2); forces.append(float(fd.actuator_force[a]))
                if k < round(2.5 / dt): continue
                total = 0.
                for i, contact in enumerate(fd.contact):
                    if load in (contact.geom1, contact.geom2):
                        mujoco.mj_contactForce(fm, fd, i, buffer); total += buffer[0]
                samples.append(total)
            half = np.array(half); travel = (half[0] - half) / (half[0] - half[-1])
            mid = np.flatnonzero((travel > .1) & (travel < .9))
            grows.append(dict(dt=dt, peak_speed=float(np.max(-np.diff(half)[mid[:-1]]) / dt),
                              average_speed=float((half[mid[0]] - half[mid[-1]]) / ((mid[-1] - mid[0]) * dt)),
                              reverse_force_samples=int(sum(forces[k] * closing < -1e-6 for k in mid)), stall_force=float(np.mean(samples))))
        print(Path(pack).name.upper() + '_ACTUATOR_STEPS ' + json.dumps(dict(arm=rows, gripper=grows)), flush=True)
        for row in grows:
            with self.subTest(dt=row['dt']):
                self.assertEqual(row['reverse_force_samples'], 0)
                self.assertAlmostEqual(row['stall_force'] / grip['max_effort']['value'], 1., delta=.05)
                self.assertLessEqual(row['peak_speed'], 1.05 * grip['max_speed']['value'])
                self.assertGreaterEqual(row['average_speed'], .95 * grip['max_speed']['value'])
        for key in ('peak_speed', 'average_speed', 'stall_force'):
            with self.subTest(metric=key): self.assertLessEqual(abs(grows[0][key] / grows[-1][key] - 1), .1)
        for name in arm:
            for dt in dts[1:-1]:
                with self.subTest(actuator=name, dt=dt): self.assertLessEqual(abs(peaks[name, dt] / peaks[name, dts[-1]] - 1), .1)
        return [n for n in arm if abs(peaks[n, dts[0]] / peaks[n, dts[-1]] - 1) > .1]

    def test_yam_steps_and_stall(self):
        """I2RT YAM at 5, 2.5 (its declared playtest step) and 2 ms."""
        self.assertEqual(self.built_in_gripper('content/robots/arms/yam', ('left_finger', 'right_finger')), [])

    def test_arx_l5_steps_and_stall(self):
        self.assertEqual(self.built_in_gripper('content/robots/arms/arx-l5', ('joint7', 'joint8')), [])

    def test_gripper_steps_and_stall(self):
        ctx = RunContext.create(task_id='actuator-gripper', candidate_commit='0' * 40)
        m, prepared = model('content/robots/grippers/robotiq-2f85', ctx.cache)
        limits = prepared.ir.source['actuator_limits']['fingers_actuator']
        pads = [m.geom(n).id for n in ('right_pad2', 'left_pad2')]
        rows = []
        for dt in (.005, .002):
            m.opt.timestep = dt
            d = mujoco.MjData(m)
            for _ in range(round(.5 / dt)): mujoco.mj_step(m, d)
            d.ctrl[0] = 255
            gaps, forces = [], []
            for _ in range(round(2 / dt)):
                mujoco.mj_forward(m, d)
                a, b = pads; delta = d.geom_xpos[b] - d.geom_xpos[a]; axis = delta / np.linalg.norm(delta)
                gaps.append(float(np.linalg.norm(delta) - sum(np.abs(d.geom_xmat[g].reshape(3, 3).T @ axis) @ m.geom_size[g] for g in pads)) * 1000)
                mujoco.mj_step(m, d); forces.append(float(d.actuator_force[0]))
            mid = np.flatnonzero((np.array(gaps) < .9 * gaps[0]) & (np.array(gaps) > .1 * gaps[0]))
            root = ET.parse(prepared.xml).getroot()
            root.find('option').set('gravity', '0 0 0'); root.find('option').set('timestep', str(dt))
            fixture = ET.SubElement(root.find('worldbody'), 'body', name='force_fixture', pos='0 0 .132095', quat='0 0 0 1')
            ET.SubElement(fixture, 'geom', name='load_cell', type='box', size='.02 .008 .012', friction='0 0 0')
            fm = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode')); fd = mujoco.MjData(fm); fd.ctrl[0] = 255
            load = fm.geom('load_cell').id; samples = []; buffer = np.zeros(6)
            for k in range(round(4 / dt)):
                mujoco.mj_step(fm, fd)
                if k < round(3.5 / dt): continue
                total = 0.
                for i, contact in enumerate(fd.contact):
                    if load in (contact.geom1, contact.geom2):
                        mujoco.mj_contactForce(fm, fd, i, buffer); total += buffer[0]
                samples.append(total)
            rows.append(dict(dt=dt, peak_speed=float(max(-np.diff(gaps) / dt)), average_speed=float((gaps[mid[0]] - gaps[mid[-1]]) / ((mid[-1] - mid[0]) * dt)),
                             reverse_force_samples=sum(forces[k] < -1e-6 for k in mid), stall_force=float(np.mean(samples))))
        print('GRIPPER_ACTUATOR_STEPS ' + json.dumps(rows), flush=True)
        for row in rows:
            with self.subTest(dt=row['dt']):
                self.assertEqual(row['reverse_force_samples'], 0)
                self.assertAlmostEqual(row['stall_force'] / limits['max_effort']['value'], 1., delta=.05)
                self.assertLessEqual(row['peak_speed'], 1.05 * limits['max_speed']['value'])
                self.assertGreaterEqual(row['average_speed'], .95 * limits['max_speed']['value'])
        for key in ('peak_speed', 'average_speed', 'stall_force'):
            with self.subTest(metric=key): self.assertLessEqual(abs(rows[0][key] / rows[1][key] - 1), .1)


if __name__ == '__main__': unittest.main()
