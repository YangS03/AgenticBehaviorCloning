"""Integration tests for loose-body threaded engagement (gap G27):
- CUDA + CUDA graph full lifecycle & bit-for-bit checkpoint restore
- Misalignment reliability sweep & seat accuracy measurement
- Step-cost benchmark vs plain free body (CPU and CUDA graph)
- Parallel-gripper Franka Panda arm regrip-screwing a loose threaded cap by real contact & friction."""
import hashlib
import math
import os
from pathlib import Path
import tempfile
import time
import unittest

import mujoco
import numpy as np
import warp as wp

from ars.base.contracts.physics.threads import first_thread_stop, quat_rot
from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.threads import ThreadedEngagement
from ars.world.robots.manager import RobotManager
from ars.world.scene.compiler import compile_scene

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / 'third_party/mujoco_menagerie'
PANDA_MANIFEST = REPO / 'content/robots/arms/franka-panda/manifest.json'


def _has_cuda():
    try:
        wp.init()
        return wp.is_cuda_available()
    except Exception:
        return False


def _quat_axis_angle(axis, angle):
    n = math.sqrt(sum(a * a for a in axis))
    ax, ay, az = (a / n for a in axis)
    return (ax * math.sin(0.5 * angle), ay * math.sin(0.5 * angle), az * math.sin(0.5 * angle), math.cos(0.5 * angle))


def _make_scene(tmp, thread_dict, script_body, *, part_pos=(0.0, 0.0, 0.255), part_quat=(0.0, 0.0, 0.0, 1.0)):
    behavior = None
    if thread_dict is not None or script_body is not None:
        behavior = dict(schema='ars.object-behavior.v1')
        if thread_dict is not None:
            behavior['threads'] = [thread_dict]
        if script_body is not None:
            sp = tmp / f'drv_{abs(hash(script_body)) % 100000}.py'
            raw = script_body.encode('utf-8')
            sp.write_bytes(raw)
            behavior['script'] = dict(path=str(sp), sha256=hashlib.sha256(raw).hexdigest(), params={})
    return SceneConfig.from_dict(dict(
        schema_version=1,
        solver='mujoco',
        control_hz=50,
        substeps=4,
        bodies=[dict(name='cap', position=list(part_pos), quaternion=list(part_quat),
                     half_extents=[0.015, 0.015, 0.015], density=1851.85)],
        behavior=behavior,
    ))


def _solve_panda_ik(m, d, target_pos, yaw):
    """Damped least-squares IK for Franka Panda TCP pointing straight down (-Z) with given wrist yaw."""
    site_id = m.site('ars_tcp').id
    # Target orientation: TCP Z = (0,0,-1), TCP X = (cos(yaw), sin(yaw), 0), TCP Y = (-sin(yaw), cos(yaw), 0)?
    # Actually at home, let us rotate home TCP frame around world Z by `yaw`!
    d_ref = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d_ref, m.key('home').id)
    mujoco.mj_forward(m, d_ref)
    R0 = d_ref.site_xmat[site_id].reshape(3, 3).copy()
    cz, sz = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    R_des = Rz @ R0

    q = d.qpos[:7].copy()
    lo, hi = m.jnt_range[:7, 0], m.jnt_range[:7, 1]
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))
    for _ in range(40):
        d.qpos[:7] = q
        mujoco.mj_kinematics(m, d)
        pos_err = target_pos - d.site_xpos[site_id]
        R_cur = d.site_xmat[site_id].reshape(3, 3)
        R_err = R_des @ R_cur.T
        rot_err = 0.5 * np.array([
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ])
        err = np.concatenate([pos_err, rot_err])
        if np.linalg.norm(pos_err) < 1e-4 and np.linalg.norm(rot_err) < 1e-3:
            break
        mujoco.mj_jacSite(m, d, jacp, jacr, site_id)
        J = np.vstack([jacp[:, :7], jacr[:, :7]])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), err)
        q = np.clip(q + 0.6 * dq, lo, hi)
    return q


class ThreadEngageIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._cache_dir = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        cls.cache = Path(cls._cache_dir.name)
        cls.cuda = _has_cuda()

    @classmethod
    def tearDownClass(cls):
        cls._cache_dir.cleanup()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))

    def test_cuda_graph_lifecycle_and_checkpoint_determinism(self):
        if not self.cuda:
            self.skipTest('CUDA unavailable')
        td = dict(
            id='cap_thread',
            part=dict(body='cap', anchor=[0, 0, -0.02], axis=[0, 0, -1]),
            counterpart=dict(body='world', anchor=[0, 0, 0.235], axis=[0, 0, -1]),
            lead=0.004,
            turns=3.0,
            turn_torque=0.05,
        )
        script = """API_VERSION = 1
def step(ctx):
    if ctx.step < 10:
        ctx.apply_force('cap', (0.0, 0.0, 0.05 * 9.81), torque=(0.0, 0.0, -0.04))
    elif ctx.step < 35:
        ctx.apply_force('cap', (0.0, 0.0, -20.0))
    elif ctx.step < 140:
        ctx.apply_force('cap', (0.0, 0.0, 0.0), torque=(0.0, 0.0, -0.15))
    elif ctx.step < 153:
        ctx.apply_force('cap', (0.0, 0.0, 0.0), torque=(0.0, 0.0, 0.15))
"""
        phi0 = math.radians(137.0)
        cfg = _make_scene(self.tmp, td, script, part_quat=_quat_axis_angle((0, 0, -1), phi0))
        ex = compile_scene(cfg, device='cuda:0', use_cuda_graph=True, cache=self.cache, checkpoints=True)
        try:
            cap_idx = ex.model.body_label.index('cap')
            ex.step(10)
            self.assertEqual(ex.object_states()['cap_thread.engaged'], 1.0)
            z_eng = float(ex.state_0.body_q.numpy()[cap_idx, 2])
            ex.step(25)
            self.assertLess(abs(float(ex.state_0.body_q.numpy()[cap_idx, 2]) - z_eng), 5e-4)

            ex.step(30)
            ckpt = ex.capture_checkpoint()
            ex.step(75)
            st_seat = ex.object_states()
            z_seat = float(ex.state_0.body_q.numpy()[cap_idx, 2])
            self.assertEqual(st_seat['cap_thread.seated'], 1.0, st_seat)
            self.assertAlmostEqual(st_seat['cap_thread.turns'], 3.0, delta=0.03)
            self.assertAlmostEqual(z_seat, 0.255 - 0.012, delta=5e-4)

            ex.step(15)
            self.assertEqual(ex.object_states()['cap_thread.engaged'], 0.0)
            self.assertEqual(ex.object_states()['cap_thread.unscrewed'], 1.0)

            ex.restore_checkpoint(ckpt)
            ex.step(75)
            self.assertEqual(ex.object_states(), st_seat)
            self.assertEqual(float(ex.state_0.body_q.numpy()[cap_idx, 2]), z_seat)
        finally:
            ex.close()

    def test_franka_panda_parallel_gripper_regrip_screwing(self):
        """Real Franka Panda arm + parallel gripper (contact & friction only, no weld) grasps a loose cap,
        brings it into the capture region, and screws it to seated via wrist-twist + open + regrip cycles."""
        device = 'cuda:0' if self.cuda else 'cpu'
        use_graph = self.cuda
        prepared = RobotManager(SOURCE, self.cache).prepare(PANDA_MANIFEST)
        m = mujoco.MjModel.from_xml_path(str(prepared.xml))
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, m.key('home').id)
        mujoco.mj_forward(m, d)
        site_id = m.site('ars_tcp').id
        home_tcp = d.site_xpos[site_id].copy()

        # Place loose cap right under a comfortable Panda reach target (x=0.45, y=0.0, mouth z=0.20)
        mouth_z = 0.20
        cap_half_z = 0.022
        cap_half_xy = 0.018  # 36 mm wide -> fits comfortably inside 80 mm Franka gripper!
        cap_z0 = mouth_z + cap_half_z  # anchor at local (0,0,-cap_half_z) -> starts right at mouth!
        target_xy = np.array([0.45, 0.0])

        # Start arm hovering 4.5 cm ABOVE cap at yaw=0.0 rad (aligned with flats); match initial_ctrl to initial_joints!
        # ControlStack ramps actuator8 at ~1.25/step: 175 (~55 mm gap) -> 60 (firm pinch on 36 mm cap) takes ~90 steps.
        OPEN_GRIP, CLOSE_GRIP = 175.0, 60.0
        q_start = _solve_panda_ik(m, d, np.array([target_xy[0], target_xy[1], cap_z0 + 0.045]), yaw=0.0)
        init_joints = {f'joint{i+1}': float(q_start[i]) for i in range(7)}
        init_joints.update(finger_joint1=0.0275, finger_joint2=0.0275)
        init_ctrl = {f'actuator{i+1}': float(q_start[i]) for i in range(7)}
        init_ctrl['actuator8'] = OPEN_GRIP

        td = dict(
            id='cap_thread',
            part=dict(body='cap', anchor=[0, 0, -cap_half_z], axis=[0, 0, -1]),
            counterpart=dict(body='world', anchor=[float(target_xy[0]), float(target_xy[1]), mouth_z], axis=[0, 0, -1]),
            lead=0.004,
            turns=1.0,
            turn_torque=0.025,
            hold_force=30.0,
            capture_angle=0.30,
            capture_radial=0.010,
            capture_axial=0.012,
        )
        cfg = SceneConfig.from_dict(dict(
            schema_version=1,
            solver='mujoco',
            control_hz=50,
            substeps=4,
            # The closing gripper adds about 40 contacts in one substep; the default 4 iterations do not
            # converge on the CPU backend, which then throws the cap out of the gripper.
            solver_iterations=20,
            ground_height=0.0,
            bodies=[dict(name='cap', position=[float(target_xy[0]), float(target_xy[1]), cap_z0],
                         half_extents=[cap_half_xy, cap_half_xy, cap_half_z], density=1200.0, friction=1.2)],
            statics=[
                # Pedestal right under the mouth with small recess so cap rests at mouth_z before grasp,
                # and cap can advance 1 turn = 4 mm down into the bore!
                dict(name='pedestal', kind='box',
                     position=[float(target_xy[0]), float(target_xy[1]), (mouth_z - 0.008) / 2.0],
                     half_extents=[0.04, 0.04, (mouth_z - 0.008) / 2.0], friction=0.8),
            ],
            model_robots=[dict(
                name='arm',
                pack=str(PANDA_MANIFEST),
                pack_sha256=hashlib.sha256(PANDA_MANIFEST.read_bytes()).hexdigest(),
                source_root=str(SOURCE),
                position=[0.0, 0.0, 0.0],
                initial_joints=init_joints,
                initial_ctrl=init_ctrl,
            )],
            behavior=dict(threads=[td]),
        ))

        # Precompute IK trajectory for 4 regrip strokes of ~115 deg each (total > 1.0 turn!)
        # Wait: rotating clockwise looking down (-Z) decreases world Z yaw (right-hand around -Z = -yaw around +Z!).
        ex = compile_scene(cfg, device=device, use_cuda_graph=use_graph, cache=self.cache)
        try:
            def cmd(q7, grip):
                vals = {f'actuator{i+1}': float(q7[i]) for i in range(7)}
                vals['actuator8'] = float(grip)
                ex.robots.set_actuator_controls('arm', vals)

            # Lower onto cap -> close -> twist 90 deg clockwise (0 -> -pi/2, flat-to-flat symmetry!) -> open -> lift -> rewind -> repeat!
            q_cur = q_start.copy()
            stroke_rad = math.pi / 2.0
            for s_idx in range(7):
                st_now = ex.object_states()
                turns_now = st_now['cap_thread.turns']
                if st_now['cap_thread.seated'] >= 0.5:
                    break
                z_cur = (mouth_z - turns_now * 0.004 + cap_half_z) if st_now['cap_thread.engaged'] > 0.5 else (mouth_z - 0.008 + cap_half_z)
                # 1. Lower straight onto cap at yaw=0.0 rad (gripper open) and settle
                q_grasp = _solve_panda_ik(m, d, np.array([target_xy[0], target_xy[1], z_cur]), yaw=0.0)
                for k in range(25):
                    w = (k + 1) / 25.0
                    cmd((1 - w) * q_cur + w * q_grasp, OPEN_GRIP)
                    ex.step(1)
                q_cur = q_grasp
                # 2. Close gripper firmly on cap (real contact + friction, respecting ControlStack ramp!)
                cmd(q_cur, CLOSE_GRIP)
                ex.step(95)
                # 3. Twist clockwise (yaw 0.0 -> -pi/2) while descending along helix!
                for k in range(50):
                    w = (k + 1) / 50.0
                    yaw_k = -stroke_rad * w
                    z_k = z_cur - (stroke_rad * w / (2.0 * math.pi)) * 0.004
                    q_k = _solve_panda_ik(m, d, np.array([target_xy[0], target_xy[1], z_k]), yaw=yaw_k)
                    cmd(q_k, CLOSE_GRIP)
                    ex.step(1)
                    q_cur = q_k
                # 4. Open gripper cleanly
                cmd(q_cur, OPEN_GRIP)
                ex.step(90)
                # 5. Lift straight UP at current yaw (-pi/2) so fingers clear the cap completely!
                q_up = _solve_panda_ik(m, d, np.array([target_xy[0], target_xy[1], z_cur + 0.055]), yaw=-stroke_rad)
                for k in range(20):
                    w = (k + 1) / 20.0
                    cmd((1 - w) * q_cur + w * q_up, OPEN_GRIP)
                    ex.step(1)
                q_cur = q_up
                # 6. Rewind wrist yaw (-pi/2 -> 0.0) while high in the air!
                q_rew = _solve_panda_ik(m, d, np.array([target_xy[0], target_xy[1], z_cur + 0.055]), yaw=0.0)
                for k in range(20):
                    w = (k + 1) / 20.0
                    cmd((1 - w) * q_cur + w * q_rew, OPEN_GRIP)
                    ex.step(1)
                q_cur = q_rew

            # Lift arm away so cap is untouched -> verify it stays engaged & seated!
            q_lift = _solve_panda_ik(m, d, np.array([target_xy[0], target_xy[1], mouth_z + 0.12]), yaw=0.0)
            for k in range(20):
                w = (k + 1) / 20.0
                cmd((1 - w) * q_cur + w * q_lift, OPEN_GRIP)
                ex.step(1)
            ex.step(20)
            st = ex.object_states()
            self.assertEqual(st['cap_thread.engaged'], 1.0, st)
            self.assertEqual(st['cap_thread.seated'], 1.0, st)
            self.assertAlmostEqual(st['cap_thread.turns'], 1.0, delta=0.04)
        finally:
            ex.close()

    def test_step_cost_vs_plain_free_body(self):
        """Measure per-control-step cost of threaded engagement vs identical plain free body."""
        device = 'cuda:0' if self.cuda else 'cpu'
        use_graph = self.cuda
        td = dict(
            id='cap_thread',
            part=dict(body='cap', anchor=[0, 0, -0.02], axis=[0, 0, -1]),
            counterpart=dict(body='world', anchor=[0, 0, 0.235], axis=[0, 0, -1]),
            lead=0.004,
            turns=3.0,
        )
        cfg_plain = _make_scene(self.tmp, None, None)
        cfg_free = _make_scene(self.tmp, td, None, part_pos=(0.2, 0.0, 0.255))
        cfg_eng = _make_scene(self.tmp, {**td, 'initial_turns': 0.5}, None, part_pos=(0.0, 0.0, 0.255 - 0.002))

        timings = {}
        for name, cfg in (('plain', cfg_plain), ('thread_free', cfg_free), ('thread_engaged', cfg_eng)):
            ex = compile_scene(cfg, device=device, use_cuda_graph=use_graph, cache=self.cache)
            try:
                ex.step(20)  # warm up
                t0 = time.perf_counter()
                ex.step(200)
                dt_ms = (time.perf_counter() - t0) * 1000.0 / 200.0
                timings[name] = dt_ms
            finally:
                ex.close()
        print(f'[PERF {device}] plain={timings["plain"]:.3f} ms/step, '
              f'thread_free={timings["thread_free"]:.3f} ms/step, '
              f'thread_engaged={timings["thread_engaged"]:.3f} ms/step')
        # Sanity bound: engaged step stays well below real-time 20 ms control period.
        self.assertLess(timings['thread_engaged'], 15.0)

    def test_cpu_lifecycle_self_lock_backdrive_seat_torque_dynamic_and_misalignment(self):
        """Full CPU MuJoCo runtime checks (always runs in CPU CI gate): lifecycle, self-lock, checkpoint replay,
        back-drivable, optional seat_torque tightening, dynamic counterpart, and misalignment capture/rejection."""
        # 1. Full lifecycle + self-lock + checkpoint bit-for-bit replay + reset
        td = dict(
            id='cap_thread',
            part=dict(body='cap', anchor=[0, 0, -0.02], axis=[0, 0, -1]),
            counterpart=dict(body='world', anchor=[0, 0, 0.235], axis=[0, 0, -1]),
            lead=0.004, turns=3.0, turn_torque=0.05,
        )
        script = """API_VERSION = 1
def step(ctx):
    if ctx.step < 10:
        ctx.apply_force('cap', (0.0, 0.0, 0.05 * 9.81), torque=(0.0, 0.0, -0.04))
    elif ctx.step < 35:
        ctx.apply_force('cap', (0.0, 0.0, -20.0))
    elif ctx.step < 140:
        ctx.apply_force('cap', (0.0, 0.0, 0.0), torque=(0.0, 0.0, -0.15))
    elif ctx.step < 153:
        ctx.apply_force('cap', (0.0, 0.0, 0.0), torque=(0.0, 0.0, 0.15))
"""
        cfg = _make_scene(self.tmp, td, script, part_quat=_quat_axis_angle((0, 0, -1), math.radians(113.0)))
        ex = compile_scene(cfg, device='cpu', use_cuda_graph=False, cache=self.cache, checkpoints=True)
        try:
            cap_i = ex.model.body_label.index('cap')
            ex.step(10)
            self.assertEqual(ex.object_states()['cap_thread.engaged'], 1.0)
            z_eng = float(ex.state_0.body_q.numpy()[cap_i, 2])
            ex.step(25)
            self.assertLess(abs(float(ex.state_0.body_q.numpy()[cap_i, 2]) - z_eng), 5e-4)
            ex.step(30)
            ckpt = ex.capture_checkpoint()
            ex.step(75)
            st_seat = ex.object_states()
            z_seat = float(ex.state_0.body_q.numpy()[cap_i, 2])
            self.assertEqual(st_seat['cap_thread.seated'], 1.0, st_seat)
            self.assertAlmostEqual(z_seat, 0.255 - 0.012, delta=5e-4)
            ex.step(13)
            self.assertEqual(ex.object_states()['cap_thread.unscrewed'], 1.0)
            ex.restore_checkpoint(ckpt)
            ex.step(75)
            self.assertEqual(ex.object_states(), st_seat)
            self.assertEqual(float(ex.state_0.body_q.numpy()[cap_i, 2]), z_seat)
            ex.reset()
            self.assertEqual(ex.object_states()['cap_thread.engaged'], 0.0)
        finally:
            ex.close()

        # 2. Back-drivable (self_locking=False)
        td_bd = dict(id='bd', part=dict(body='cap', anchor=[0, 0, -0.02], axis=[0, 0, -1]),
                     counterpart=dict(body='world', anchor=[0, 0, 0.235], axis=[0, 0, -1]),
                     lead=0.02, turns=1.0, self_locking=False, initial_turns=0.1)
        ex = compile_scene(_make_scene(self.tmp, td_bd, "API_VERSION = 1\ndef step(ctx):\n    ctx.apply_force('cap', (0,0,-5.0))\n",
                                       part_pos=(0, 0, 0.253)), device='cpu', use_cuda_graph=False, cache=self.cache)
        try:
            ex.step(40)
            self.assertGreater(ex.object_states()['bd.turns'], 0.5)
        finally:
            ex.close()

        # 3. Optional seat_torque tightening + release hold + unscrew
        td_tq = dict(id='tq', part=dict(body='cap', anchor=[0, 0, -0.02], axis=[0, 0, -1]),
                     counterpart=dict(body='world', anchor=[0, 0, 0.235], axis=[0, 0, -1]),
                     lead=0.004, turns=1.0, turn_torque=0.04, seat_torque=0.15, initial_turns=0.2)
        s_tq = """API_VERSION = 1
def step(ctx):
    if ctx.step < 60: ctx.apply_force('cap', (0, 0, 0), torque=(0, 0, -0.08))
    elif ctx.step < 95: ctx.apply_force('cap', (0, 0, 0), torque=(0, 0, -0.25))
    elif ctx.step >= 115: ctx.apply_force('cap', (0, 0, 0), torque=(0, 0, 0.15))
"""
        ex = compile_scene(_make_scene(self.tmp, td_tq, s_tq, part_pos=(0, 0, 0.255 - 0.0008)),
                           device='cpu', use_cuda_graph=False, cache=self.cache)
        try:
            ex.step(60)
            self.assertEqual(ex.object_states()['tq.seated'], 0.0)
            ex.step(35)
            self.assertEqual(ex.object_states()['tq.seated'], 1.0)
            ex.step(20)
            self.assertEqual(ex.object_states()['tq.seated'], 1.0)
            ex.step(80)
            self.assertEqual(ex.object_states()['tq.unscrewed'], 1.0)
        finally:
            ex.close()

        # 4. Dynamic counterpart (free bottle)
        td_dyn = dict(id='dyn', part=dict(body='cap', anchor=[0, 0, -0.02], axis=[0, 0, -1]),
                      counterpart=dict(body='bottle', anchor=[0, 0, 0.035], axis=[0, 0, -1]),
                      lead=0.004, turns=2.0, turn_torque=0.04)
        sp = self.tmp / 'dyn_drv.py'
        s_dyn = """API_VERSION = 1
def step(ctx):
    if ctx.step < 15:
        ctx.apply_force('cap', (0, 0, 0.05 * 9.81), torque=(0, 0, -0.03))
    else:
        ctx.apply_force('cap', (0, 0, 0), torque=(0, 0, -0.10))
        ctx.apply_force('bottle', (0, 0, 0), torque=(0, 0, 0.10))
"""
        sp.write_text(s_dyn, encoding='utf-8')
        cfg_dyn = SceneConfig.from_dict(dict(
            schema_version=1, solver='mujoco', control_hz=50, substeps=4,
            bodies=[
                dict(name='bottle', position=[0, 0, 0.02], half_extents=[0.03, 0.03, 0.02], density=3000.0),
                dict(name='cap', position=[0, 0, 0.075], half_extents=[0.015, 0.015, 0.015], density=1851.85),
            ],
            behavior=dict(threads=[td_dyn], script=dict(path=str(sp), sha256=hashlib.sha256(sp.read_bytes()).hexdigest(), params={})),
        ))
        ex = compile_scene(cfg_dyn, device='cpu', use_cuda_graph=False, cache=self.cache)
        try:
            ex.step(100)
            self.assertEqual(ex.object_states()['dyn.seated'], 1.0)
        finally:
            ex.close()

        # 5. Misalignment capture vs rejection
        td_m = {**td, 'capture_angle': math.radians(15.0), 'capture_radial': 0.008, 'capture_axial': 0.008}
        for tilt_deg, rad_m, expect in ((0.0, 0.0, 1.0), (13.0, 0.006, 1.0), (22.0, 0.0, 0.0), (0.0, 0.015, 0.0)):
            q = _quat_axis_angle((1, 0, 0), math.radians(tilt_deg))
            ax = quat_rot(q, (0, 0, -1))
            off = quat_rot(q, (0, 0, -0.02))
            reach = first_thread_stop(ThreadedEngagement(**td_m))[4][0][0]
            pos = (rad_m - off[0], -off[1], 0.235 + reach * math.sin(math.radians(tilt_deg)) - off[2])  # touching
            s_m = f"API_VERSION = 1\ndef step(ctx):\n    ctx.apply_force('cap', (0,0,0.05*9.81), torque=({0.025*ax[0]:.6f},{0.025*ax[1]:.6f},{0.025*ax[2]:.6f}))\n"
            ex = compile_scene(_make_scene(self.tmp, td_m, s_m, part_pos=pos, part_quat=q),
                               device='cpu', use_cuda_graph=False, cache=self.cache)
            try:
                ex.step(12)
                self.assertEqual(ex.object_states()['cap_thread.engaged'], expect, (tilt_deg, rad_m))
            finally:
                ex.close()



    def _assert_axial_push_pull_and_helix_coupled(self, device, use_cuda_graph):
        lead = 0.004
        td = dict(
            id='t',
            part=dict(body='cap', anchor=[0, 0, -0.02], axis=[0, 0, -1]),
            counterpart=dict(body='world', anchor=[0, 0, 0.235], axis=[0, 0, -1]),
            lead=lead, turns=2.0, turn_torque=0.04, initial_turns=0.5,
        )
        # 1) Pure axial pushes (20 N, 50 N) and pull-outs (-20 N, -50 N) without torque must not move the part.
        for force_n in (20.0, 50.0, -20.0, -50.0):
            script = (
                'API_VERSION = 1\n'
                'def step(ctx):\n'
                '    if ctx.step >= 5:\n'
                f'        ctx.apply_force("cap", (0.0, 0.0, {-force_n:.1f}))\n'
            )
            cfg = _make_scene(self.tmp, td, script, part_pos=(0.0, 0.0, 0.253))
            ex = compile_scene(cfg, device=device, use_cuda_graph=use_cuda_graph, cache=self.cache)
            try:
                cap_i = ex.model.body_label.index('cap')
                ex.step(5)
                z0 = float(ex.state_0.body_q.numpy()[cap_i, 2])
                t0 = ex.object_states()['t.turns']
                ex.step(50)
                st = ex.object_states()
                z1 = float(ex.state_0.body_q.numpy()[cap_i, 2])
                t1 = st['t.turns']
                self.assertEqual(st['t.engaged'], 1.0, (device, force_n, st))
                self.assertEqual(st['t.unscrewed'], 0.0, (device, force_n, st))
                self.assertLess(abs(z1 - z0), 2e-4, f'{device} force={force_n}N dz={(z1 - z0) * 1e3:.4f}mm')
                self.assertLess(abs(t1 - t0), 0.01, f'{device} force={force_n}N dturns={t1 - t0:.5f}')
            finally:
                ex.close()

        # 2) Same 20 N and 50 N axial push WHILE turning must advance strictly along axial = lead * turns to seat.
        for force_n in (20.0, 50.0):
            script = (
                'API_VERSION = 1\n'
                'def step(ctx):\n'
                '    if ctx.step >= 5:\n'
                f'        ctx.apply_force("cap", (0.0, 0.0, {-force_n:.1f}), torque=(0.0, 0.0, -0.12))\n'
            )
            cfg = _make_scene(self.tmp, td, script, part_pos=(0.0, 0.0, 0.253))
            ex = compile_scene(cfg, device=device, use_cuda_graph=use_cuda_graph, cache=self.cache)
            try:
                cap_i = ex.model.body_label.index('cap')
                ex.step(5)
                z0 = float(ex.state_0.body_q.numpy()[cap_i, 2])
                t0 = ex.object_states()['t.turns']
                max_err = 0.0
                for _ in range(12):
                    ex.step(5)
                    st = ex.object_states()
                    z_now = float(ex.state_0.body_q.numpy()[cap_i, 2])
                    t_now = st['t.turns']
                    err = abs((z0 - z_now) - lead * (t_now - t0))
                    max_err = max(max_err, err)
                st_end = ex.object_states()
                self.assertEqual(st_end['t.seated'], 1.0, (device, force_n, st_end))
                self.assertAlmostEqual(st_end['t.turns'], 2.0, delta=0.03)
                self.assertLess(max_err, 2e-4, f'{device} push+turn force={force_n}N max_err={max_err * 1e3:.4f}mm')
            finally:
                ex.close()

    def test_axial_push_pull_blocked_and_helix_coupled_cpu(self):
        """20 N and 50 N axial push/pull without torque stays < 0.2 mm; push while turning follows lead * turns (CPU)."""
        self._assert_axial_push_pull_and_helix_coupled('cpu', False)

    def test_axial_push_pull_blocked_and_helix_coupled_cuda(self):
        """20 N and 50 N axial push/pull without torque stays < 0.2 mm; push while turning follows lead * turns (CUDA)."""
        if not self.cuda:
            self.skipTest('CUDA unavailable')
        self._assert_axial_push_pull_and_helix_coupled('cuda:0', True)

    def _push_at_mouth(self, script, steps, device, *, part_quat=(0., 0., 0., 1.), counterpart='world', height=0.0,
                       half_extents=(0.03, 0.03, 0.01), density=2800.0, each=None, checkpoints=False, **thread):
        """Step a cap at the thread mouth; returns (nose depth past the mouth [m], states) per step."""
        td = dict(id='t', part=dict(body='cap', anchor=[0, 0, -0.03], axis=[0, 0, -1]),
                  counterpart=dict(body=counterpart, anchor=[0, 0, 0.2 if counterpart == 'world' else 0.05],
                                   axis=[0, 0, -1]),
                  lead=0.0036, turns=1.5, turn_torque=0.04, capture_radial=0.0016, capture_axial=0.001,
                  radius=0.0124)
        td.update(thread)
        path = self.tmp / f'push_{hashlib.sha256(script.encode()).hexdigest()[:8]}.py'
        path.write_text(script, encoding='utf-8')
        mouth = 0.2 if counterpart == 'world' else 0.1
        nose = quat_rot(part_quat, (0.0, 0.0, -0.03))
        bodies = [dict(name='cap', position=[-nose[0], -nose[1], mouth + height - nose[2]], quaternion=list(part_quat),
                       half_extents=list(half_extents), density=density)]
        if counterpart != 'world':
            bodies.append(dict(name=counterpart, position=[0, 0, 0.05], half_extents=[0.05, 0.05, 0.05], density=3000.0))
        cfg = SceneConfig.from_dict(dict(
            schema_version=1, solver='mujoco', control_hz=500, substeps=2, bodies=bodies,
            behavior=dict(threads=[td], script=dict(path=str(path), params={},
                                                    sha256=hashlib.sha256(path.read_bytes()).hexdigest()))))
        ex = compile_scene(cfg, device=device, use_cuda_graph=device != 'cpu', cache=self.cache,
                           checkpoints=checkpoints)
        rows = []
        try:
            cap = ex.model.body_label.index('cap')
            base = None if counterpart == 'world' else ex.model.body_label.index(counterpart)

            def sample():
                q = ex.state_0.body_q.numpy()
                front = q[cap, 2] + quat_rot(tuple(q[cap, 3:7]), (0.0, 0.0, -0.03))[2]
                return float((mouth if base is None else q[base, 2] + 0.05) - front), ex.object_states()

            for k in range(steps):
                ex.step(1)
                rows.append(sample())
                if each is not None:
                    each(k, ex, sample, rows)
        finally:
            ex.close()
        return rows

    def _assert_first_thread_stops(self, device):
        from ars.world.physics.probes.contact_forces import ContactSample, contact_pairs
        reported = []

        def contacts(k, ex, sample, rows):
            if k == 140:  # the first thread carries 20 N here
                self.assertGreater(int((ex.solver.mj_data.ncon if device == 'cpu' else ex.solver.mjw_data.nacon.numpy()[0])), 0)
                reported.append((contact_pairs(ex)['pairs'], len(ContactSample(ex).read()[0][0])))

        push_then_turn = ('API_VERSION = 1\n'
                          'def step(ctx):\n'
                          '    if ctx.step < 150: ctx.apply_force("cap", (0, 0, -20.0))\n'
                          '    else: ctx.apply_force("cap", (0, 0, -2.0), torque=(0, 0, -0.055))\n')
        for counterpart in ('world', 'bottle'):
            rows = self._push_at_mouth(push_then_turn, 1000, device, counterpart=counterpart, height=0.004,
                                      each=contacts)
            pushed, turned = rows[:150], rows[150:]
            self.assertLess(max(r[0] for r in pushed), 5e-4)
            self.assertGreater(pushed[-1][0], 0.0)
            self.assertEqual(max(r[1]['t.engaged'] for r in pushed), 0.0)
            engaged = next(i for i, r in enumerate(turned) if r[1]['t.engaged'] > 0.5)
            jump = np.abs(np.diff([r[0] for r in turned[max(0, engaged - 3):engaged + 4]])).max()
            self.assertLess(jump, 2e-4)
            self.assertEqual(turned[-1][1]['t.seated'], 1.0, turned[-1])
            self.assertAlmostEqual(turned[-1][0], 0.0054, delta=3e-4)

        self.assertEqual(reported[0], ([], 0))
        self.assertFalse([p for p in reported[1][0] if 'cap' in p[:2]])

        # A small nut with the default thread radius.
        rows = self._push_at_mouth(
            push_then_turn.replace('-20.0', '-5.0').replace('-2.0)', '-0.5)').replace('-0.055', '-0.03'), 1000, device,
            height=0.001, half_extents=(0.008, 0.008, 0.005), density=7800.0, lead=0.00125, turns=3.0, turn_torque=0.012,
            capture_radial=0.0008, capture_axial=0.0005, capture_angle=0.0349, radius=None)
        self.assertLess(max(r[0] for r in rows[:150]), 0.0005)
        self.assertEqual(max(r[1]['t.engaged'] for r in rows[:150]), 0.0)
        self.assertEqual(rows[-1][1]['t.seated'], 1.0, rows[-1])

        # Held off the axis, pushed at the nose with 5 N and turned a full turn: the thread bites below the
        # cross-threading tilt (half a lead over the diameter, 4.15 degrees here) and never above it.
        tilted = ('API_VERSION = 1\n'
                  'import math\n'
                  'from scipy.spatial.transform import Rotation as R\n'
                  'last = [None]\n'
                  'def step(ctx):\n'
                  '    pose = ctx.pose("cap")\n'
                  '    now = R.from_quat(pose[3:7])\n'
                  '    goal = R.from_euler("x", math.radians(TILT)) * R.from_euler("z", -2 * math.pi * ctx.step / 400)\n'
                  '    rate = (now * last[0].inv()).as_rotvec() / 0.002 if last[0] is not None else [0, 0, 0]\n'
                  '    last[0] = now\n'
                  '    torque = 5.0 * (goal * now.inv()).as_rotvec() - 0.02 * R.identity().apply(rate)\n'
                  '    nose = now.apply([0, 0, -0.03]) + [float(v) for v in pose[:3]]\n'
                  '    ctx.apply_force("cap", (-200.0 * float(nose[0]), -200.0 * float(nose[1]), -5.0),\n'
                  '                    point=tuple(float(v) for v in nose), torque=tuple(float(v) for v in torque))\n')
        for tilt, engages in ((3.3, 1.0), (6.0, 0.0)):  # the hold gives about 1 degree when the nose lands
            rows = self._push_at_mouth(tilted.replace('TILT', str(tilt)), 400, device,
                                       part_quat=_quat_axis_angle((1, 0, 0), math.radians(tilt)), height=0.002)
            before = [r for r in rows if r[1]['t.engaged'] < 0.5]
            self.assertLess(max(r[0] for r in before), 0.001, tilt)
            self.assertEqual(max(r[1]['t.engaged'] for r in rows), engages, tilt)

    def _assert_seated_unscrew_push_rescrew(self, device):
        from ars.world.physics.core.render_export import export_render_scene
        script = ('API_VERSION = 1\n'
                  'def step(ctx):\n'
                  '    depth = 0.23 - ctx.pose("cap")[2]\n'
                  '    if ctx.step < 700: ctx.apply_force("cap", (0, 0, 1.0), torque=(0, 0, 0.06 if depth > 0.0 else 0.0))\n'
                  '    elif ctx.step < 800: ctx.apply_force("cap", (0, 0, -20.0))\n'
                  '    else: ctx.apply_force("cap", (0, 0, -2.0), torque=(0, 0, -0.055))\n')
        kept = {}

        def each(k, ex, sample, rows):
            if k == 799:
                kept['pushed'] = ex.capture_checkpoint()
                kept['shapes'] = export_render_scene(ex).shapes
                kept['mass'] = float(ex.model.body_mass.numpy()[ex.model.body_label.index('cap')])
            elif k == 1599:
                ex.restore_checkpoint(kept['pushed'])
                kept['again'] = []
                for _ in range(800):
                    ex.step(1)
                    kept['again'].append(sample())

        rows = self._push_at_mouth(script, 1600, device, height=-0.0054, initial_turns=1.5, each=each,
                                  checkpoints=True)
        self.assertEqual(rows[0][1]['t.engaged'], 1.0)
        self.assertEqual((rows[699][1]['t.engaged'], rows[699][1]['t.unscrewed']), (0.0, 1.0))
        self.assertLess(max(r[0] for r in rows[700:800]), 5e-4)
        self.assertEqual(max(r[1]['t.engaged'] for r in rows[700:800]), 0.0)
        self.assertEqual(rows[-1][1]['t.seated'], 1.0, rows[-1])
        self.assertAlmostEqual(rows[-1][0], 0.0054, delta=3e-4)
        self.assertEqual(kept['again'], rows[800:])
        self.assertFalse([s.label for s in kept['shapes'] if '__thread' in s.label])
        self.assertAlmostEqual(kept['mass'], 2800.0 * 0.06 * 0.06 * 0.02, places=5)

    def test_seated_unscrew_push_rescrew_and_checkpoint_cpu(self):
        """Unscrewed from seated, a part is stopped when pushed back, screws in again, and a checkpoint restores it (CPU)."""
        self._assert_seated_unscrew_push_rescrew('cpu')

    def test_seated_unscrew_push_rescrew_and_checkpoint_cuda(self):
        """Unscrewed from seated, a part is stopped when pushed back, screws in again, and a checkpoint restores it (CUDA)."""
        if not self.cuda:
            self.skipTest('CUDA unavailable')
        self._assert_seated_unscrew_push_rescrew('cuda:0')

    def test_first_thread_stops_a_straight_push_cpu(self):
        """An unengaged part stops at the mouth, engages there by turning, and does not engage when tilted (CPU)."""
        self._assert_first_thread_stops('cpu')

    def test_first_thread_stops_a_straight_push_cuda(self):
        """An unengaged part stops at the mouth, engages there by turning, and does not engage when tilted (CUDA)."""
        if not self.cuda:
            self.skipTest('CUDA unavailable')
        self._assert_first_thread_stops('cuda:0')


if __name__ == '__main__':
    unittest.main()
