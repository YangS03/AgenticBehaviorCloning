"""Legged packs on their locomotion policies (drives/legged.py) on the gate's device profile (CPU and CUDA): Unitree Go1
(Playground policy), Unitree G1 29-dof (unitree_rl_lab velocity policy, 5-frame observation history), ANYbotics ANYmal C
(Newton's mjw_anymal), Berkeley Humanoid (Playground joystick policy with a gait clock) and LimX Tron1 wheel-legged
(IsaacLab policy with a 10-frame history encoder, velocity-driven wheels, park hold, non-holonomic base moves)."""
import math
import os
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

import numpy as np

from ars.base.records.artifacts import RunContext
from ars.world.assets.sources import digest
from ars.base.contracts.scene.config import SceneConfig
from ars.app.runtime.session.commands import CommandService
from ars.world.scene.compiler import compile_scene

DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')


class LeggedDrive:
    PACK = NAME = None
    HEIGHT = 0.          # the base stays above this while standing and walking
    MOVE_TIMEOUT_S = 15
    SUBSTEPS = 6         # 3.33 ms at 50 Hz; packs with a finer max_timestep_s set more
    STAND_DRIFT_M, STAND_YAW_DEG = .02, 3.  # drift in the first 3 s from the home keyframe

    @classmethod
    def setUpClass(cls):
        from ars.world.robots.parts.registry import part_files
        repo = Path(__file__).resolve().parents[2]
        pack = next(p.with_name('manifest.json') for p in part_files(repo) if p.parent.name == cls.PACK)
        cls.tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        root = Path(cls.tmp.name)
        cls.ctx = RunContext.create(task_id='legged', candidate_commit='0'*40, root=root/'data', cache=root/'cache')
        cls.config = SceneConfig.from_dict(dict(schema_version=1, bodies=[], solver='mujoco', control_hz=50,
            substeps=cls.SUBSTEPS, solver_iterations=20, mujoco_integrator='euler',
            model_robots=[dict(name=cls.NAME, pack=str(pack), source_root=str(pack.parent), pack_sha256=digest(pack),
                               base='physics')]))
        cls.e = cls.compile()

    @classmethod
    def compile(cls, **options):
        return compile_scene(cls.config, device=DEVICE, use_cuda_graph=DEVICE != 'cpu', cache=cls.ctx.cache, **options)

    @classmethod
    def tearDownClass(cls):
        cls.e.close()
        cls.tmp.cleanup()

    def base(self, e=None):
        e = e or self.e
        return e.snapshot()['model_robots'][0]['base_pose'], e.state_0.body_q.numpy()[e.model_bindings[0].base_body][2]

    def test_1_stands_still(self):
        start, _ = self.base()
        self.e.step(150)
        end, height = self.base()
        self.assertLess(math.hypot(end['x']-start['x'], end['y']-start['y']), self.STAND_DRIFT_M)
        self.assertLess(abs(end['yaw_deg']-start['yaw_deg']), self.STAND_YAW_DEG)
        self.assertGreater(height, self.HEIGHT)

    def test_2_base_move_1m_and_90_degrees(self):
        service = CommandService(self.e, self.ctx)

        def step(count, before_step, after_step):
            for i in range(count):
                reason = before_step(i)
                if reason: return reason
                service.advance_steps(1)
                reason = after_step(i)
                if reason: return reason
        service.motion_runner = step
        try:
            receipt = service.execute(dict(schema='ars.command.v1', request_id=uuid4().hex, generation=self.e.generation,
                name='base_move', payload=dict(instance=self.NAME, frame='base', target=dict(x=1., y=0., yaw_deg=90.),
                                               timeout_s=self.MOVE_TIMEOUT_S)))
            self.assertEqual(receipt['status'], 'APPLIED', receipt)
            moved = receipt['data']
            self.assertEqual(moved['status'], 'reached', moved)
            self.assertLess(moved['error']['pos_m'], .05)
            self.assertLess(moved['error']['yaw_deg'], 5.)
            self.assertGreater(moved['path_m'], .9)
            self.assertGreater(self.base()[1], self.HEIGHT)
        finally:
            service.close()

    def test_3_checkpoint_restores_policy_state(self):
        e = self.compile(checkpoints=True)
        self.addCleanup(e.close)
        drive = e.base_drives[0, self.NAME]
        drive.drive([.5, 0., .3])
        e.step(20)
        checkpoint = e.capture_checkpoint()
        action, history = drive.action.numpy().copy(), drive.history.numpy().copy()
        e.step(20)
        expected = self.base(e)[0]
        drive.drive(None)
        e.step(5)
        e.restore_checkpoint(checkpoint)
        np.testing.assert_array_equal(drive.command.numpy(), np.float32([.5, 0., .3]))
        np.testing.assert_array_equal(drive.action.numpy(), action)
        np.testing.assert_array_equal(drive.history.numpy(), history)
        e.step(20)
        restored = self.base(e)[0]
        # CPU is the strict restore check. On CUDA, MuJoCo-Warp numbers contacts and constraint rows with atomics, so
        # two runs from one state differ by ~1e-7 m; a solve that is not fully converged (Berkeley Humanoid) can flip
        # its early-stop decision and grow that to 0.2 mm in 20 steps. With solver_options.deterministic run_to_run
        # the restored run matches exactly (README of berkeley-humanoid-loco); the gate does not pay for that mode.
        pos, yaw = (1e-4, 1e-2) if DEVICE == 'cpu' else (1e-3, .25)
        for key, tolerance in (('x', pos), ('y', pos), ('yaw_deg', yaw)):
            self.assertAlmostEqual(restored[key], expected[key], delta=tolerance)


class Go1Tests(LeggedDrive, unittest.TestCase):
    PACK, NAME, HEIGHT = 'unitree-go1-loco', 'go1', .27

    def test_4_broken_policy_is_reported(self):
        # A diverged training run: the policy gives NaN. The motors hold their last targets and the step says why.
        import torch
        drive = self.e.base_drives[0, self.NAME]
        policy, targets = drive.policy, self.e.control.mujoco.ctrl
        self.addCleanup(self.e.reset)
        self.addCleanup(setattr, drive, 'policy', policy)
        self.e.reset()
        self.e.step(5)
        self.e.settle()
        before = targets.numpy().copy()
        drive.policy = lambda observation: torch.full_like(policy(observation), float('nan'))
        with self.assertRaisesRegex(FloatingPointError, 'non-finite action'):
            self.e.step(2)
            self.e.settle()
        np.testing.assert_array_equal(targets.numpy(), before)
        drive.policy = policy
        self.e.reset()
        self.e.step(5)
        self.assertEqual(int(self.e.health_signals()['nonfinite'].max()), 0)
        # A robot joint at a finite speed no simulation step resolves counts as an invalid state.
        speeds = self.e.state_0.joint_qd.numpy()
        speeds[drive.dofs.numpy()[0]] = 1e6
        self.e.state_0.joint_qd.assign(speeds)
        self.assertGreater(int(self.e.health_signals()['nonfinite'].max()), 0)


class G1Tests(LeggedDrive, unittest.TestCase):
    PACK, NAME, HEIGHT, MOVE_TIMEOUT_S = 'unitree-g1-loco', 'g1', .75, 20


class AnymalCTests(LeggedDrive, unittest.TestCase):
    PACK, NAME, HEIGHT, MOVE_TIMEOUT_S = 'anybotics-anymal-c-loco', 'anymal', .5, 20
    STAND_DRIFT_M, STAND_YAW_DEG = .05, 6.  # it settles 3-4 cm and about 5 deg from the keyframe (README)


class BerkeleyHumanoidTests(LeggedDrive, unittest.TestCase):
    PACK, NAME, HEIGHT, SUBSTEPS = 'berkeley-humanoid-loco', 'bh', .45, 10  # the policy needs a 2 ms step

    def test_4_gait_clock_advances_per_policy_period(self):
        drive = self.e.base_drives[0, self.NAME]
        phases = []
        for _ in range(4):
            self.e.step(drive.decimation)
            cos, sin = drive.history.numpy()[-4:].reshape(2, 2)
            phases.append(np.arctan2(sin, cos))
        np.testing.assert_allclose(np.angle(np.exp(1j * (phases[0][1] - phases[0][0]))), np.pi, atol=1e-5)
        step = np.angle(np.exp(1j * np.diff(phases, axis=0)))
        np.testing.assert_allclose(step, 2 * np.pi * 1.375 * .02, atol=1e-5)


class Tron1Tests(LeggedDrive, unittest.TestCase):
    PACK, NAME, HEIGHT, MOVE_TIMEOUT_S = 'limx-tron1-wf-loco', 'tron1', .75, 20
    STAND_DRIFT_M, STAND_YAW_DEG = .06, 4.  # it settles about 5 cm and 3 deg in the first second (README)
    LEGS = ['abad_L_Joint', 'abad_R_Joint', 'hip_L_Joint', 'hip_R_Joint', 'knee_L_Joint', 'knee_R_Joint']
    WHEELS = ['wheel_L_Joint', 'wheel_R_Joint']

    def test_4_observation_is_the_deploy_frame(self):
        """LimX's deploy frame: gyro x 0.25, gravity, leg positions, all joint velocities x 0.05, last action; the
        encoder stacks 10 of them oldest first, the policy reads [encoder 3, frame, command]."""
        e, drive = self.e, self.e.base_drives[0, self.NAME]
        b = drive.binding
        drive.drive([.3, 0., .4])
        e.step(10)
        arrays = dict(drive.checkpoint_arrays())
        for _ in range(3):
            s = e.state_0
            x, y, z, w = s.body_q.numpy()[b.base_body][3:7]
            R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                          [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
            q, qd = s.joint_q.numpy(), s.joint_qd.numpy()
            frame = np.concatenate([.25 * R.T @ s.body_qd.numpy()[b.base_body][3:6], R.T @ [0, 0, -1.],
                                    [q[b.coordinates[j]] for j in self.LEGS],
                                    [.05 * qd[b.dofs[j]] for j in self.LEGS + self.WHEELS], drive.action.numpy()])
            before = arrays['policy_encoder_history'].numpy().reshape(10, 28).copy()
            e.step(drive.decimation)
            stacked = arrays['policy_encoder_history'].numpy().reshape(10, 28)
            np.testing.assert_allclose(stacked[-1], frame, atol=1e-5)
            np.testing.assert_array_equal(stacked[:-1], before[1:])
            np.testing.assert_allclose(drive.history.numpy()[3:31], frame, atol=1e-5)
            np.testing.assert_allclose(drive.history.numpy()[31:], [.3, 0., .4], atol=1e-6)
        drive.drive(None)


if __name__ == '__main__':
    unittest.main()
