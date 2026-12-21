"""Per-world pose of fixed bodies (Execution.set_root_frames, init_state.fixed_body_pose): a board (fixed root with a
hinged flap) and a wheel hinged on the world, moved per world, step exactly like scenes compiled with them moved
statically, on MuJoCo C (cpu_worlds) and MuJoCo-Warp (CUDA graphs); the randomiser is seeded and carries free parts."""
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from ars.base.contracts.scene.config import SceneConfig
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
BOARD = """<mujoco model="board"><worldbody><body name="board"><geom type="box" size=".15 .1 .01" mass="2"/>
<geom type="cylinder" size=".01 .03" pos=".08 0 .04"/>
<body name="flap" pos="-.1 0 .02"><joint name="flap" type="hinge" axis="0 1 0" range="-1 1" damping=".01"/>
<geom type="box" size=".03 .02 .004" pos=".03 0 .005" mass=".05"/></body></body></worldbody></mujoco>"""
WHEEL = """<mujoco model="wheel"><worldbody><body name="wheel"><joint name="spin" type="hinge" axis="0 0 1" damping=".001"/>
<geom type="cylinder" size=".04 .005" mass=".1"/><geom type="box" size=".005 .005 .005" pos=".03 0 .01" mass=".01"/>
</body></worldbody></mujoco>"""
PUCK = """<mujoco model="puck"><worldbody><body name="puck"><freejoint name="puck_free"/><geom type="box" size=".02 .02 .01" mass=".1"/>
</body></worldbody></mujoco>"""
PIVOT = (.4, 0.)
OBJECTS = dict(board=(.4, 0., .01), wheel=(.45, .05, .025), puck=(.33, -.05, .035))
POSES = [(0., 0., 0.), (.03, -.02, 10.), (-.04, .03, -20.)]   # dx, dy (m), yaw (deg) about PIVOT
STEPS = 150


def cuda():
    wp.init()
    return wp.get_cuda_device_count() > 0


def transform(pose):
    r = Rotation.from_euler('z', pose[2], degrees=True)
    pivot = np.array([*PIVOT, 0.])
    return pivot + np.array([pose[0], pose[1], 0.]) - r.apply(pivot), r


class FixedBodyPose(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('ex_s1_fixtures', ROOT / 'tests/fixtures/ex_s1_fixtures.py')
        cls.packs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.packs)
        cls.tmp = tempfile.TemporaryDirectory()
        models = {'t/board.xml': BOARD, 't/wheel.xml': WHEEL, 't/puck.xml': PUCK}
        with patch.dict(cls.packs.MODELS, models), patch.dict(cls.packs.PACKS, {
                name: (f't/{name}.xml', {'home': 'default'} if name != 'board' else {}) for name in ('board', 'wheel', 'puck')}):
            cls.fixture = cls.packs.build(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def compile(self, device, worlds, pose=None):
        objects = []
        for name, position in OBJECTS.items():
            quaternion = (0., 0., 0., 1.)
            if pose is not None:
                p, r = transform(pose)
                position, quaternion = (p + r.apply(position)).tolist(), r.as_quat().tolist()
            objects.append(self.packs.instance(self.fixture, name, name, position=tuple(position), quaternion=tuple(quaternion)))
        robot = self.packs.instance(self.fixture, 'neutral-arm', 'arm', position=(0., 0., 0.))
        config = self.packs.scene(model_robots=[robot], objects=objects, ground_height=0.)
        graph = device != 'cpu'
        return compile_scene(SceneConfig.from_dict(config), device=device, use_cuda_graph=graph, cache=Path(self.tmp.name),
                             num_worlds=worlds)

    def rows(self, e, moved):
        """Reset rows: flap and wheel turning; with ``moved`` the puck (a free part on the board) moved per world."""
        import torch
        view = e.observe_tensors()
        rows = {k: view[k].clone() for k in ('body_q', 'body_qd', 'joint_q', 'joint_qd')}
        m, J = e.model, e.layout.joints
        for j in range(J):
            label, start = m.joint_label[j], int(m.joint_qd_start.numpy()[j])
            if label.startswith('wheel/'):
                rows['joint_qd'][:, start] = 5.
            if label.startswith('board/') and m.joint_parent.numpy()[j] != -1:
                rows['joint_qd'][:, start] = 1.
            if label.startswith('puck/') and moved:
                q0, body = int(m.joint_q_start.numpy()[j]), int(m.joint_child.numpy()[j])
                for w, pose in enumerate(POSES):
                    p, r = transform(pose)
                    for key, index in (('joint_q', (w, slice(q0, q0 + 7))), ('body_q', (w, body))):
                        x = rows[key][index].cpu().numpy().astype(np.float64)
                        rows[key][index] = torch.tensor(np.concatenate((p + r.apply(x[:3]), (r * Rotation.from_quat(x[3:])).as_quat())))
        return rows

    def run_steps(self, e, rows):
        e.reset(initial=rows)
        first = e.observe_tensors()['body_q'].cpu().numpy().copy()
        ctrl = e.observe_tensors()['ctrl'].clone()
        for _ in range(STEPS):
            e.set_controls(ctrl)
            e.step()
        return first, e.observe_tensors()['body_q'].cpu().numpy().copy(), e.health_tensors()['max_contact_depth'].cpu().numpy().copy()

    def assert_poses(self, a, b, tolerance):
        self.assertLess(np.abs(a[..., :3] - b[..., :3]).max(), tolerance)
        qa, qb = (x[..., 3:] / np.linalg.norm(x[..., 3:], axis=-1, keepdims=True) for x in (a.astype(np.float64), b.astype(np.float64)))
        self.assertLess((1 - np.abs((qa * qb).sum(-1))).max(), 1e-9 + tolerance)

    def check_device(self, device):
        import torch
        e = self.compile(device, len(POSES))
        self.addCleanup(e.close)
        labels = e.root_frame_labels()
        group = [l for l in labels if l.split('/')[0] in ('board', 'wheel')]
        self.assertEqual(len(group), 2)
        self.assertTrue(any(l.startswith('arm/') for l in labels))   # the fixed robot base is a root too
        self.assertFalse(any(l.startswith('puck/') for l in labels))  # free bodies are not
        nominal = e.root_frames(group)
        frames = nominal.clone()
        for w, pose in enumerate(POSES):
            p, r = transform(pose)
            for k in range(len(group)):
                x = nominal[w, k].cpu().numpy().astype(np.float64)
                frames[w, k] = torch.tensor(np.concatenate((p + r.apply(x[:3]), (r * Rotation.from_quat(x[3:])).as_quat())))
        e.set_root_frames(group, frames)
        torch.testing.assert_close(e.root_frames(group), frames)
        torch.testing.assert_close(e.root_frames(group, nominal=True), nominal)
        first, last, depth = self.run_steps(e, self.rows(e, moved=True))
        torch.testing.assert_close(e.root_frames(group), frames)   # reset keeps the frames
        for w, pose in enumerate(POSES):
            with self.subTest(device=device, world=w):
                s = self.compile(device, 1, pose)
                try:
                    s_first, s_last, s_depth = self.run_steps(s, self.rows(s, moved=False))
                finally:
                    s.close()
                self.assert_poses(first[w], s_first[0], 1e-6)
                self.assert_poses(last[w], s_last[0], 1e-5)
                self.assertLess(abs(float(depth[w]) - float(s_depth[0])), 1e-6)
        with self.assertRaisesRegex(ValueError, 'unique bodies'):
            e.set_root_frames(['puck/puck/worldbody/puck'], frames[:, :1])

    def test_cpu_worlds(self):
        self.check_device('cpu')

    @unittest.skipUnless(cuda(), 'CUDA unavailable')
    def test_cuda_graph(self):
        self.check_device('cuda:0')

    def test_randomiser_is_seeded_and_carries_parts(self):
        import torch
        from ars.app.learning.init_state.root_pose import FixedBodyPose as Randomiser
        e = self.compile('cpu', 4)
        self.addCleanup(e.close)
        entries = [dict(bodies=['board', 'wheel'], carry=['puck'], pivot_m=None, x_m=[-.05, .05], y_m=[-.05, .05],
                        yaw_deg=[-30., 30.])]
        rows = lambda: {k: v.clone() for k, v in e.observe_tensors().items() if k != 'ctrl'}
        draws = []
        for _ in range(2):
            randomiser = Randomiser(entries, e, seed=7, device='cpu')
            out = randomiser.reset(torch.arange(4), rows())
            draws.append(randomiser.offset.clone())
        torch.testing.assert_close(draws[0], draws[1])
        self.assertGreater(draws[0][:, 0, 2].std().item(), 0.)
        e.reset(initial=out)
        body_q = e.observe_tensors()['body_q']
        names = list(e.model.body_label[:e.layout.bodies])
        board, puck = names.index('board/board/worldbody/board'), names.index('puck/puck/worldbody/puck')
        local = randomiser.pose_in(body_q, board)
        torch.testing.assert_close(local, torch.tensor([0., 0., 0., 0., 0., 0., 1.]).expand(4, 7), atol=1e-6, rtol=0)
        # The puck keeps its pose on the board; the board turned by the drawn yaw about its own origin.
        relative = lambda w: (Rotation.from_quat(body_q[w, board, 3:].numpy()).inv().apply(body_q[w, puck, :3].numpy() - body_q[w, board, :3].numpy()))
        for w in range(1, 4):
            np.testing.assert_allclose(relative(w), relative(0), atol=1e-5)
            yaw = Rotation.from_quat(body_q[w, board, 3:].numpy()).as_euler('zyx')[0]
            self.assertAlmostEqual(yaw, float(randomiser.offset[w, 0, 2]), places=5)
            np.testing.assert_allclose(body_q[w, board, :2].numpy(), np.array(OBJECTS['board'][:2]) + randomiser.offset[w, 0, :2].numpy(), atol=1e-6)
        # A masked reset moves only the selected worlds.
        before = e.root_frames(randomiser.bodies)
        mask = torch.tensor([True, False, True, False])
        e.reset_where(mask, initial=randomiser.reset_where(mask, rows()))
        after = e.root_frames(randomiser.bodies)
        torch.testing.assert_close(after[~mask], before[~mask])
        self.assertTrue((after[mask] - before[mask]).abs().max() > 0)

    def test_row_with_its_own_offset_is_used_as_recorded(self):
        """A reset row recorded with the board moved (a part held over it) puts the board at that offset and keeps the
        row; rows without an offset (NaN) get the draw and the carried part."""
        import torch
        from ars.app.learning.init_state.root_pose import FixedBodyPose as Randomiser
        e = self.compile('cpu', 4)
        self.addCleanup(e.close)
        entries = [dict(bodies=['board', 'wheel'], carry=['puck'], pivot_m=None, x_m=[-.05, .05], y_m=[-.05, .05],
                        yaw_deg=[-30., 30.])]
        rows = {k: v.clone() for k, v in e.observe_tensors().items() if k != 'ctrl'}
        recorded = {k: v.clone() for k, v in rows.items()}
        own = torch.full((4, 1, 3), float('nan'))
        own[:2, 0] = torch.tensor([.03, -.02, math.radians(10.)])
        randomiser = Randomiser(entries, e, seed=7, device='cpu')
        e.reset(initial=randomiser.reset(torch.arange(4), rows, own=own))
        torch.testing.assert_close(randomiser.offset[:2], own[:2])
        self.assertGreater((randomiser.offset[2:] - own[:2]).abs().min().item(), 1e-4)   # the others were drawn
        body_q = e.observe_tensors()['body_q']
        names = list(e.model.body_label[:e.layout.bodies])
        board, puck = names.index('board/board/worldbody/board'), names.index('puck/puck/worldbody/puck')
        for w in range(4):
            np.testing.assert_allclose(body_q[w, board, :2].numpy(), np.array(OBJECTS['board'][:2]) + randomiser.offset[w, 0, :2].numpy(), atol=1e-6)
        torch.testing.assert_close(body_q[:2, puck], recorded['body_q'][:2, puck])          # the row as recorded
        self.assertGreater((body_q[2:, puck, :2] - recorded['body_q'][2:, puck, :2]).abs().max().item(), 1e-4)   # carried
        with self.assertRaisesRegex(ValueError, 'fixed_body_offset'):
            randomiser.reset(torch.arange(4), rows, own=torch.zeros((4, 2, 3)))
        mask = torch.tensor([False, True, False, True])
        before = randomiser.offset.clone()
        randomiser.reset_where(mask, {k: v.clone() for k, v in recorded.items()}, own=own.flip(0))   # worlds 2, 3 now carry the offset
        torch.testing.assert_close(randomiser.offset[3], own[0])
        torch.testing.assert_close(randomiser.offset[[0, 2]], before[[0, 2]])

    def test_recorded_offsets_are_kept_without_carry(self):
        """Rows generated at a board pose (provenance fixed_body_offset) get that offset and their parts stay put."""
        import torch
        from ars.app.learning.init_state.root_pose import FixedBodyPose as Randomiser
        e = self.compile('cpu', 4)
        self.addCleanup(e.close)
        entries = [dict(bodies=['board', 'wheel'], carry=['puck'], pivot_m=None, x_m=[-.05, .05], y_m=[-.05, .05],
                        yaw_deg=[-30., 30.])]
        recorded = [[.02, -.01, .3]]
        randomiser = Randomiser(entries, e, seed=3, device='cpu', provenance=[dict(fixed_body_offset=recorded), {}])
        rows = {k: v.clone() for k, v in e.observe_tensors().items() if k != 'ctrl'}
        names = list(e.model.body_label[:e.layout.bodies])
        puck = names.index('puck/puck/worldbody/puck')
        before = rows['body_q'][:, puck].clone()
        out = randomiser.reset(torch.arange(4), rows, states=torch.tensor([0, 1, 0, 1]))
        for w in (0, 2):
            torch.testing.assert_close(randomiser.offset[w], torch.tensor(recorded))
            torch.testing.assert_close(out['body_q'][w, puck], before[w])          # no carry: the row already holds it
        for w in (1, 3):
            self.assertFalse(torch.allclose(out['body_q'][w, puck], before[w]))    # drawn offset, carried
        with self.assertRaisesRegex(ValueError, 'fixed_body_offset'):
            Randomiser(entries, e, seed=3, device='cpu', provenance=[dict(fixed_body_offset=[[0., 0.]])])


if __name__ == '__main__':
    unittest.main()
