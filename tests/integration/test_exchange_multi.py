"""SuperDex Host and the layer clutch exchanging every substep in one world (execution.exchange.ExchangePlan).

A soft SuperDex fingertip rides a kinematic finger bone that never touches the cube; only the fingertip's contact,
fed back through the Host impulse exchange, turns the U layer of the fixed-core clutch cube.
"""
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from ars.base.contracts.physics.effects import effect
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT/'examples/articulated/layer-clutch'
CENTER = np.array([0., 0., .09])
LAYER = CENTER + [0, 0, .019]  # U layer centre
TIP = np.array([.020, .034, .109])  # fingertip centre, 0.8 mm outside the +y face near the +x edge
OUT = (TIP-LAYER)*[1, 1, 0]/np.linalg.norm((TIP-LAYER)*[1, 1, 0])
BONE = TIP + .012*OUT  # finger bone: radius 0.052 m, outside every cubie corner (0.040 m)
RATE = -3.  # rad/s about +z (clockwise seen from above)


def write_scene(root, **clutch):
    scene = json.loads((EXAMPLE/'scene.json').read_text())
    behavior = json.loads((EXAMPLE/'behavior.json').read_text())
    behavior['layer_clutches'][0].update(clutch)
    (root/'behavior.json').write_text(json.dumps(behavior))
    scene['bodies'][26]['position'] = BONE.tolist()  # pad0: the finger bone
    scene['bodies'][27]['position'] = [.2, .2, .4]  # pad1: out of reach
    scene['soft_contact'] = {'ke': 10000.0, 'kd': 100.0, 'friction': 0.6}
    scene['softs'] = [{'name': 'tip', 'position': (TIP-[0, 0, .005]).tolist(), 'density': 1000.0, 'young': 100000.0,
                       'poisson': 0.3, 'stiffness_damping': 0.005, 'particle_radius': 0.0015, 'size': [.01, .01, .01],
                       'cells': [2, 2, 2], 'sets': [{'name': 'mount', 'axis': 1, 'lower': .0045, 'upper': .0055}]}]
    scene['host'] = {'substeps': 4, 'feedback': 'contact_impulse', 'threads': 1, 'alpha': 1.0, 'torque_max': .1,
                     'dv_max': 5.0, 'exchange_substeps': 1}
    (root/'scene.json').write_text(json.dumps(scene))
    return root/'scene.json'


def place_bone(ex, angle, rate):
    rotation = Rotation.from_rotvec(angle*np.array([0, 0, 1.]))
    position = LAYER + rotation.apply(BONE-LAYER)
    spin = np.array([0, 0, rate])
    pose, twist = np.r_[position, rotation.as_quat()], np.r_[np.cross(spin, position-LAYER), spin]
    body = ex.model.body_label.index('pad0')
    joint = list(ex.model.joint_child.numpy()).index(body)
    coords = ex.model.joint_q_start.numpy()[joint]+np.arange(7)
    dofs = ex.model.joint_qd_start.numpy()[joint]+np.arange(6)
    for name, index, value in (('body_q', body, pose), ('joint_q', coords, pose), ('body_qd', body, twist), ('joint_qd', dofs, twist)):
        array = getattr(ex.state_0, name)
        host = array.numpy()
        host[index] = value
        array.assign(host)


def mount(ex):
    """Pins the fingertip's outer face and lets it ride the finger bone."""
    place_bone(ex, 0., 0.)
    ex.particle_boundary('pin', 'tip', 'mount')
    host = effect(ex, 'host')
    nodes = next(s for s in host.sets if s['name'] == 'mount')['indices']
    with ex.read_state() as state:
        points = state.particle_q.numpy()[nodes]
        bone = state.body_q.numpy()[ex.model.body_label.index('pad0')]
    local = Rotation.from_quat(bone[3:]).inv().apply(points-bone[:3])
    ex.particle_boundary('ride', 'tip', 'mount', body='pad0', local=local.tolist())
    for _ in range(10):
        place_bone(ex, 0., 0.)
        ex.step()


def digest(ex):
    sha = hashlib.sha256()
    with ex.read_state() as state:
        for name in ('body_q', 'body_qd', 'joint_q', 'joint_qd', 'particle_q', 'particle_qd'):
            sha.update(getattr(state, name).numpy().tobytes())
    sha.update(json.dumps(ex.object_states(), sort_keys=True).encode())
    return sha.hexdigest()


def sweep(ex, start, stop, record=None):
    for i in range(start, stop):
        place_bone(ex, RATE*i/ex.config.control_hz, RATE)
        ex.step()
        if record is not None:record(i)


class HostAndClutch(unittest.TestCase):
    def build(self, device, graph, checkpoints=False, **clutch):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))))
        cache = Path(os.environ.get('ARS_CACHE_ROOT') or root/'cache')
        ex = compile_scene(load_project(write_scene(root, **clutch))[0], device=device, use_cuda_graph=graph,
                           cache=cache, checkpoints=checkpoints)
        self.addCleanup(ex.close)
        return ex

    def turn_by_superdex(self, device, graph):
        ex = self.build(device, graph)
        plan = ex._exchange_plan.describe()
        # The clutch projection runs first at every substep boundary, then the Host reads the constrained cube.
        self.assertEqual(plan['block_substeps'], 1)
        self.assertEqual([(p['effect'], p['exchange_substeps'], p['projects']) for p in plan['participants']],
                         [('scene_rules', 1, True), ('host', 1, False)])
        self.assertEqual(ex._exchange_graph_mode, graph)
        mount(ex)
        host = effect(ex, 'host')
        cubies = [ex.model.body_label.index(f'piece{i}') for i in range(26)]
        bone = ex.model.body_label.index('pad0')
        seen, peak = [], [0., 0.]

        def record(_):
            states = ex.object_states()
            seen.append((states['cube.face'], states['cube.angle']))
            rows = host.measurement['exchanges']
            self.assertEqual(len(rows), ex.config.substeps)  # one Host exchange per native substep
            for row in rows:
                impulse = np.abs(np.asarray(row['impulse']['raw_world_origin']))
                peak[0] = max(peak[0], impulse[cubies].max())
                peak[1] = max(peak[1], impulse[bone].max())
        sweep(ex, 0, 140, record)
        place_bone(ex, 0., 0.)
        ex.step(50)
        states = ex.object_states()
        self.assertGreater(peak[0], 0)  # the fingertip pushes cubies through the Host feedback
        self.assertEqual({face for face, _ in seen}, {-1, 0})
        self.assertLess(min(angle for _, angle in seen), -1.2)
        self.assertEqual((states['cube.face'], states['cube.solved']), (-1, 0))
        self.assertEqual(sum(states[f'cube.cubie_{i}'] != i for i in range(26)), 8)
        self.assertEqual(ex.steps_replayed if graph else ex.steps_eager, 10+140+50)

    def test_cpu(self):
        self.turn_by_superdex('cpu', False)

    @unittest.skipUnless(wp.is_cuda_available(), 'CUDA unavailable')
    def test_cuda_graph(self):
        self.turn_by_superdex('cuda:0', True)

    def determinism_and_restore(self, device, graph):
        first = self.build(device, graph, checkpoints='boundaries')
        mount(first)
        sweep(first, 0, 30)
        checkpoint = first.capture_checkpoint()
        self.assertEqual(first.object_states()['cube.face'], 0)  # mid-turn: both exchanges carry state
        expected = []
        sweep(first, 30, 70, lambda _: expected.append(digest(first)))
        first.restore_checkpoint(checkpoint)
        self.assertEqual(first.capture_checkpoint(), checkpoint)
        replay = []
        sweep(first, 30, 70, lambda _: replay.append(digest(first)))
        self.assertEqual(replay, expected)
        # A second execution of the same scene steps the composed schedule to the same bits.
        second = self.build(device, graph, checkpoints='boundaries')
        mount(second)
        sweep(second, 0, 30)
        again = []
        sweep(second, 30, 70, lambda _: again.append(digest(second)))
        self.assertEqual(again, expected)

    def test_determinism_and_restore_cpu(self):
        self.determinism_and_restore('cpu', False)

    @unittest.skipUnless(wp.is_cuda_available(), 'CUDA unavailable')
    def test_determinism_and_restore_cuda_graph(self):
        self.determinism_and_restore('cuda:0', True)


if __name__ == '__main__':
    unittest.main()
