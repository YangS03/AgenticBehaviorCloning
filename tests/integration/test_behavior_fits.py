"""Force-threshold fits (base.contracts.scene.behavior Fit, world.physics.effects.common.scene_rules.fits) on the pen-cap example
(examples/articulated/special-objects/pen-cap): pull_force 3 N, insert_force 2 N, contact-only scripted finger.

Acceptance: a 2.1-2.3 N pull under the clip (about 0.7 x pull_force) holds the cap on for 0.6 s; ramping on to about 5 N
detaches it with a measured pull of 3.0-3.5 N; lifted 12 mm and lowered back onto the barrel it rests seated (within
1 mm) but stays off; pressed down with about 3 N it re-attaches with a measured insertion force of 2-5 N. Events and
object_states report both; a checkpoint taken while the cap is off restores and continues bit-identically (tolerance
0). A misaligned push does not attach: the cap seated but turned 0.3 rad about the pen axis from the seat pose (past
angle_tolerance 0.1) and pressed home with about 4 N (2 x insert_force) stays off, while the same push on the aligned
cap attaches. MuJoCo C on the CPU (ARS_TEST_DEVICE=cuda:0: MuJoCo-Warp with the CUDA graph and solver_options.deterministic
run_to_run), about 1100 control steps.
"""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

EXAMPLES = Path(__file__).resolve().parents[2] / 'examples' / 'articulated' / 'special-objects'
# The misaligned-push case: the finger moves clear of the clip, goes up, over the pen axis and down until it presses
# the seated cap's top with ke 2000 N/m x 2 mm = 4 N.
PRESS = dict(duration=2.2, keys=[[0.0, {'pusher/x': 0, 'pusher/y': 0, 'pusher/z': 0}],
                                 [0.3, {'pusher/x': 0, 'pusher/y': 0.0225, 'pusher/z': 0}],
                                 [0.7, {'pusher/x': 0, 'pusher/y': 0.0225, 'pusher/z': 0.2}],
                                 [1.1, {'pusher/x': 0, 'pusher/y': -0.0175, 'pusher/z': 0.2}],
                                 [1.6, {'pusher/x': 0, 'pusher/y': -0.0175, 'pusher/z': 0.130}],
                                 [2.2, {'pusher/x': 0, 'pusher/y': -0.0175, 'pusher/z': 0.130}]])


def _special_objects():
    sys.path.insert(0, str(EXAMPLES))
    try:
        import special_objects
    finally:
        sys.path.remove(str(EXAMPLES))
    return special_objects


class PenCapFit(unittest.TestCase):
    def setUp(self):
        self.device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def compile(self, scene):
        from ars.base.project.loading import load_project
        from ars.world.scene.compiler import compile_scene
        if self.device != 'cpu':
            # MuJoCo-Warp orders contacts nondeterministically unless asked (KG-PHY-002); bit-identity needs run_to_run.
            data = json.loads(scene.read_text(encoding='utf-8'))
            data['solver_options'] = dict(data.get('solver_options') or {}, deterministic='run_to_run')
            scene.write_text(json.dumps(data, indent=2), encoding='utf-8')
        config, _ = load_project(scene)
        e = compile_scene(config, device=self.device, use_cuda_graph=self.device != 'cpu',
                          cache=Path(os.environ['ARS_TEST_TMP']), checkpoints='boundaries')
        self.addCleanup(e.close)
        return config, e

    def player(self, e, config, interaction):
        from ars.base.contracts.scene.rules import resolve
        special_objects = _special_objects()
        start = e.model.joint_target_q_start.numpy()
        index = {n: int(start[resolve(e.model.joint_label, n)]) for n in interaction['keys'][0][1]}

        def run(a, b):
            for step in range(a, b):
                targets = e.control.joint_target_q.numpy()
                for name, value in special_objects.keyframes(interaction, (step + 1) / config.control_hz).items():
                    targets[index[name]] = value
                e.control.joint_target_q.assign(targets)
                e.step(1)
            return e.snapshot()
        return run

    def test_hold_detach_reseat_attach_and_checkpoint(self):
        from ars.base.contracts.scene.rules import resolve
        scene = _special_objects().build('pen-cap', self.tmp / 'pen-cap')
        config, e = self.compile(scene)
        interaction = json.loads((scene.parent / 'interaction.json').read_text(encoding='utf-8'))
        run = self.player(e, config, interaction)
        cap = resolve(e.model.body_label, 'pen/cap')
        seat = e.model.body_q.numpy()[cap, :3].copy()

        held = run(0, 170)  # about 2.2 N up under the clip since t = 1.1 s
        self.assertEqual(held['object_states']['capped'], 1.)
        self.assertEqual(held['rule_events'], [])
        off = run(170, 230)
        states = off['object_states']
        self.assertEqual((states['capped'], states['cap.detaches']), (0., 1.))
        self.assertTrue(3. <= states['cap.pull_force_n'] <= 3.5, states)
        (event,) = off['rule_events']
        self.assertEqual(event['rule_id'], 'cap/detach')
        self.assertTrue(170 < event['step'] <= 230)
        checkpoint = e.capture_checkpoint()
        lifted = run(230, 320)  # the finger lifts the cap 12 mm by its clip
        self.assertGreater(np.asarray(lifted['body_q'])[cap, 2] - seat[2], .008)
        resting = run(320, 500)  # lowered back onto the barrel, the finger moves above the cap
        self.assertEqual(resting['object_states']['capped'], 0.)
        self.assertLess(np.linalg.norm(np.asarray(resting['body_q'])[cap, :3] - seat), .001)
        final = run(500, round(interaction['duration'] * config.control_hz))
        states = final['object_states']
        self.assertEqual((states['capped'], states['cap.attaches'], states['cap.detaches']), (1., 1., 1.))
        self.assertTrue(2. <= states['cap.insert_force_n'] <= 5., states)
        self.assertEqual(sorted(r['rule_id'] for r in final['rule_events']), ['cap/attach', 'cap/detach'])
        expected = e.capture_checkpoint()
        e.restore_checkpoint(checkpoint)
        self.assertEqual(e.snapshot()['object_states'], off['object_states'])
        run(230, round(interaction['duration'] * config.control_hz))
        actual = e.capture_checkpoint()
        self.assertEqual(actual.step, expected.step)
        for a, b in zip(actual.fields, expected.fields):
            self.assertEqual(a, b, f'{a.name} differs after restore')

    def press(self, turn):
        """Capped 0 at the start, the cap seated on the barrel turned `turn` rad about the pen axis (the seat pose is
        the weld's relpose, unturned), then pressed home with about 4 N. Returns the last snapshot and the cap's turn."""
        from ars.base.contracts.scene.rules import resolve
        special_objects = _special_objects()
        here = self.tmp / f'src-{turn}'
        shutil.copytree(EXAMPLES / 'pen-cap', here / 'pen-cap')
        shutil.copy(EXAMPLES / 'pusher.xml', here / 'pusher.xml')
        pen = here / 'pen-cap' / 'pen.xml'
        pen.write_text(pen.read_text(encoding='utf-8').replace('<body name="cap" pos="0 0 0.13">',
                                                               f'<body name="cap" pos="0 0 0.13" euler="0 0 {turn}">'),
                       encoding='utf-8')
        behavior = json.loads((here / 'pen-cap' / 'behavior.json').read_text(encoding='utf-8'))
        behavior['state'][0]['initial'] = 0
        behavior['constraints'][0].update(active=False, relpose=[0, 0, 0.13, 0, 0, 0, 1])  # xyzw
        (here / 'pen-cap' / 'behavior.json').write_text(json.dumps(behavior), encoding='utf-8')
        interaction = dict(json.loads((here / 'pen-cap' / 'interaction.json').read_text(encoding='utf-8')), **PRESS)
        (here / 'pen-cap' / 'interaction.json').write_text(json.dumps(interaction), encoding='utf-8')
        original = special_objects.HERE
        special_objects.HERE = here
        try:
            scene = special_objects.build('pen-cap', self.tmp / f'pen-cap-{turn}')
        finally:
            special_objects.HERE = original
        config, e = self.compile(scene)
        self.assertEqual(e.snapshot()['object_states']['capped'], 0.)
        last = self.player(e, config, interaction)(0, round(PRESS['duration'] * config.control_hz))
        q = np.asarray(last['body_q'])[resolve(e.model.body_label, 'pen/cap'), 3:]  # xyzw
        return last, 2 * np.arctan2(abs(q[2]), abs(q[3]))

    def test_misaligned_push_does_not_attach(self):
        turned, angle = self.press(0.3)
        states = turned['object_states']
        self.assertEqual((states['capped'], states['cap.attaches']), (0., 0.), states)
        self.assertGreater(angle, .25)  # it was pressed while still turned past angle_tolerance
        aligned, _ = self.press(0.0)
        states = aligned['object_states']
        self.assertEqual((states['capped'], states['cap.attaches']), (1., 1.), states)
        self.assertTrue(2. <= states['cap.insert_force_n'], states)


if __name__ == '__main__':
    unittest.main()
