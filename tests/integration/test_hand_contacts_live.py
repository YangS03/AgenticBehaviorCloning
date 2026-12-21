"""Per-finger hand contact feedback on a live scene: a LEAP hand pinches a fixed object and closes on a free one.

The aggregation reads real solver contact rows (`read_contact_forces`), so this catches field-name drift between
the contact probe and `summarize_hand_contacts` that mocked rows cannot.
"""
import math
import os
import unittest
from pathlib import Path

from ars.app.runtime.session.commands import CommandService
from ars.base.contracts.scene.config import SceneConfig
from ars.base.records.artifacts import RunContext
from ars.world.assets.sources import digest
from ars.world.physics.probes.hand_contacts import body_to_finger_map, summarize_hand_contacts
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
PACK = ROOT / 'content/robots/hands/leap-hand-right'
PINCH = [-0.017, -0.024, 0.447]  # between the closed index and thumb tips of the hand mounted at z=0.25
CLOSE = {'if_mcp_act': 1.2, 'if_pip_act': 1.0, 'if_dip_act': 0.6, 'mf_mcp_act': 1.2, 'mf_pip_act': 1.0,
         'mf_dip_act': 0.6, 'th_cmc_act': 1.1, 'th_axl_act': 0.5, 'th_mcp_act': 0.8}


class HandContactsLive(unittest.TestCase):
    def execution(self, *, statics=(), bodies=(), gravity=-9.81, close=True, pack=PACK):
        manifest = pack / 'manifest.json'
        ctx = RunContext.create(task_id='hand-contacts-live', candidate_commit='0' * 40, repository=ROOT)
        cfg = SceneConfig.from_dict(dict(
            schema_version=1, solver='mujoco', control_hz=100.0, substeps=4, solver_iterations=50, contact_gap=0.0,
            gravity=gravity, statics=list(statics), bodies=list(bodies),
            model_robots=[dict(name='hand', pack=str(manifest), pack_sha256=digest(manifest), source_root=str(pack),
                               position=[0.0, 0.0, 0.25], quaternion=[0.0, 0.0, 0.0, 1.0])]))
        ex = compile_scene(cfg, device=DEVICE, use_cuda_graph=False, cache=ctx.cache)
        self.addCleanup(ex.close)
        svc = CommandService(ex, ctx, realtime=True, recording_policy='operations')
        self.addCleanup(svc.close)
        if close:
            ex.robots.set_actuator_controls('hand', CLOSE)
            ex.step(60)
        return ex, svc

    def check_pinch(self, ex, svc, name):
        with ex.read_state() as state:
            rep = summarize_hand_contacts(ex, state, instance='hand', target_object=name)['robots']['hand']
        self.assertIn('index', rep['fingers_in_contact'], rep)
        self.assertIn('thumb', rep['fingers_in_contact'], rep)
        for finger in ('index', 'thumb'):
            row = rep['per_finger'][finger]
            self.assertGreater(row['normal_force_N'], 0.1, row)
            self.assertEqual(row['objects'], [name])
            self.assertTrue(row['contact_points'])
            self.assertGreater(row['largest_equivalent_patch_m2'], 0.)
        # The thumb touches with its pad alone, the index also with the housing beside the pad.
        self.assertAlmostEqual(rep['per_finger']['thumb']['largest_equivalent_patch_m2'], math.pi * .005**2, delta=1e-9)
        self.assertGreater(rep['total_normal_force_N'], 0.2)
        # Same aggregation through the command the agent's ars_contact_forces calls.
        res = svc.execute({'schema': 'ars.command.v1', 'request_id': 'cf-' + name, 'generation': ex.generation,
                           'name': 'contact_forces', 'payload': {'max_contacts': 256, 'robot': 'hand', 'object': name}})
        self.assertEqual(res['status'], 'APPLIED', res)
        self.assertIn('thumb', res['data']['hand_contacts']['hand']['fingers_in_contact'])

    def test_dexee_distal_pads_keep_their_finger_namespace(self):
        ex, _ = self.execution(pack=PACK.parent / 'shadow-dexee', close=False)
        links = body_to_finger_map(ex, ex.model_bindings[0])
        for finger in ('F0', 'F1', 'F2'):
            self.assertEqual(links[f'{finger}/finger_distal'], finger)

    def test_pinch_fixed_object(self):
        ex, svc = self.execution(statics=[dict(name='knob', kind='sphere', radius=0.016, position=PINCH,
                                               quaternion=[0, 0, 0, 1])])
        self.check_pinch(ex, svc, 'knob')

    def test_free_object_touched_while_closing(self):
        # Two position-servo fingertips do not hold a free object still at zero gravity (it chatters between them),
        # so close slowly and require each of index and thumb to report the free body at some step.
        ex, svc = self.execution(gravity=0.0, close=False, bodies=[dict(
            name='cube', half_extents=[0.016] * 3, position=PINCH, quaternion=[0, 0, 0, 1], density=1000.0)])
        seen, via_command = set(), set()
        for i in range(1, 101):
            ex.robots.set_actuator_controls('hand', {k: v * i / 100 for k, v in CLOSE.items()})
            ex.step(2)
            with ex.read_state() as state:
                rep = summarize_hand_contacts(ex, state, instance='hand', target_object='cube')['robots']['hand']
            for finger in rep['fingers_in_contact']:
                row = rep['per_finger'][finger]
                self.assertEqual(row['objects'], ['cube'], row)
                self.assertTrue(row['contact_points'])
                seen.add(finger)
            if rep['fingers_in_contact'] and not via_command:
                res = svc.execute({'schema': 'ars.command.v1', 'request_id': f'cf-cube-{i}', 'generation': ex.generation,
                                   'name': 'contact_forces', 'payload': {'max_contacts': 256, 'robot': 'hand',
                                                                        'object': 'cube'}})
                self.assertEqual(res['status'], 'APPLIED', res)
                via_command |= set(res['data']['hand_contacts']['hand']['fingers_in_contact'])
        self.assertLessEqual({'index', 'thumb'}, seen)
        self.assertTrue(via_command)

if __name__ == '__main__':
    unittest.main()
