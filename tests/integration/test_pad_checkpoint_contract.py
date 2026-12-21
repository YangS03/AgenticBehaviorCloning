import unittest

from ars.base.contracts.scene.config import SceneConfig
from ars.base.records.artifacts import RunContext
from ars.world.assets.sources import digest
from ars.world.physics.probes.hand_contacts import summarize_hand_contacts
from ars.world.scene.compiler import compile_scene
from test_hand_contacts_live import CLOSE, PACK, PINCH, ROOT


class PadCheckpoint(unittest.TestCase):
    def test_restoring_open_hand_discards_later_pinch(self):
        manifest = PACK / 'manifest.json'
        ctx = RunContext.create(task_id='pad-checkpoint', candidate_commit='0' * 40, repository=ROOT)
        cfg = SceneConfig.from_dict(dict(
            schema_version=1, solver='mujoco', control_hz=100., substeps=4, solver_iterations=50, contact_gap=0.,
            statics=[dict(name='knob', kind='sphere', radius=.016, position=PINCH, quaternion=[0, 0, 0, 1])],
            bodies=[], model_robots=[dict(name='hand', pack=str(manifest), pack_sha256=digest(manifest),
                                          source_root=str(PACK), position=[0, 0, .25], quaternion=[0, 0, 0, 1])]))
        ex = compile_scene(cfg, device='cpu', use_cuda_graph=False, cache=ctx.cache, checkpoints='boundaries')
        self.addCleanup(ex.close)

        def patch():
            with ex.read_state() as state:
                summary = summarize_hand_contacts(ex, state, instance='hand', target_object='knob')
            if not summary['sample_valid']:
                return None
            return max(row['largest_equivalent_patch_m2'] for row in summary['robots']['hand']['per_finger'].values())

        ex.step()
        self.assertEqual(patch(), 0.)
        opened = ex.capture_checkpoint()
        ex.robots.set_actuator_controls('hand', CLOSE)
        ex.step(60)
        self.assertGreater(patch(), 0.)
        ex.restore_checkpoint(opened)
        self.assertIsNone(patch())
        ex.step()
        self.assertEqual(patch(), 0.)
