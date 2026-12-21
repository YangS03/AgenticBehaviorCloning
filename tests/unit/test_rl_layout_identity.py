"""A reset set fits a simulation by its layout identity (rl-unify S4b): RLEnv compares the set's layout.names (bodies,
joints with their widths, actuators, in column order) with Backend.layout(); the scene file's bytes (scene_sha256) are
provenance only. A set built on the parity scene loads on a cosmetically different copy of it (same scene, other file
bytes); a set whose names miss a joint of the simulation, or order two of them differently, is refused with the
difference named. CPU, the fleet parity scene."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

if __package__:   # python -m unittest tests.unit.<module> (the gate) and discover -s tests/unit alike
    from . import test_rl_backend_fleet_parity as parity
else:
    import test_rl_backend_fleet_parity as parity


class LayoutIdentity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ars.app.evaluation.fleet import FleetEnv
        from ars.base.records.artifacts import RunContext
        from ars.base.tasks.definition import load_task
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.ctx = RunContext.create(task_id='rl-layout', candidate_commit='0' * 40, repository=parity.ROOT)
        (cls.root / 'a').mkdir()
        task = load_task(parity.scene_files(cls.root / 'a'))
        fleet = FleetEnv(task, num_worlds=parity.WORLDS, device='cpu', cache=cls.ctx.cache)
        try:
            cls.reset_path = parity.build_reset_set(task, fleet, cls.root / 'set')
        finally:
            fleet.close()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def env(self, task_path, reset_path):
        from ars.app.learning.ppo.runner import DEFAULT_PPO, rl_task
        from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
        from ars.base.tasks.definition import load_task
        fields, init_state = parity.CASES['delta']
        reset_set = ResetSet(reset_path, 'cpu')
        spec = dict(schema='ars.rl-task.v3', task=fields, init_state=dict(init_state),
                    method=dict(kind='ppo', budget=dict(iterations=1, gpu_hours=.1, worlds=parity.WORLDS)))
        return RLEnv(load_task(task_path), rl_task(json.loads(task_path.read_text()), spec, reset_set.sha256), reset_set,
                     worlds=parity.WORLDS, device='cpu', cache=self.ctx.cache, gamma=DEFAULT_PPO['algorithm']['gamma'],
                     seed=5)

    def renamed_set(self, name, edit):
        """A copy of the parity set whose manifest layout.names went through edit (rows unchanged)."""
        out = self.root / name
        out.mkdir()
        shutil.copy(self.reset_path.parent / 'states.npz', out / 'states.npz')
        manifest = json.loads(self.reset_path.read_text())
        edit(manifest['layout']['names'])
        (out / 'reset_set.json').write_text(json.dumps(manifest))
        return out / 'reset_set.json'

    def test_a_cosmetically_different_scene_keeps_its_sets(self):
        import torch
        (self.root / 'b').mkdir()
        task_path = parity.scene_files(self.root / 'b')
        scene = task_path.parent / 'scene.json'
        scene.write_text(json.dumps(json.loads(scene.read_text()), indent=2, sort_keys=True))   # other bytes, same scene
        task = json.loads(task_path.read_text())
        task['scene_sha256'] = __import__('hashlib').sha256(scene.read_bytes()).hexdigest()
        task_path.write_text(json.dumps(task))
        self.assertNotEqual(task['scene_sha256'], json.loads(self.reset_path.read_text())['scene_sha256'])
        env = self.env(task_path, self.reset_path)
        try:
            env.step(torch.zeros((env.num_envs, env.num_actions)))
        finally:
            env.close()

    def test_a_missing_or_reordered_joint_is_refused(self):
        task_path = self.root / 'a/task.json'
        def missing(names):
            names['joints'][3][0] += '_old'
        def reordered(names):
            names['joints'][2], names['joints'][3] = names['joints'][3], names['joints'][2]
        for name, edit, message in (('missing', missing, r'joints: the set lacks \[.*joint2.*\], has extra \[.*joint2_old'),
                                    ('reordered', reordered, r"joints: reordered from #2 \(set '.*joint2', simulation '.*joint1'\)")):
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'reset set rows do not fit this simulation: ' + message):
                self.env(task_path, self.renamed_set(name, edit))


if __name__ == '__main__':
    unittest.main()
