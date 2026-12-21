"""RLEnv on its default FleetBackend gives bit-identical obs/critic/reward/done/time_outs/success to the tensors recorded
before the Backend seam (rl-unify S1): a tiny Panda + cube goal scene on CPU, 2 worlds, fixed seed, 20 steps per case.
Record again only for an intended behaviour change: ARS_RECORD_RL_PARITY=1 python -m unittest tests.unit.<this module>."""
import hashlib
import json
import os
import platform
from pathlib import Path
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / 'tests/fixtures/rl_backend_parity/fleet.npz'
RECORD = os.environ.get('ARS_RECORD_RL_PARITY') == '1'
STEPS, WORLDS = 20, 2
GOAL = dict(kind='all', of=[
    dict(kind='body_axis', subject='cube', index=0, lower=.45, upper=.55),
    dict(kind='body_axis', subject='arm/hand', index=0, lower=.3, upper=.6),
    dict(kind='hold_for', seconds=.05, of=[dict(kind='body_axis', subject='arm/hand', index=2, lower=.2, upper=.6)]),
    dict(kind='relative_pose', subject='cube', frame='arm/hand', position=[0., 0., .5], quaternion=[0., 0., 0., 1.],
         position_tolerance=.35, angle_tolerance=3.)])
POLICY = dict(schema='ars.agent-policy.v1', robot='arm', action_space='joint')
CASES = {   # name: (task fields, init_state extras); short horizons so time-outs and resets happen within STEPS
    'delta': (dict(horizon_steps=12, decimation=2, action=dict(POLICY, joint=dict(mode='delta', max_delta_rad=.05)),
                   observation=dict(actor=dict(tags=['proprio'], privileged=['world'],
                                               fields=['joints.q', 'tcp.pose', 'goal.error', 'prev_action', 'action.reference']),
                                    critic=dict(tags=['proprio', 'world'], fields=['joints.qd', 'goal.subjects', 'goal.target']))),
              dict(sampler=dict(kind='sgs'))),
    'absolute': (dict(horizon_steps=8, decimation=1, action=dict(POLICY, joint=dict(mode='absolute')),
                      observation=dict(actor=dict(tags=['proprio'], privileged=['world'], fields=['joints.q', 'fixed_body.pose']),
                                       critic=dict(tags=['proprio', 'world'], fields=['joints.q', 'prev_action', 'goal.error']))),
                 dict(sampler=dict(kind='uniform'), fixed_body_pose=[dict(bodies=['arm'], carry=['cube'], x_m=[-.05, .05],
                                                                          y_m=[-.05, .05], yaw_deg=[-20, 20])])),
}


def scene_files(root):
    scene = dict(schema_version=1, solver='mujoco', control_hz=100, substeps=2, solver_iterations=100, ground_height=0.,
                 contact_gap=0., bodies=[dict(name='cube', position=[.5, 0., .025], half_extents=[.025] * 3, density=500.,
                                              friction=.8)],
                 robots=[dict(name='arm', pack=str(ROOT / 'content/robots/arms/franka-panda/manifest.json'),
                              source_root=str(ROOT / 'third_party/mujoco_menagerie'), position=[0, 0, 0])])
    (root / 'scene.json').write_text(json.dumps(scene))
    task = dict(schema='ars.task.v1', name='rl-parity', scene='scene.json',
                scene_sha256=hashlib.sha256((root / 'scene.json').read_bytes()).hexdigest(), goal=GOAL, max_steps=200,
                seed=0, instructions=['reach'], terminate_on_success=True)
    (root / 'task.json').write_text(json.dumps(task))
    return root / 'task.json'


def build_reset_set(task, fleet, out):
    """Four rows: two moving arm states taken as rest rows, two later ones as dynamic rows (ctrl restored)."""
    import torch
    from ars.app.learning.init_state.reset_sets import write_npz
    from ars.app.learning.speed import learning_speed
    from ars.base.contracts.learning.reset_set import COLUMNS, SCHEMA, StateLayout, state_row, validate_reset_set
    from ars.world.physics.probes.inspection import state_names
    e = learning_speed(fleet.execution)
    e.reset()
    ctrl = e.observe_tensors()['ctrl'].clone()
    ctrl[:, :7] += torch.empty_like(ctrl[:, :7]).uniform_(-.6, .6, generator=torch.Generator().manual_seed(7))
    e.set_controls(ctrl)
    e.step(30)
    snapshots = e.snapshots()
    e.step(30)
    snapshots += e.snapshots()
    layout = StateLayout(bodies=e.layout.bodies, coords=e.layout.coords, dofs=e.layout.dofs, actuators=e.actuators,
                         names=state_names(e))
    rows = np.array([state_row(s, layout) for s in snapshots], np.float32)
    arrays, start = {}, 0
    for column, _, _ in COLUMNS:
        arrays[column] = rows[:, start:start + layout.width(column)]
        start += layout.width(column)
    out.mkdir(parents=True, exist_ok=True)
    digest = write_npz(out / 'states.npz', arrays)
    manifest = validate_reset_set(dict(
        schema=SCHEMA, scene_sha256=task.scene_file_sha256, task_sha256=task.task_sha256, seed=0, layout=layout.to_dict(),
        families={'reaching': dict(count=4, params=dict(gripper=dict(open={'actuator8': 255.}, closed={'actuator8': 0.})))},
        validation=dict(max_initial_penetration_m=.001, settle_steps=0, finite=True),
        states=dict(path='states.npz', sha256=digest, count=4),
        index=[dict(id=i, family='reaching', state='rest' if i < 2 else 'dynamic', provenance={}) for i in range(4)],
        rejections={}))
    (out / 'reset_set.json').write_text(json.dumps(manifest))
    return out / 'reset_set.json'


def trace(env, seed):
    """Initial observations, then per step obs, critic, reward, done, time_outs, success and the reset rows."""
    import torch
    out = {'obs0': env.obs.clone(), 'critic0': env.critic_obs.clone(), 'rows0': env.state_of.clone()}
    steps = {k: [] for k in ('obs', 'critic', 'reward', 'done', 'time_outs', 'success', 'rows')}
    generator = torch.Generator().manual_seed(seed)
    for _ in range(STEPS):
        action = torch.rand((env.num_envs, env.num_actions), generator=generator) * 2.4 - 1.2   # some clamped
        obs, reward, done, extras = env.step(action)
        for key, value in (('obs', obs), ('critic', extras['observations']['critic']), ('reward', reward), ('done', done),
                           ('time_outs', extras['time_outs']), ('success', extras['success']), ('rows', env.state_of)):
            steps[key].append(value.clone())
    out.update({k: torch.stack(v) for k, v in steps.items()})
    return {k: v.cpu().numpy() for k, v in out.items()}


def machine():
    """Where float results are bit-reproducible: the OS and torch's CPU kernel ISA (AVX2 and AVX512 reductions round
    differently in the last bit, e.g. the summed reward terms)."""
    import torch
    return f'{platform.system()}/{torch.backends.cpu.get_cpu_capability()}'


class FleetParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ars.app.evaluation.fleet import FleetEnv
        from ars.base.records.artifacts import RunContext
        from ars.base.tasks.definition import load_task
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.ctx = RunContext.create(task_id='rl-parity', candidate_commit='0' * 40, repository=ROOT)
        cls.task_path = scene_files(root)
        cls.task = load_task(cls.task_path)
        fleet = FleetEnv(cls.task, num_worlds=WORLDS, device='cpu', cache=cls.ctx.cache)
        try:
            cls.reset_path = build_reset_set(cls.task, fleet, root / 'set')
        finally:
            fleet.close()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_case(self, name):
        from ars.app.learning.ppo.runner import DEFAULT_PPO, rl_task
        from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
        fields, init_state = CASES[name]
        reset_set = ResetSet(self.reset_path, 'cpu')
        spec = dict(schema='ars.rl-task.v3', task=dict(fields, reward=dict(kind='terms')),    # as recorded
                    init_state=dict(init_state),
                    method=dict(kind='ppo', budget=dict(iterations=1, gpu_hours=.1, worlds=WORLDS)))
        env = RLEnv(self.task, rl_task(json.loads(self.task_path.read_text()), spec, reset_set.sha256), reset_set,
                    worlds=WORLDS, device='cpu', cache=self.ctx.cache, gamma=DEFAULT_PPO['algorithm']['gamma'], seed=5)
        try:
            return trace(env, seed=11)
        finally:
            env.close()

    def test_fleet_backend_matches_recorded_tensors(self):
        traces = {name: self.run_case(name) for name in CASES}
        flat = {f'{name}/{key}': value for name, t in traces.items() for key, value in t.items()}
        if RECORD:
            FIXTURE.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(FIXTURE, platform=np.array(machine()), **flat)
            self.skipTest(f'recorded {FIXTURE}')
        recorded = np.load(FIXTURE)
        self.assertEqual(set(recorded.files) - {'platform'}, set(flat))
        for name in CASES:   # the trace exercises what it should: resets, time-outs
            self.assertTrue(flat[f'{name}/time_outs'].any(), name)
        exact = str(recorded['platform']) == machine()   # other machines: float results may differ in the last bits
        for key, value in flat.items():
            with self.subTest(key=key):
                if exact or value.dtype.kind in 'bi':
                    np.testing.assert_array_equal(value, recorded[key])
                else:
                    np.testing.assert_allclose(value, recorded[key], rtol=0, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
