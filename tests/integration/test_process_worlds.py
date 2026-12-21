"""Process worlds (world.scene.process_worlds): K = 4 worlds of a small cloth scene, each a single-world execution in
its own worker process, reset and stepped on different schedules, must equal K separate single-world runs of the
same step counts; the per-world random generators follow their seeds. Evidence of the solver rows' 'process_worlds'
claim (base.contracts.solvers). CPU lane; ARS_TEST_DEVICE=cuda:N runs it on a GPU."""
import json
import os
import random
import sys
import time
import unittest
from pathlib import Path

import numpy as np

from ars.base.records.artifacts import RunContext

DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
ROOT = Path(__file__).resolve().parents[2]
K = 4
TOLERANCE = 1e-6  # m
# (world_ids or None for all, steps) applied after the first whole reset; world 1 is reset again after the first entry.
SCHEDULE = ((None, 3), ('reset', [1]), ([0, 2], 2), ([3], 1), (None, 2))


def cloth(solver):
    """tests/fixtures/cloth.json (a 4 x 4-cell sheet falling onto the ground), VBD or native FBA."""
    data = json.loads((ROOT / 'tests/fixtures/cloth.json').read_text())
    if solver == 'fba':
        data.update(solver='fba', fba={'contact_warmstart': True, 'friction_anchors': True}, solver_iterations=10,
                    substeps=4)
        for c in data['cloths']:
            c.update(tri_kd=0, edge_kd=0)
    from ars.base.contracts.scene.config import SceneConfig
    return SceneConfig.from_dict(data)


def compile(config, task, **kwargs):
    from ars.world.scene.compiler import compile_scene
    context = RunContext.create(task_id=task, candidate_commit='0' * 40)
    return compile_scene(config, device=DEVICE, use_cuda_graph=False, cache=context.cache, **kwargs)


def steps_since_reset():
    counts = [0] * K
    for worlds, n in SCHEDULE:
        if worlds == 'reset':
            for w in n:
                counts[w] = 0
            continue
        for w in (range(K) if worlds is None else worlds):
            counts[w] += n
    return counts


def measure(solver, timed_steps=10):
    config = cloth(solver)
    worlds = compile(config, f'process-worlds-{solver}', num_worlds=K, worlds_mode='process')
    try:
        seeds = {w: 1000 + 7 * w for w in range(K)}
        worlds.reset(seeds=seeds)
        rng = worlds.rng_states()
        for worlds_ids, n in SCHEDULE:
            if worlds_ids == 'reset':
                worlds.reset(n)
            else:
                worlds.step(n, world_ids=worlds_ids)
        ends = [s['particle_q'] for s in worlds.states()]
        snapshots = worlds.snapshots()
        t = time.perf_counter()
        worlds.step(timed_steps)
        process_rate = K * timed_steps / (time.perf_counter() - t)
    finally:
        worlds.close()
    expected_rng = []
    for w in range(K):
        random.seed(seeds[w])
        np.random.seed(seeds[w])
        expected_rng.append((random.getstate(), np.random.get_state()[1].tolist()))
    counts = steps_since_reset()
    singles = {}
    single = compile(config, f'process-worlds-{solver}-single')
    try:
        start = single.state_0.particle_q.numpy().copy()
        for n in sorted(set(counts)):
            single.reset()
            if n:
                single.step(n)
            singles[n] = single.state_0.particle_q.numpy().copy()
        single.reset()
        t = time.perf_counter()
        single.step(timed_steps)
        single_rate = timed_steps / (time.perf_counter() - t)
    finally:
        single.close()
    deviation = [float(np.abs(ends[w] - singles[counts[w]]).max()) for w in range(K)]
    values = dict(solver=solver, device=DEVICE, worlds=K, particles=int(start.shape[0]), steps_since_reset=counts,
                  max_deviation_m=deviation, fall_mm=[round(1e3 * float(start[:, 2].mean() - e[:, 2].mean()), 3)
                                                     for e in ends],
                  snapshot_steps=[s['step'] for s in snapshots], snapshot_worlds=[s['world_id'] for s in snapshots],
                  rng_seeded=[tuple(a) == b for a, b in zip(rng, expected_rng)],
                  single_world_steps_per_s=round(single_rate, 2),
                  process_world_steps_per_s=round(process_rate, 2),
                  speedup=round(process_rate / single_rate, 2))
    print(f'ARS_PROCESS_WORLDS_{solver.upper()} ' + json.dumps(values), file=sys.stderr, flush=True)
    return values


class ProcessWorlds(unittest.TestCase):
    def check(self, values):
        counts = values['steps_since_reset']
        self.assertEqual(values['snapshot_steps'], counts)
        self.assertEqual(values['snapshot_worlds'], list(range(K)))
        for w in range(K):
            self.assertLess(values['max_deviation_m'][w], TOLERANCE, w)
        # Independent worlds: different step counts left the sheet at different heights; equal counts, equal heights.
        self.assertGreater(values['fall_mm'][0], values['fall_mm'][1])
        self.assertEqual(values['fall_mm'][0], values['fall_mm'][2])
        self.assertTrue(all(values['rng_seeded']))

    def test_vbd_cloth_matches_single_worlds(self):
        self.check(measure('vbd'))

    def test_fba_cloth_matches_single_worlds(self):
        self.check(measure('fba'))

    def test_fleet_env_runs_cloth_episodes(self):
        """FleetEnv(worlds_mode='process') over the VBD sheet: per-world episodes with their seeds, the sheet lands
        (goal: highest particle below 5 cm, held 0.1 s) in every world, world 1 restarted mid-run."""
        import hashlib
        import tempfile
        from ars.app.evaluation.actions import Action
        from ars.app.evaluation.fleet import FleetEnv
        from ars.base.tasks.definition import load_task
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            scene = Path(tmp, 'cloth.json')
            scene.write_bytes((ROOT / 'tests/fixtures/cloth.json').read_bytes())
            goal = dict(kind='hold_for', seconds=.1, of=[dict(kind='particle_set_axis', subject='neutral_sheet/all',
                                                              index=2, frame='world', stat='max', lower=-1., upper=.05)])
            Path(tmp, 'task.json').write_text(json.dumps(dict(
                schema='ars.task.v1', name='sheet-lands', scene='cloth.json', max_steps=60, seed=17,
                scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(), goal=goal, instructions=['Let it fall'])))
            task = load_task(Path(tmp, 'task.json'))
            context = RunContext.create(task_id='process-worlds-fleet', candidate_commit='0' * 40)
            fleet = FleetEnv(task, num_worlds=2, device=DEVICE, cache=context.cache, use_cuda_graph=False,
                             worlds_mode='process')
            try:
                first = fleet.reset({0: 0, 1: 1})
                self.assertEqual([first[w]['seed'] for w in (0, 1)], [17, 18])
                self.assertEqual([tuple(s[1][:3]) for s in fleet.execution.rng_states()],
                                 [tuple(np.random.RandomState(seed).get_state()[1][:3]) for seed in (17, 18)])
                ends, calls = [], 0
                while not all(fleet.done):
                    results = fleet.step({w: Action() for w, done in enumerate(fleet.done) if not done})
                    calls += 1
                    ends += [(w, obs['episode_id'], obs['seed'], info['success'], obs['step'], calls)
                             for w, (obs, _, terminated, truncated, info) in results.items() if terminated or truncated]
                    if calls == 5:
                        fleet.reset({1: 2})  # world 1 drops episode 1 and starts episode 2
            finally:
                fleet.close()
        print('ARS_PROCESS_WORLDS_FLEET ' + json.dumps(ends), file=sys.stderr, flush=True)
        (w0, e0, seed0, ok0, n0, at0), (w1, e1, seed1, ok1, n1, at1) = sorted(ends)
        self.assertEqual((w0, e0, seed0, w1, e1, seed1), (0, 0, 17, 1, 2, 19))
        self.assertTrue(ok0 and ok1)
        # Same physics from its own reset: world 1 needs as many steps as world 0 and ends 5 calls later.
        self.assertEqual(n1, n0)
        self.assertEqual(at1, at0 + 5)


if __name__ == '__main__':
    for name in sys.argv[1:] or ('vbd', 'fba'):
        measure(name)
