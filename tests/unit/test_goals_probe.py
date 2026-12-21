"""The TSK-01 goals probe reads the trial's ars.samples.v1 file itself; the request carries only its {path, sha256}."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from ars.agent_workflows_verified.checks.task import PROBE
from ars.base.records.samples import write_samples

X = dict(kind='body_axis', subject='body', index=0, lower=1, upper=2)
Y_ONCE = dict(kind='once', of=[dict(kind='body_axis', subject='body', index=1, lower=1, upper=2)])


class GoalsProbeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)

    def goals(self, xs, ys, budgets=None, nan_at=None, sha256=None):
        samples = [dict(worker_session_id='w', generation=0, step=i, time_s=float(i), body_names=['body'],
                        body_q=[[x, y, 0, 0, 0, 0, 1]], body_qd=[[math.nan if i == nan_at else 0.] * 6], joint_q=[0.],
                        joint_qd=[0.], usage=dict(sim_steps=i)) for i, (x, y) in enumerate(zip(xs, ys))]
        path = self.root / 'samples.npz'
        write_samples(path, samples)
        request = dict(operation='goals', trial=dict(budgets=budgets or dict(sim_steps=100)),
                       samples=dict(path=str(path), sha256=sha256 or hashlib.sha256(path.read_bytes()).hexdigest()),
                       plan=dict(steps=[dict(id='x', done_when=X), dict(id='y', done_when=Y_ONCE)]))
        proc = subprocess.run([sys.executable, '-B', '-c', PROBE], input=json.dumps(request), capture_output=True,
                              text=True, timeout=120)
        return proc if proc.returncode else json.loads(proc.stdout)

    def test_first_met_and_final_holds(self):
        result = self.goals([0, 1, 1, 0], [0, 1, 0, 0])
        self.assertEqual(result, dict(within_budget=True, steps=[
            dict(step_id='x', first_met=1, coord=dict(worker_session_id='w', generation=0, step=1), holds_at_end=False),
            dict(step_id='y', first_met=1, coord=dict(worker_session_id='w', generation=0, step=1), holds_at_end=True)]))

    def test_online_stops_at_nonfinite_or_exhausted_sample(self):
        diverged = self.goals([0, 1], [0, 1], nan_at=0)['steps']
        self.assertEqual([(s['first_met'], s['holds_at_end']) for s in diverged], [(None, True), (None, True)])
        late = self.goals([0, 0, 1], [0, 0, 1], budgets=dict(sim_steps=1))['steps']
        self.assertEqual([s['first_met'] for s in late], [None, None])
        # Success on the sample that exhausts the budget counts, outside the budget.
        at_limit = self.goals([0, 1], [0, 1], budgets=dict(sim_steps=1))
        self.assertEqual(([s['first_met'] for s in at_limit['steps']], at_limit['within_budget']), ([1, 1], False))

    def test_samples_hash_is_verified(self):
        proc = self.goals([1], [1], sha256='0' * 64)
        self.assertIn('trial samples hash mismatch', proc.stderr)


if __name__ == '__main__':
    unittest.main()
