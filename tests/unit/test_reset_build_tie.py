import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

if __package__:
    from .tie_support import FIXTURE, tie_module
else:
    from tie_support import FIXTURE, tie_module


def tie_rows(old):
    """The task's Recorded (examples/playground/cable-tie/recorded.py) on the fixture model (old: the lineage output dir
    with meta.json and model.mjb)."""
    import mujoco
    meta = json.loads((old / 'meta.json').read_text())
    model = mujoco.MjModel.from_binary_path(str(old / 'model.mjb'))
    task = tie_module('recorded').TieRecorded(
        model, scene_sha256=json.loads((old / 'reset_set.json').read_text())['scene_sha256'],
        control_channels=meta['control_channels'], lead=meta['ratchet']['lead'], pitch=meta['ratchet']['pitch'])
    return task, meta


@unittest.skipUnless(FIXTURE.exists(), f'{FIXTURE} (ARS_EXPERIMENT_DATA) not on this host')
class ResetBuildTie(unittest.TestCase):
    def test_rows_equal_the_lineage_builder(self):
        from ars.app.learning.init_state.recordings import build
        from ars.app.learning.tasks.goal.env import ResetSet
        old = FIXTURE / 'old-traj40'
        task, meta = tie_rows(old)
        want = json.loads((old / 'reset_set.json').read_text())
        with tempfile.TemporaryDirectory() as tmp, np.load(old / 'states.npz') as was:
            got = build(tmp, [FIXTURE / 'recordings/nom0'], task, every_s=.2, tau='recording', order='tau')
            self.assertEqual(got['states']['count'], want['states']['count'])
            self.assertEqual({k: got['layout'][k] for k in want['layout']}, want['layout'])   # lineage v3: widths only
            for a, b in zip(got['index'], want['index']):
                p, q = a['provenance'], b['provenance']
                self.assertEqual((a['family'], a['state']), ('trajectory', 'dynamic'))
                self.assertEqual({k: p[k] for k in q}, q)          # every lineage field, equal (tau, t_s, teeth, ...)
            self.assertEqual(got['validation'], want['validation'])
            with np.load(Path(tmp) / 'states.npz') as now:
                self.assertEqual(set(now.files), set(was.files) | {'control_channels'})
                for k in was.files:
                    with self.subTest(column=k):
                        old_k = was[k].transpose(0, 2, 1) if k == 'control_state' else was[k]
                        self.assertEqual(now[k].dtype, old_k.dtype)
                        np.testing.assert_array_equal(now[k], old_k)
                self.assertEqual(now['control_channels'].tolist(), meta['control_channels'])
            report = json.loads((Path(tmp) / 'build_report.json').read_text())
            lineage = json.loads((old / 'build_report.json').read_text())
            for k in ('rows', 'per_tau_group', 'per_phase', 'max_penetration_mm', 'teeth_hist'):
                self.assertEqual(report[k], lineage[k], k)
            rs = ResetSet(Path(tmp) / 'reset_set.json', 'cpu')
            self.assertEqual(sorted(rs.extra), ['lock', 'plastic', 'qacc_warmstart'])
            self.assertEqual(tuple(rs.control_state.shape), (len(rs), len(meta['control_channels']), 6))
            self.assertTrue(bool(rs.dynamic.all()))

    def test_event_windows(self):
        """events=True: the grid rows unchanged, plus rows every 0.05 s (20 Hz) inside the windows of each arm's finger
        pads over the tie head and the strap's free end."""
        import mujoco
        from ars.app.learning.init_state.recordings import build, event_samples, read
        task, _ = tie_rows(FIXTURE / 'old-traj40')
        name = lambda ids: [mujoco.mj_id2name(task.model, mujoco.mjtObj.mjOBJ_BODY, i) for i in ids]
        self.assertEqual([name(f) for f in task.fingers], [['left__left_pad', 'left__right_pad'], ['right__left_pad', 'right__right_pad']])
        self.assertEqual(name(task.objects), ['tie', 'tie_strap_117'])
        recording = FIXTURE / 'recordings/nom0'
        with tempfile.TemporaryDirectory() as tmp:
            grid = build(f'{tmp}/grid', [recording], task, every_s=.2, tau='recording')
            ev = build(f'{tmp}/ev', [recording], task, every_s=.2, events=True, tau='recording')
            header, z = read(recording, ('joint_q',))
            want, windows = event_samples(task, z['joint_q'], header['control_dt_s'], .05)
            self.assertGreater(len(windows), 0)
            self.assertEqual(ev['families']['trajectory']['params']['events'], {'stride_s': .05})
            rows = {p['provenance']['sample']: p['provenance'] for p in ev['index']}
            grid_rows = {p['provenance']['sample']: p['provenance'] for p in grid['index']}
            self.assertEqual({k: rows[k] for k in grid_rows}, grid_rows)      # every grid row, the same provenance
            extra = sorted(set(rows) - set(grid_rows))
            self.assertEqual(extra, sorted(set(want) - set(grid_rows)))
            self.assertTrue(extra and all(rows[k]['grid'] == 'event' for k in extra))
            self.assertTrue(all(k % 10 == 0 for k in extra))                  # 0.05 s at the recording's 0.005 s
            with np.load(f'{tmp}/grid/states.npz') as a, np.load(f'{tmp}/ev/states.npz') as b:
                at = [sorted(rows).index(k) for k in sorted(grid_rows)]
                for c in a.files:
                    np.testing.assert_array_equal(b[c][at] if c != 'control_channels' else b[c], a[c], c)
            print(f'\n[tie events] {len(grid_rows)} grid rows + {len(extra)} event rows, windows {[(round(float(a), 2), round(float(b), 2)) for a, b in windows]}')

    def test_recordings_of_another_layout_are_skipped(self):
        from ars.app.learning.init_state.recordings import build
        from ars.base.contracts.learning.reset_set import StateLayout
        task, _ = tie_rows(FIXTURE / 'old-traj40')
        names = task.layout.to_dict()['names']
        names['bodies'][3] += '_renamed'
        task.layout = StateLayout(**dict(task.layout.to_dict(), names=names))
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "other_layout.*body names differ from #3"):
            build(tmp, [FIXTURE / 'recordings/nom0'], task)


if __name__ == '__main__':
    unittest.main()
