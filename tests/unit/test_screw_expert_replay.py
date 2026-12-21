import json
import unittest

import numpy as np
import torch

if __package__:
    from . import test_screw_common as K
else:
    import test_screw_common as K

WHY = K.available()
COPIES, MIN_SUCCESS, END_STEPS = 4, 25, 15


@unittest.skipIf(WHY, WHY)
class ScrewExpertReplay(unittest.TestCase):
    def test_replay_succeeds_where_the_lineage_env_did(self):
        from ars.app.learning.init_state.recordings import read
        from ars.world.physics.control.actions import from_joint_target
        old = json.loads((K.OLD_ENV / 'replay/replay.json').read_text())
        rows = [r['row'] for r in old] * COPIES
        K.lineage_rows(K.stage_set())
        env, b = K.make_env(len(rows), exclude_start_success=None)
        try:
            dev, W, dec = env.device, len(rows), env.decimation
            prov = [env.reset_set.manifest['index'][r]['provenance'] for r in rows]
            self.assertEqual([p['sample'] for p in prov], [r['sample'] for r in old] * COPIES)
            # the shared row limit is the lineage replay budget (policy steps)
            self.assertEqual((env.row_limit[rows] // dec).tolist(), [r['budget'] for r in old] * COPIES)
            # labels: the action that reproduces each recorded waypoint from the previous commanded one
            _, z = read(K.DATASET / 'raw/nominal-0', ('joint_target', 'control_state'))
            n = len(z['joint_target'])
            goal = torch.as_tensor(np.asarray(z['control_state'])[:n - 1, 1], dtype=torch.float64)
            acts = from_joint_target('delta', torch.as_tensor(np.asarray(z['joint_target'])[:n - 1], dtype=torch.float64),
                                     previous=goal, scale=env.joint_step.double().cpu()).float().to(dev)
            A = torch.cat([acts, torch.zeros((1, acts.shape[1]), device=dev)])
            k0 = torch.as_tensor([p['sample'] for p in prov], device=dev)
            K.force_rows(env, rows)
            env.reset()
            ended = torch.full((W,), -1, dtype=torch.long, device=dev)
            success = torch.zeros(W, dtype=torch.bool, device=dev)
            steps = 0
            while bool((ended < 0).any()):
                _, _, done, extras = env.step(A[(k0 + steps).clamp(max=len(acts))])
                steps += 1
                new = done & (ended < 0)
                success |= new & extras['success']
                ended = torch.where(new, steps, ended)
            got = [dict(row=r, success=bool(s), ended_at=int(e)) for r, s, e in zip(rows, success.tolist(), ended.tolist())]
            print('replay', json.dumps(got))
            self.assertTrue(all(r['success'] for r in old))
            ok = np.array([g['success'] for g in got]).reshape(COPIES, -1)
            print(f'replay: {int(ok.sum())} / {ok.size} trials succeed; per row {ok.sum(0).tolist()}')
            self.assertGreaterEqual(int(ok.sum()), MIN_SUCCESS)
            self.assertTrue(ok.any(0).all(), ok.sum(0).tolist())
            for g, r in zip(got, old * COPIES):
                if g['success']:
                    self.assertLessEqual(abs(g['ended_at'] - r['ended_at']), END_STEPS, (g, r))
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
