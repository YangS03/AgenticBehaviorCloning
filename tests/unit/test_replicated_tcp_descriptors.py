"""tcp.descriptors on a replicated (Fleet) layout reads the model once, not once per world binding: the per-binding
_fixed_base scan and actuator array copies made RL start-up quadratic in the world count (perf/rl-startup)."""
from types import SimpleNamespace
from unittest import mock
import unittest

import numpy as np

from ars.world.robots import tcp


class Counted:
    """A device array stand-in whose numpy() calls are counted."""

    def __init__(self, value, counts, name):
        self.value, self.counts, self.name = np.asarray(value), counts, name

    def numpy(self):
        self.counts[self.name] = self.counts.get(self.name, 0) + 1
        return self.value


def replicated(worlds, counts):
    """One fixed-base arm per world: one joint, one position-servo actuator, a TCP site per world."""
    kp = 50.
    actuators = dict(trnid=[[w, 0] for w in range(worlds)], trntype=[0] * worlds, dyntype=[0] * worlds,
                     gaintype=[0] * worlds, biastype=[1] * worlds, gear=[[1, 0, 0, 0, 0, 0]] * worlds,
                     gainprm=[[kp] + [0] * 9] * worlds, biasprm=[[0, -kp] + [0] * 8] * worlds, ctrlspec=[1] * worlds)
    model = SimpleNamespace(
        shape_body=Counted(list(range(worlds)), counts, 'shape_body'),
        shape_transform=Counted([[0., 0., .1 * w, 0., 0., 0., 1.] for w in range(worlds)], counts, 'shape_transform'),
        mujoco=SimpleNamespace(**{f'actuator_{k}': Counted(v, counts, k) for k, v in actuators.items()}))
    semantics = {'tcp': {'site': 'ars_tcp'}, 'joint_groups': {'arm': ['j']}, 'channels': {'arm': {'actuators': ['a']}}}
    bindings = [SimpleNamespace(instance='arm', semantics=semantics, sites={'ars_tcp': w}, actuators={'a': w},
                                dofs={'j': w}, ranges={'a': (-1., 1.)}, mount_pose=(0.,) * 7, world_id=w, support={}, source={})
                for w in range(worlds)]
    return SimpleNamespace(model=model, model_bindings=bindings, layout=SimpleNamespace(count=worlds))


class ReplicatedDescriptors(unittest.TestCase):
    def test_one_model_read_per_instance_and_one_frame_per_world(self):
        counts = {}
        execution = replicated(64, counts)
        with mock.patch.object(tcp, '_fixed_base', return_value=True) as fixed:
            frames = tcp.descriptors(execution, worlds=True)
        self.assertEqual(fixed.call_count, 1)
        self.assertEqual({k: v for k, v in counts.items() if k.startswith(('trn', 'dyn', 'gain', 'bias', 'gear', 'ctrl'))},
                         {k: 1 for k in ('trnid', 'trntype', 'dyntype', 'gaintype', 'biastype', 'gear', 'gainprm', 'biasprm', 'ctrlspec')})
        self.assertEqual([(f['world_id'], f['shape_index'], f['body_index'], f['local_pose'][2]) for f in frames],
                         [(w, w, w, .1 * w) for w in range(64)])

    def test_non_fixed_base_instance_has_no_frames(self):
        with mock.patch.object(tcp, '_fixed_base', return_value=False) as fixed:
            self.assertEqual(tcp.descriptors(replicated(8, {}), worlds=True), [])
        self.assertEqual(fixed.call_count, 1)


if __name__ == '__main__':
    unittest.main()
