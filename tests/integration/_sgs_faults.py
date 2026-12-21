"""Test-only fault injection into `ars train` (unittest.mock; nothing outside the tests reads it):

    python tests/integration/_sgs_faults.py <faults> <ars arguments>

<faults>: comma list, e.g. 'nanpre@3:1,speed@4:2,drop@5:3,grad@2'. nanpre@s:w = NaN joint_qd of world w before env step
s; speed@s:w = body 1 COM speed 1e3 m/s after the physics of step s; drop@s:w = world w counted as dropped at step s
(statistic only); grad@k = NaN actor gradient at backward call k (the update guard skips it). Steps count from 0 per
process (tasks.goal.statistics.Statistics.steps), so the spec needs task.statistics.
"""
import sys
from unittest import mock

import torch

from ars.app.learning.ppo import runner as ppo
from ars.app.learning.tasks.goal import env as goal_env
from ars.app.learning.tasks.goal import statistics


def parse(text):
    out = {}
    for item in filter(None, text.split(',')):
        kind, at = item.split('@')
        if kind == 'grad':
            out.setdefault('grad', set()).add(int(at))
        else:
            step, world = at.split(':')
            out.setdefault(kind, {}).setdefault(int(step), []).append(int(world))
    return out


def main(argv):
    faults = parse(argv[0])
    step, post, drop_flags, runner_class = (goal_env.RLEnv.step, statistics.Statistics.post,
                                            statistics.Statistics.drop_flags, ppo._runner_class)

    def env_step(self, actions):
        for w in faults.get('nanpre', {}).get(self.statistics.steps, ()):
            self.execution.observe_tensors()['joint_qd'][w] = float('nan')
        return step(self, actions)

    def stats_post(self, view):
        for w in faults.get('speed', {}).get(self.steps, ()):
            view['body_qd'][w, 1, 0] = 1e3
        post(self, view)

    def stats_drop(self, view, contact):
        drop = drop_flags(self, view, contact)
        for w in faults.get('drop', {}).get(self.steps, ()):
            drop[w] = True
        return drop

    def faulty_runner():
        class Runner(runner_class()):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                calls = [0]
                actor = next(p for n, p in self.alg.policy.named_parameters() if not n.startswith('critic'))

                def poison(grad):
                    calls[0] += 1
                    return torch.full_like(grad, float('nan')) if calls[0] in faults.get('grad', ()) else grad

                actor.register_hook(poison)
        return Runner

    with mock.patch.object(goal_env.RLEnv, 'step', env_step), \
            mock.patch.object(statistics.Statistics, 'post', stats_post), \
            mock.patch.object(statistics.Statistics, 'drop_flags', stats_drop), \
            mock.patch.object(ppo, '_runner_class', faulty_runner):
        from ars.front.cli.main import main as ars
        return ars(argv[1:])


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
