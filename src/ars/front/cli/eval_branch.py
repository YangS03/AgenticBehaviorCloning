"""Run evaluator probes from a checkpoint in another worker."""
from contextlib import contextmanager

from ars.env import open_env


@contextmanager
def probe_branch(primary, source):
    ref = primary.checkpoint()
    with open_env(source, primary.config) as branch:
        observation, status = branch.restore(ref)
        yield branch, observation, status
