"""Single-scene task environments."""
from ars.app.evaluation.env import Env, EnvConfig, EvalStatus, StepResult, TaskEnv

__all__ = ['EnvConfig', 'EvalStatus', 'StepResult', 'TaskEnv', 'open_env']


def open_env(source, config=EnvConfig(), started=None) -> TaskEnv:
    """Open one sealed scene or (scene, task) pair in its own worker. `started` is called with the path of the worker's log
    before the worker starts, which can take minutes."""
    return Env.open(source, config, started)
