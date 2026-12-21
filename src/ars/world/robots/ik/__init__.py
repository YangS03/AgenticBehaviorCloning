"""Pluggable TCP inverse kinematics behind one ARS contract; facts come from the robot pack/model only.

Backends (static registry, no entry points): `local_lm` (default, numpy + mujoco) and `mink` (optional
dependencies, lazy import). Both accept an agent objective (objective.py): the shared least-squares
`residuals(ctx, q)` form, and on mink also the native `build(ctx)`. Backend protocol::

    backend = create_backend(name, problem, objective=None, params=None)
    result = backend.solve(seed_q, (position, wxyz), qpos=..., previous=None, budget_s=None)  # IkResult
"""
DEFAULT_BACKEND = 'local_lm'
BACKENDS = ('local_lm', 'mink')


def create_backend(name, problem, objective=None, params=None):
    if name == 'local_lm':
        from ars.world.robots.ik.local_lm import LocalLM
        if params and objective is None: raise ValueError('IK parameters require an objective')
        return LocalLM(problem, objective, params)
    if name == 'mink':
        from ars.world.robots.ik.mink_backend import MinkBackend
        return MinkBackend(problem, objective, params)
    raise ValueError(f'unknown IK backend {name!r}; expected one of {list(BACKENDS)}')
