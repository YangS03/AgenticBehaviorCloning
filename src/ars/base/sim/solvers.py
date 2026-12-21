"""Solver lookups shared by physics and robots (no import-time engine dependency)."""


def mujoco_solver(solver):
    """The SolverMuJoCo of a native, one-way or FBA-coupled solver, or None."""
    import newton
    for candidate in (solver, getattr(solver, 'rigid', None)):
        if isinstance(candidate, newton.solvers.SolverMuJoCo):
            return candidate
    return None
