"""Particle material catalogue (no engine imports) and the solver id -> class lookup."""
from types import MappingProxyType

from .materials import KINDS
from .materials.kind import MaterialKind


REGISTRY: dict[str, MaterialKind] = {kind.name: kind for kind in KINDS}
# Solver id (base.contracts.solvers.PARTICLE_SOLVERS) -> (module, class): the only classes adapter() loads.
_CLASSES = (("pbf", "ars.world.physics.backends.pbf.solver", "SolverPBF"),
            ("mpm", "ars.world.physics.backends.mpm.solver", "SolverPlasticMPM"))
SOLVERS = MappingProxyType({sid: f"{module}:{name}" for sid, module, name in _CLASSES})


def adapter(solver):
    """Solver class of a particle solver id, imported on use. Only the particle composition (particles/coupling.py)
    calls it, so the pbf and mpm backends never reach each other (tests/unit/test_physics_layout.py); the loaded class
    must be exactly the one the table names."""
    import importlib
    for sid, module, name in _CLASSES:
        if sid == solver:
            cls = getattr(importlib.import_module(module), name)
            if (cls.__module__, cls.__qualname__) != (module, name):
                raise TypeError(f"particle solver {solver!r}: {module}:{name} is {cls.__module__}:{cls.__qualname__}")
            return cls
    raise KeyError(solver)


def material(name):
    if name not in REGISTRY:
        raise ValueError(f"unknown particle material {name!r}; known materials: {', '.join(REGISTRY)}")
    return REGISTRY[name]


def capability_text():
    return dict(limits=list(dict.fromkeys(line for kind in REGISTRY.values() for line in kind.limits)),
                cost="Compile reports particle count, wall-limited substeps, estimated ms/frame and RTF.")
