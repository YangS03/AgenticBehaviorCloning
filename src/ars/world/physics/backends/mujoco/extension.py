"""Extension points of the MuJoCo solver (Newton SolverMuJoCo).

SpecMutator: an effect that changes how SolverMuJoCo builds, updates or resets the MuJoCo model (spec edits before
compile, a hook after a model update, the reset of state it carries). Today a mutator returns a subclass of the solver
class built so far, because Newton's SolverMuJoCo offers those points only as overridable methods. The composition root
(core/assembly.py) passes the registered mutators in order; compose() applies the ones the scene needs.

Checkpoint owners: a solver class a mutator returns declares `ars_checkpoint_pin = CheckpointPin(...)` in its own
class body when the MuJoCo checkpoint may carry it; the pin (name, audited sha256 of the class's source file, the
owners it may stack on, its rank in the checkpoint's solver_sources) is the effect's, not this backend's.
MuJoCoCheckpoint pins the source file of every class between the solver's type and Newton's SolverMuJoCo and refuses a
class without a pin or stacked on an owner its pin does not allow; it imports no mutator.

Sleep: a solver class whose spec edits rule out the compact awake solve (sleep.capture) sets
`ars_compact_sleep = False`.
"""
from typing import Callable, NamedTuple

ROOT = 'newton'   # the pin name of Newton's SolverMuJoCo (checkpoint.SOURCE_PINS)


class SpecMutator(NamedTuple):
    name: str
    applies: Callable   # (model, config) -> bool
    mutate: Callable    # (base solver class, model, config) -> a subclass of base


class CheckpointPin(NamedTuple):
    name: str           # its key in the checkpoint's solver_sources
    sha256: str         # audited digest of the source file of the class that declares it
    over: tuple         # pin names of the owners it may stack on directly (ROOT: Newton's SolverMuJoCo)
    rank: int           # position of its digest in solver_sources (after ROOT)


def compose(base, mutators, model, config):
    """`base` with every mutator that applies to the scene, in the order given."""
    for mutator in mutators:
        if mutator.applies(model, config):
            base = mutator.mutate(base, model, config)
    return base


def checkpoint_owners(kind, root):
    """[(CheckpointPin, class)] of the classes between `kind` and `root` (Newton's SolverMuJoCo) in rank order; raises
    for a class without a pin or one stacked on an owner its pin does not allow."""
    chain = []
    for cls in kind.__mro__:
        if cls is root:
            break
        pin = cls.__dict__.get('ars_checkpoint_pin')
        if pin is None:
            raise RuntimeError(f'unadapted MuJoCo checkpoint owner: {cls.__module__}.{cls.__qualname__}')
        chain.append((pin, cls))
    else:
        raise RuntimeError(f'unadapted MuJoCo checkpoint owner: {kind.__module__}.{kind.__qualname__}')
    for i, (pin, cls) in enumerate(chain):
        below = chain[i + 1][0].name if i + 1 < len(chain) else ROOT
        if below not in pin.over:
            raise RuntimeError(f'unadapted MuJoCo checkpoint owner: {cls.__module__}.{cls.__qualname__}')
    return sorted(chain, key=lambda item: item[0].rank)
