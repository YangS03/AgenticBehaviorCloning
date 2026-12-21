"""Composition of several effects' per-substep exchanges (Effect.exchange_substeps) in one control step.

Each exchanging effect e declares m_e, the native substeps between two of its exchange() calls; m_e divides the scene's
n substeps. Execution advances the native solver in blocks of g = gcd(m_e) substeps and, after the block that ends at
native substep s, calls every e with s % m_e == 0. A native substep is the solver's indivisible integration step and an
exchange is a state write between two of them, so a finer block only inserts the other effects' writes at substep
boundaries the solver already has: each effect still sees exactly m_e native substeps between two of its calls, with
its own interval index, count (n / m_e) and interval dt. With one exchanging effect g = m and the schedule is the
single-effect one. Effects that override exchange() without exchange_substeps run once after the last block.

Order at a shared boundary: the projecting effects (Effect.exchange_projects: they overwrite rigid body state with its
constrained form) first, then the others, each group in effect schedule order. A projection completes the native rigid
step; a coupling that reads rigid poses to step another solver must read the constrained state, or the other solver
integrates against a configuration the projection then overwrites. Two projections writing the same body do not
compose (one pass of sequential projections onto two constraints keeps only the later one) and are refused here.
"""
from math import gcd

from ars.base.contracts.physics.effects import Effect


class ExchangePlan:
    """The exchange schedule of one execution, fixed when its effects are built.

    block: native substeps per block (None: no effect sets exchange_substeps). boundaries: per block, the
    (effect, index, count, dt) calls after it, in call order. per_step: the exchange hooks that run once per control
    step. graph: some exchanging effect needs captured CUDA graph blocks (Effect.exchange_graph).
    """

    def __init__(self, effects, substeps, control_hz):
        participants = []
        for position, e in enumerate(effects):
            m = e.exchange_substeps
            if m is None:
                continue
            if type(m) is not int or m < 1 or substeps % m:
                raise ValueError(f'{e.info.name}: exchange_substeps={m!r} must be a positive divisor of the '
                                 f'{substeps} native substeps of a control step')
            participants.append((not e.exchange_projects, position, e, m))
        participants.sort(key=lambda row: row[:2])
        _check_projections([e for _, _, e, _ in participants if e.exchange_projects])
        self.participants = tuple((e, m) for _, _, e, m in participants)
        self.per_step = tuple(e.exchange for e in effects if e.exchange_substeps is None
                              and type(e).exchange is not Effect.exchange)
        self.graph = any(e.exchange_graph for e, _ in self.participants)
        self.block = None
        self.boundaries = ()
        if self.participants:
            block = 0
            for _, m in self.participants:
                block = gcd(block, m)
            self.block = block
            rows = []
            for end in range(block, substeps + 1, block):
                rows.append(tuple((e, end // m - 1, substeps // m, 1. / (control_hz * (substeps // m)))
                                  for e, m in self.participants if end % m == 0))
            self.boundaries = tuple(rows)

    def describe(self):
        """JSON-ready schedule: block length and, per exchanging effect, its substeps and call order."""
        return dict(block_substeps=self.block,
                    participants=[dict(effect=e.info.name, exchange_substeps=m, projects=bool(e.exchange_projects),
                                       graph=bool(e.exchange_graph)) for e, m in self.participants],
                    per_control_step=[hook.__self__.info.name for hook in self.per_step])


def _check_projections(projecting):
    owners = {}
    for e in projecting:
        bodies = e.exchange_bodies()
        if bodies is None:
            if len(projecting) > 1:
                others = ', '.join(o.info.name for o in projecting if o is not e)
                raise ValueError(f'{e.info.name} projects an unknown body set at its exchange and cannot share a world '
                                 f'with the exchange projection of {others}: two projections at one boundary compose '
                                 f'only on disjoint bodies (declare exchange_bodies())')
            continue
        for body in (int(b) for b in bodies):
            if body in owners and owners[body] is not e:
                raise ValueError(f'exchange projections of {owners[body].info.name} and {e.info.name} both write body '
                                 f'{body}: sequential projections onto two constraints do not compose (the later one '
                                 f'undoes the earlier); each body may be projected by one effect')
            owners[body] = e
