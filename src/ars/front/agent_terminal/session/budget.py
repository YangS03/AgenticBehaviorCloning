"""Per-session accounting caps for ars.task.v2 budgets: the `session` section of contracts/agent/budgets.json."""
import math

from ars.base.contracts.agent.budgets import DEFAULTS, SOURCE


DEFAULT_CAPS = DEFAULTS['session']


class BudgetExceeded(RuntimeError):
    def __init__(self, kind, used, amount, cap):
        self.kind, self.used, self.amount, self.cap = kind, used, amount, cap
        super().__init__(f'Session budget exceeded: {kind}: {used} + {amount} > {cap} '
                         f'(limit session.{kind}, set in {SOURCE} or the run budget file)')


class Budget:
    def __init__(self, budgets=None):
        self.caps = DEFAULT_CAPS | (budgets or {})
        for kind, cap in self.caps.items():
            if kind not in DEFAULT_CAPS or not math.isfinite(cap) or cap < 0:
                raise ValueError(f'Invalid session budget: {kind}={cap}')
        self.used = dict.fromkeys((*self.caps, 'wall_s'), 0)

    def charge(self, kind, amount=1):
        if not math.isfinite(amount) or amount < 0:
            raise ValueError('Budget charge must be finite and nonnegative')
        used = self.used[kind]
        if kind != 'wall_s' and used + amount > self.caps[kind]:
            raise BudgetExceeded(kind, used, amount, self.caps[kind])
        self.used[kind] += amount
