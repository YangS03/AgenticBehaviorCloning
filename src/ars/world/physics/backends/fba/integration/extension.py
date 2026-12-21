"""Extension point of the FBA effect (backends/fba/integration/effect.py).

FbaExtension: a material or constitutive extension of the FBA soft solver (fill compaction today). The composition
root (core/registry.py) passes the extension classes to the FBA effect; the effect builds those that apply to the scene
and calls, in that order:
  before_control(soft)            before each control step, after the coupler's begin_control (soft: the SolverFBA)
  after_control(soft, state, dt)  after each control step
  reset()                         on Execution reset
  diagnostics() -> dict           under its name in the effect's diagnostics
  history() -> {field: wp.array}  its carried state, saved by FBAHistory as fba.history.<name>.<field>
  validate_history({field: ndarray}) raise ValueError for a saved history it cannot restore
An extension class gives `name` and `applies(config)`. The checkpoint records every passed extension by name (None
when it does not apply), so a save and a restore agree on which extensions carry state. A scene where none applies
runs the plain FBA effect, which keeps no per-control-step hook.
"""


class FbaExtension:
    name = ''

    @classmethod
    def applies(cls, config):
        return True

    def __init__(self, execution):
        self.execution = execution

    def before_control(self, soft):
        pass

    def after_control(self, soft, state, dt):
        pass

    def reset(self):
        pass

    def diagnostics(self):
        return {}

    def history(self):
        return {}

    def validate_history(self, arrays):
        pass
