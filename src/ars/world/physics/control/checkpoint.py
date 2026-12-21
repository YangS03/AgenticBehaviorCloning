"""Checkpoint view of the control stack (namespace `control_stack`): every stack-driven robot's interpolation state
(world.physics.control.setpoints) and its gravity feed-forward share of joint_f. The actuator inputs themselves are
Control state (the native provider). A restore therefore continues a ramp exactly where it was: undo/redo of a
joint_target keeps the target, and nothing jumps or pulls back."""
from ars.base.sim.checkpoint.composer import ArrayProvider

# Backend modules whose state meaning this file pins (tests/unit/test_checkpoint_providers.py); the guard is identity():
# the robots, their channel names and world count, and the saved field set.
PINNED = frozenset({'ars.world.physics.control'})
FIELDS = ('start', 'goal', 'step', 'steps', 'q', 'v', 'speed', 'accel')


class ControlStackCheckpoint(ArrayProvider):
    """The ControlStack effect's interpolation and feed-forward arrays, per robot instance."""
    namespace = 'control_stack'
    version = 'ars.control-stack-checkpoint.v1'

    def __init__(self, stack):
        self.stack = stack

    def identity(self):
        return dict(fields=list(FIELDS),
                    robots={owner: [list(s.names), s.worlds] for owner, s in sorted(self.stack.groups.items())},
                    gravity=sorted(owner for owner, g in self.stack.gravity.items() if g is not None))

    def arrays(self):
        pairs = []
        for owner, setpoints in sorted(self.stack.groups.items()):
            pairs.extend((f'control_stack.{owner}.{name}', getattr(setpoints, '_' + name)) for name in FIELDS)
            if (gravity := self.stack.gravity.get(owner)) is not None:
                pairs.append((f'control_stack.{owner}.gravity', gravity.last))
        return pairs
