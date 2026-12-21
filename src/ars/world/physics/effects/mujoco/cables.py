"""MuJoCo constants of scene cables (base.contracts.scene.cables), applied to the flexes Newton builds from them.

world.physics.core.builders.cable adds each cable as Newton particles and springs with a newton.solvers.mujoco.add_flex row
(young, damping, radius, friction, edge-length equality). Newton creates the flex and its edge-length equality with
MuJoCo's default 0.02 s time constant, which let a 0.6 m cable hanging over a table edge stretch 2.2 %. cables(base)
sets the time constants of MuJoCo's cable recipe (doc/skills/deformables/SKILL.md 3.1 of the mujoco package: edge
equality solref 0.003 1, solimp 0.99 0.999 0.001) and a stiffer flex contact, so a cable rests on a table instead of
sinking into it. The discrete integrator (which cables require) does not clamp these time constants to two timesteps.
"""
from ars.world.physics.backends.mujoco.extension import SpecMutator
from ars.world.physics.effects.mujoco.pins import PINS

EDGE_SOLREF = (.003, 1.)
EDGE_SOLIMP = (.99, .999, .001, .5, 2.)
CONTACT_SOLREF = (.004, 1.)
CONTACT_SOLIMP = (.95, .99, .001, .5, 2.)


def cables(base):
    """base (a SolverMuJoCo class) for a model with scene cables."""

    class Cables(base):
        def _init_flexes(self, model, spec, shape_mapping, particles):
            import mujoco
            bodies = super()._init_flexes(model, spec, shape_mapping, particles)
            for flex in spec.flexes:
                flex.solref, flex.solimp = CONTACT_SOLREF, CONTACT_SOLIMP
            for equality in spec.equalities:
                if equality.type == mujoco.mjtEq.mjEQ_FLEX:
                    equality.solref, equality.solimp = EDGE_SOLREF, EDGE_SOLIMP
            return bodies

    Cables.__name__ = Cables.__qualname__ = f'Cables{base.__name__}'
    # The wrapper adds no solver state (only the flex constants at build); MuJoCo checkpoints pin it with its base.
    Cables.ars_checkpoint_pin = PINS['cables']
    Cables.ars_compact_sleep = False   # sleep.capture: no compact awake solve with scene cables
    return Cables


SPEC_MUTATOR = SpecMutator('cables', lambda model, config: bool(config.cables), lambda base, model, config: cables(base))
