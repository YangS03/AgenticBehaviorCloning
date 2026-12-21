"""Dip, lift clear of the bath, compress in thirds, then let the top spring back."""
from ars.base.contracts.physics.effects import effect

DIP = [('Dry', (), 0, 8), ('Dip', ('bottom','top'), -.041, 22),
       ('Soak', (), 0, 8), ('Lift', ('bottom','top'), .041, 22), ('Wet', (), 0, 6)]
SQUEEZE = [('Squeeze 1', ('top',), -.004, 10), ('Squeeze 2', ('top',), -.004, 10),
           ('Squeeze 3', ('top',), -.004, 10), ('Hold', (), 0, 4), ('Rebound', (), 0, 25)]


def pin(execution):
    pins = effect(execution, 'particle_constraints')
    for name in ('bottom','top'):
        pins.pin('sponge', name, (execution.state_0,execution.state_1))


def advance(execution, stages):
    pins = effect(execution, 'particle_constraints')
    for label, moving, dz, steps in stages:
        if label == 'Rebound':
            pins.release('sponge', 'top', (execution.state_0,execution.state_1))
        for name in moving:
            pose = pins.describe('sponge', name)['pose']
            pins.move('sponge', name, [pose[0],pose[1],pose[2]+dz], pose[3:], steps, execution.config.substeps)
        for step in range(steps):
            execution.step()
            yield label, step == steps-1
