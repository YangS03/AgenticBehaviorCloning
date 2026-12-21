"""3×3 layer clutch. Cubies are ordered lexicographically by solved (x,y,z)."""
from dataclasses import dataclass
from itertools import product
from math import pi

from ars.base.contracts.validate import identifier, number

SLOTS = tuple(p for p in product((-1, 0, 1), repeat=3) if any(p))
# Face normal, screen right and screen down, seen from outside.
FACES = (((0,0,1),(1,0,0),(0,-1,0)), ((1,0,0),(0,1,0),(0,0,-1)),
         ((0,-1,0),(1,0,0),(0,0,-1)), ((0,0,-1),(1,0,0),(0,1,0)),
         ((-1,0,0),(0,-1,0),(0,0,-1)), ((0,1,0),(-1,0,0),(0,0,-1)))
LETTERS = 'URFDLB'


@dataclass(frozen=True)
class LayerClutch:
    id: str
    cubies: tuple
    capture_angle: float
    detent_torque: float
    friction_torque: float
    damping: float
    core: str | None = None
    # Optional compliance; unset (None) keeps the rigid clutch (orthogonal layers locked exactly, instant capture).
    # play: rad. Backlash band of one blocked layer while another face turns: an orthogonal layer pushed past the dry
    # friction rotates up to +/-play (inelastic stop at the band edge) and seats with the turning layer. Speedcubes
    # show about 1-2 degrees (0.017-0.035 rad).
    play: float | None = None
    # switch_window: rad. Alignment tolerance for changing axes: a turning layer within switch_window of a detent
    # seats there when an orthogonal face is pushed harder than it (beyond the dry friction), and that face starts
    # turning in the same exchange (corner cutting). Below half a detent pitch; about 0.1-0.2 rad.
    switch_window: float | None = None
    # detent_stiffness: N*m/rad, detent_damping: N*m*s/rad. Soft detent: within capture_angle of a detent the layer
    # is pulled in by an implicit spring-damper instead of the instant capture. It seats when it approaches within the
    # dry friction rest band (friction_torque over the small-angle detent stiffness, at least 1e-3 rad), when friction
    # stops it inside the well, or when it crosses the detent. A real cube's detent: about 0.2-1 N*m/rad, damped near
    # critically (2*sqrt(stiffness * layer moment of inertia)).
    detent_stiffness: float | None = None
    detent_damping: float | None = None

    unlock_cone: float | None = None

    @property
    def unlock_angle(self):
        return self.capture_angle if self.unlock_cone is None else self.unlock_cone

    def __post_init__(self):
        identifier(self.id, 'layer clutch')
        object.__setattr__(self, 'cubies', tuple(self.cubies))
        if len(self.cubies) != 26 or len(set(self.cubies)) != 26:
            raise ValueError('layer clutch requires 26 distinct free cubies in solved slot order')
        for key in ('capture_angle', 'detent_torque', 'friction_torque', 'damping'):
            number(getattr(self, key), 'layer clutch ' + key, positive=True)
        if self.capture_angle >= pi/4:
            raise ValueError('capture_angle must be below half a detent pitch')
        for key in ('play', 'switch_window', 'detent_stiffness', 'detent_damping', 'unlock_cone'):
            if getattr(self, key) is not None:
                number(getattr(self, key), 'layer clutch ' + key, positive=True)
        if self.unlock_cone is not None and self.unlock_cone >= pi/2:
            raise ValueError('unlock_cone must be below pi/2 rad')
        if self.play is not None and self.play >= pi/16:
            raise ValueError('play is a backlash band and must be below pi/16 rad')
        if self.switch_window is not None and self.switch_window >= pi/4:
            raise ValueError('switch_window must be below half a detent pitch')
        if self.detent_damping is not None and self.detent_stiffness is None:
            raise ValueError('detent_damping requires detent_stiffness')

    def state_names(self):
        keys = ['solved', 'face', 'angle']
        keys += [f'cubie_{i}' for i in range(26)]
        keys += [f'{face}{i+1}' for face in LETTERS for i in range(9)]
        return [self.id + '.' + key for key in keys]
