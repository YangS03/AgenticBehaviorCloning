"""Paper-like libuipc shells (contracts.scene.cloth_uipc): plastic hinge bending, pre-scored creases and the paper,
cardstock and foil presets."""
from dataclasses import dataclass, fields

from ars.base.contracts.validate import number, object_fields, vector

PLASTIC_MODES = ('strain', 'stress')


@dataclass(frozen=True)
class PlasticBending:
    """Plastic hinge bending for libuipc shells (StrainPlasticDiscreteShellBending or StressPlasticDiscreteShellBending).

    mode='strain' (default): updates edge rest angle when |theta - theta_bar| > yield_angle [rad], decoupled from kappa
    and valley/mountain-symmetric. mode='stress': yields when generalized bending moment exceeds yield_stress."""
    yield_angle: float = .13
    hardening: float = 0.
    mode: str = 'strain'
    yield_stress: float | None = None

    def __post_init__(self):
        if self.mode not in PLASTIC_MODES:
            raise ValueError(f'plastic_bending mode: one of {PLASTIC_MODES}')
        number(self.hardening, 'plastic_bending hardening', nonnegative=True)
        if self.mode == 'strain':
            number(self.yield_angle, 'plastic_bending yield_angle', positive=True)
            if self.yield_stress is not None:
                raise ValueError('plastic_bending yield_stress is only valid for mode="stress"')
        else:
            if self.yield_stress is None:
                raise ValueError('plastic_bending mode="stress" requires yield_stress')
            number(self.yield_stress, 'plastic_bending yield_stress', positive=True)
            number(self.yield_angle, 'plastic_bending yield_angle', nonnegative=True)

    @classmethod
    def from_dict(cls, data):
        object_fields(data, (f.name for f in fields(cls)), 'plastic_bending')
        return cls(**data)


@dataclass(frozen=True)
class ScoredCrease:
    """Pre-scored crease line in local rest XY [m]: softens bending and/or lowers yield_angle along start -> end."""
    start: tuple
    end: tuple
    width: float = .01
    yield_angle: float | None = None
    stiffness_scale: float = .5

    def __post_init__(self):
        object.__setattr__(self, 'start', vector(self.start, 2, 'crease start'))
        object.__setattr__(self, 'end', vector(self.end, 2, 'crease end'))
        dx, dy = self.end[0] - self.start[0], self.end[1] - self.start[1]
        if dx * dx + dy * dy <= 1e-12:
            raise ValueError('crease start and end must be distinct points')
        number(self.width, 'crease width', positive=True)
        number(self.stiffness_scale, 'crease stiffness_scale', positive=True)
        if self.yield_angle is not None:
            number(self.yield_angle, 'crease yield_angle', positive=True)

    @classmethod
    def from_dict(cls, data):
        object_fields(data, (f.name for f in fields(cls)), 'scored crease')
        return cls(**data)


def paper_material(gsm: float = 80.) -> dict:
    """Paper parameters for areal weight `gsm` [g/m^2] (ISO 2493 / libuipc alternating-grid D_eff ~= 3.73*k_b)."""
    number(gsm, 'gsm', positive=True)
    ratio = float(gsm) / 80.
    return dict(
        areal_density=float(gsm) / 1000.,
        stretch_stiffness=20000. * ratio,
        poisson=.3,
        shear_young=5.0e6 * ratio,
        bending=1.2e-4 * (ratio ** 2.5),
        thickness=min(.0008, max(.0003, .0004 * (ratio ** .35))),
        triangulation='alternating',
        plastic_bending=PlasticBending(yield_angle=.04, hardening=0., mode='strain'),
    )


PAPER_PRESETS = {
    'paper': paper_material(80.),
    'paper_80gsm': paper_material(80.),
    'paper_90gsm': paper_material(90.),
    'cardstock': dict(
        areal_density=.22, stretch_stiffness=55000., poisson=.3, shear_young=1.3e7, bending=1.35e-3, thickness=.0005,
        triangulation='alternating', plastic_bending=PlasticBending(yield_angle=.16, hardening=.02, mode='strain'),
    ),
    'foil': dict(
        areal_density=.07, stretch_stiffness=25000., poisson=.33, shear_young=6.0e6, bending=3.0e-5, thickness=.0004,
        triangulation='alternating', plastic_bending=PlasticBending(yield_angle=.05, hardening=0., mode='strain'),
    ),
}
