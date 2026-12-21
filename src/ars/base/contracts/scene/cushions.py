"""Cushions, pillows and bolsters as scene softs: a short row ``{"kind": "cushion"|"pillow"|"bolster", "name",
"position", ...}`` expands into a SoftGrid row with a SoftShape, the fill's material (and plasticity) and a cover,
plus the FBA options the fill was validated with (for example, a 2 kg box on a cotton seat cushion sinks
11-13 cm and leaves a permanent dent; a pillow squeezed at the waist by a gripper; no penetration, checkpoints exact).

A row may override any SoftGrid field (``young``, ``poisson``, ``density``, ``cells``, ``plasticity`` object or
``false``, ``shape`` / ``cover`` objects) and gives ``fill`` (FILLS), ``size`` (DEFAULT_SIZES) and ``spacing``, the
largest horizontal lattice spacing in m (default SPACING; keep it at most a quarter of the smallest contact footprint,
e.g. 0.025 for a parallel-gripper pad). Rayleigh damping is scene-wide in FBA, so every cushion of a scene shares one
fill damping (fba_options refuses mixed fills unless the scene's fba gives rayleigh_alpha/beta itself)."""
import math

COTTON_PLASTICITY = dict(yield_strain=.08, hardening_ratio=.82, max_compaction=.4, densification=1.5,
                         densification_power=2., fluff_yield=.1, fluff_rate=.5, cycle_rate=24.)
# density kg/m^3, young Pa, poisson, Rayleigh alpha 1/s and beta s, plasticity (None: elastic, recovers fully).
FILLS = {
    'cotton': dict(density=24., young=1150., poisson=.02, rayleigh_alpha=3.5, rayleigh_beta=.012, plasticity=COTTON_PLASTICITY),
    'cotton_lumbar': dict(density=24., young=1300., poisson=.02, rayleigh_alpha=3.5, rayleigh_beta=.012,
                          plasticity=dict(COTTON_PLASTICITY, hardening_ratio=.72)),
    'memory_foam': dict(density=28., young=850., poisson=.08, rayleigh_alpha=3., rayleigh_beta=.35, plasticity=None),
    'latex': dict(density=45., young=1800., poisson=.25, rayleigh_alpha=2., rayleigh_beta=.08, plasticity=None),
}
DEFAULT_SIZES = {'cushion': (.48, .48, .18), 'pillow': (.24, .36, .135), 'bolster': (.5, .18, .18)}
SPACING = {'cushion': .035, 'pillow': .026, 'bolster': .035}  # largest horizontal lattice spacing, m
PARTICLE_RADIUS = .002  # 2-3 mm: the face contacts keep the surfaces apart, the radius only pads the particles
# FBA options of the validated cushion scenes: Neo-Hookean fill, face contacts against rigid faces (hard contact:
# no contact_stiffness), 10 nonsmooth-Newton linear iterations.
FBA_OPTIONS = dict(stretching_model='neohookean', friction=True, nsn_schur_mode='full', nsn_linear_iterations=10,
                   face_contacts=True, face_contact_gap=.02, face_contact_edge_radius=.0015)
SOFT_ITERATIONS = 15  # two-way coupling iterations per substep the cushion scenes need (the default is 10)
SOFT_FRICTION = .75
KINDS = tuple(DEFAULT_SIZES)


def is_cushion(row):
    return isinstance(row, dict) and row.get('kind') in KINDS


def expand(row):
    """The SoftGrid row (a dict) of one cushion row; raises ValueError on an unknown fill or field."""
    row = dict(row)
    kind = row.pop('kind')
    fill = row.pop('fill', 'cotton')
    if fill not in FILLS:
        raise ValueError(f'unknown cushion fill {fill!r}; fills are {", ".join(FILLS)}')
    size = tuple(float(v) for v in row.pop('size', DEFAULT_SIZES[kind]))
    spacing = float(row.pop('spacing', SPACING[kind]))
    if not 0. < spacing <= .04:
        raise ValueError('cushion spacing must be in (0, 0.04] m')
    material = FILLS[fill]
    if kind == 'bolster':  # a round cross-section needs as many cells across as up
        across = max(4, math.ceil(max(size[1], size[2]) / spacing))
        cells = (max(2, math.ceil(size[0] / spacing)), across, across)
    else:
        cells = (max(2, math.ceil(size[0] / spacing)), max(2, math.ceil(size[1] / spacing)), 3)
    plasticity = row.pop('plasticity', material['plasticity'])
    soft = dict(size=list(size), cells=list(cells), density=material['density'], young=material['young'],
                poisson=material['poisson'], stiffness_damping=0., particle_radius=PARTICLE_RADIUS,
                shape=dict(kind=kind), cover=dict(subdivisions=1, smoothing=.45))
    if plasticity:
        soft['plasticity'] = dict(plasticity)
    soft.update(row)
    soft['shape'] = dict(soft['shape'], kind=kind)
    return soft


def fba_options(rows, fba):
    """``fba`` (the scene's fba options) completed for the cushion rows: the validated defaults and the fill damping."""
    options = dict(fba or {})
    if len(rows) > 1:
        options.setdefault('particle_enable_self_contact', True)
    for key, value in FBA_OPTIONS.items():
        options.setdefault(key, value)
    fills = {row.get('fill', 'cotton') for row in rows}
    damping = {(FILLS[f]['rayleigh_alpha'], FILLS[f]['rayleigh_beta']) for f in fills if f in FILLS}
    if 'rayleigh_alpha' not in options and 'rayleigh_beta' not in options:
        if len(damping) > 1:
            raise ValueError('cushion fills ' + ', '.join(sorted(fills)) + ' need different Rayleigh damping, which is '
                             'scene-wide in FBA: use one fill or give fba rayleigh_alpha and rayleigh_beta')
        if damping:
            options['rayleigh_alpha'], options['rayleigh_beta'] = damping.pop()
    return options
