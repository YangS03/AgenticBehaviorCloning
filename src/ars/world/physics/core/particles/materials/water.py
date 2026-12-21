"""Water, the PBF liquid material."""
from .kind import MaterialKind

WATER = MaterialKind(
    name="water", phase="liquid", solver="pbf", density=1000., spacing_m=.0025,
    params=dict(iterations=8, eps=100., xsph=.01, friction=0., h_ratio=2.),
    color=(.55, .70, .85),
    limits=("PBF water has fixed viscosity",
            "rigid bodies push the liquid; it pushes back (weight, wall pressure) only with particle_options.coupling "
            "two_way, within the contact substep; one-way by default",
            "walls thinner than 2 particle spacings need more substeps (the compile chooses them and reports the cost)"),
    calibration="tests/integration/test_particles_pbf.py")
