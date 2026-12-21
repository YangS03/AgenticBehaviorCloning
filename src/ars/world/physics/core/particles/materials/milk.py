"""Steamed milk, an opaque PBF liquid material for pouring and 2D surface-fluid layers."""
from .kind import MaterialKind

MILK = MaterialKind(
    name="milk", phase="liquid", solver="pbf", density=1030., spacing_m=.003,
    params=dict(iterations=8, eps=100., xsph=.02, friction=.02, h_ratio=2.),
    color=(.945, .910, .845),
    limits=("opaque PBF liquid with gentle XSPH smoothing; microfoam surface transport runs on the 2D surface_fluids layer",
            "rigid bodies push the liquid; two_way coupling returns both PBF impulses and absorbed surface-layer weight",
            "walls thinner than 2 particle spacings need more substeps (the compile chooses them and reports the cost)"),
    calibration="tests/integration/test_surface_fluid.py")
