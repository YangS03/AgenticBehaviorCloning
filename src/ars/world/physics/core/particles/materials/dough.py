"""Dough / modelling clay: an elasto-viscoplastic soft solid on Newton's implicit MPM (experimental)."""
from .kind import MaterialKind

# Firm dough or plasticine: 200 kPa Young's modulus, 2 kPa von Mises yield stress (a 2 x 2 cm press yields under
# ~1 N), no internal friction, compaction and tension effectively off (1 GPa cap, 100 kPa tensile limit).
# Up to 500 rheology iterations (the solve stops at Newton's 1e-4 tolerance, so a resting block takes ~6): a
# blade or plate driving plastic flow needs hundreds, and a solve cut off at 50 left a stress error whose effect
# grew with the step length (press force 0.5 N at 240 Hz, 0.9 N at 480 Hz, 1.0 N at 960 Hz, against 1.1 N with
# 500; tests/integration/test_mpm_coupling_dt.py).
DOUGH = MaterialKind(
    name="dough", phase="plastic", solver="mpm", density=1200., spacing_m=.0025,
    params=dict(young_modulus=2.e5, poisson_ratio=.3, yield_stress=2.e3, viscosity=0., friction=0.,
                yield_pressure=1.e9, tensile_yield_ratio=1.e-4, voxel_ratio=2., iterations=500,
                carry_residual_strain="none"),
    color=(.93, .82, .62),
    limits=("experimental: one plastic material (dough), von Mises yield without hardening, on Newton implicit MPM",
            "rigid bodies press the dough; it pushes back only with particle_options.coupling two_way, which is not "
            "validated for dough",
            "single world, eager (no CUDA graph); checkpoints are not validated for dough"),
    calibration="tests/integration/test_soft_plasticity.py")
