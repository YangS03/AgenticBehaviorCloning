"""Interpolate positive material coefficients in log space across the melting interval."""
import warp as wp


@wp.kernel
def update(temperature: wp.array(dtype=wp.float64), start: int, interval: wp.vec2, cold: wp.vec3, melted: wp.vec3,
           modulus: wp.array(dtype=float), poisson: wp.array(dtype=float), strength: wp.array(dtype=float),
           viscosity: wp.array(dtype=float)):
    i = start + wp.tid()
    celsius = wp.float32(temperature[i] - wp.float64(273.15))
    u = wp.clamp((celsius-interval[0])/(interval[1]-interval[0]), 0., 1.)
    u = u*u*(3.-2.*u)
    shear = cold[0]*wp.pow(melted[0]/cold[0], u)
    # Retain the cold bulk modulus as the fat crystal network loses shear stiffness.
    bulk = (2.8/0.6)*cold[0]
    modulus[i] = 9.*bulk*shear/(3.*bulk+shear)
    poisson[i] = (3.*bulk-2.*shear)/(6.*bulk+2.*shear)
    strength[i] = cold[1]*wp.pow(melted[1]/cold[1], u)
    viscosity[i] = cold[2]*wp.pow(melted[2]/cold[2], u)
