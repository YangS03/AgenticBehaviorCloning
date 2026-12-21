"""Soft-finger contact on existing hand collision surfaces.

The declared collision surface is the outside of the pad: contact starts there (margin 0). The soft layer lies inside
it and only sets how the contact stiffens with penetration, from the layer stiffness at the surface to a nearly rigid
core at the layer thickness.
"""
from math import pi, sqrt
from xml.etree.ElementTree import SubElement

from ars.world.assets.mjcf.surface import pad_geoms, pad_shape

# MuJoCo contact stiffness scales with the effective mass of the two bodies; the pads are calibrated for 50 g.
REFERENCE_MASS_KG = .05
# Two 2 ms steps, the shortest contact time MuJoCo resolves at that step. At longer steps MuJoCo itself raises it.
TIMECONST_S = .004
# The upper surface value bounds the stiffness at what TIMECONST_S resolves (about 58 kN/m); harder materials share it.
SURFACE_IMPEDANCE_MAX = .95
CORE_IMPEDANCE = .99


def youngs_modulus_pa(region):
    """Young's modulus of the pad material: given, or from Shore A hardness S by Gent (1958):
    E [MPa] = 0.0981 (56 + 7.62336 S) / (0.137505 (254 - 2.54 S))."""
    if 'modulus_pa' in region:
        return region['modulus_pa']
    s = region['shore_a']
    return 1e6 * .0981 * (56 + 7.62336 * s) / (.137505 * (254 - 2.54 * s))


def layer_stiffness(region, radius):
    """Normal stiffness E A / h (N/m) of the layer under the declared contact disk."""
    return youngs_modulus_pa(region) * pi * radius**2 / region['thickness_m']


def surface_impedance(stiffness):
    """Impedance d at which a static MuJoCo contact has this stiffness: K = m d^2 / ((1 - d) (CORE TIMECONST)^2)."""
    x = stiffness * (CORE_IMPEDANCE * TIMECONST_S)**2 / REFERENCE_MASS_KG
    return min((sqrt(x * x + 4 * x) - x) / 2, SURFACE_IMPEDANCE_MAX)


def apply_pads(root, model, pads):
    radius = pads['radius_m']
    for body, geom, gid, region, name in list(pad_geoms(root, model, pads)):
        if name:
            layer = body.find(f"geom[@name='{name}']")
            geom = SubElement(body, 'geom', pad_shape(body, region['surface'])) if layer is None else layer
            geom.attrib.update(name=name, mass='0', group='3', contype=str(model.geom_contype[gid]),
                               conaffinity=str(model.geom_conaffinity[gid]))
        mu = model.geom_friction[gid, 0]
        # Integral of Coulomb traction over a uniformly loaded disk.
        spin = (2 / 3) * mu * radius
        surface = surface_impedance(layer_stiffness(region, radius))
        geom.attrib.update(condim='6', priority='1', margin='0', solref=f'{TIMECONST_S} 1',
                           solimp=f'{surface:.4g} {CORE_IMPEDANCE} {region["thickness_m"]}',
                           friction=f'{mu:.9g} {spin:.9g} {pads["rolling_length_m"]:.9g}')
