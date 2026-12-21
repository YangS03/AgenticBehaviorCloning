"""Cable-tie parameters: nominal values and randomised samples from spec.json, converted to SI.

Angles stay in degrees (the generated MJCF uses compiler angle="degree"); everything else is SI.
"""
import json
import math
from pathlib import Path

import numpy as np

SPEC = json.loads((Path(__file__).with_name('spec.json')).read_text(encoding='utf-8'))
_SCALE = {'mm': 1e-3, 'deg': 1.0, 'GPa': 1e9, 'kg/m3': 1.0, '1/m': 1.0, '1': 1.0, 'N*mm/rad': 1e-3}


def _si(name, value):
    return float(value) * _SCALE[SPEC['parameters'][name]['unit']]


def fixed(name):
    """A fixed value from spec.json (SI, mm converted)."""
    entry = SPEC['fixed'].get(name) or SPEC['regularisers'][name]
    value = entry['value']
    return value * 1e-3 if entry.get('unit') == 'mm' else value


def nominal():
    """The nominal tie, SI."""
    return {name: _si(name, entry['nominal']) for name, entry in SPEC['parameters'].items()}


def sample(rng, n=1, names=None):
    """n random ties: uniform (or log-uniform where dist='log') inside each range; names limits what is randomised."""
    out = []
    for _ in range(n):
        p = nominal()
        for name, entry in SPEC['parameters'].items():
            if names is not None and name not in names:
                continue
            lo, hi = entry['range']
            if entry.get('dist') == 'log':
                value = math.exp(rng.uniform(math.log(lo), math.log(hi)))
            else:
                value = rng.uniform(lo, hi)
            p[name] = _si(name, value)
        out.append(p)
    return out


def bending(p, length):
    """Hinge stiffnesses (N m/rad) of a segment of the given length: out-of-plane, in-plane (edge), twist."""
    w, t, e = p['strap_width'], p['strap_thickness'], p['youngs_modulus']
    shear = e / (2 * (1 + p['poisson_ratio']))
    torsion = (1 / 3) * (1 - 0.63 * t / w) * w * t ** 3  # thin rectangle, Roark
    return e * w * t ** 3 / 12 / length, e * t * w ** 3 / 12 / length, shear * torsion / length


def yield_deg(p, length):
    """Per-joint springyield (deg) for a segment: plastic flow starts above the yield curvature."""
    return math.degrees(p['yield_curvature'] * length)


def regulariser_armature(k, name):
    """Declared inertia regulariser: armature giving the joint the frequency fixed in spec.json."""
    return k / (2 * math.pi * fixed(name)) ** 2


def tie_mass(p):
    """Strap mass (kg), head excluded."""
    return p['density'] * p['strap_width'] * p['strap_thickness'] * p['strap_length']


def table(samples):
    """Min/median/max of every parameter over samples (SI), for reports."""
    return {k: [float(np.min(v)), float(np.median(v)), float(np.max(v))]
            for k, v in ((k, [s[k] for s in samples]) for k in samples[0])}
