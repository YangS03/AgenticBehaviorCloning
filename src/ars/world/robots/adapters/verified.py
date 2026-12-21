"""Recorded physics verification of robot packs, as a scene compile reads it: the step a part was verified at
(`part.json` `properties.verified_timestep_s`), a composed pack's verification report (`provenance.json`
`physics_verification`), the rule that merges several robots' options into one scene's, and the MuJoCo settings a
scene runs them with.

This module only reads what the composition tooling (`ars.world.robots.parts`) recorded. When a scene needs a robot
verified at other options than recorded, it calls the verifier named by DEFAULT_VERIFIER (loaded by name at that
point), or the one given by `verify=` / `register_verifier`; it never imports the tooling."""
import json
import math
from pathlib import Path

import numpy as np

from ars.base.contracts.scene.solver import DEFAULT_MUJOCO_OPTIONS

PROPERTY = 'verified_timestep_s'


def verified_timestep(part, name='part'):
    """The part's verified step in seconds; a part without one is refused."""
    field = part.get('properties', {}).get(PROPERTY)
    if field is None:
        raise ValueError(f'{name} has no verified physics timestep (part.json properties.{PROPERTY}); '
                         'measure it with `ars robots parts verify-timestep`')
    return float(field['value'])


OPTION_ORDER = {'integrator': ('Euler', 'implicitfast', 'implicit'), 'solver': ('PGS', 'CG', 'Newton'),
                'cone': ('pyramidal', 'elliptic')}
SMALLER_OPTIONS = ('timestep', 'tolerance', 'ls_tolerance', 'noslip_tolerance')


def demanding_option(key, a, b):
    """The more demanding of two values of one physics option: the later entry of OPTION_ORDER, the smaller of a
    step or tolerance (SMALLER_OPTIONS), else the larger number (iterations, impratio). Values keep their type; two
    values without that order (an unordered name, a vector) are incompatible."""
    if key in OPTION_ORDER:
        if a not in OPTION_ORDER[key] or b not in OPTION_ORDER[key]:
            raise ValueError(f'incompatible physics option {key}: {a}, {b}')
        return max(a, b, key=OPTION_ORDER[key].index)
    try:
        x, y = float(a), float(b)
    except (TypeError, ValueError):
        raise ValueError(f'incompatible physics option {key}: {a}, {b}') from None
    return (a if x <= y else b) if key in SMALLER_OPTIONS else (a if x >= y else b)


# A part that does not declare an option was validated with what an ARS scene uses for it: DEFAULT_MUJOCO_OPTIONS
# (elliptic cone, impratio 10) where ARS sets one, MuJoCo's default otherwise. Reading MuJoCo's impratio 1 here gave a
# composed robot a softer friction cone than its arm was validated with (xarm7 on agilex-bunker: 0.93 mm hold slip; 0 at 10).
SUPPORT_OPTIONS = dict(timestep=.002, integrator='Euler', solver='Newton', iterations=100, noslip_iterations=0, tolerance=1e-8,
                       ls_tolerance=.01, ls_iterations=50, **DEFAULT_MUJOCO_OPTIONS)
# Options a part carries only when its MJCF declares them; a part without one ran MuJoCo's default (merge_options).
OPTIONAL_OPTIONS = dict(noslip_tolerance=1e-6)


def merge_options(a, b, control_hz):
    value = lambda options, k: options.get(k, OPTIONAL_OPTIONS.get(k))
    selected = {k: value(a, k) if value(a, k) == value(b, k) else demanding_option(k, value(a, k), value(b, k))
                for k in [*a, *(k for k in b if k not in a)]}
    if selected['integrator'] not in ('Euler', 'implicitfast', 'RK4') or selected['solver'] not in ('Newton', 'CG'):
        raise ValueError('selected integrator or solver is unavailable in the scene worker')
    period = 1. / control_hz
    if math.isfinite(selected['timestep']):  # inf: only passive parts so far, no step to snap
        selected['timestep'] = period / (2 * math.ceil(period / (2 * selected['timestep']) - 1e-12))
    return selected


def support_timestep(pack):
    """The step a robot pack with a base is verified at: a composed pack's physics verification step (its merged
    step while that verification runs), else its part's `verified_timestep_s`. A pack's MJCF option is never read."""
    pack = Path(pack)
    sidecar = pack / 'provenance.json'
    provenance = json.loads(sidecar.read_bytes()) if sidecar.is_file() else {}
    if 'physics_verification' in provenance:
        return float(provenance['physics_verification']['options']['timestep'])
    merged = [edge['physics_options'] for edge in provenance.get('edges', []) if 'physics_options' in edge]
    if merged:
        return float(merged[-1]['timestep'])
    return verified_timestep(json.loads((pack / 'part.json').read_bytes()), pack.as_posix())


def verified_options(packs, control_hz):
    """(merged options, [(pack directory, provenance, options)]) of the packs whose provenance holds a physics
    verification, or (None, []) when none does; a failed verification refuses."""
    verified, assemblies = None, []
    for pack in packs:
        sidecar = Path(pack).parent / 'provenance.json'
        provenance = json.loads(sidecar.read_bytes()) if sidecar.is_file() else {}
        report = provenance.get('physics_verification')
        if report is None:
            continue
        if not report['passed']:
            raise ValueError(report['failure'])
        options = {**SUPPORT_OPTIONS, **report['options']}
        verified = merge_options(verified or options, options, control_hz)
        assemblies.append((sidecar.parent, provenance, options))
    return verified, assemblies


def scene_options(options, control_hz):
    """The same MuJoCo settings for the worker and the standalone checklist."""
    steps = round(1 / (control_hz * options['timestep']))
    if not np.isclose(steps * control_hz * options['timestep'], 1., rtol=1e-12, atol=0):
        raise ValueError('verified physics timestep does not divide the control period')
    return dict(substeps=steps, mujoco_integrator=options['integrator'].lower(),
                solver_iterations=options['iterations'], solver_options={
                    'constraint_solver': options['solver'].lower(), 'cone': options['cone'],
                    'impratio': options['impratio'], 'tolerance': options['tolerance'],
                    'noslip_iterations': options.get('noslip_iterations', 0), 'ls_tolerance': options['ls_tolerance'], 'ls_iterations': options['ls_iterations'],
                    **({'noslip_tolerance': options['noslip_tolerance']} if 'noslip_tolerance' in options else {})})


# The one plugin seam from the robots runtime into the composition tooling (INTERFACES.md): the verifier a scene
# compile calls when a robot runs at other options than it was verified at. It is named, not imported, and loaded by
# name only when such a recheck runs, so scene compile never loads the tooling otherwise.
DEFAULT_VERIFIER = 'ars.world.robots.parts.verification:recheck_scene'
_verifier = None


def register_verifier(verify):
    """Replace the default verifier (None restores it). verify(pack directory, provenance, options, control_hz, cache)
    raises when the robot fails at those options."""
    global _verifier
    _verifier = verify


def _registered():
    if _verifier is not None:
        return _verifier
    from importlib import import_module
    module, name = DEFAULT_VERIFIER.split(':')
    return getattr(import_module(module), name)


def scene_with_verified_options(config, cache=None, *, verify=None):
    """`config` with the MuJoCo options its composed robots were verified at. A robot verified at other options
    than the scene runs is verified again by `verify` (default: register_verifier's, else DEFAULT_VERIFIER)."""
    from dataclasses import replace
    from ars.base.contracts import solvers
    from ars.base.contracts.scene.config import SceneConfig
    from ars.base.contracts.scene.solver import SolverOptions

    verified, assemblies = verified_options([instance.pack for instance in config.model_robots], config.control_hz)
    if verified is None:
        return config
    explicit = getattr(config, '_explicit_physics', ())
    if config.solver != 'mujoco':
        raise ValueError('verified robot physics requires the MuJoCo solver')
    # The scene runs the coarsest step the robots allow, in an even substep count, finer only where the scene needs
    # more substeps (FBA coupling: >= 4). A finer step than verified is checked again below (the verifier).
    minimum = 4 if getattr(config, 'fba_coupling', None) else 2
    if round(1 / (config.control_hz * verified['timestep'])) < minimum:
        verified = {**verified, 'timestep': 1 / (config.control_hz * minimum)}
    settings = scene_options(verified, config.control_hz)
    if config.physics_step and config.physics_step.substeps != settings['substeps']:
        raise ValueError('scene physics_step conflicts with verified robot timestep')
    defaults = dict(mujoco_integrator=SceneConfig.mujoco_integrator, substeps=SceneConfig.substeps,
                    solver_iterations=solvers.primary(config).iterations)
    for key, default in defaults.items():
        given = key in explicit or getattr(config, key) != default
        if given and getattr(config, key) != settings[key]:
            raise ValueError(f'scene {key}={getattr(config, key)} conflicts with verified {settings[key]}')
    for key, val in settings['solver_options'].items():
        declared = getattr(config.solver_options, key, None)
        if declared is not None and declared != val:
            raise ValueError(f'scene solver_options.{key}={declared} conflicts with verified {val}')
    for pack, provenance, options in assemblies:
        if verified != options or config.control_hz != provenance['physics_verification'].get('control_hz', config.control_hz):
            (verify or _registered())(pack, provenance, verified, config.control_hz, cache)
    settings['solver'] = 'mujoco'
    settings['solver_options'] = replace(config.solver_options or SolverOptions(), **settings['solver_options'])
    return replace(config, **settings)
