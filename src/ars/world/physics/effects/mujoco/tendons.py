"""MuJoCo 4.1 spatial tendons that MuJoCo-Warp 4.1.0 does not run as MuJoCo C does: spools and damped cables.

Spool: ``<geom geom="drum" turns="N"/>`` in a spatial tendon winds it on a drum by the hinge angle (mjWRAP_SPOOL).
Newton 1.9 reads that element as a plain cylinder wrap and drops ``turns``. robots.adapters.newton therefore stores the
authored turns in Newton's ``mujoco:tendon_wrap_prm`` of that geom wrap entry (Newton reads that field for pulleys
only), and spools(base) builds the tendon with mjsWrap.turns, so MuJoCo C compiles and steps the spool as authored.
MuJoCo-Warp has no spool wrap (put_model raises NotImplementedError). On the CPU Newton still builds a MuJoCo-Warp model
for its parameter kernels; spools(base) hands put_model a copy in which each spool is the drum's cylinder wrap, which
MuJoCo C never reads.

Cable: a spatial tendon with springlength "0 L", L > 0. MuJoCo C 4.1 combines its spring and damper into a pull-only
tension (zero when slack, never pushing); MuJoCo-Warp 4.1.0 still applies the damper at every length (a slack cable
drags its load). Undamped cables agree on both.

native.make_solver refuses both on cuda (UnsupportedPhysics ``tendon_spool_cuda``, ``damped_cable_cuda``).
"""
import copy

import numpy as np

from ars.world.physics.backends.mujoco.extension import SpecMutator


def turns(model):
    """{Newton shape index of the drum: turns} for every spool wrap in model; {} without spools."""
    attributes = getattr(model, 'mujoco', None)
    types = getattr(attributes, 'tendon_wrap_type', None)
    if types is None or len(types) == 0:
        return {}
    rows = zip(types.numpy(), attributes.tendon_wrap_shape.numpy(), attributes.tendon_wrap_prm.numpy())
    spools = {}
    for kind, shape, value in rows:
        if kind == 1 and value != 0:   # Newton wrap type 1: geom
            if spools.setdefault(int(shape), float(value)) != float(value):
                raise ValueError(f'shape {int(shape)} is the drum of spools with different turns')
    return spools


def damped_cables(mj_model):
    """Names of the damped cables in a compiled MuJoCo model (see module docstring)."""
    import mujoco
    spatial = [t for t in range(mj_model.ntendon) if any(
        mj_model.wrap_type[k] != mujoco.mjtWrap.mjWRAP_JOINT
        for k in range(mj_model.tendon_adr[t], mj_model.tendon_adr[t] + mj_model.tendon_num[t]))]
    return [mj_model.tendon(t).name for t in spatial if mj_model.tendon_lengthspring[t][0] == 0
            and mj_model.tendon_lengthspring[t][1] > 0 and mj_model.tendon_damping[t] != 0]


def spools(base):
    """base (a SolverMuJoCo class) for a model with spool wraps on the CPU."""

    class Spools(base):
        @classmethod
        def import_mujoco(cls):
            mujoco, mujoco_warp = super().import_mujoco()
            return mujoco, _CylinderPut(mujoco, mujoco_warp)

        def _init_tendons(self, model, spec, joint_mapping, shape_mapping, site_mapping, template_world):
            drums = {shape_mapping[shape]: value for shape, value in turns(model).items() if shape in shape_mapping}
            return super()._init_tendons(model, _Spec(spec, drums), joint_mapping, shape_mapping, site_mapping,
                                         template_world)

    Spools.__name__ = Spools.__qualname__ = f'Spools{base.__name__}'
    return Spools


class _Spec:
    """The MjSpec Newton adds tendons to; a geom wrap on a drum gets its turns."""

    def __init__(self, spec, drums):
        self._spec, self._drums = spec, drums

    def __getattr__(self, name):
        return getattr(self._spec, name)

    def add_tendon(self, *args, **options):
        return _Tendon(self._spec.add_tendon(*args, **options), self._drums)


class _Tendon:
    def __init__(self, tendon, drums):
        object.__setattr__(self, '_tendon', tendon)
        object.__setattr__(self, '_drums', drums)

    def __getattr__(self, name):
        return getattr(self._tendon, name)

    def __setattr__(self, name, value):
        setattr(self._tendon, name, value)

    def wrap_geom(self, geom, *args):
        wrap = self._tendon.wrap_geom(geom, *args)
        if geom in self._drums:
            wrap.turns = self._drums[geom]
        return wrap


class _CylinderPut:
    """mujoco_warp with put_model taking spools as the drum's cylinder wrap (see module docstring)."""

    def __init__(self, mujoco, mujoco_warp):
        self._mujoco, self._mujoco_warp = mujoco, mujoco_warp

    def __getattr__(self, name):
        return getattr(self._mujoco_warp, name)

    def put_model(self, mj_model, *args, **options):
        spool = mj_model.wrap_type == self._mujoco.mjtWrap.mjWRAP_SPOOL
        if np.any(spool):
            mj_model = copy.copy(mj_model)
            mj_model.wrap_type[spool] = self._mujoco.mjtWrap.mjWRAP_CYLINDER
            mj_model.wrap_prm[spool] = -1   # no side site
        return self._mujoco_warp.put_model(mj_model, *args, **options)


def _spool_solver(base, model, config):
    if model.device.is_cuda:
        from ars.base.contracts.physics.seam import UnsupportedPhysics
        raise UnsupportedPhysics(['tendon_spool_cuda'])   # MuJoCo-Warp 4.1 has no spool wrap
    return spools(base)


SPEC_MUTATOR = SpecMutator('spools', lambda model, config: bool(turns(model)), _spool_solver)
