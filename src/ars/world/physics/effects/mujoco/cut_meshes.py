"""Use MuJoCo's compiled asset cache across cutting topologies (scenes with cuttables)."""

from functools import cache
from hashlib import sha256
from types import SimpleNamespace

import mujoco
import numpy as np

from ars.world.physics.backends.mujoco.extension import SpecMutator
from ars.world.physics.effects.mujoco.pins import PINS


class _Spec(mujoco.MjSpec):
    def add_mesh(self, *, uservert, userface, **options):
        # Newton exports inline arrays, which bypass MuJoCo's cache. The same
        # float32 vertices and int32 faces in a virtual MSH need no filesystem.
        vertices = np.asarray(uservert, dtype=np.float32)
        faces = np.asarray(userface, dtype=np.int32)
        header = np.array([vertices.size // 3, 0, 0, faces.size // 3], dtype=np.int32)
        data = header.tobytes() + vertices.tobytes() + faces.tobytes()
        path = f"{sha256(data).hexdigest()}-{options['maxhullvert']}.msh"
        self.assets[path] = data
        return super().add_mesh(file=path, **options)


@cache
def cutting_solver(base):
    """Scope the spec factory to this solver, including plastic and adhesion variants."""
    class SolverMuJoCo(base):
        ars_checkpoint_pin = PINS['cut_meshes']   # the MuJoCo checkpoint pins this source (backends/mujoco/extension.py)

        @classmethod
        def import_mujoco(cls):
            mj, warp = super().import_mujoco()
            return SimpleNamespace(**dict(vars(mj), MjSpec=_Spec)), warp

    return SolverMuJoCo


def warm_splits(rigid):
    """Preload MuJoCo-Warp 4.1's sparse Jacobian and blocked Newton kernels through quartering."""
    from mujoco_warp._src import derivative, forward, solver, support, types

    m = rigid.mjw_model
    if not m.is_sparse or m.nv <= types.H_ONE_TILE_MAX:
        return
    device = rigid.model.device
    atomic = bool(m.opt.deterministic & types.DeterminismType.ATOMICS)
    tile = types.TILE_SIZE_JTDAJ_DENSE
    for nv in range(m.nv + 6, m.nv + 19, 6):
        if atomic:
            support._apply_ft_scatter(nv, True).module.load(device)
            if m.nactuator:
                forward._qfrc_actuator(nv, True).module.load(device)
                # Each added free root contributes a 6x6 lower triangular mass block.
                size = m.nM + 21 * ((nv - m.nv) // 6)
                derivative._qderiv_actuator_passive_actuation_sparse(size, True).module.load(device)
        for subtract in (True, False):
            solver._mul_jac_vec_kernel(True, nv, nv, False, subtract, atomic).module.load(device)
        if m.opt.solver == types.SolverType.NEWTON and nv <= solver._SPARSE_BLOCK_CHOLESKY_DIM:
            padded = (nv // tile + 1) * tile
            kernel = solver._update_gradient_cholesky_blocked(tile, padded, nv, False)
            kernel.module.load(device, block_dim=m.block_dim.update_gradient_cholesky_blocked)


# SpecMutator (backends/mujoco/extension.py): applied last, over the solver class the other mutators built.
SPEC_MUTATOR = SpecMutator('cut_meshes', lambda model, config: bool(config.cuttables),
                           lambda base, model, config: cutting_solver(base))
