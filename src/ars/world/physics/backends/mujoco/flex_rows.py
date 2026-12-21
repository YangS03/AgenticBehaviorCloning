"""Constraint-row support of MuJoCo-Warp models with non-interpolated flexes (scene cables), sized from the scene.

MuJoCo-Warp 4.1 keeps ``Model.max_efc_J_rownnz``, the most non-zeros one constraint Jacobian row may have, and sizes
the record buffers of its deterministic atomics from it (solver._update_gradient JT*D*J: njmax x support(support+1)/2
records per launch, plus a sort workspace for all of them). put_model computes it from the geom pairs, equalities,
limits and tendons, except that any flex makes it nv: "the flex contact estimate samples one cell of an interpolated
flex, so it is not a bound". With solver_options.deterministic on CUDA the buffers of every launch inside the captured
control step stay allocated as long as the CUDA graph lives (one set per substep), so a 25-segment cable (nv 84,
njmax 1602, 10 substeps) held 5.8 GB per compiled topology, and a cut or a cold restore builds a second topology while
the first is alive.

A non-interpolated flex (flex_interp 0; every ARS cable) is not sampled by cell: its contact rows span the bodies of
one element (or one vertex) plus the other side, its edge equalities two vertices, and put_model's own
_calculate_max_contact_nnz already bounds them element by element. bound_flex_rows() sets max_efc_J_rownnz to the
value put_model computes for models without flexes, with that flex contact bound included; it changes no kernel
launch width or reduction order (record buffers only), so results stay bit-identical. Interpolated flexes keep nv.
The upstream function is fingerprinted: a MuJoCo-Warp upgrade fails here loudly instead of being bounded blindly.
"""
import hashlib
import inspect

import numpy as np

SOURCE_SHA256 = '620c0025e7ede47a2fcdbdd55c71dbc7331dbbe678ebab12cb7228a9a4514226'   # mujoco_warp 4.1.0 io._max_efc_J_rownnz


def flex_row_bound(mj_model):
    """Most non-zeros of one constraint Jacobian row of ``mj_model`` (host MjModel), or None when it has no flex or an
    interpolated one (MuJoCo-Warp's nv then stands)."""
    from mujoco_warp._src import io
    digest = hashlib.sha256(inspect.getsource(io._max_efc_J_rownnz).encode()).hexdigest()
    if digest != SOURCE_SHA256:
        raise RuntimeError('mujoco_warp io._max_efc_J_rownnz changed (sha256 %s); re-verify the flex row bound of '
                           'ars.world.physics.backends.mujoco.flex_rows before using it' % digest)
    if not mj_model.nflex or np.any(np.asarray(mj_model.flex_interp) != 0):
        return None
    pairs = io._nxn_pairid_contact(mj_model)
    ancestors = io._body_isdofancestor(mj_model)
    rownnz = max([1, io._calculate_max_contact_nnz(mj_model, pairs, ancestors)]
                 + [nnz for _, nnz in io._efc_rownnz(mj_model)])
    if mj_model.ntendon:
        rownnz = max(rownnz, int(mj_model.ten_J_rownnz.max()))
    return int(min(rownnz, mj_model.nv))


def bound_flex_rows(solver):
    """Sets ``solver.mjw_model.max_efc_J_rownnz`` from flex_row_bound (CUDA SolverMuJoCo, before its first step);
    returns the value in effect."""
    model = solver.mjw_model
    bound = flex_row_bound(solver.mj_model)
    if bound is not None and bound < model.max_efc_J_rownnz:
        model.max_efc_J_rownnz = bound
    return int(model.max_efc_J_rownnz)
