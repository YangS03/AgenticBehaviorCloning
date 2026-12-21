# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tiled Warp kernels of SolverFBA, launched with ``block_dim`` 128.

Warp builds a module once per launch ``block_dim``. These kernels live apart from :mod:`.kernels`, whose kernels run
at the default ``block_dim``, so their launches build only this small module rather than a second copy of
:mod:`.kernels` (50-80 s mid-run).
"""

import warp as wp

# Tile sizes for the dense GEMM used by ``compute_wi_tiled_kernel``.
# ``32 x 32 x 32`` with ``128`` threads per block was empirically fastest for
# k ~ 1200 contacted DOFs among N ~ 7000 particles on an RTX 5090 in fp64.
_WI_TILE_M = wp.constant(32)
_WI_TILE_N = wp.constant(32)
_WI_TILE_K = wp.constant(32)
_WI_TILE_THREADS = 128


@wp.kernel
def compute_wi_tiled_kernel(
    S_iso_scaled: wp.array2d[wp.float64],
    Wi: wp.array2d[wp.float64],
    N_pad: int,
):
    """Compute ``Wi = X^T · X`` via blocked dense GEMM where ``X = sqrt(D_inv) · S_iso``.

    A dense blocked matrix-matrix multiply instead of an O(k² · nnz_col) sparse
    column intersection. For k≈1200, N≈7000 and a mean S column
    nnz ≈ 1700 (``S`` columns ~24% dense), the densified GEMM is
    >3x faster than the sparse intersection because the inner loop becomes a
    streamed tile-mma instead of a per-(a,b) gather over ~1700 indirected
    fp64 reads.

    Computes the *full* ``(k x k)`` ``Wi`` matrix (not just the upper triangle),
    so ``compose_W_from_wi_kernel`` can index it symmetrically without a
    follow-up mirror pass.

    Launched with ``wp.launch_tiled`` over a ``(k_pad/TILE_M, k_pad/TILE_N)``
    grid; one CUDA block per output tile, ``_WI_TILE_THREADS`` threads per
    block.

    Args:
        S_iso_scaled: Dense densified S-columns buffer of shape
            ``(N_pad, k_pad)``, float64. ``S_iso_scaled[i, a] =
            sqrt(D_inv[i]) * S[i, isodof_perm[a]]``. Padding (``i >= N``,
            ``a >= k``) must be zero.
        Wi: Output dense Schur factor block of shape ``(k_pad, k_pad)``,
            float64.  Both upper and lower triangles are written.
        N_pad: Padded row count of ``S_iso_scaled``; must be a multiple of
            ``_WI_TILE_K``.
    """
    tile_i, tile_j = wp.tid()
    acc = wp.tile_zeros(shape=(_WI_TILE_M, _WI_TILE_N), dtype=wp.float64)
    for k_tile in range(0, N_pad, _WI_TILE_K):
        a = wp.tile_load(S_iso_scaled, shape=(_WI_TILE_K, _WI_TILE_M), offset=(k_tile, tile_i * _WI_TILE_M))
        b = wp.tile_load(S_iso_scaled, shape=(_WI_TILE_K, _WI_TILE_N), offset=(k_tile, tile_j * _WI_TILE_N))
        a_T = wp.tile_transpose(a)
        wp.tile_matmul(a_T, b, acc)
    wp.tile_store(Wi, acc, offset=(tile_i * _WI_TILE_M, tile_j * _WI_TILE_N))


# Tile width for the NSN matvec kernels below.  ``128`` matches the PCR
# matvec tile size (see ``nsn_pcr_solver.py``): the NSN n_rows is the same
# Schur dimension, and an fp64 sweep on an RTX 5090 found the same sweet
# spot at n_rows ~ 600..1500.
_NSN_MATVEC_TILE_K = wp.constant(128)
_NSN_MATVEC_BLOCK_DIM = 128


@wp.kernel
def compute_penetration_kernel(
    r: wp.array[wp.float64],
    W: wp.array2d[wp.float64],
    omega: wp.array[wp.float64],
    lam: wp.array[wp.float64],
    n_rows: wp.int32,
    n_rows_pad: wp.int32,
    dt: wp.float64,
    penetration: wp.array[wp.float64],
):
    """Compute ``penetration = -r + dt² · W · (ω · λ)``.

    The expression of the host reference's FB-Newton loop:
    ``penetration = -r + (dt*dt) * (W @ (omega * lam))``.

    Block-per-row tiled reduction: each block computes one ``penetration[i]``
    cooperatively by accumulating ``TILE_K``-wide strips of
    ``W[i, j] * omega[j] * lam[j]`` and reducing with ``wp.tile_sum``.
    Launched via :func:`wp.launch_tiled` with ``dim=n_rows`` and
    ``block_dim=_NSN_MATVEC_BLOCK_DIM``, about 4-5x faster than a thread per
    row at n_rows ~ 600..1500 on an RTX 5090 in fp64.

    Args:
        r: Contact residual (fp64), shape ``[n_rows]``.
        W: Schur complement, shape ``[n_rows, n_rows]``.
        omega: FB row weights, shape ``[n_rows]``.
        lam: Current lambda, shape ``[n_rows]``.
        n_rows: Active row count (``M`` frictionless, ``3M`` frictional).
        n_rows_pad: ``ceil(n_rows / TILE_K) * TILE_K``. The K loop runs up
            to this so the partial last tile reduces through the same
            ``tile_sum`` path; bounds-checked ``tile_load`` zero-pads OOB.
        dt: Timestep.
        penetration: Output penetration, shape ``[n_rows]``.
    """
    i = wp.tid()
    wol = wp.float64(0.0)
    for k_tile in range(0, n_rows_pad, _NSN_MATVEC_TILE_K):
        w_row = wp.tile_load(W[i], shape=(_NSN_MATVEC_TILE_K,), offset=(k_tile,))
        o_tile = wp.tile_load(omega, shape=(_NSN_MATVEC_TILE_K,), offset=(k_tile,))
        l_tile = wp.tile_load(lam, shape=(_NSN_MATVEC_TILE_K,), offset=(k_tile,))
        ol = wp.tile_map(wp.mul, o_tile, l_tile)
        prod = wp.tile_map(wp.mul, w_row, ol)
        s = wp.tile_sum(prod)
        # ``tile_extract`` broadcasts the (1,) reduction to every thread in
        # the block; folding into a scalar accumulator keeps the cross-iter
        # state out of shared memory (re-assigning a shared tile broke the
        # register-vs-shared promotion of Warp 1.14).
        wol = wol + wp.tile_extract(s, 0)
    # All threads in the block write the same value. CUDA coalesces
    # identical writes (equivalent to a single thread emit).
    penetration[i] = -r[i] + dt * dt * wol


@wp.kernel
def compute_nsn_rhs_kernel(
    h: wp.array[wp.float64],
    omega: wp.array[wp.float64],
    pene0: wp.array[wp.float64],
    r: wp.array[wp.float64],
    W: wp.array2d[wp.float64],
    lam: wp.array[wp.float64],
    n_rows: wp.int32,
    n_rows_pad: wp.int32,
    dt: wp.float64,
    rhs: wp.array[wp.float64],
):
    """Compute the NSN inner right-hand side ``rhs = (1/dt²) · (h - ω · J·x_corrected)``.

    The expressions of the host reference:

        J_x = (pene0 - r) + (dt*dt) * (W @ (omega * lam))
        rhs = (1.0 / (dt*dt)) * (h - omega * J_x)

    Block-per-row tiled reduction (see :func:`compute_penetration_kernel`)
    for the ``W @ (omega · lam)`` matvec.  The two expressions stay fused in
    a single kernel so we avoid materialising ``J_x`` to a scratch buffer.

    Args:
        h: Per-row Schur RHS contribution, shape ``[n_rows]``.
        omega: Per-row FB weighting, shape ``[n_rows]``.
        pene0: Per-row anchor projection, shape ``[n_rows]``.
        r: Contact residual, shape ``[n_rows]``.
        W: Schur complement, shape ``[n_rows, n_rows]``.
        lam: Current lambda, shape ``[n_rows]``.
        n_rows: Active row count.
        n_rows_pad: ``ceil(n_rows / TILE_K) * TILE_K``. See
            :func:`compute_penetration_kernel`.
        dt: Timestep.
        rhs: Output NSN RHS, shape ``[n_rows]``.
    """
    i = wp.tid()
    wol = wp.float64(0.0)
    for k_tile in range(0, n_rows_pad, _NSN_MATVEC_TILE_K):
        w_row = wp.tile_load(W[i], shape=(_NSN_MATVEC_TILE_K,), offset=(k_tile,))
        o_tile = wp.tile_load(omega, shape=(_NSN_MATVEC_TILE_K,), offset=(k_tile,))
        l_tile = wp.tile_load(lam, shape=(_NSN_MATVEC_TILE_K,), offset=(k_tile,))
        ol = wp.tile_map(wp.mul, o_tile, l_tile)
        prod = wp.tile_map(wp.mul, w_row, ol)
        s = wp.tile_sum(prod)
        wol = wol + wp.tile_extract(s, 0)
    j_x = (pene0[i] - r[i]) + dt * dt * wol
    rhs[i] = (wp.float64(1.0) / (dt * dt)) * (h[i] - omega[i] * j_x)
