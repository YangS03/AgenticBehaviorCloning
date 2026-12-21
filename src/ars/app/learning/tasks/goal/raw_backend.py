# SPDX-License-Identifier: Apache-2.0
"""The pieces every task backend on raw MuJoCo-Warp data (its own model, no ARS scene: examples/playground/yam-screw,
cable-tie) repeats: one reset write into a device array, the health dict RLEnv reads and the fixed capacity report.

What a reset writes, whether it skips an empty mask, the forward and the control hold stay in the backend (their order
differs per task and changes the motion). Callers pass torch views of the Warp arrays: no Warp, model or task imports
here. Everything is device-side, no host sync.
"""
import torch

from ars.base.contracts.physics.seam import FAULT_NONFINITE, FAULT_OVERFLOW


def write_selected(dst, values, *, worlds=None, mask=None):
    """Reset values into ``dst`` (worlds first), in place: n rows into the worlds of index tensor ``worlds`` (in its
    order), else (``mask`` bool (W,)) the masked rows of W rows. Values are cast to dst's dtype and reshaped to
    (n, *dst.shape[1:])."""
    values = values.to(dst.dtype).reshape(len(values), *dst.shape[1:])
    if worlds is not None:
        dst[worlds] = values
    else:
        dst.copy_(torch.where(mask.view(-1, *[1] * (dst.dim() - 1)), values, dst))


def take_overflow(raw, bits):
    """The ``bits`` of the per-world MuJoCo-Warp overflow flags ``raw`` (torch view of Data.overflow), then ``raw``
    zeroed: the flags are sticky, so each overflow is reported once (on the current stream)."""
    out = raw & bits
    raw.zero_()
    return out


def raw_health(bits, *, nonfinite, depth, robot_contact, count, iterations, cap):
    """Backend.health() of the step: ``bits`` (W,) capacity overflow bits (MUJOCO_CAPACITY_BITS), ``nonfinite`` (W,)
    the backend's own finite-state flags (bool or 0/1), ``depth`` (W,) peak contact depth (m), ``robot_contact`` (W,)
    0/1, ``count`` (W,) contacts, ``iterations`` (W,) solver iterations and ``cap`` (W,) their limit. What each signal
    covers (which contacts, which substeps) is the backend's."""
    faults = (bits != 0).int() * FAULT_OVERFLOW + (nonfinite != 0).int() * FAULT_NONFINITE
    return dict(faults=faults, overflow_bits=bits.int(), nonfinite=nonfinite.float(), max_contact_depth=depth,
                robot_contact=robot_contact.float(), contact_count=count, solver_iterations=iterations,
                solver_iterations_cap=cap)


def raw_capacity(rows, *, njmax, naconmax, worlds):
    """Backend.capacity() of fixed MuJoCo-Warp buffers: ``rows`` the live (W,) constraint-row view (Data.nefc),
    ``njmax`` rows per world, ``naconmax`` the contact pool of all worlds (reported per world). No growth bounds: the
    PPO runner must use fixed capacity."""
    return dict(rows=rows, njmax=int(njmax), nconmax=int(naconmax) // int(worlds), njmax_bound=None, nconmax_bound=None)
