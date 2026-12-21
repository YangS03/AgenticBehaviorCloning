"""Device-side contact force decode for the substep motion monitor (MuJoCo-Warp only).

The kernel is mujoco_warp's own contact_force_kernel (same contact_force_fn per contact, so the same float32 wrenches),
launched over a fixed row count so it can be captured: rows at or past nacon, and every row while a capacity flag is
set, are left unwritten; the host reads none of them (contact_forces.ContactSample.read).
"""
import warp as wp
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5


@wp.kernel
def contact_wrenches(
    opt_cone: int,
    contact_frame: wp.array(dtype=wp.mat33),
    contact_friction: wp.array(dtype=vec5),
    contact_dim: wp.array(dtype=int),
    contact_efc_address: wp.array2d(dtype=int),
    contact_worldid: wp.array(dtype=int),
    contact_adhesion: wp.array(dtype=float),
    efc_force: wp.array2d(dtype=float),
    nacon: wp.array(dtype=int),
    overflow: wp.array(dtype=int),
    capacity_bits: int,
    out: wp.array(dtype=wp.spatial_vector),
):
    tid = wp.tid()
    if tid >= nacon[0] or (overflow[0] & capacity_bits) != 0:
        return
    out[tid] = contact_force_fn(opt_cone, contact_frame, contact_friction, contact_dim, contact_efc_address,
                                contact_adhesion, efc_force, nacon, contact_worldid[tid], tid, False)
