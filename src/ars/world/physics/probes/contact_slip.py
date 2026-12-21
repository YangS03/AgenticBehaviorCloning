"""Relative contact velocity (slip) of the last solved contacts, on MuJoCo C (cpu) and MuJoCo-Warp (cuda).

Per contact: the velocity of the body of geom[1] relative to the body of geom[0] at the contact point, linear and
angular, in world axes. It is the quantity of the MuJoCo 4 contact sensor fields ``linvel`` / ``angvel``
(mjCONDATA_LINVEL / ANGVEL) for every solver contact, without declaring sensors in the model: computed from ``cvel`` and
``subtree_com`` of the same substep as the contacts (before integration), as MuJoCo computes the sensor. MuJoCo-Warp
refuses those sensor fields in models with flexes; a flex contact has no rigid body pair, so ``relative_velocities``
refuses it with ``UnsupportedSlip`` on both backends.
"""
import numpy as np
import warp as wp


class UnsupportedSlip(ValueError):
    """A contact whose relative velocity is not defined here (flex contacts: no rigid body pair)."""


@wp.kernel
def _relative_velocity(contact_geom: wp.array(dtype=wp.vec2i), contact_pos: wp.array(dtype=wp.vec3),
                       contact_worldid: wp.array(dtype=int), geom_bodyid: wp.array(dtype=int),
                       body_rootid: wp.array(dtype=int), cvel: wp.array2d(dtype=wp.spatial_vector),
                       subtree_com: wp.array2d(dtype=wp.vec3), linear: wp.array(dtype=wp.vec3),
                       angular: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    geoms = contact_geom[i]
    world = contact_worldid[i]
    point = contact_pos[i]
    b0 = geom_bodyid[geoms[0]]
    b1 = geom_bodyid[geoms[1]]
    v0 = cvel[world, b0]
    v1 = cvel[world, b1]
    # cvel is a spatial velocity at the subtree com of the body's root (MuJoCo's com-based frame).
    p0 = point - subtree_com[world, body_rootid[b0]]
    p1 = point - subtree_com[world, body_rootid[b1]]
    linear[i] = (wp.spatial_bottom(v1) - wp.cross(p1, wp.spatial_top(v1))) - (wp.spatial_bottom(v0) - wp.cross(p0, wp.spatial_top(v0)))
    angular[i] = wp.spatial_top(v1) - wp.spatial_top(v0)


FLEX_REFUSAL = 'slip velocity of flex contacts is unsupported (no rigid body pair)'


def relative_velocities(rigid, count):
    """(linear, angular) relative velocities [m/s, rad/s], world axes, of the first ``count`` solver contacts.

    Flex contacts are refused before any computation; only a model with flexes reads its contact geoms for that."""
    if rigid.use_mujoco_cpu:
        m, d = rigid.mj_model, rigid.mj_data
        geoms = np.array(d.contact.geom[:count]).reshape(-1, 2)
        if m.nflex and np.any(geoms < 0):
            raise UnsupportedSlip(FLEX_REFUSAL)
        bodies = m.geom_bodyid[geoms]
        points = np.array(d.contact.pos[:count]).reshape(-1, 3)
        cvel = d.cvel[bodies]  # (n, 2, 6): angular then linear, at the root subtree com
        offsets = points[:, None] - d.subtree_com[m.body_rootid[bodies]]
        velocity = cvel[..., 3:] - np.cross(offsets, cvel[..., :3])
        return velocity[:, 1] - velocity[:, 0], cvel[:, 1, :3] - cvel[:, 0, :3]
    m, d = rigid.mjw_model, rigid.mjw_data
    device = rigid.model.device
    c = d.contact
    if count and m.nflex and np.any(c.geom.numpy()[:count] < 0):
        raise UnsupportedSlip(FLEX_REFUSAL)
    linear = wp.zeros(max(count, 1), dtype=wp.vec3, device=device)
    angular = wp.zeros(max(count, 1), dtype=wp.vec3, device=device)
    if count:
        wp.launch(_relative_velocity, dim=count, device=device,
                  inputs=[c.geom, c.pos, c.worldid, m.geom_bodyid, m.body_rootid, d.cvel, d.subtree_com],
                  outputs=[linear, angular])
    return linear.numpy()[:count].astype(float), angular.numpy()[:count].astype(float)
