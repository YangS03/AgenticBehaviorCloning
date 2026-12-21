"""Liquid volumes (SceneConfig.fluid.liquids): buoyancy and drag on the scene's bodies and objects, every substep.

Each body is taken as its inertia box (the box with the body's mass and principal inertia, MuJoCo's own fluid body
model): exact for a uniform box, 11 % less volume than a uniform sphere. The box is cut into SAMPLES^3 cells; a cell's
submerged share is its vertical overlap with the liquid (linear across the cell height, so an upright box floats at
the exact depth). Buoyancy rho g V_cell acts at every submerged cell centre; drag is MuJoCo's inertia-box quadratic
drag at the liquid density times the submerged fraction, capped so one substep cannot reverse the velocity. No waves,
no surface motion, no added mass, no flow; robot links get no liquid force. Forces go to State.body_f (world frame,
about the centre of mass), so the stage runs in CUDA graphs and replicated worlds.
"""
import numpy as np
import warp as wp

from ars.base.contracts.physics.effects import FLUID, Effect

SAMPLES = 4  # cells per inertia-box axis


@wp.kernel
def _liquid_wrench(body_q: wp.array(dtype=wp.transform), body_qd: wp.array(dtype=wp.spatial_vector),
                   bodies: wp.array(dtype=int), com: wp.array(dtype=wp.vec3), axes: wp.array(dtype=wp.quat),
                   half: wp.array(dtype=wp.vec3), mass: wp.array(dtype=float), inertia: wp.array(dtype=wp.vec3),
                   low: wp.array(dtype=wp.vec3), high: wp.array(dtype=wp.vec3), density: wp.array(dtype=float),
                   gravity: float, dt: float, n: int, body_f: wp.array(dtype=wp.spatial_vector)):
    i = wp.tid()
    b = bodies[i]
    pose = body_q[b]
    rot = wp.quat_to_matrix(wp.transform_get_rotation(pose) * axes[i])
    centre = wp.transform_point(pose, com[i])
    h = half[i]
    cell = h * (2.0 / float(n))
    height = wp.abs(rot[2, 0]) * cell[0] + wp.abs(rot[2, 1]) * cell[1] + wp.abs(rot[2, 2]) * cell[2]
    cell_volume = cell[0] * cell[1] * cell[2]
    volume = 8.0 * h[0] * h[1] * h[2]
    qd = body_qd[b]
    lin = wp.transpose(rot) @ wp.spatial_top(qd)
    ang = wp.transpose(rot) @ wp.spatial_bottom(qd)
    full = h * 2.0
    force = wp.vec3(0.0)
    torque = wp.vec3(0.0)
    for k in range(density.shape[0]):
        lo = low[k]
        hi = high[k]
        rho = density[k]
        submerged = float(0.0)
        for ix in range(n):
            for iy in range(n):
                for iz in range(n):
                    local = wp.vec3((float(ix) + 0.5) * cell[0] - h[0], (float(iy) + 0.5) * cell[1] - h[1],
                                    (float(iz) + 0.5) * cell[2] - h[2])
                    p = centre + rot @ local
                    if p[0] < lo[0] or p[0] > hi[0] or p[1] < lo[1] or p[1] > hi[1]:
                        continue
                    top = wp.clamp((hi[2] - p[2]) / height + 0.5, 0.0, 1.0)
                    bottom = wp.clamp((p[2] - lo[2]) / height + 0.5, 0.0, 1.0)
                    share = wp.max(top + bottom - 1.0, 0.0) * cell_volume
                    if share > 0.0:
                        lift = wp.vec3(0.0, 0.0, rho * gravity * share)
                        force += lift
                        torque += wp.cross(p - centre, lift)
                        submerged += share
        if submerged > 0.0:
            scale = rho * submerged / volume
            drag = -0.5 * scale * wp.vec3(full[1] * full[2] * wp.abs(lin[0]) * lin[0],
                                          full[0] * full[2] * wp.abs(lin[1]) * lin[1],
                                          full[0] * full[1] * wp.abs(lin[2]) * lin[2])
            spin = -scale / 64.0 * wp.vec3(
                full[0] * (wp.pow(full[1], 4.0) + wp.pow(full[2], 4.0)) * wp.abs(ang[0]) * ang[0],
                full[1] * (wp.pow(full[0], 4.0) + wp.pow(full[2], 4.0)) * wp.abs(ang[1]) * ang[1],
                full[2] * (wp.pow(full[0], 4.0) + wp.pow(full[1], 4.0)) * wp.abs(ang[2]) * ang[2])
            I = inertia[i]
            for a in range(3):  # at most the momentum of the substep: drag slows, never reverses
                drag[a] = wp.sign(drag[a]) * wp.min(wp.abs(drag[a]), mass[i] * wp.abs(lin[a]) / dt)
                spin[a] = wp.sign(spin[a]) * wp.min(wp.abs(spin[a]), I[a] * wp.abs(ang[a]) / dt)
            force += rot @ drag
            torque += rot @ spin
    body_f[b] = body_f[b] + wp.spatial_vector(force, torque)


def inertia_boxes(mass, inertia):
    """(principal axes as body-frame xyzw quaternions, inertia-box half extents, principal moments) of bodies."""
    from scipy.spatial.transform import Rotation
    moments, vectors = np.linalg.eigh(inertia)
    vectors[np.linalg.det(vectors) < 0, :, 2] *= -1  # proper rotations
    total = moments.sum(1, keepdims=True)
    sides = np.sqrt(np.maximum(6. / mass[:, None] * (total - 2 * moments), 1e-12))
    return Rotation.from_matrix(vectors).as_quat(), sides / 2, moments


def liquid_bodies(model, config):
    """Newton body indices of the scene's bodies and objects (every world), with positive mass."""
    names = [b.name for b in config.bodies] + [o.name for o in config.objects]
    mass = model.body_mass.numpy()
    return [i for i, label in enumerate(model.body_label) if mass[i] > 0
            and any(label == n or label.startswith(n + '/') for n in names)]


class LiquidForces(Effect):
    info = FLUID

    def __init__(self, execution):
        model, config = execution.model, execution.config
        self.device = model.device
        bodies = liquid_bodies(model, config)
        self.count = len(bodies)
        if not self.count:
            return
        mass = model.body_mass.numpy()[bodies].astype(np.float64)
        quat, half, moments = inertia_boxes(mass, model.body_inertia.numpy()[bodies].astype(np.float64))
        liquids = config.fluid.liquids
        arrays = [(bodies, int), (model.body_com.numpy()[bodies], wp.vec3), (quat, wp.quat), (half, wp.vec3),
                  (mass, float), (moments, wp.vec3), ([x.region[0] for x in liquids], wp.vec3),
                  ([x.region[1] for x in liquids], wp.vec3), ([x.density for x in liquids], float)]
        self.args = [wp.array(np.asarray(v, dtype=np.int32 if t is int else np.float32), dtype=t, device=self.device)
                     for v, t in arrays]
        self.gravity = -float(config.gravity)

    def before_forces(self, state, dt):
        if self.count:
            wp.launch(_liquid_wrench, self.count, inputs=[state.body_q, state.body_qd, *self.args, self.gravity, float(dt),
                                                          SAMPLES, state.body_f], device=self.device)

    def diagnostics(self):
        return {'bodies': self.count, 'samples_per_body': SAMPLES ** 3}
