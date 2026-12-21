"""EXPERIMENTAL: NeDO, a learned replacement for the VBD iteration (scene field ``vbd_backend: "nedo"``).

NeDO (Neural Dynamics Optimizer, Zhou et al. 2026) keeps the implicit Euler step of Newton's ``SolverVBD`` (setup,
collision detection, Divide-and-Truncate, forward step, velocity update) and replaces only the per-iteration block
solve with a small trained network. The solver comes from the newton-neural port, ``newton_neural.nedo.SolverNeDO``
(github.com/newton-physics/newton-neural PR #8, head 64911417, a draft built on Newton 1.8.0).

Status and licence:
- Experimental, for evaluation only. Nothing in ARS selects it by default; ``vbd_backend`` defaults to ``"vbd"``.
- The newton-neural code is Apache-2.0, but the NeDO authors ask to treat the PRETRAINED WEIGHTS as
  RESEARCH-ONLY / NON-COMMERCIAL (AMASS/SMPL-derived training data; zhojyu/nedo issue #3). Do not ship them.
- Needs torch and the newton-neural package (installed without its dependencies; torch 2.7.1 of the ARS main
  environment works with the torch shim below). Both are imported only when a scene selects NeDO, so ARS without
  them is unchanged.
- Particles only (cloth and tet soft bodies), standalone or with an external rigid solver (``one_way``). Rods and
  NeDO-integrated rigid bodies are refused (see below). Not deterministic run to run (GPU atomics, tf32); no
  checkpoints (its optimizer history lives outside ``State``).
- Contact damping (``soft_contact_kd`` and the shape ``kd``) is not part of NeDO's objective; see "Contact objective"
  below. Material damping (``tri_kd``, ``edge_kd``, tet ``k_damp``) is kept as authored.

Weights. ARS never ships or bundles the NeDO weights and never falls back to the copy inside the newton-neural package:
the deformable checkpoint is read from the file named by the environment variable ``ARS_NEDO_CHECKPOINT``. Once the
weight terms are accepted it points to the copy registered in the ARS experiment data store; tests that need NeDO
skip when it is unset.

Contact objective. The NeDO network was trained on an incremental potential
whose particle contact is the cubic penalty plus smoothed friction and nothing else (zhojyu/nedo
``nedo/energy/kernels.py`` ``_body_contact_terms`` and ``nedo/energy/contact.py``; no damping term anywhere). PR #8
also adds VBD's closing-gap damper, ``force -= (kd / dt) * approach * n``, to every particle contact
(``newton_neural/_src/nedo/kernels.py`` ``body_particle_contact``, line 720 at 64911417, and ``damp_collision`` in
``accumulate_self_contact_force``, lines 1165-1197). VBD can carry that term because its Newton step uses its Hessian
``(kd / dt) n n^T``; NeDO sees only the gradient. With Newton's default material (kd = (10 + 100) / 2 = 55 at dt = 1/300)
the damper is ~16500 N/m against ~7 N/m of inertia per cloth particle: after the first iteration a resting particle
receives ~5700 times its weight from it, the learned steps never converge, and the cloth jitters at 1-9 m/s and walks
off. With the damper removed, NeDO rests like VBD (6e-6 m/s), on Newton 1.8.0 + PR #8 as on 1.9. This module therefore
rebinds ``body_particle_contact`` (the PR #8 function without the damper) and ``damp_collision`` (zero) in NeDO's
kernel module. The trained law is cubic (normal load k p^2 / r at depth p), so cloth rests deeper than with VBD's
quadratic law: p = sqrt(m g r / k), 1.27e-5 m for the ARS rest cloth against VBD's ~1e-7 m. Switching NeDO to the
quadratic law takes it off its training distribution (towel pinch: 28 vertices through the fingers).

Step-scale history. The NeDO network scales each update by a learned
step scale that it adapts from iteration to iteration. The official solver (zhojyu/nedo ``nedo/solver/solver.py``) makes
the history, step scale included, once and carries it from time step to time step. PR #8 defaults to
``history_at_step_start="clear"``: every time step restarts at the initial step scale, 1e-4 m. The first iteration
then moves every particle by about 0.1 mm even when the cloth is at rest, and 30 iterations do not take that back.
A 20 x 20 cm, 40 x 40 cloth resting on a table jitters at 0.03-0.15 m/s with "clear" and settles at 1.7e-5 m/s with
"carry", as VBD does (1.9e-5). Coarse cloth (2 cm cells) hides the difference. This module therefore builds the
particle optimizer with ``history_at_step_start="carry"`` unless the caller passes one.

Shape truncation. The official solver runs Divide and Truncate
(zhojyu/nedo ``config.yaml`` ``dat: true``) on cloth-cloth contact only: ``nedo/solver/solver.py`` ``_truncate``
projects the update against the collision snapshot of the cloth, while bodies enter through a penalty energy
(``nedo/energy/kernels.py`` ``_body_contact_terms``) and are never truncated against. PR #8 leaves
``rigid_soft_enable_dat`` off by default, and Newton 1.9 refuses it with an external rigid solver (the ``one_way``
path). ARS adds a particle-side body DAT: it truncates the particle displacement at the division plane of every
particle-shape contact row with Newton 1.9's own kernels (``apply_rigid_soft_truncation`` with the shapes at rest
during the particle solve, then ``apply_truncation_ts``). The planes are built at the pose the particle solve sees,
``state_out.body_q`` of the step (the pose VBD's body-particle contact uses), not ``state_in.body_q``, which the
``one_way`` coupling restores to the previous pose before the particle solve. Unlike Newton's rigid-soft DAT it adds no
bound on the motion of particles without a contact row, as VBD without DAT: with one detection per substep such a bound
caps the free-fall speed (4.9 mm per substep held a falling towel back and made it bounce). With self-contact on, the
override keeps Newton's self-contact DAT exactly: the vertex-triangle and edge-edge division planes and Newton's bound of
half the relaxed self-contact query radius per detection (without them a folded NeDO cloth overflowed its self-contact
buffers and let layers pass). Option ``particle_body_dat``
(scene field of the same name, ``"off"`` there): ``"all"`` (default), ``"bodies"`` (rows of shapes on bodies only)
or ``False``. Two pinch rules. (1) The body planes truncate only the
displacement component along the normal of the particle's closest contact row (the row whose plane the particle is
nearest to, at the body pose of this step); tangential motion is kept. Scaling the whole displacement, as Newton does,
froze a particle squeezed between two pads (t = 0 every iteration), so it could not follow the lifting fingers (lifted
0.00), and its stuck gradient blew up the cloth's shared step scale. (2) Before and after the step, a particle a body
has moved over (centre closer than ``swept_clearance_m`` to, or behind, a vertex row's contact plane at the body's pose
of this step) is pushed out to that clearance in front of the plane, as an animated object pushes cloth in the DAT paper
(arXiv 2604.15513, 3.7): the external rigid solver moves the body first, and the learned iterate pushes swept particles
out too slowly. Full-surface mesh contact: the particle's path relative to the mesh is pushed out of the first entering
face that needs a correction; a rotating body's path is subdivided until its chord error is below
``swept_chord_bound_m``; a particle already inside is pushed out of the closest surface point (scaled-mesh metric).
Pinned and kinematic particles keep their prescribed positions even when a moving body encloses them.

Iterations. The official configuration runs 30 NeDO iterations per step (zhojyu/nedo ``config.yaml``). Scenes carry
iteration counts tuned for VBD (``one_way.soft_iterations`` 10, ``solver_iterations`` 10-20), with which the learned
steps do not converge: a resting cloth moves at 0.05 m/s after 10 iterations and at 1.8e-5 m/s after 30. At 30 a
landing towel still has single-particle speed spikes (0.021-0.028 m/s against the 0.02 m/s settle threshold) for up to
1.4 s. At 60 (about 1.7x the wall time of 30) it settles at once in 8 of 10 runs (0.65 and 0.87 s in the others),
at 100 in 8 of 8. NeDO runs ``iterations`` (60) unless the scene sets
``nedo_iterations``; it ignores the VBD counts.

Tuned values. Every value ARS tuned for NeDO lives in ``nedo.json`` with its source and is read into ``DEFAULTS``.
Acceptance: the trained cubic law rests a particle at the depth where k p^2 / r = m g
(``rest_penetration``); NeDO's rest row allows ``rest_penetration_tolerance`` times that depth instead of VBD's
1e-5 m. The pinch rows need no NeDO value: on the YAM pinch-lift with a feasible pad gap no vertex is inside a
finger at any frame (15 runs).

Gradient normalisation (hanger pinch). The network sees each particle's gradient divided by
the gradient RMS of its group (one cloth), and the group shares one step scale. A few particles wedged between a pad
and the table or the other layer carry gradients 10^4 times those of the rest of the cloth (0.04 -> 700 at the
lifter pinch of examples/playground/nedo-hanger-insert), so they alone set the RMS: every other particle's gradient
input drops to about zero, the shared step scale grows 1000x (2e-5 -> 0.025 m), and the whole T-shirt moves at the
per-step truncation bound (1.4 m/s median 0.15 s after the pinch) until it leaves the table and overflows the
self-contact buffers. VBD keeps such a squeeze local (each particle solves its own block). For the group statistics
only (peak and RMS), ARS therefore clips each particle's gradient to ``gradient_clip`` (300) times the group's
``gradient_quantile`` (0.99) quantile of the free particles' gradient norms; the network input of every particle
keeps its own unclipped gradient (the wedged ones saturate in the soft clip as before). The bound is set by two
measurements, so keep it there: a cloth landing flat on the ground reaches 100x but never 300x (a bound of 10-100x
lets it rest 0.2-1.6 mm inside the ground instead of 0.05 mm, as it hides the contact rows that drive the step scale),
and the hanger pinch needs a bound below 1000x. With 300x, NeDO sees exactly the upstream inputs on resting, falling
and landing cloth. Kinematic hanger rig, cloth on the table at the pinch + 0.4 s: 1003 of 6877 particles without the
clip, 5852 with it (VBD 6817; neither a step-scale cap nor 8-24 scale groups kept the cloth down). Gating the clip on
persistence, stalled progress or truncated updates did not separate the two cases.
Vertices of cloth triangles with a vertex in the contact band of a moving-body mesh get the tighter cap
Q / sqrt(1 - q) (Q: the group's norm at quantile q): the top 1 - q fraction then adds at most Q^2 to the group's mean
squared norm, whatever the mesh tessellation.

Newton 1.9 shim. PR #8 targets Newton 1.8.0 and reaches into private Newton code. ARS pins Newton 1.9.0rc1, where
those internals changed; this module adapts NeDO to 1.9 in-process, without changing newton-neural's files:

1. ``damp_collision`` gained ``contact_damping_bidirectional`` in 1.9. NeDO's self-contact force pass calls the 1.8
   signature; the rebinding above (no contact damping) replaces it, so the flag does not apply to NeDO.
2. ``forward_step`` lost ``pos_prev``: 1.9 records ``particle_q_prev`` in the kinematic prologue of ``step`` (and keeps
   kinematic particles out of the inertial target). NeDO launches ``forward_step`` with the 1.8 argument list; the
   adapter kernel takes that list and runs the 1.9 body, ignoring ``pos_prev`` (already recorded).
3. ``rigid_compliant_alm=False`` (the legacy penalty branch NeDO asks for) was removed in 1.9; compliant ALM is
   always on. It affects body rows only, so the argument is dropped.
4. ``evaluate_joint_force_hessian`` lost the legacy penalty rows (``joint_penalty_k``, ``joint_is_hard``,
   ``joint_compliant_alm``). NeDO rigid was trained on the legacy plain-penalty joint objective, which 1.9 no longer
   has, so ARS refuses NeDO-integrated bodies. The adapter only keeps NeDO's kernel module compilable (Warp compiles
   the whole module); its body rows are never launched.
5. ``_solve_rigid_body_iteration`` / ``_solve_particle_iteration`` are called with the 1.9 argument lists
   (``world_residual`` added, ``state_out`` removed from the rigid call). The adapters route them to NeDO's methods.
   NeDO computes no residual, so a requested ``SOLVER_RESIDUAL`` observable stays zero.

Torch shim. newton-neural declares torch >= 2.11, but the only newer API that the NeDO inference path touches is
``torch.backends.cuda.matmul.fp32_precision`` (torch >= 2.9), used by ``Float32Products`` to switch TF32 around the
network call. On older torch (the ARS main environment has 2.7.1) the context manager drives the equivalent legacy
flag ``torch.backends.cuda.matmul.allow_tf32`` instead (point 6). A solver whose first TF32 inference exceeds the
upstream tolerance retries the same inputs in IEEE FP32 and keeps the validated precision.
"""
import json
import logging
from functools import lru_cache
from pathlib import Path

import warp as wp

# Tuned values with their sources ("Tuned values" in the module docstring).
_SOURCED = json.loads(Path(__file__).with_suffix('.json').read_text('utf-8'))
DEFAULTS = {key: entry['value'] for key, entry in _SOURCED.items() if key != 'schema'}
CHECKPOINT_ENV = 'ARS_NEDO_CHECKPOINT'


def rest_penetration(mass, gravity, radius, ke):
    """Depth [m] at which NeDO's trained cubic contact law (normal load ke p^2 / radius) carries a particle of
    ``mass`` [kg] under ``gravity`` [m/s^2]; ``radius`` is the contact band and ``ke`` the pair's stiffness [N/m]."""
    return (mass * gravity * radius / ke) ** .5


def _missing(exc):
    return RuntimeError("vbd_backend 'nedo' needs torch and newton-neural (PR #8) in the Python environment "
                        f"({exc})")


def checkpoint_path():
    """The NeDO deformable weights: the file named by ``ARS_NEDO_CHECKPOINT`` ("Weights" in the module docstring)."""
    import os
    value = os.environ.get(CHECKPOINT_ENV, '').strip()
    if not value:
        raise RuntimeError(f"vbd_backend 'nedo' needs {CHECKPOINT_ENV} set to the NeDO deformable checkpoint (the data "
                           "store copy; research-only weights, see ars.world.physics.backends.nedo.solver)")
    path = Path(value)
    if not path.is_file():
        raise RuntimeError(f"{CHECKPOINT_ENV}={value} is not a file")
    return path


def _torch_tf32_switch(matmul=None, precision=None):
    """Torch shim of the module docstring: on torch < 2.9 drive the legacy TF32 flag instead of ``fp32_precision``.
    Returns True when it patched ``precision`` (arguments: test doubles of the torch flag and newton-neural module)."""
    if matmul is None:
        import torch
        matmul = torch.backends.cuda.matmul
    if hasattr(matmul, 'fp32_precision'):
        return False
    if precision is None:
        from newton_neural._src.core import precision

    def enter(self):
        self._found = matmul.allow_tf32
        self._wrote = self._found != self._tensor_float
        if self._wrote:
            matmul.allow_tf32 = self._tensor_float

    def exit_(self, *raised):
        if self._wrote:
            matmul.allow_tf32 = self._found

    precision.Float32Products.__enter__ = enter
    precision.Float32Products.__exit__ = exit_
    precision.tensor_float_products = lambda device: device.type == 'cuda' and matmul.allow_tf32
    return True


@lru_cache(maxsize=1)
def solver_class():
    """The NeDO solver class adapted to the installed Newton 1.9 (imports torch and newton-neural)."""
    try:
        import torch  # noqa: F401  (newton-neural needs it; fail here with one clear message)
        from newton_neural.nedo import SolverNeDO
        from newton_neural._src.core.precision import Precision
        from newton_neural._src.nedo import kernels, vbd_access
        from newton_neural._src.nedo import optimizer_kernels
        from newton_neural._src.nedo.deformable import NeDODeformable
    except ImportError as exc:
        raise _missing(exc) from exc
    _torch_tf32_switch()
    import newton
    from newton._src.geometry.kernels import mesh_query_point_sign, resolve_mesh_sign_method, triangle_closest_point
    from newton._src.geometry.soft_contacts_mesh import _segment_triangle_hit
    from newton._src.solvers.vbd import particle_vbd_kernels as particle_kernels
    from newton._src.solvers.vbd import rigid_vbd_kernels as rigid
    from newton._src.utils.mesh import (MeshAdjacencyData, get_vertex_adjacent_face_id_order,
                                        get_vertex_num_adjacent_faces)

    mesh_clip = wp.constant((1.0 - DEFAULTS['gradient_quantile']) ** -.5)
    clearance = wp.constant(DEFAULTS['swept_clearance_m'])
    chord_bound = wp.constant(DEFAULTS['swept_chord_bound_m'])
    active = wp.constant(int(newton.ParticleFlags.ACTIVE))
    kinematic = wp.constant(int(newton.ParticleFlags.KINEMATIC))

    @wp.func
    def damp_collision(gap_rate: float, b_i: float, collision_normal: wp.vec3, collision_damping: float, dt: float):
        # No contact damping in NeDO's objective ("Contact objective" in the module docstring).
        return wp.vec3(0.0), wp.mat33(0.0)

    @wp.func
    def body_particle_contact(
        i: int, contact_penalty: int, dt: float, friction_epsilon: float, pos: wp.array[wp.vec3],
        pos_prev: wp.array[wp.vec3], particle_radius: wp.array[float], soft_contact_indices: wp.array[wp.vec3i],
        soft_contact_barycentric: wp.array[wp.vec3], soft_contact_shape: wp.array[int],
        soft_contact_body_pos: wp.array[wp.vec3], soft_contact_body_vel: wp.array[wp.vec3],
        soft_contact_normal: wp.array[wp.vec3], soft_contact_ke: float, soft_contact_kd: float,
        soft_contact_mu: float, shape_material_ke: wp.array[float], shape_material_kd: wp.array[float],
        shape_material_mu: wp.array[float], shape_margin: wp.array[float], shape_body: wp.array[wp.int32],
        body_q: wp.array[wp.transform], body_q_prev: wp.array[wp.transform], body_com: wp.array[wp.vec3],
    ):
        # PR #8 kernels.body_particle_contact (64911417, lines 633-724) without the closing-gap damper of line 720.
        corners = soft_contact_indices[i]
        bary = soft_contact_barycentric[i]
        v0 = corners[0]
        c1 = corners[1]
        c2 = corners[2]
        if c1 < 0:
            bary = wp.vec3(1.0, 0.0, 0.0)
        x = bary[0] * pos[v0]
        x_prev = bary[0] * pos_prev[v0]
        radius = particle_radius[v0]
        if c1 >= 0:
            x += bary[1] * pos[c1]
            x_prev += bary[1] * pos_prev[c1]
            radius = wp.max(radius, particle_radius[c1])
        if c2 >= 0:
            x += bary[2] * pos[c2]
            x_prev += bary[2] * pos_prev[c2]
            radius = wp.max(radius, particle_radius[c2])
        shape_index = soft_contact_shape[i]
        body_index = shape_body[shape_index]
        X_wb = wp.transform_identity()
        X_wb_prev = wp.transform_identity()
        com_local = wp.vec3(0.0)
        if body_index >= 0:
            X_wb = body_q[body_index]
            X_wb_prev = body_q_prev[body_index]
            com_local = body_com[body_index]
        bx = wp.transform_point(X_wb, soft_contact_body_pos[i])
        n = soft_contact_normal[i]
        distance = wp.dot(n, x - bx)
        band = radius + shape_margin[shape_index]
        if band - distance <= 0.0:
            return False, wp.vec3(0.0), body_index, wp.vec3(0.0)
        ke, _kd, mu = kernels.average_contact_material(
            soft_contact_ke, soft_contact_kd, soft_contact_mu, shape_material_ke[shape_index],
            shape_material_kd[shape_index], shape_material_mu[shape_index])
        load = kernels.nedo_contact_load(contact_penalty, distance, band, ke)
        bx_prev = wp.transform_point(X_wb_prev, soft_contact_body_pos[i])
        bv = (bx - bx_prev) / dt + wp.transform_vector(X_wb, soft_contact_body_vel[i])
        u = (x - x_prev) - bv * dt  # relative displacement since step start
        f_friction, _k = kernels.compute_projected_isotropic_friction(mu, load, n, u, friction_epsilon * dt)
        return True, load * n + f_friction, body_index, bx - wp.transform_point(X_wb, com_local)

    @wp.func
    def movable(flags: int, inv_mass: float):
        return (flags & active) != 0 and (flags & kinematic) == 0 and inv_mass != 0.0

    @wp.kernel
    def mask_fixed_displacements(flags: wp.array[int], inv_mass: wp.array[float], displacements: wp.array[wp.vec3]):
        i = wp.tid()
        if not movable(flags[i], inv_mass[i]):
            displacements[i] = wp.vec3(0.0)

    @wp.kernel
    def forward_step(dt: float, gravity: wp.array[wp.vec3], particle_world: wp.array[wp.int32],
                     pos_prev: wp.array[wp.vec3], pos: wp.array[wp.vec3], vel: wp.array[wp.vec3],
                     inv_mass: wp.array[float], external_force: wp.array[wp.vec3],
                     particle_flags: wp.array[wp.int32], inertia_out: wp.array[wp.vec3],
                     displacements_out: wp.array[wp.vec3]):
        # Newton 1.9 particle_vbd_kernels.forward_step; pos_prev was recorded by the step prologue.
        i = wp.tid()
        flags = particle_flags[i]
        if not movable(flags, inv_mass[i]):
            inertia_out[i] = pos[i]
            if displacements_out:
                displacements_out[i] = wp.vec3(0.0)
            return
        vel_new = vel[i] + (gravity[particle_world[i]] + external_force[i] * inv_mass[i]) * dt
        inertia_out[i] = pos[i] + vel_new * dt
        if displacements_out:
            displacements_out[i] = vel_new * dt

    @wp.kernel
    def body_rows_only(count: wp.array[wp.int32], indices: wp.array[wp.vec3i], shape: wp.array[wp.int32],
                       shape_body: wp.array[wp.int32], out: wp.array[wp.vec3i]):
        # Copy of the soft contact rows with the rows of static shapes switched off (corner 0 = -1).
        i = wp.tid()
        row = indices[i]
        if i >= count[0] or shape_body[shape[i]] < 0:
            row = wp.vec3i(-1, -1, -1)
        out[i] = row

    @wp.kernel
    def row_distance_min(count: wp.array[wp.int32], indices: wp.array[wp.vec3i], shape: wp.array[wp.int32],
                         shape_body: wp.array[wp.int32], body_pos: wp.array[wp.vec3], normal: wp.array[wp.vec3],
                         body_q: wp.array[wp.transform], particle_q: wp.array[wp.vec3], best: wp.array[float]):
        i = wp.tid()
        if i >= count[0]:
            return
        row = indices[i]
        if row[0] < 0:
            return
        b = shape_body[shape[i]]
        x = body_pos[i]
        if b >= 0:
            x = wp.transform_point(body_q[b], body_pos[i])
        n = wp.normalize(normal[i])
        for k in range(3):
            if row[k] >= 0:
                wp.atomic_min(best, row[k], wp.dot(particle_q[row[k]] - x, n))

    @wp.kernel
    def row_normal_of_min(count: wp.array[wp.int32], indices: wp.array[wp.vec3i], shape: wp.array[wp.int32],
                          shape_body: wp.array[wp.int32], body_pos: wp.array[wp.vec3], normal: wp.array[wp.vec3],
                          body_q: wp.array[wp.transform], particle_q: wp.array[wp.vec3], best: wp.array[float],
                          axes: wp.array[wp.mat33]):
        i = wp.tid()
        if i >= count[0]:
            return
        row = indices[i]
        if row[0] < 0:
            return
        b = shape_body[shape[i]]
        x = body_pos[i]
        if b >= 0:
            x = wp.transform_point(body_q[b], body_pos[i])
        n = wp.normalize(normal[i])
        for k in range(3):
            if row[k] >= 0:
                if wp.dot(particle_q[row[k]] - x, n) == best[row[k]]:
                    axes[row[k]] = wp.outer(n, n)

    @wp.kernel
    def truncate_along_contact_axis(axes: wp.array[wp.mat33], body_ts: wp.array[float],
                                    displacements: wp.array[wp.vec3]):
        i = wp.tid()
        t = body_ts[i]
        if t >= 1.0:
            return
        m = axes[i]
        d = displacements[i]
        trace = m[0, 0] + m[1, 1] + m[2, 2]
        if trace <= 0.0:
            displacements[i] = d * t
            return
        displacements[i] = d - m * d * (1.0 - t)

    @wp.kernel
    def swept_particle_push(count: wp.array[wp.int32], indices: wp.array[wp.vec3i], shape: wp.array[wp.int32],
                            shape_body: wp.array[wp.int32], body_pos: wp.array[wp.vec3], normal: wp.array[wp.vec3],
                            body_q: wp.array[wp.transform], particle_q: wp.array[wp.vec3],
                            features: wp.array[wp.vec3i], push: wp.array[wp.vec3]):
        i = wp.tid()
        if i >= count[0] or (features and features[i][0] >= 0):
            return
        row = indices[i]
        b = shape_body[shape[i]]
        if b < 0 or row[0] < 0 or row[1] >= 0:
            return
        n = wp.normalize(normal[i])
        depth = wp.dot(particle_q[row[0]] - wp.transform_point(body_q[b], body_pos[i]), n)
        if depth < clearance:
            wp.atomic_add(push, row[0], (clearance - depth) * n)

    @wp.func
    def mark_mesh_contact(p: int, tris: wp.array2d[int], adj: MeshAdjacencyData, clip: wp.array[float]):
        wp.atomic_min(clip, p, mesh_clip)
        for j in range(get_vertex_num_adjacent_faces(adj, p)):
            face, corner = get_vertex_adjacent_face_id_order(adj, p, j)
            for k in range(3):
                wp.atomic_min(clip, tris[face, k], mesh_clip)

    @wp.func
    def entering_push(mesh: wp.uint64, start: wp.vec3, end: wp.vec3, x: wp.vec3, scale: wp.vec3):
        correction = wp.vec3(0.0)
        first = float(wp.inf)
        if wp.length_sq(end - start) > 0.0:
            query = wp.mesh_query_aabb(mesh, wp.min(start, end), wp.max(start, end))
            tri = int(0)
            while wp.mesh_query_aabb_next(query, tri):
                a = wp.mesh_get_point(mesh, 3 * tri)
                b = wp.mesh_get_point(mesh, 3 * tri + 1)
                c = wp.mesh_get_point(mesh, 3 * tri + 2)
                if wp.dot(wp.cross(b - a, c - a), end - start) < 0.0:
                    t = _segment_triangle_hit(start, end, a, b, c)[0]
                    if t >= 0.0 and t < first:
                        n = wp.normalize(wp.cw_div(wp.mesh_eval_face_normal(mesh, tri), scale))
                        depth = wp.dot(x - wp.cw_mul(a, scale), n)
                        if depth < clearance:
                            first = t
                            correction = (clearance - depth) * n
        return correction

    @wp.kernel
    def mesh_particle_push(pairs: wp.array[wp.vec2i], shape_body: wp.array[int], flags: wp.array[int],
                           transforms: wp.array[wp.transform], scales: wp.array[wp.vec3], sources: wp.array[wp.uint64],
                           properties: wp.array[int], lower: wp.array[wp.vec3], upper: wp.array[wp.vec3],
                           margin: wp.array[float], radius: wp.array[float], previous_body: wp.array[wp.transform],
                           body_q: wp.array[wp.transform], previous_q: wp.array[wp.vec3], q: wp.array[wp.vec3],
                           particle_flags: wp.array[int], tris: wp.array2d[int], adj: MeshAdjacencyData,
                           clip: wp.array[float], push: wp.array[wp.vec3]):
        p, s = pairs[wp.tid()][0], pairs[wp.tid()][1]
        b = shape_body[s]
        if b < 0 or (flags[s] & int(newton.ShapeFlags.COLLIDE_PARTICLES)) == 0 or (particle_flags[p] & active) == 0:
            return
        pose = wp.transform_multiply(body_q[b], transforms[s])
        prev = wp.transform_multiply(previous_body[b], transforms[s])
        x = wp.transform_point(wp.transform_inverse(pose), q[p])
        start = wp.transform_point(wp.transform_inverse(prev), previous_q[p])
        band = radius[p] + margin[s]
        old_body, new_body = previous_body[b], body_q[b]
        rel0, rel1 = previous_q[p] - old_body.p, q[p] - new_body.p
        axis_rot, angle, error = wp.vec3(0.0), float(0.0), float(0.0)
        if not (old_body.q == new_body.q):
            axis_rot, angle = wp.quat_to_axis_angle(wp.quat_inverse(old_body.q) * new_body.q)
            # For the rotating body-frame path, chord error <= max |path''| / (8 * steps^2).
            error = angle * (angle * wp.max(wp.length(rel0), wp.length(rel1)) + 2.0 * wp.length(rel1 - rel0)) / 8.0
        for axis in range(3):
            if (wp.min(start[axis], x[axis]) > upper[s][axis] + band + error
                    or wp.max(start[axis], x[axis]) < lower[s][axis] - band - error):
                return

        mesh, scale = sources[s], scales[s]
        local, origin = wp.cw_div(x, scale), wp.cw_div(start, scale)
        steps = wp.max(1, int(wp.ceil(wp.sqrt(error / chord_bound))))
        for j in range(1, steps + 1):
            end = local
            if j < steps:
                t = float(j) / float(steps)
                rot = old_body.q * wp.quat_from_axis_angle(axis_rot, t * angle)
                body_point = wp.quat_rotate_inv(rot, wp.lerp(rel0, rel1, t))
                end = wp.cw_div(wp.transform_point(wp.transform_inverse(transforms[s]), body_point), scale)
            correction = entering_push(mesh, origin, end, x, scale)
            if wp.length_sq(correction) > 0.0:
                wp.atomic_add(push, p, wp.transform_vector(pose, correction))
                if clip:
                    mark_mesh_contact(p, tris, adj, clip)
                return
            origin = end

        nearest = mesh_query_point_sign(mesh, local, wp.inf, resolve_mesh_sign_method(properties[s]))
        if not nearest.result:
            return
        face = nearest.face
        surface = wp.cw_mul(wp.mesh_eval_position(mesh, face, nearest.u, nearest.v), scale)
        distance = wp.length(x - surface)
        if wp.abs(scale[0]) != wp.abs(scale[1]) or wp.abs(scale[0]) != wp.abs(scale[2]):
            # The seed gives a world-metric upper bound on the distance to the nearest triangle.
            extent = wp.cw_div(wp.vec3(distance), wp.abs(scale))
            query = wp.mesh_query_aabb(mesh, local - extent, local + extent)
            candidate = int(0)
            while wp.mesh_query_aabb_next(query, candidate):
                a = wp.cw_mul(wp.mesh_get_point(mesh, 3 * candidate), scale)
                v = wp.cw_mul(wp.mesh_get_point(mesh, 3 * candidate + 1), scale)
                c = wp.cw_mul(wp.mesh_get_point(mesh, 3 * candidate + 2), scale)
                point, bary, feature = triangle_closest_point(a, v, c, x)
                d = wp.length(x - point)
                if d < distance:
                    surface, distance, face = point, d, candidate
        gap = nearest.sign * distance
        if clip and gap < band:
            mark_mesh_contact(p, tris, adj, clip)
        if gap < clearance:
            n = wp.normalize(wp.cw_div(wp.mesh_eval_face_normal(mesh, face), scale))
            if distance > 0.0:
                n = nearest.sign * (x - surface) / distance
            wp.atomic_add(push, p, wp.transform_vector(pose, (clearance - gap) * n))

    @wp.kernel
    def apply_push(push: wp.array[wp.vec3], flags: wp.array[int], inv_mass: wp.array[float],
                   particle_q: wp.array[wp.vec3]):
        i = wp.tid()
        if movable(flags[i], inv_mass[i]):
            particle_q[i] = particle_q[i] + push[i]

    @wp.func
    def evaluate_joint_force_hessian(
        body_index: int, joint_index: int, body_q: wp.array[wp.transform], body_q_prev: wp.array[wp.transform],
        body_q_rest: wp.array[wp.transform], body_com: wp.array[wp.vec3], joint_type: wp.array[int],
        joint_enabled: wp.array[bool], joint_parent: wp.array[int], joint_child: wp.array[int],
        joint_X_p: wp.array[wp.transform], joint_X_c: wp.array[wp.transform], joint_axis: wp.array[wp.vec3],
        joint_rod_rest_kb_local: wp.array[wp.vec3], joint_rod_rest_twist: wp.array[float],
        joint_qd_start: wp.array[int], joint_target_q_start: wp.array[int], joint_constraint_start: wp.array[int],
        joint_penalty_k: wp.array[float], joint_rho: wp.array[float], joint_material_k: wp.array[float],
        joint_penalty_kd: wp.array[float], joint_sigma_start: wp.array[wp.vec3], joint_C_fric: wp.array[wp.vec3],
        joint_target_ke: wp.array[float], joint_target_kd: wp.array[float], joint_target_q: wp.array[float],
        joint_target_qd: wp.array[float], joint_limit_lower: wp.array[float], joint_limit_upper: wp.array[float],
        joint_limit_ke: wp.array[float], joint_limit_kd: wp.array[float],
        joint_drive_limit_support: wp.array[float], joint_drive_lambda: wp.array[float],
        joint_limit_lambda: wp.array[float], joint_lambda_lin: wp.array[wp.vec3],
        joint_lambda_ang: wp.array[wp.vec3], joint_C0_lin: wp.array[wp.vec3], joint_C0_ang: wp.array[wp.vec3],
        joint_is_hard: wp.array[wp.int32], stab_alpha: float, joint_compliant_alm: int,
        joint_dof_dim: wp.array2d[int], joint_rest_angle: wp.array[float], joint_angle_prev: wp.array[float],
        dt: float,
    ):
        # Compile-only (point 4 of the module docstring): bodies are refused, so this is never launched.
        f, tau, h_ll, h_al, h_aa = rigid.evaluate_joint_force_hessian(
            body_index, joint_index, body_q, body_q_prev, body_q_rest, body_com, joint_type, joint_enabled,
            joint_parent, joint_child, joint_X_p, joint_X_c, joint_axis, joint_rod_rest_kb_local,
            joint_rod_rest_twist, joint_qd_start, joint_target_q_start, joint_constraint_start, joint_rho,
            joint_material_k, 0.0, 0.0, joint_penalty_kd, joint_sigma_start, joint_C_fric, joint_target_ke,
            joint_target_kd, joint_target_q, joint_target_qd, joint_limit_lower, joint_limit_upper, joint_limit_ke,
            joint_limit_kd, joint_drive_limit_support, joint_drive_lambda, joint_limit_lambda, joint_lambda_lin,
            joint_lambda_ang, joint_C0_lin, joint_C0_ang, stab_alpha, joint_dof_dim, joint_rest_angle,
            joint_angle_prev, dt)
        return f, tau, h_ll, h_al, h_aa

    # Warp resolves wp.func names from the module globals when it first compiles the module, so rebinding them
    # before the first launch is enough.
    for module in (kernels, vbd_access):
        module.damp_collision = damp_collision
        module.evaluate_joint_force_hessian = evaluate_joint_force_hessian
    kernels.body_particle_contact = body_particle_contact
    vbd_access.forward_step = forward_step

    def deformable(**options):
        """``NeDODeformable`` with clipped group statistics ("Gradient normalisation" in the module docstring). The
        checkpoint reader accepts only the exact class, so the methods are set on the instance."""
        optimizer = NeDODeformable(**options)
        upstream_bind = optimizer.bind

        def bind(solver):
            upstream_bind(solver)
            group, free = wp.to_torch(optimizer._group).long(), wp.to_torch(optimizer._free)
            optimizer._members = [torch.nonzero((group == g) & free).flatten()
                                  for g in range(optimizer.graph.group_count)]
            optimizer._clipped = wp.zeros_like(optimizer._gradient)

        def clip_statistics():
            # Peak per group of the gradient clipped at gradient_clip (or the tighter mesh cap) times the group's
            # gradient_quantile norm; the clipped gradient goes to _clipped for the RMS.
            self = optimizer
            gradient = wp.to_torch(self._gradient)
            norm = gradient.norm(dim=1)
            bound = torch.full_like(norm, float('inf'))
            for members in self._members:
                if len(members):
                    level = torch.quantile(norm[members], DEFAULTS['gradient_quantile'])
                    if level > 0:
                        factor = (self.solver._clip_factor[members] if self.solver._body_dat
                                  else DEFAULTS['gradient_clip'])
                        bound[members] = factor * level
            clipped = wp.to_torch(self._clipped)
            torch.mul(gradient, (bound / norm.clamp_min(1e-30)).clamp(max=1.)[:, None], out=clipped)
            peak = wp.to_torch(self._peak)[:, 0]
            peak.zero_()
            peak.scatter_reduce_(0, wp.to_torch(self._group).long(), clipped.abs().amax(dim=1), reduce='amax')

        def iterate(data, clear_history):
            # NeDODeformable.iterate (newton-neural PR #8, 64911417) with the statistics taken from clip_statistics.
            self, ok = optimizer, optimizer_kernels
            if clear_history:
                self._apply_history_option()
            count = self.graph.node_count
            self._peak.zero_()
            self._scaled_squares.zero_()
            self._launch(ok.evaluate_particle_gradient, count, [self._particle_forces, self._free, self._group],
                         [self._gradient, self._peak])
            self.clip_statistics()
            self._launch(ok.accumulate_scaled_squares, count, [self._clipped, self._group, self._peak],
                         [self._scaled_squares])
            self.fit_frames(self._wp_particle_q)
            self._launch(ok.evaluate_particle_features, count, [
                self._gradient, self._wp_last_gradient, self._wp_last_update, self._wp_frames, self._group,
                self._peak, self._scaled_squares, self._free_count, self._wp_log_scale], [self._wp_features])
            direction = self._network()
            self._launch(ok.evaluate_particle_update, count,
                         [direction, self._wp_new_log_scale, self._wp_frames, self._free, self._group],
                         [self._wp_proposed])
            return self._proposed

        optimizer.bind, optimizer.clip_statistics, optimizer.iterate = bind, clip_statistics, iterate
        return optimizer

    class _SolverVBD19(newton.solvers.SolverVBD):
        def __init__(self, model, **options):
            options.pop('rigid_compliant_alm', None)  # point 3
            super().__init__(model, **options)

    class SolverNeDO19(SolverNeDO, _SolverVBD19):
        """``SolverNeDO`` on Newton 1.9 (see the module docstring)."""

        def __init__(self, model, **options):
            if model.body_count and not options.get('integrate_with_external_rigid_solver', False):
                raise NotImplementedError(
                    'NeDO on Newton 1.9 steps particles only: Newton 1.9 removed the plain-penalty joint and contact '
                    'rows that NeDO rigid was trained on. Use vbd_backend "vbd", or an external rigid solver.')
            if model.particle_count and options.get('particle_optimizer') is None:
                # Step-scale carry ("Step-scale history" in the module docstring).
                options['particle_optimizer'] = deformable(checkpoint=checkpoint_path(), history_at_step_start='carry')
            options.setdefault('iterations', DEFAULTS['iterations'])  # "Iterations" in the module docstring
            self._body_dat = options.pop('particle_body_dat', 'all')
            if self._body_dat not in (False, 'bodies', 'all'):
                raise ValueError(f"particle_body_dat must be False, 'bodies' or 'all', got {self._body_dat!r}")
            super().__init__(model, **options)
            self._precision_fallback = None
            if self.precision is Precision.TF32 and isinstance(self.particle_optimizer, NeDODeformable):
                optimizer = self.particle_optimizer
                network = optimizer._network

                prefix = (f'the deployed network of {type(optimizer).__name__} '
                          'differs from its eager call in IEEE float32 by ')

                def validated_network():
                    # PR #8 raises its first-call tolerance failure as a plain RuntimeError ("Torch shim").
                    try:
                        return network()
                    except RuntimeError as exc:
                        if optimizer.precision is not Precision.TF32 or not str(exc).startswith(prefix):
                            raise
                        self._precision_fallback = str(exc)
                    self.precision = Precision.FP32
                    optimizer._deploy(self)
                    output = network()  # validated FP32 output on the same inputs
                    logging.getLogger(__name__).warning('NeDO switched to validated FP32: %s', self._precision_fallback)
                    return output

                optimizer._network = validated_network
            # Particle-side Divide and Truncate against the shapes ("Shape truncation" in the module docstring).
            if not (model.particle_count and model.shape_count):
                self._body_dat = False
            self._dat_rows = None
            self._step_state_out = None  # state_out of the step being solved (set by _advance)
            if self._body_dat:
                self._dat_body_ts = wp.ones(max(model.body_count, 1), dtype=float, device=self.device)
                self._dat_particle_ts = wp.ones(model.particle_count, dtype=float, device=self.device)
                self._dat_axes = wp.zeros(model.particle_count, dtype=wp.mat33, device=self.device)
                self._closest = wp.zeros(model.particle_count, dtype=float, device=self.device)
                self._mesh_clip = wp.full(model.particle_count, DEFAULTS['gradient_clip'], dtype=float,
                                          device=self.device)
                self._clip_factor = wp.to_torch(self._mesh_clip)
                self._swept_push = wp.zeros(model.particle_count, dtype=wp.vec3, device=self.device)

        def diagnostics(self):
            return {'precision': self.precision.value, 'precision_fallback': self._precision_fallback}

        def _penetration_free_truncation(self, state, contacts):
            model = self.model
            wp.launch(mask_fixed_displacements, dim=model.particle_count, inputs=[model.particle_flags,
                      model.particle_inv_mass], outputs=[self.particle_displacements], device=self.device)
            if not self._body_dat or contacts is None:
                return super()._penetration_free_truncation(state, contacts)
            gamma = self.dat_conservative_bound_relaxation
            max_displacement = wp.inf
            self.truncation_ts.fill_(1.0)
            # Self-contact planes and displacement bound exactly as Newton's _penetration_free_truncation.
            if self.particle_enable_self_contact:
                max_displacement = self._self_contact_query_radius * gamma * 0.5
                wp.launch(particle_kernels.apply_planar_truncation_parallel_by_collision,
                          dim=self.particle_self_contact_evaluation_kernel_launch_size, inputs=[
                              self.pos_prev_collision_detection, self.particle_displacements, model.tri_indices,
                              model.edge_indices, self.trimesh_collision_info, gamma],
                          outputs=[self.truncation_ts], device=self.device)
            # The external rigid solver has already moved the bodies, so the shapes stand still during the particle
            # solve: reference pose = current pose = state_out.body_q, and only the particle side is truncated.
            body_q = (state if self._step_state_out is None else self._step_state_out).body_q
            rows = contacts.soft_contact_indices
            if self._body_dat == 'bodies':
                if self._dat_rows is None or self._dat_rows.shape[0] != rows.shape[0]:
                    self._dat_rows = wp.empty_like(rows)
                wp.launch(body_rows_only, dim=rows.shape[0], inputs=[contacts.soft_contact_count, rows,
                          contacts.soft_contact_shape, model.shape_body], outputs=[self._dat_rows], device=self.device)
                rows = self._dat_rows
            # Body planes into their own scalars, applied along the closest row normal (KG-CLOTH-009: scaling the whole
            # displacement froze a squeezed particle, so it could not follow lifting fingers).
            self._dat_particle_ts.fill_(1.0)
            self._dat_axes.zero_()
            wp.launch(rigid.apply_rigid_soft_truncation, dim=contacts.soft_contact_max, inputs=[
                contacts.soft_contact_count, rows, contacts.soft_contact_shape,
                contacts.soft_contact_body_pos, contacts.soft_contact_normal, contacts.soft_contact_barycentric,
                contacts.soft_contact_rigid_indices, model.shape_body, model.shape_transform, model.shape_scale,
                model.shape_source_ptr, self.pos_prev_collision_detection, self.particle_displacements,
                body_q, body_q, model.body_com, gamma, False],
                outputs=[self._dat_particle_ts, self._dat_body_ts], device=self.device)
            self._closest.fill_(1.0e9)
            args = [contacts.soft_contact_count, rows, contacts.soft_contact_shape, model.shape_body,
                    contacts.soft_contact_body_pos, contacts.soft_contact_normal, body_q,
                    self.pos_prev_collision_detection]
            wp.launch(row_distance_min, dim=contacts.soft_contact_max, inputs=args, outputs=[self._closest],
                      device=self.device)
            wp.launch(row_normal_of_min, dim=contacts.soft_contact_max, inputs=args + [self._closest],
                      outputs=[self._dat_axes], device=self.device)
            wp.launch(truncate_along_contact_axis, dim=model.particle_count, inputs=[
                self._dat_axes, self._dat_particle_ts], outputs=[self.particle_displacements], device=self.device)
            wp.launch(particle_kernels.apply_truncation_ts, dim=model.particle_count, inputs=[
                self.pos_prev_collision_detection, self.particle_displacements, self.truncation_ts,
                max_displacement],
                outputs=[self.particle_displacements, state.particle_q], device=self.device)

        def _advance(self, state_in, state_out, control, contacts, dt, observables):
            self._step_state_out = state_out
            if self._body_dat:
                self._mesh_clip.fill_(DEFAULTS['gradient_clip'])
            if self._body_dat and contacts is not None:
                self._push_swept_particles(state_in, contacts, state_out.body_q, clip=self._mesh_clip)
            super()._advance(state_in, state_out, control, contacts, dt, observables)
            if self._body_dat and contacts is not None:
                self._push_swept_particles(state_out, contacts, state_out.body_q, previous_q=self.particle_q_prev)

        def _push_swept_particles(self, state, contacts, body_q, previous_q=None, clip=None):
            # Before and after the step: particles a body moved over are pushed swept_clearance_m in front of its
            # contact planes (pinch rule 2 in the module docstring).
            self._swept_push.zero_()
            wp.launch(swept_particle_push, dim=contacts.soft_contact_max, inputs=[
                contacts.soft_contact_count, contacts.soft_contact_indices, contacts.soft_contact_shape,
                self.model.shape_body, contacts.soft_contact_body_pos, contacts.soft_contact_normal, body_q,
                state.particle_q, contacts._soft_contact_mesh_features], outputs=[self._swept_push], device=self.device)
            data = contacts._soft_contact_mesh_data
            if data is not None:
                model = self.model
                wp.launch(mesh_particle_push, dim=len(data.vertex_pairs), inputs=[
                    data.vertex_pairs, model.shape_body, model.shape_flags, model.shape_transform, model.shape_scale,
                    model.shape_source_ptr, model._shape_mesh_properties, model.shape_collision_aabb_lower,
                    model.shape_collision_aabb_upper, model.shape_margin, model.particle_radius, state.body_q, body_q,
                    state.particle_q if previous_q is None else previous_q, state.particle_q, model.particle_flags,
                    model.tri_indices, self.particle_adjacency, clip],
                    outputs=[self._swept_push], device=self.device)
            wp.launch(apply_push, dim=self.model.particle_count,
                      inputs=[self._swept_push, self.model.particle_flags, self.model.particle_inv_mass],
                      outputs=[state.particle_q], device=self.device)

        def _solve_rigid_body_iteration(self, state_in, control, contacts, dt, world_residual=None):
            SolverNeDO._solve_rigid_body_iteration(self, state_in, self._step_state_out, control, contacts, dt)

        def _solve_particle_iteration(self, state_in, state_out, contacts, dt, world_residual=None):
            SolverNeDO._solve_particle_iteration(self, state_in, state_out, contacts, dt)

    return SolverNeDO19
