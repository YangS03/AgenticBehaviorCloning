"""Backend-agnostic contact-driven writing and absorbent wet-surface effect (effects/common/writing).

Reads rigid contacts from MuJoCo and deformable shell contacts via the neutral ``ShellContactProvider`` protocol
(never imports any backend). Shares ``SurfaceCanvas`` (built on ``surface.contamination.TexelAtlas``) for both
pen ink deposition and liquid film/absorbent wetness with an exact ``int64`` nanoliter lifecycle ledger.
"""
from __future__ import annotations

import math

import numpy as np

from ars.base.contracts.physics.contacts import ShellContactProvider
from ars.base.contracts.physics.effects import WRITING, Effect
from ars.base.contracts.scene.rules import resolve
from ars.base.contracts.world_frame import rotation_matrix
from ars.base.sim.solvers import mujoco_solver
from ars.world.physics.effects.common.writing.canvas import VOL_SCALE, SurfaceCanvas
from ars.world.physics.effects.common.writing.checkpoint import WritingCheckpoint
from ars.world.physics.effects.common.writing.readout import TargetMatcher, canvas_readout

PARK_Z = -50.0


def _closest_point_on_triangles(points: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray):
    """For each point in ``points`` [P, 3], find closest triangle among ``(v0, v1, v2)`` [F, 3].

    Returns ``(min_dist [P], tri_idx [P], bary [P, 3])``. Vectorized over triangles per point batch.
    """
    p_count = len(points)
    f_count = len(v0)
    if p_count == 0 or f_count == 0:
        return np.zeros(0), np.zeros(0, dtype=np.int64), np.zeros((0, 3))
    ab = v1 - v0  # [F, 3]
    ac = v2 - v0  # [F, 3]
    d_ab_ab = np.einsum('ij,ij->i', ab, ab)
    d_ab_ac = np.einsum('ij,ij->i', ab, ac)
    d_ac_ac = np.einsum('ij,ij->i', ac, ac)
    denom = np.maximum(d_ab_ab * d_ac_ac - d_ab_ac * d_ab_ac, 1e-18)

    out_dist = np.full(p_count, np.inf, dtype=np.float64)
    out_tri = np.zeros(p_count, dtype=np.int64)
    out_bary = np.zeros((p_count, 3), dtype=np.float64)

    # Process in chunks to bound peak memory even on dense meshes.
    chunk = 64
    for start in range(0, p_count, chunk):
        pts = points[start:start + chunk]  # [B, 3]
        ap = pts[:, None, :] - v0[None, :, :]  # [B, F, 3]
        d1 = np.einsum('bfi,fi->bf', ap, ab)
        d2 = np.einsum('bfi,fi->bf', ap, ac)
        # Barycentric coordinates of projection onto triangle plane, clamped to simplex.
        s = (d_ac_ac[None, :] * d1 - d_ab_ac[None, :] * d2) / denom[None, :]
        t = (d_ab_ab[None, :] * d2 - d_ab_ac[None, :] * d1) / denom[None, :]
        s = np.clip(s, 0.0, 1.0)
        t = np.clip(t, 0.0, 1.0)
        over = s + t > 1.0
        if np.any(over):
            inv = 1.0 / np.where(over, s + t, 1.0)
            s = np.where(over, s * inv, s)
            t = np.where(over, t * inv, t)
        w0 = 1.0 - s - t
        proj = w0[..., None] * v0[None, :, :] + s[..., None] * v1[None, :, :] + t[..., None] * v2[None, :, :]
        diff = pts[:, None, :] - proj
        d2_mat = np.einsum('bfi,bfi->bf', diff, diff)
        best = np.argmin(d2_mat, axis=1)
        rows = np.arange(len(pts))
        out_dist[start:start + chunk] = np.sqrt(d2_mat[rows, best])
        out_tri[start:start + chunk] = best
        out_bary[start:start + chunk, 0] = w0[rows, best]
        out_bary[start:start + chunk, 1] = s[rows, best]
        out_bary[start:start + chunk, 2] = t[rows, best]
    return out_dist, out_tri, out_bary


class _SurfaceSlot:
    """Live runtime state for one ``WritingSurface``."""

    def __init__(self, spec, canvas: SurfaceCanvas, *, rigid_shape: int = -1, rigid_body: int = -1,
                 tool_bodies: dict[str, int] | None = None, edge_uvs: np.ndarray | None = None):
        self.spec = spec
        self.canvas = canvas
        self.rigid_shape = int(rigid_shape)
        self.rigid_body = int(rigid_body)
        self.tool_bodies = dict(tool_bodies or {})
        self.matcher = TargetMatcher(canvas, spec.target_pattern) if spec.target_pattern is not None else None
        self.prev_uv: dict[str, tuple[float, float] | None] = {t.name: None for t in spec.tools}
        self.ink_remaining: dict[str, float | None] = {t.name: t.ink_capacity for t in spec.tools}
        self.edge_uvs = edge_uvs
        self.applied_scales = (np.ones(len(edge_uvs), dtype=np.float64)
                               if (edge_uvs is not None and spec.absorbent is not None
                                   and spec.absorbent.kind == 'absorbent'
                                   and spec.absorbent.bending_soften_min < 1.0)
                               else None)
        self._soften_cooldown = 0
        self.front_texture = canvas.side_provider('front')
        self.back_texture = canvas.side_provider('back')


class WritingEffect(Effect):
    """Contact-driven pen writing and shared absorbent wet-surface response."""

    info = WRITING
    checks_every_step = False

    def __init__(self, execution):
        self.execution = execution
        self.config = execution.config.writing
        self.shell_provider: ShellContactProvider | None = None
        self.surfaces: list[_SurfaceSlot] = []
        self.displays = []  # display.KeyDisplay per SceneConfig.writing.displays entry
        self._rigid = None
        self._geom_to_shape = None
        self._wrench_scratch = np.zeros(6)
        self._particle_spans: list[tuple[str, int, int, int]] = []
        self.particle_rem_q: np.ndarray | None = None
        self._initial_rem_q: np.ndarray | None = None

    def start(self, states):
        ex = self.execution
        model = ex.model
        # Discover generic ShellContactProvider without naming or importing any backend.
        self.shell_provider = next((e for e in ex.effects if isinstance(e, ShellContactProvider)), None)
        self._rigid = mujoco_solver(ex.solver)
        if self._rigid is not None:
            self._geom_to_shape = self._rigid.mjc_geom_to_newton_shape.numpy()[0]

        body_labels = list(model.body_label) if model.body_count else []
        shape_labels = list(model.shape_label) if model.shape_count else []
        shape_body = model.shape_body.numpy() if model.shape_count else np.zeros(0, dtype=np.int32)
        shape_scale = model.shape_scale.numpy() if model.shape_count else np.zeros((0, 3), dtype=np.float32)

        self.surfaces = []
        for spec in self.config.surfaces:
            tool_bodies = {}
            for tool in spec.tools:
                tool_bodies[tool.name] = int(resolve(body_labels, tool.body))
            abs_cfg = spec.absorbent
            cap = abs_cfg.capacity_ml_per_m2 if abs_cfg is not None else 140.0
            darken = abs_cfg.darken if abs_cfg is not None else 0.0
            back_bleed = abs_cfg.back_bleed if abs_cfg is not None else 0.0
            tint = abs_cfg.tint if abs_cfg is not None else None

            if spec.target_kind == 'cloth_uipc':
                if self.shell_provider is None:
                    raise RuntimeError(f'writing surface {spec.name!r}: no ShellContactProvider active')
                bounds = self.shell_provider.cloth_rest_bounds(spec.target)
                edge_uvs = self.shell_provider.cloth_edge_uvs(spec.target)
                canvas = SurfaceCanvas(bounds, spec.resolution, base_color=spec.base_color,
                                       back_color=spec.back_color, capacity_ml_per_m2=cap,
                                       darken=darken, back_bleed=back_bleed, tint=tint)
                self.surfaces.append(_SurfaceSlot(spec, canvas, tool_bodies=tool_bodies, edge_uvs=edge_uvs))
            else:
                shape_idx = self._find_rigid_shape(spec.target, body_labels, shape_labels, shape_body)
                half = shape_scale[shape_idx]
                bounds = ((-float(half[0]), -float(half[1])), (float(half[0]), float(half[1])))
                canvas = SurfaceCanvas(bounds, spec.resolution, base_color=spec.base_color,
                                       back_color=spec.back_color, capacity_ml_per_m2=cap,
                                       darken=darken, back_bleed=back_bleed, tint=tint)
                self.surfaces.append(_SurfaceSlot(spec, canvas, rigid_shape=shape_idx,
                                                  rigid_body=int(shape_body[shape_idx]),
                                                  tool_bodies=tool_bodies))

        self._init_particle_ledger()
        from ars.world.physics.effects.common.writing.display import KeyDisplay
        self.displays = [KeyDisplay(spec, ex) for spec in self.config.displays]

    @staticmethod
    def _find_rigid_shape(target: str, body_labels: list[str], shape_labels: list[str], shape_body: np.ndarray) -> int:
        # Match by body label first, then by shape label prefix/exact match.
        for b_idx, label in enumerate(body_labels):
            if label == target or label.endswith('/' + target):
                hits = np.flatnonzero(shape_body == b_idx)
                if len(hits):
                    return int(hits[0])
        for s_idx, label in enumerate(shape_labels):
            if label == target or label.startswith(target + '/') or label.endswith('/' + target):
                return int(s_idx)
        raise ValueError(f'writing surface target rigid shape {target!r} not found in model')

    def _init_particle_ledger(self):
        ex = self.execution
        has_absorbent = any(s.spec.absorbent is not None for s in self.surfaces)
        particles = getattr(ex.config, 'particles', ())
        if not has_absorbent or not particles or not ex.model.particle_count:
            self._particle_spans = []
            self.particle_rem_q = None
            self._initial_rem_q = None
            return
        from ars.world.physics.core.particles.seeding import recipe
        span_map = {name: (int(a), int(b)) for name, a, b in ex.particle_spans}
        rem = np.zeros(ex.model.particle_count, dtype=np.int64)
        spans = []
        for entity in particles:
            if entity.name not in span_map:
                continue
            start, end = span_map[entity.name]
            kind, spacing, _ = recipe(entity)
            if kind.phase != 'liquid':
                continue
            vol_nl = max(1, int(round((float(spacing) ** 3) * VOL_SCALE)))
            rem[start:end] = vol_nl
            spans.append((entity.name, start, end, vol_nl))
        self._particle_spans = spans
        self.particle_rem_q = rem
        self._initial_rem_q = rem.copy()

    def _rigid_contacts_for_slot(self, slot: _SurfaceSlot, body_q: np.ndarray, body_qd: np.ndarray):
        """Query simulated MuJoCo rigid contacts between ``slot.rigid_shape`` and ``slot.tool_bodies``."""
        if self._rigid is None or not slot.tool_bodies:
            return []
        model = self.execution.model
        shape_body = model.shape_body.numpy()
        shape_tf = model.shape_transform.numpy()
        target_shape = slot.rigid_shape
        tool_body_set = set(slot.tool_bodies.values())

        # Surface world pose.
        sb = slot.rigid_body
        local_tf = shape_tf[target_shape]
        if sb >= 0:
            bp = body_q[sb]
            r_b = np.asarray(rotation_matrix(bp[3:7]), dtype=np.float64)
            s_pos = bp[:3].astype(np.float64) + r_b @ local_tf[:3].astype(np.float64)
            s_rot = r_b @ np.asarray(rotation_matrix(local_tf[3:7]), dtype=np.float64)
            s_vel = body_qd[sb, :3].astype(np.float64)
        else:
            s_pos = local_tf[:3].astype(np.float64)
            s_rot = np.asarray(rotation_matrix(local_tf[3:7]), dtype=np.float64)
            s_vel = np.zeros(3, dtype=np.float64)

        rows = []
        mapping = self._geom_to_shape
        if self._rigid.use_mujoco_cpu:
            import mujoco
            d = self._rigid.mj_data
            c = d.contact
            ncon = int(d.ncon)
            for i in range(ncon):
                if c.efc_address[i] < 0:
                    continue
                g0, g1 = int(c.geom[i, 0]), int(c.geom[i, 1])
                s0 = int(mapping[g0]) if 0 <= g0 < len(mapping) else -1
                s1 = int(mapping[g1]) if 0 <= g1 < len(mapping) else -1
                if s0 == target_shape and s1 >= 0 and int(shape_body[s1]) in tool_body_set:
                    tb, sign = int(shape_body[s1]), 1.0
                elif s1 == target_shape and s0 >= 0 and int(shape_body[s0]) in tool_body_set:
                    tb, sign = int(shape_body[s0]), -1.0
                else:
                    continue
                mujoco.mj_contactForce(self._rigid.mj_model, d, i, self._wrench_scratch)
                fn = float(self._wrench_scratch[0])
                if fn <= 0.0:
                    continue
                pt = np.asarray(c.pos[i], dtype=np.float64)
                normal = np.asarray(c.frame[i, :3], dtype=np.float64) * sign
                local_pt = s_rot.T @ (pt - s_pos)
                v_rel = body_qd[tb, :3].astype(np.float64) - s_vel
                rows.append((tb, pt, (float(local_pt[0]), float(local_pt[1])), normal, fn, v_rel))
        else:
            import mujoco_warp as mjw
            import warp as wp
            d = self._rigid.mjw_data
            ncon = int(d.nacon.numpy()[0])
            if ncon <= 0:
                return rows
            ids = wp.array(np.arange(ncon, dtype=np.int32), dtype=wp.int32, device=model.device)
            forces = wp.empty(ncon, dtype=wp.spatial_vector, device=model.device)
            mjw.contact_force(self._rigid.mjw_model, d, ids, False, forces)
            geoms = d.contact.geom.numpy()[:ncon]
            poss = d.contact.pos.numpy()[:ncon]
            frames = d.contact.frame.numpy()[:ncon]
            f_arr = forces.numpy()[:ncon]
            for i in range(ncon):
                g0, g1 = int(geoms[i, 0]), int(geoms[i, 1])
                s0 = int(mapping[g0]) if 0 <= g0 < len(mapping) else -1
                s1 = int(mapping[g1]) if 0 <= g1 < len(mapping) else -1
                if s0 == target_shape and s1 >= 0 and int(shape_body[s1]) in tool_body_set:
                    tb, sign = int(shape_body[s1]), 1.0
                elif s1 == target_shape and s0 >= 0 and int(shape_body[s0]) in tool_body_set:
                    tb, sign = int(shape_body[s0]), -1.0
                else:
                    continue
                fn = float(f_arr[i, 0])
                if fn <= 0.0:
                    continue
                pt = np.asarray(poss[i], dtype=np.float64)
                normal = np.asarray(frames[i, 0], dtype=np.float64) * sign
                local_pt = s_rot.T @ (pt - s_pos)
                v_rel = body_qd[tb, :3].astype(np.float64) - s_vel
                rows.append((tb, pt, (float(local_pt[0]), float(local_pt[1])), normal, fn, v_rel))
        return rows

    def _step_writing(self, state, dt: float, body_q: np.ndarray, body_qd: np.ndarray) -> None:
        cloth_targets = {s.spec.target for s in self.surfaces if s.spec.target_kind == 'cloth_uipc' and s.spec.tools}
        shell_contacts = (self.shell_provider.shell_contacts(cloth_targets)
                          if (cloth_targets and self.shell_provider is not None) else [])

        for slot in self.surfaces:
            if not slot.spec.tools:
                continue
            if slot.spec.target_kind == 'cloth_uipc':
                raw_contacts = [
                    (c.body, np.asarray(c.point_world, dtype=np.float64), c.cloth_uv,
                     np.asarray(c.normal_world, dtype=np.float64), float(c.normal_force),
                     np.asarray(c.rel_velocity, dtype=np.float64))
                    for c in shell_contacts if c.cloth_name == slot.spec.target
                ]
            else:
                raw_contacts = self._rigid_contacts_for_slot(slot, body_q, body_qd)

            for tool in slot.spec.tools:
                tb = slot.tool_bodies[tool.name]
                bp = body_q[tb]
                r_b = np.asarray(rotation_matrix(bp[3:7]), dtype=np.float64)
                tip_w = bp[:3].astype(np.float64) + r_b @ np.asarray(tool.tip_local, dtype=np.float64)
                axis_w = r_b @ np.asarray(tool.axis_local, dtype=np.float64)

                # Filter genuine simulated contacts near the pen tip.
                matched = []
                for cb, pt, uv, normal, fn, v_rel in raw_contacts:
                    if cb != tb or fn <= 0.0:
                        continue
                    if float(np.linalg.norm(pt - tip_w)) <= tool.tip_radius_m:
                        matched.append((uv, normal, fn, v_rel))
                if not matched:
                    slot.prev_uv[tool.name] = None
                    continue

                total_f = sum(m[2] for m in matched)
                if total_f <= tool.min_load:
                    slot.prev_uv[tool.name] = None
                    continue

                u = sum(m[0][0] * m[2] for m in matched) / total_f
                v = sum(m[0][1] * m[2] for m in matched) / total_f
                n_w = sum(m[1] * m[2] for m in matched) / total_f
                n_norm = float(np.linalg.norm(n_w))
                n_w = n_w / n_norm if n_norm > 1e-12 else np.array([0.0, 0.0, 1.0])
                v_rel = sum(m[3] * m[2] for m in matched) / total_f

                # Tilt: cos(angle between barrel axis and surface normal).
                cos_tilt = abs(float(np.dot(axis_w, n_w)))
                if cos_tilt < tool.tilt_min_cos:
                    slot.prev_uv[tool.name] = None
                    continue
                tilt_dark = min(1.0, (cos_tilt - tool.tilt_min_cos) / max(0.30, 0.85 - tool.tilt_min_cos))
                tilt_widen = 1.0 + tool.tilt_widen * (1.0 - cos_tilt)

                # Contact force -> width & darkness.
                f_norm = min(1.5, (total_f - tool.min_load) / (tool.reference_load - tool.min_load))
                f_unit = min(1.0, max(0.0, f_norm))
                radius = (tool.min_radius_m + (tool.max_radius_m - tool.min_radius_m) * (f_unit ** 0.7)) * tilt_widen

                # Tangent speed -> darkness inversely proportional to speed.
                v_tan_vec = v_rel - float(np.dot(v_rel, n_w)) * n_w
                v_tan = float(np.linalg.norm(v_tan_vec))
                speed_dark = 1.0 / (1.0 + v_tan / tool.v_ref)

                # Optional finite ink supply.
                rem = slot.ink_remaining[tool.name]
                if rem is not None:
                    if rem <= 0.0:
                        slot.prev_uv[tool.name] = None
                        continue
                    supply = min(1.0, rem / max(1e-6, 0.15 * float(tool.ink_capacity)))
                else:
                    supply = 1.0

                dt_scale = max(0.25, float(dt) * 50.0)
                amount = min(0.95, 0.28 * tool.rate * dt_scale * (0.35 + 0.65 * f_unit) * tilt_dark * speed_dark * supply)
                prev = slot.prev_uv[tool.name]
                if prev is not None and math.hypot(u - prev[0], v - prev[1]) <= 0.04:
                    u0, v0 = prev
                else:
                    u0, v0 = u, v
                added = slot.canvas.deposit_stroke(u0, v0, u, v, radius, amount, tool.color)
                slot.prev_uv[tool.name] = (u, v)
                if rem is not None and added > 0.0:
                    seg = max(math.hypot(u - u0, v - v0), 0.35 * radius)
                    slot.ink_remaining[tool.name] = max(0.0, rem - seg * (0.35 + 0.65 * f_unit))

    def _step_absorbent(self, state, dt: float, body_q: np.ndarray) -> None:
        absorbent_slots = [s for s in self.surfaces if s.spec.absorbent is not None]
        if not absorbent_slots:
            return

        # 1. Liquid particle consumption into the shared surface canvas using exact int64 nL ledger.
        if self.particle_rem_q is not None and state.particle_q is not None and self.execution.model.particle_flags is not None:
            from ars.world.physics.core.particles.measures import ACTIVE
            flags = self.execution.model.particle_flags.numpy()
            pq = state.particle_q.numpy()
            pqd = state.particle_qd.numpy()
            deactivated = False

            for slot in absorbent_slots:
                resp = slot.spec.absorbent
                allowed = set(resp.liquids)
                candidate_indices = []
                for name, start, end, _ in self._particle_spans:
                    if allowed and name not in allowed:
                        continue
                    active_local = np.flatnonzero(((flags[start:end] & ACTIVE) != 0) & (self.particle_rem_q[start:end] > 0))
                    if len(active_local):
                        candidate_indices.append(active_local + start)
                if not candidate_indices:
                    continue
                pids = np.concatenate(candidate_indices)
                pts = pq[pids].astype(np.float64)
                rad = float(resp.contact_radius_m)

                if slot.spec.target_kind == 'cloth_uipc' and self.shell_provider is not None:
                    verts, rest_uv, faces = self.shell_provider.cloth_live_mesh(slot.spec.target)
                    lo = verts.min(axis=0) - rad
                    hi = verts.max(axis=0) + rad
                    in_box = np.all((pts >= lo) & (pts <= hi), axis=1)
                    if not np.any(in_box):
                        continue
                    near_pids = pids[in_box]
                    near_pts = pts[in_box]
                    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
                    dists, tri_idx, bary = _closest_point_on_triangles(near_pts, v0, v1, v2)
                    hit = np.flatnonzero(dists <= rad)
                    if not len(hit):
                        continue
                    frac = 1.0 - math.exp(-float(resp.absorb_rate_s) * float(dt))
                    for h_i in hit:
                        p = int(near_pids[h_i])
                        rem_nl = int(self.particle_rem_q[p])
                        if rem_nl <= 0:
                            continue
                        f_i = int(tri_idx[h_i])
                        uv_hit = (bary[h_i, 0] * rest_uv[faces[f_i, 0]]
                                  + bary[h_i, 1] * rest_uv[faces[f_i, 1]]
                                  + bary[h_i, 2] * rest_uv[faces[f_i, 2]])
                        want = max(1, int(round(rem_nl * frac)))
                        if rem_nl - want <= int(0.15 * self._initial_rem_q[p]):
                            want = rem_nl
                        taken = slot.canvas.absorb_nl(float(uv_hit[0]), float(uv_hit[1]), rad * 0.85, want)
                        if taken > 0:
                            self.particle_rem_q[p] -= taken
                            if self.particle_rem_q[p] <= 0:
                                flags[p] &= ~ACTIVE
                                pq[p] = (0.0, 0.0, PARK_Z)
                                pqd[p] = (0.0, 0.0, 0.0)
                                deactivated = True
                elif slot.spec.target_kind == 'rigid' and slot.rigid_shape >= 0:
                    model = self.execution.model
                    local_tf = model.shape_transform.numpy()[slot.rigid_shape]
                    half = model.shape_scale.numpy()[slot.rigid_shape]
                    sb = slot.rigid_body
                    if sb >= 0:
                        bp = body_q[sb]
                        r_b = np.asarray(rotation_matrix(bp[3:7]), dtype=np.float64)
                        s_pos = bp[:3].astype(np.float64) + r_b @ local_tf[:3].astype(np.float64)
                        s_rot = r_b @ np.asarray(rotation_matrix(local_tf[3:7]), dtype=np.float64)
                    else:
                        s_pos = local_tf[:3].astype(np.float64)
                        s_rot = np.asarray(rotation_matrix(local_tf[3:7]), dtype=np.float64)
                    loc = (pts - s_pos) @ s_rot
                    in_surf = ((np.abs(loc[:, 0]) <= half[0] + rad) & (np.abs(loc[:, 1]) <= half[1] + rad)
                               & (np.abs(loc[:, 2] - half[2]) <= rad))
                    hit = np.flatnonzero(in_surf)
                    if not len(hit):
                        continue
                    frac = 1.0 - math.exp(-float(resp.absorb_rate_s) * float(dt))
                    for h_i in hit:
                        p = int(pids[h_i])
                        rem_nl = int(self.particle_rem_q[p])
                        if rem_nl <= 0:
                            continue
                        want = max(1, int(round(rem_nl * frac)))
                        if rem_nl - want <= int(0.15 * self._initial_rem_q[p]):
                            want = rem_nl
                        taken = slot.canvas.absorb_nl(float(loc[h_i, 0]), float(loc[h_i, 1]), rad * 0.85, want)
                        if taken > 0:
                            self.particle_rem_q[p] -= taken
                            if self.particle_rem_q[p] <= 0:
                                flags[p] &= ~ACTIVE
                                pq[p] = (0.0, 0.0, PARK_Z)
                                pqd[p] = (0.0, 0.0, 0.0)
                                deactivated = True

            if deactivated:
                self.execution.model.particle_flags.assign(flags)
                state.particle_q.assign(pq)
                state.particle_qd.assign(pqd)
                if hasattr(self.execution, 'invalidate_graph'):
                    self.execution.invalidate_graph()

        # 2. Shared canvas dynamics (evaporation, wicking, wet-region ink bleed) + absorbent softening response.
        for slot in absorbent_slots:
            resp = slot.spec.absorbent
            if resp.evaporate_rate_s > 0.0:
                slot.canvas.evaporate(dt, resp.evaporate_rate_s)
            if resp.wicking_m2_s > 0.0 or resp.ink_bleed_m2_s > 0.0:
                slot.canvas.diffuse(dt, resp.wicking_m2_s, resp.ink_bleed_m2_s)
            if slot.applied_scales is not None and self.shell_provider is not None:
                if slot._soften_cooldown > 0:
                    slot._soften_cooldown -= 1
                else:
                    w_edge = slot.canvas.sample_wetness_at_uv(slot.edge_uvs)
                    target = 1.0 - (1.0 - float(resp.bending_soften_min)) * np.clip(w_edge, 0.0, 1.0)
                    diff = np.abs(target - slot.applied_scales)
                    min_edges = max(1, int(0.10 * len(target)))
                    if int(np.sum(diff >= float(resp.soften_step))) >= min_edges:
                        self.shell_provider.set_edge_bending_scale(slot.spec.target, target)
                        slot.applied_scales[:] = target
                        slot._soften_cooldown = 60

    def after_control(self, state, dt):
        if self.displays:
            joint_q = state.joint_q.numpy()
            for display in self.displays:
                display.step(joint_q, dt)
        if not self.surfaces:
            return
        body_q = state.body_q.numpy() if state.body_q is not None else np.zeros((0, 7), dtype=np.float32)
        body_qd = state.body_qd.numpy() if state.body_qd is not None else np.zeros((0, 6), dtype=np.float32)
        self._step_writing(state, dt, body_q, body_qd)
        self._step_absorbent(state, dt, body_q)

    def reset(self, states):
        for slot in self.surfaces:
            slot.canvas.reset()
            slot.prev_uv = {t.name: None for t in slot.spec.tools}
            slot.ink_remaining = {t.name: t.ink_capacity for t in slot.spec.tools}
            if slot.applied_scales is not None:
                changed = not np.allclose(slot.applied_scales, 1.0)
                slot.applied_scales.fill(1.0)
                if changed and self.shell_provider is not None:
                    self.shell_provider.set_edge_bending_scale(slot.spec.target, slot.applied_scales)
        if self._initial_rem_q is not None and self.particle_rem_q is not None:
            self.particle_rem_q[:] = self._initial_rem_q
        for display in self.displays:
            display.reset()

    def checkpoint(self, execution, providers):
        return WritingCheckpoint(self)

    def render(self):
        """Expose generic ``surface_textures`` channel consumed by renderers without naming this effect."""
        textures = {}
        for slot in self.surfaces:
            textures[slot.spec.target] = slot.front_texture
            if slot.spec.target_kind == 'cloth_uipc':
                textures[f'{slot.spec.target}:back'] = slot.back_texture
        for display in self.displays:  # keyed by shape label; the provider's projection maps it onto the box face
            textures[display.label] = display.texture
        return {'surface_textures': textures}

    def snapshot(self):
        out = {}
        for slot in self.surfaces:
            out[slot.spec.name] = canvas_readout(
                slot.canvas,
                matcher=slot.matcher,
                ink_threshold=slot.spec.ink_threshold,
                wet_threshold=slot.spec.wet_threshold,
                tool_ink=slot.ink_remaining if slot.spec.tools else None,
            )
        for display in self.displays:
            out[display.spec.name] = display.readout()
        return {'surface_canvas': out}

    def invariants(self, state):
        """EFF-02: each canvas's liquid ledger: what it absorbed less what evaporated is what its texels hold (exact
        int64 nL)."""
        ledger = [dict(quantity=f'{slot.spec.name} liquid', unit='nL', initial=0, sources=int(slot.canvas.ledger_nl[0]),
                       sinks=int(slot.canvas.ledger_nl[1]), parts=dict(texels=int(slot.canvas.absorbed_nl.sum())), tol_abs=0)
                  for slot in self.surfaces]
        return dict(ledger=ledger, bounds=[], rest={}, transitions=[], drawn={})

    def canvas(self, name: str) -> SurfaceCanvas:
        for slot in self.surfaces:
            if slot.spec.name == name:
                return slot.canvas
        for display in self.displays:
            if display.spec.name == name:
                return display.canvas
        raise KeyError(name)
