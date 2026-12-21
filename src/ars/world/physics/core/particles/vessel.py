"""General opening-surface exit and exterior-wall cling tracking for particle solvers (PBF & MPM).

Tracks every active liquid or granular particle leaving a container cavity by counting crossings of
the container's discovered opening surface(s) (cavity-to-exterior interfaces), reporting exit count
and share per opening, wall leakage (exits bypassing all openings), and exterior-wall cling.
Requires no up axis, no symmetry, and no argmax-spout assumption.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ars.world.assets.collision.vessel import (
    CavityOpenings,
    SpoutGeometry,
    detect_cavity_openings,
    detect_spout_geometry,
)

_ACTIVE_FLAG = 1  # newton.ParticleFlags.ACTIVE


class OpeningExitTracker:
    """Tracks active PBF/MPM particles exiting any concave container across its opening surface(s)."""

    def __init__(
        self,
        body_index: int,
        particle_count: int,
        cavity: CavityOpenings,
        *,
        cling_band_m: float = 0.005,
        cling_away_from_opening_m: float = 0.010,
        max_opening_snap_m: float | None = None,
        particle_span: tuple[int, int] | None = None,
    ):
        self.body_index = int(body_index)
        self.cavity = cavity
        self.cling_band_m = float(cling_band_m)
        self.cling_away_from_opening_m = float(cling_away_from_opening_m)
        self.max_opening_snap_m = (
            float(max_opening_snap_m)
            if max_opening_snap_m is not None
            else max(4.0 * cavity.pitch, 0.010)
        )
        self._n = int(particle_count)
        self._span = particle_span
        self.reset()

    @classmethod
    def from_mesh(
        cls,
        model,
        body_suffix: str,
        mesh_path: str | Path,
        *,
        voxel_size_m: float | None = None,
        is_solid_collider: bool = True,
        opening_names: dict[str, tuple[float, float, float]] | None = None,
        cling_band_m: float = 0.005,
        cling_away_from_opening_m: float = 0.010,
        particle_span: tuple[int, int] | None = None,
        device: str | None = None,
    ) -> "OpeningExitTracker":
        body_index = next(
            i for i, label in enumerate(model.body_label)
            if label == body_suffix or label.endswith("/" + body_suffix)
        )
        dev = device
        if dev is None and hasattr(model, "device"):
            dev = str(model.device)
        cavity = detect_cavity_openings(
            mesh_path,
            voxel_size_m=voxel_size_m,
            is_solid_collider=is_solid_collider,
            opening_names=opening_names,
            device=dev,
        )
        return cls(
            body_index,
            model.particle_count,
            cavity,
            cling_band_m=cling_band_m,
            cling_away_from_opening_m=cling_away_from_opening_m,
            particle_span=particle_span,
        )

    def reset(self) -> None:
        self._prev_in: np.ndarray | None = None
        self._prev_loc: np.ndarray | None = None
        self.initial_inside = 0
        self.exited = np.zeros(self._n, dtype=bool)
        self.exit_opening = np.full(self._n, -2, dtype=np.int32)  # -2 not exited, -1 wall leak, >=0 opening idx
        self.exit_xyz = np.zeros((self._n, 3), dtype=np.float64)
        self.exit_step = np.full(self._n, -1, dtype=np.int32)
        self.clung = np.zeros(self._n, dtype=bool)
        self._last_in = np.zeros(self._n, dtype=bool)

    def _to_voxel(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cav = self.cavity
        idx = np.floor((pts - cav.origin[None, :]) / cav.pitch).astype(np.int32)
        in_bounds = (
            (idx[:, 0] >= 0) & (idx[:, 0] < cav.dims[0])
            & (idx[:, 1] >= 0) & (idx[:, 1] < cav.dims[1])
            & (idx[:, 2] >= 0) & (idx[:, 2] < cav.dims[2])
        )
        return idx, in_bounds

    def _classify_zone(self, p_loc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (in_cavity, in_exterior, ext_wall_d, opening_d) for body-local particle positions."""
        cav = self.cavity
        idx, ok = self._to_voxel(p_loc)
        in_cav = np.zeros(len(p_loc), dtype=bool)
        in_ext = np.ones(len(p_loc), dtype=bool)
        ext_d = np.full(len(p_loc), 1.0e6, dtype=np.float32)
        op_d = np.full(len(p_loc), 1.0e6, dtype=np.float32)
        if np.any(ok):
            iv = idx[ok]
            i0, i1, i2 = iv[:, 0], iv[:, 1], iv[:, 2]
            in_cav[ok] = cav.cavity_mask[i0, i1, i2]
            in_ext[ok] = cav.exterior_mask[i0, i1, i2]
            ext_d[ok] = cav.ext_wall_dist[i0, i1, i2]
            op_d[ok] = cav.opening_dist[i0, i1, i2]
        return in_cav, in_ext, ext_d, op_d

    def _match_crossing_opening(self, p0: np.ndarray, p1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Trace segments p0 -> p1 to find which opening surface each exiting particle crossed."""
        cav = self.cavity
        n = len(p0)
        op_idx = np.full(n, -1, dtype=np.int32)  # -1 = wall_leak (bypassed all openings)
        cross_xyz = 0.5 * (p0 + p1)
        if n == 0 or len(cav.openings) == 0:
            return op_idx, cross_xyz

        # Sample 9 points along each segment to catch exact cavity -> exterior crossing & opening band.
        ts = np.linspace(0.0, 1.0, 9, dtype=np.float64)
        best_dist = np.full(n, np.inf, dtype=np.float64)
        found_band = np.zeros(n, dtype=bool)
        for t in ts:
            pt = (1.0 - t) * p0 + t * p1
            idx, ok = self._to_voxel(pt)
            if not np.any(ok):
                continue
            iv = idx[ok]
            i0, i1, i2 = iv[:, 0], iv[:, 1], iv[:, 2]
            oid = cav.opening_id_grid[i0, i1, i2]
            od = cav.opening_dist[i0, i1, i2]
            ok_ids = np.flatnonzero(ok)
            hit = oid > 0
            if np.any(hit):
                h_ids = ok_ids[hit]
                better = (~found_band[h_ids]) | (od[hit] < best_dist[h_ids])
                if np.any(better):
                    upd = h_ids[better]
                    op_idx[upd] = oid[hit][better].astype(np.int32) - 1
                    best_dist[upd] = od[hit][better]
                    cross_xyz[upd] = pt[upd]
                    found_band[upd] = True

        # Fallback for fast particles jumping across the thin band in one frame:
        # check if midpoint/endpoints are within max_opening_snap_m of an opening (and did not cross thick solid).
        missing = np.flatnonzero(~found_band)
        if len(missing):
            # Sample 13 points to check if segment passes through solid voxels far from openings.
            centroids = np.array([op.centroid_m for op in cav.openings], dtype=np.float64)
            for m_i in missing:
                q0, q1 = p0[m_i], p1[m_i]
                seg = q0[None, :] + np.linspace(0.0, 1.0, 13)[:, None] * (q1 - q0)[None, :]
                s_idx, s_ok = self._to_voxel(seg)
                min_od = 1.0e6
                best_oid = -1
                best_pt = 0.5 * (q0 + q1)
                if np.any(s_ok):
                    iv = s_idx[s_ok]
                    ods = cav.opening_dist[iv[:, 0], iv[:, 1], iv[:, 2]]
                    k_min = int(np.argmin(ods))
                    min_od = float(ods[k_min])
                    best_pt = seg[s_ok][k_min]
                    if min_od <= self.max_opening_snap_m:
                        # Assign to nearest opening surface centroid/bbox.
                        d_op = np.linalg.norm(centroids - best_pt[None, :], axis=1)
                        best_oid = int(np.argmin(d_op))
                op_idx[m_i] = best_oid
                cross_xyz[m_i] = best_pt

        return op_idx, cross_xyz

    def update(self, state, step: int) -> None:
        pq = state.particle_q.numpy()
        pf = state.particle_flags.numpy() if hasattr(state, "particle_flags") else None
        bq = state.body_q.numpy()[self.body_index]
        R_wp = Rotation.from_quat(bq[3:7]).as_matrix()
        p_loc = (pq - bq[:3]) @ R_wp
        active = ((pf & _ACTIVE_FLAG) != 0) if pf is not None else np.ones(len(pq), dtype=bool)
        self._update_local(p_loc, active, step)

    def update_with_flags(self, state, model_flags, step: int) -> None:
        pq = state.particle_q.numpy()
        pf = model_flags.numpy()
        bq = state.body_q.numpy()[self.body_index]
        R_wp = Rotation.from_quat(bq[3:7]).as_matrix()
        p_loc = (pq - bq[:3]) @ R_wp
        active = (pf & _ACTIVE_FLAG) != 0
        self._update_local(p_loc, active, step)

    def _update_local(self, p_loc: np.ndarray, active: np.ndarray, step: int) -> None:
        if self._span is not None:
            span_mask = np.zeros(self._n, dtype=bool)
            span_mask[self._span[0] : self._span[1]] = True
            active = active & span_mask

        in_cav, in_ext, ext_d, op_d = self._classify_zone(p_loc)
        in_now = active & in_cav
        ext_now = active & in_ext

        if self._prev_in is None:
            self.initial_inside = int(in_now.sum())
            self._prev_in = in_now.copy()
            self._prev_loc = p_loc.copy()
            self._last_in = in_now.copy()
            return

        # A particle previously inside that is now in exterior air has exited the container.
        just_left = self._prev_in & ext_now & (~self.exited)
        if np.any(just_left):
            ids = np.flatnonzero(just_left)
            op_ids, cross_pts = self._match_crossing_opening(self._prev_loc[ids], p_loc[ids])
            self.exited[ids] = True
            self.exit_opening[ids] = op_ids
            self.exit_xyz[ids] = cross_pts
            self.exit_step[ids] = int(step)

        # Keep "in" latch for particles grazing a wall voxel between cavity and exterior.
        still_inside = in_now | (self._prev_in & active & (~ext_now) & (~self.exited))

        # Exterior wall cling: after exiting, particle stays inside a thin layer along the outer wall
        # and well away from every opening lip.
        cling_now = (
            self.exited
            & ext_now
            & (ext_d <= self.cling_band_m)
            & (op_d >= self.cling_away_from_opening_m)
        )
        self.clung |= cling_now
        self._prev_in = still_inside
        self._prev_loc = p_loc.copy()
        self._last_in = still_inside

    def summary(self) -> dict:
        total = int(self.exited.sum())
        still_in = int(self._last_in.sum())
        wall_leaks = int((self.exit_opening == -1).sum())
        cling_n = int(self.clung.sum())

        openings_out = []
        opening_shares = {}
        for k, op in enumerate(self.cavity.openings):
            mask_k = self.exit_opening == k
            cnt = int(mask_k.sum())
            share = round(float(cnt / total), 4) if total > 0 else 0.0
            mean_xyz = (
                [round(float(v * 1000.0), 2) for v in self.exit_xyz[mask_k].mean(axis=0)]
                if cnt > 0
                else None
            )
            openings_out.append(
                {
                    "id": op.id,
                    "count": cnt,
                    "share": share,
                    "area_mm2": op.area_mm2,
                    "centroid_mm": [round(v * 1000.0, 2) for v in op.centroid_m],
                    "normal": [round(v, 3) for v in op.normal],
                    "exit_xyz_mean_mm": mean_xyz,
                }
            )
            opening_shares[op.id] = share

        return {
            "initial_inside": int(self.initial_inside),
            "still_inside": still_in,
            "total_exited": total,
            "opening_count": len(self.cavity.openings),
            "openings": openings_out,
            "opening_shares": opening_shares,
            "wall_leak_count": wall_leaks,
            "wall_leak_share": round(float(wall_leaks / total), 4) if total > 0 else 0.0,
            "cling_count": cling_n,
            "cling_share": round(float(cling_n / total), 4) if total > 0 else 0.0,
        }


class SpoutExitTracker:
    """Backwards-compatible single-spout exit tracker backed by spout-sector classification + opening cling."""

    def __init__(
        self,
        body_index: int,
        particle_count: int,
        spout: SpoutGeometry,
        *,
        spout_half_angle_deg: float | None = None,
        spout_radial_margin_m: float = 0.002,
        cling_band_m: float = 0.005,
        cling_below_rim_m: float = 0.010,
    ):
        self.body_index = int(body_index)
        self.spout = spout
        self.spout_half_angle_rad = (
            math.radians(spout_half_angle_deg)
            if spout_half_angle_deg is not None
            else float(spout.spout_half_angle_rad)
        )
        self.spout_radial_min = float(spout.r_body_m + spout_radial_margin_m)
        self.cling_band_m = float(cling_band_m)
        self.cling_below_rim_m = float(cling_below_rim_m)
        self._n = int(particle_count)
        self.reset()

    @classmethod
    def from_mesh(
        cls,
        model,
        body_suffix: str,
        visual_mesh_path: str | Path,
        *,
        up_axis: int = 2,
        spout_half_angle_deg: float | None = None,
    ) -> "SpoutExitTracker":
        body_index = next(
            i for i, label in enumerate(model.body_label)
            if label == body_suffix or label.endswith("/" + body_suffix)
        )
        spout = detect_spout_geometry(visual_mesh_path, up_axis=up_axis)
        return cls(body_index, model.particle_count, spout, spout_half_angle_deg=spout_half_angle_deg)

    def reset(self) -> None:
        self._prev_in: np.ndarray | None = None
        self.exited = np.zeros(self._n, dtype=bool)
        self.exit_xyz = np.zeros((self._n, 3), dtype=np.float64)
        self.exit_step = np.full(self._n, -1, dtype=np.int32)
        self.clung = np.zeros(self._n, dtype=bool)

    def _eval_outer_and_rim(self, z_loc: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sp = self.spout
        n_th = len(sp.theta_grid)
        d_th = 2.0 * math.pi / n_th
        th_f = ((theta + math.pi) / d_th) % n_th
        th0 = np.floor(th_f).astype(int) % n_th
        th1 = (th0 + 1) % n_th
        wt = th_f - np.floor(th_f)
        z_rim = (1.0 - wt) * sp.z_rim_profile[th0] + wt * sp.z_rim_profile[th1]

        z_min, z_max = float(sp.z_grid[0]), float(sp.z_grid[-1])
        n_z = len(sp.z_grid)
        z_f = np.clip((z_loc - z_min) / max(1e-6, z_max - z_min) * (n_z - 1), 0.0, n_z - 1.0001)
        z0 = np.floor(z_f).astype(int)
        z1 = np.minimum(z0 + 1, n_z - 1)
        wz = z_f - z0
        r0 = (1.0 - wt) * sp.r_outer_grid[z0, th0] + wt * sp.r_outer_grid[z0, th1]
        r1 = (1.0 - wt) * sp.r_outer_grid[z1, th0] + wt * sp.r_outer_grid[z1, th1]
        r_out = (1.0 - wz) * r0 + wz * r1
        return r_out, z_rim

    def update(self, state, step: int) -> None:
        pq = state.particle_q.numpy()
        pf = state.particle_flags.numpy() if hasattr(state, "particle_flags") else None
        bq = state.body_q.numpy()[self.body_index]
        R_wp = Rotation.from_quat(bq[3:7]).as_matrix()
        p_loc = (pq - bq[:3]) @ R_wp
        active = ((pf & _ACTIVE_FLAG) != 0) if pf is not None else np.ones(len(pq), dtype=bool)
        self._update_local(p_loc, active, step)

    def update_with_flags(self, state, model_flags, step: int) -> None:
        pq = state.particle_q.numpy()
        pf = model_flags.numpy()
        bq = state.body_q.numpy()[self.body_index]
        R_wp = Rotation.from_quat(bq[3:7]).as_matrix()
        p_loc = (pq - bq[:3]) @ R_wp
        active = (pf & _ACTIVE_FLAG) != 0
        self._update_local(p_loc, active, step)

    def _update_local(self, p_loc: np.ndarray, active: np.ndarray, step: int) -> None:
        axes = [a for a in (0, 1, 2) if a != self.spout.up_axis]
        a1, a2 = axes[0], axes[1]
        z_loc = p_loc[:, self.spout.up_axis]
        theta = np.arctan2(p_loc[:, a2], p_loc[:, a1])
        rad = np.hypot(p_loc[:, a1], p_loc[:, a2])
        r_out, z_rim = self._eval_outer_and_rim(z_loc, theta)

        in_vessel = active & (z_loc >= self.spout.z_floor_m) & (z_loc <= z_rim) & (rad <= r_out)
        if self._prev_in is not None:
            just_left = self._prev_in & (~in_vessel) & (~self.exited) & active
            if np.any(just_left):
                self.exited[just_left] = True
                self.exit_xyz[just_left] = p_loc[just_left]
                self.exit_step[just_left] = int(step)
        cling_now = (
            self.exited
            & active
            & (z_loc > self.spout.z_floor_m + 0.010)
            & (z_loc < z_rim - self.cling_below_rim_m)
            & (rad > r_out - 0.001)
            & (rad < r_out + self.cling_band_m)
        )
        self.clung |= cling_now
        self._prev_in = in_vessel

    def summary(self) -> dict:
        pts = self.exit_xyz[self.exited]
        total = int(len(pts))
        if total == 0:
            return {
                "total_exited": 0, "spout_exited": 0, "spout_tip_exited": 0, "rim_other_exited": 0,
                "spout_share": 0.0, "spout_tip_share": 0.0, "cling_count": 0, "cling_share": 0.0,
                "exit_abs_theta_deg_p50": 0.0, "exit_abs_theta_deg_p95": 0.0,
                "exit_r_mm_mean": 0.0, "exit_z_mm_mean": 0.0,
            }
        axes = [a for a in (0, 1, 2) if a != self.spout.up_axis]
        a1, a2 = axes[0], axes[1]
        theta = np.arctan2(pts[:, a2], pts[:, a1])
        d_theta = np.abs(
            np.arctan2(
                np.sin(theta - self.spout.spout_angle_rad),
                np.cos(theta - self.spout.spout_angle_rad),
            )
        )
        rad = np.hypot(pts[:, a1], pts[:, a2])
        in_spout_ang = d_theta <= self.spout_half_angle_rad
        in_spout_tip = in_spout_ang & (rad >= self.spout_radial_min)
        cling_n = int(self.clung.sum())
        return {
            "total_exited": total,
            "spout_exited": int(in_spout_ang.sum()),
            "spout_tip_exited": int(in_spout_tip.sum()),
            "rim_other_exited": int((~in_spout_ang).sum()),
            "spout_share": round(float(in_spout_ang.mean()), 4),
            "spout_tip_share": round(float(in_spout_tip.mean()), 4),
            "cling_count": cling_n,
            "cling_share": round(float(cling_n / total), 4),
            "exit_abs_theta_deg_p50": round(float(np.degrees(np.percentile(d_theta, 50))), 2),
            "exit_abs_theta_deg_p95": round(float(np.degrees(np.percentile(d_theta, 95))), 2),
            "exit_r_mm_mean": round(float(rad.mean() * 1000.0), 2),
            "exit_z_mm_mean": round(float(pts[:, self.spout.up_axis].mean() * 1000.0), 2),
        }
