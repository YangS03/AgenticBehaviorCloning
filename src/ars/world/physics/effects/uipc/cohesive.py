"""Shared backend-agnostic runtime cohesive-zone state stepper (pure NumPy, no solver imports).

Consumes `ars.base.contracts.physics.cohesive` (`CohesiveZone`, `CohesiveSeam`) and evolves mixed-mode bilinear
damage, optional pressure-sensitive re-adhesion, and optional breakable tear seams, merging adhesion and incident
seams per vertex by completing the square into one implicit `(aim_position, effective_k)` target.
Shared by thin adhered films (`cloth_uipc.films`) and peelable fruit shells.
"""
import numpy as np

from ars.base.contracts.physics.cohesive import DETACHED_DAMAGE, CohesiveSeam, CohesiveZone
from ars.base.contracts.world_frame import rotation_matrix
from ars.base.sim.cohesive import bilinear_damage


class CohesiveState:
    """Runtime state of one cohesive shell (adhesion + optional tear seams + optional re-adhesion)."""

    def __init__(self, zone: CohesiveZone, host_local: np.ndarray, host_normals: np.ndarray, areas: np.ndarray,
                 bonded_mask: np.ndarray, anchor_mask: np.ndarray | None = None,
                 seam: CohesiveSeam | None = None, seam_pairs: np.ndarray | None = None,
                 seam_lengths: np.ndarray | None = None, seam_gap=0., seam_toughness_scale=1.):
        self.zone = zone
        self.host_local = np.asarray(host_local, dtype=np.float64).reshape(-1, 3).copy()
        n = len(self.host_local)
        self.host_normals = np.asarray(host_normals, dtype=np.float64).reshape(n, 3).copy()
        norms = np.linalg.norm(self.host_normals, axis=1, keepdims=True)
        self.host_normals = np.where(norms > 1e-12, self.host_normals / np.maximum(norms, 1e-12), np.array([0., 0., 1.]))
        self.areas = np.asarray(areas, dtype=np.float64).reshape(n).copy()
        self.bonded_mask = np.asarray(bonded_mask, dtype=bool).reshape(n).copy()
        self.anchor_mask = (np.zeros(n, dtype=bool) if anchor_mask is None
                            else np.asarray(anchor_mask, dtype=bool).reshape(n).copy())
        self.detachable_mask = self.bonded_mask & ~self.anchor_mask
        self.k0_adh = self.zone.k0_area * self.areas
        self.damage = np.where(self.bonded_mask, 0.0, 1.0).astype(np.float64)
        self.was_peeled = np.zeros(n, dtype=bool)
        self.readhered = np.zeros(n, dtype=bool)
        self.last_bond_force_n = 0.0

        self.seam = seam
        self.seam_gap = np.asarray(seam_gap)
        self.opening_scale = np.sqrt(seam_toughness_scale)
        if seam is not None and seam_pairs is not None and len(seam_pairs) > 0:
            self.seam_pairs = np.asarray(seam_pairs, dtype=np.int32).reshape(-1, 2).copy()
            self.seam_lengths = np.asarray(seam_lengths, dtype=np.float64).reshape(-1).copy()
            self.k0_seam = seam.k0_area * seam.thickness_m * self.seam_lengths
            self.seam_damage = np.zeros(len(self.seam_pairs), dtype=np.float64)
        else:
            self.seam_pairs = np.zeros((0, 2), dtype=np.int32)
            self.seam_lengths = np.zeros((0,), dtype=np.float64)
            self.k0_seam = np.zeros((0,), dtype=np.float64)
            self.seam_damage = np.zeros((0,), dtype=np.float64)

        self._init_damage = self.damage.copy()
        self._init_seam_damage = self.seam_damage.copy()

    def reset(self):
        self.damage[:] = self._init_damage
        self.was_peeled[:] = False
        self.readhered[:] = False
        self.seam_damage[:] = self._init_seam_damage
        self.last_bond_force_n = 0.0

    def host_world(self, host_pose: np.ndarray | None = None,
                   host_points: np.ndarray | None = None,
                   host_normals_world: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Transform anchor points and normals into world frame from a rigid pose (7,) or live deformable points."""
        if host_points is not None:
            pts = np.asarray(host_points, dtype=np.float64).reshape(-1, 3)
            nrm = (self.host_normals if host_normals_world is None
                   else np.asarray(host_normals_world, dtype=np.float64).reshape(-1, 3))
            return pts, nrm
        if host_pose is None:
            return self.host_local.copy(), self.host_normals.copy()
        rot = np.asarray(rotation_matrix(host_pose[3:7]), dtype=np.float64)
        pos = np.asarray(host_pose[:3], dtype=np.float64)
        return self.host_local @ rot.T + pos, self.host_normals @ rot.T

    def step(self, positions: np.ndarray, *, host_pose: np.ndarray | None = None,
             host_points: np.ndarray | None = None, host_normals_world: np.ndarray | None = None
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance CZM damage and return (aim_positions, effective_k, host_forces, world_anchors)."""
        x = np.asarray(positions, dtype=np.float64).reshape(len(self.host_local), 3)
        anchors, normals = self.host_world(host_pose, host_points, host_normals_world)
        disp = x - anchors
        dn = np.einsum('ij,ij->i', disp, normals)
        dt_vec = disp - dn[:, None] * normals
        dt = np.linalg.norm(dt_vec, axis=1)
        eff = np.sqrt(np.maximum(dn, 0.0) ** 2 + (dt / self.zone.mode_mix_ratio) ** 2)

        det = self.detachable_mask
        if np.any(det):
            new_d = bilinear_damage(eff[det], self.zone.delta_0, self.zone.delta_f)
            cur = self.damage[det]
            active = cur < DETACHED_DAMAGE
            updated = np.where(active, np.maximum(cur, new_d), cur)
            just_peeled = updated >= DETACHED_DAMAGE
            self.was_peeled[det] |= just_peeled
            re_det = self.readhered[det] & just_peeled
            if np.any(re_det):
                idx = np.flatnonzero(det)[re_det]
                self.readhered[idx] = False
            self.damage[det] = updated

            if self.zone.readhesion_ratio > 0.0:
                gap = self.zone.readhesion_gap_m
                can_re = (det & self.was_peeled & (self.damage >= DETACHED_DAMAGE)
                          & (dn <= gap) & (dn >= -2.0 * gap) & (dt <= 4.0 * gap))
                if np.any(can_re):
                    self.damage[can_re] = 1.0 - self.zone.readhesion_ratio
                    self.readhered[can_re] = True

        k_adh = np.where(self.anchor_mask, self.k0_adh * 4.0,
                         np.where(self.bonded_mask & (self.damage < DETACHED_DAMAGE),
                                  self.k0_adh * np.maximum(0.0, 1.0 - self.damage), 0.0))
        host_forces = k_adh[:, None] * disp
        self.last_bond_force_n = float(np.linalg.norm(host_forces.sum(axis=0)))

        k_eff = k_adh.copy()
        num = k_adh[:, None] * anchors
        if len(self.seam_pairs) > 0:
            a, b = self.seam_pairs[:, 0], self.seam_pairs[:, 1]
            delta = x[a] - x[b]
            length = np.linalg.norm(delta, axis=1)
            offset = delta*(self.seam_gap / np.maximum(length, 1e-12))[:, None]
            sep = np.maximum(length-self.seam_gap, 0.) / self.opening_scale
            sd_new = bilinear_damage(sep, self.seam.delta_0, self.seam.delta_f)
            np.maximum(self.seam_damage, sd_new, out=self.seam_damage)
            k_s = np.where(self.seam_damage < DETACHED_DAMAGE,
                           self.k0_seam * np.maximum(0.0, 1.0 - self.seam_damage), 0.0)
            np.add.at(k_eff, a, k_s)
            np.add.at(k_eff, b, k_s)
            np.add.at(num, a, k_s[:, None] * (x[b]+offset))
            np.add.at(num, b, k_s[:, None] * (x[a]-offset))

        aim = np.where((k_eff > 0.0)[:, None], num / np.maximum(k_eff, 1e-18)[:, None], x)
        return aim, k_eff, host_forces, anchors

    def metrics(self) -> dict[str, float]:
        """Goal-ready scalar readouts for this adhered film."""
        det = self.detachable_mask
        total_area = float(self.areas[det].sum()) if np.any(det) else 0.0
        if total_area > 0.0:
            peeled_area = float(self.areas[det & (self.damage >= DETACHED_DAMAGE)].sum())
            peeled_fraction = peeled_area / total_area
            readhered_area = float(self.areas[det & self.readhered & (self.damage < DETACHED_DAMAGE)].sum())
            readhered_fraction = readhered_area / total_area
            bonded_area = float(self.areas[self.bonded_mask & (self.damage < DETACHED_DAMAGE)].sum())
        else:
            peeled_fraction = 0.0
            readhered_area = 0.0
            readhered_fraction = 0.0
            bonded_area = float(self.areas[self.bonded_mask].sum())

        if len(self.seam_lengths) > 0 and float(self.seam_lengths.sum()) > 0.0:
            torn_fraction = float(self.seam_lengths[self.seam_damage >= DETACHED_DAMAGE].sum() / self.seam_lengths.sum())
            film_torn = 1.0 if torn_fraction >= 0.5 else 0.0
        else:
            torn_fraction = 0.0
            film_torn = 0.0

        return {
            'peeled_fraction': float(np.clip(peeled_fraction, 0.0, 1.0)),
            'film_detached': 1.0 if peeled_fraction >= 0.98 else 0.0,
            'film_torn': film_torn,
            'torn_fraction': float(np.clip(torn_fraction, 0.0, 1.0)),
            'readhered_area': readhered_area,
            'readhered_fraction': float(np.clip(readhered_fraction, 0.0, 1.0)),
            'bonded_area': bonded_area,
            'bond_force_n': self.last_bond_force_n,
        }

    def live_arrays(self) -> list[tuple[str, np.ndarray]]:
        """Persistent live arrays for zero-copy ArrayProvider checkpointing."""
        items = [('damage', self.damage), ('was_peeled', self.was_peeled), ('readhered', self.readhered)]
        if len(self.seam_damage):
            items.append(('seam_damage', self.seam_damage))
        return items

    def state_arrays(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.live_arrays()}

    def restore_arrays(self, data: dict[str, np.ndarray]):
        self.damage[:] = np.asarray(data['damage'], dtype=np.float64)
        self.was_peeled[:] = np.asarray(data['was_peeled'], dtype=bool)
        self.readhered[:] = np.asarray(data['readhered'], dtype=bool)
        if len(self.seam_damage) and 'seam_damage' in data:
            self.seam_damage[:] = np.asarray(data['seam_damage'], dtype=np.float64)
