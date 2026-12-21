"""Multi-channel 2D surface canvas built on the shared wiping ``TexelAtlas``.

Shared base for non-absorbent wet films, absorbent paper/cloth wetness, and contact-driven pen ink:
- ``atlas`` (``world.physics.surface.contamination.TexelAtlas``): UV-space geometry and per-texel area [m^2].
- ``ink`` / ``ink_rgb``: ink density [0, 1] and linear RGB color deposited by contact strokes.
- ``absorbed_nl`` / ``wetness``: exact ``int64`` nanoliter liquid ledger (``VOL_SCALE = 1e12`` m^-3, matching
  ``wipe-coexist`` lifecycle units) and normalized saturation ``absorbed_nl / capacity_nl`` in [0, 1].
- Generic operations: ``deposit_stroke``, ``absorb_nl``, ``evaporate``, ``diffuse`` (conservative int64 wicking
  plus wetness-gated ink bleeding), ``render_rgb``, and bit-identical checkpoint/restore arrays.
"""
from __future__ import annotations

import math

import numpy as np

from ars.world.physics.effects.common.atlas import TexelAtlas, uv_grid_atlas

# Exact nanoliter unit matching wipe-coexist particle lifecycle: 1 unit = 1e-12 m^3 = 1e-6 mL = 1 nL.
VOL_SCALE = 1_000_000_000_000  # 1e12 nL / m^3
NL_PER_ML = 1_000_000  # 1e6 nL / mL


class SurfaceCanvas:
    """Multi-channel surface field (ink + wetness + exact int64 nL ledger) over a shared ``TexelAtlas``."""

    def __init__(self, uv_bounds: tuple[tuple[float, float], tuple[float, float]], resolution: int = 256, *,
                 base_color: tuple[float, float, float] = (0.96, 0.95, 0.92),
                 back_color: tuple[float, float, float] | None = None,
                 capacity_ml_per_m2: float = 140.0,
                 darken: float = 0.34,
                 back_bleed: float = 0.35,
                 tint: tuple[float, float, float] | None = None):
        (u0, v0), (u1, v1) = uv_bounds
        self.uv_bounds = ((float(u0), float(v0)), (float(u1), float(v1)))
        self.du = max(float(u1) - float(u0), 1e-6)
        self.dv = max(float(v1) - float(v0), 1e-6)
        self.atlas: TexelAtlas = uv_grid_atlas(self.uv_bounds, int(resolution))
        self.n = self.atlas.n
        self.texel_u = self.du / self.n
        self.texel_v = self.dv / self.n
        self.texel_area = float(self.atlas.area[0, 0])
        self.base_color = np.asarray(base_color, dtype=np.float32)
        self.back_color = np.asarray(back_color if back_color is not None else base_color, dtype=np.float32)
        self.darken = float(darken)
        self.back_bleed = float(back_bleed)
        self.tint = None if tint is None else np.asarray(tint, dtype=np.float32)

        # Per-texel liquid capacity in exact int64 nanoliters.
        cap_nl = int(round(float(capacity_ml_per_m2) * NL_PER_ML * self.texel_area))
        self.capacity_nl = max(1, cap_nl)

        self.ink = np.zeros((self.n, self.n), dtype=np.float32)
        self.ink_rgb = np.zeros((self.n, self.n, 3), dtype=np.float32)
        self.absorbed_nl = np.zeros((self.n, self.n), dtype=np.int64)
        self.wetness = np.zeros((self.n, self.n), dtype=np.float32)
        # Exact int64 lifecycle tallies: [total_absorbed_nl, total_evaporated_nl].
        self.ledger_nl = np.zeros(2, dtype=np.int64)
        self.stroke_length_m = 0.0
        self._generation = 0
        self._front = _CanvasSideTexture(self, "front")

    @property
    def revision(self) -> int:
        return self._front.revision

    @property
    def mask(self) -> np.ndarray:
        """Primary stain/ink channel alias (compatible with ``SurfaceField.mask`` conventions)."""
        return self.ink

    @property
    def channels(self) -> dict[str, np.ndarray]:
        return {'ink': self.ink, 'ink_rgb': self.ink_rgb, 'wetness': self.wetness, 'absorbed_nl': self.absorbed_nl}

    def reset(self) -> None:
        self.ink.fill(0.0)
        self.ink_rgb.fill(0.0)
        self.absorbed_nl.fill(0)
        self.wetness.fill(0.0)
        self.ledger_nl.fill(0)
        self.stroke_length_m = 0.0
        self._generation += 1

    def _uv_to_index_bounds(self, u_lo: float, u_hi: float, v_lo: float, v_hi: float, pad_m: float):
        (u0, v0), _ = self.uv_bounds
        ix0 = max(0, int(math.floor((u_lo - pad_m - u0) / self.texel_u)))
        ix1 = min(self.n, int(math.ceil((u_hi + pad_m - u0) / self.texel_u)) + 1)
        iy0 = max(0, int(math.floor((v_lo - pad_m - v0) / self.texel_v)))
        iy1 = min(self.n, int(math.ceil((v_hi + pad_m - v0) / self.texel_v)) + 1)
        return ix0, ix1, iy0, iy1

    def deposit_stroke(self, u0: float, v0: float, u1: float, v1: float, radius_m: float, amount: float,
                       color: tuple[float, float, float]) -> float:
        """Deposit an anti-aliased capsule stroke from ``(u0, v0)`` to ``(u1, v1)`` [m] into the ink channel.

        Returns the integrated ink added (dimensionless * m^2).
        """
        amount = float(amount)
        radius = max(float(radius_m), 0.5 * min(self.texel_u, self.texel_v))
        if amount <= 0.0:
            return 0.0
        ix0, ix1, iy0, iy1 = self._uv_to_index_bounds(min(u0, u1), max(u0, u1), min(v0, v1), max(v0, v1),
                                                      radius + max(self.texel_u, self.texel_v))
        if ix0 >= ix1 or iy0 >= iy1:
            return 0.0
        (bu0, bv0), _ = self.uv_bounds
        xs = bu0 + (np.arange(ix0, ix1, dtype=np.float32) + 0.5) * self.texel_u
        ys = bv0 + (np.arange(iy0, iy1, dtype=np.float32) + 0.5) * self.texel_v
        gx, gy = np.meshgrid(xs, ys)
        dx, dy = float(u1 - u0), float(v1 - v0)
        seg_sq = dx * dx + dy * dy
        if seg_sq > 1e-14:
            t = np.clip(((gx - u0) * dx + (gy - v0) * dy) / seg_sq, 0.0, 1.0)
            px = u0 + t * dx
            py = v0 + t * dy
        else:
            px, py = u0, v0
        dist = np.sqrt((gx - px) ** 2 + (gy - py) ** 2)
        aa = max(0.5 * min(self.texel_u, self.texel_v), 0.22 * radius)
        # Smooth super-Gaussian / linear edge kernel for crisp strokes without aliasing.
        falloff = np.clip((radius + aa - dist) / (2.0 * aa), 0.0, 1.0)
        if not np.any(falloff > 0.0):
            return 0.0
        delta = (amount * falloff).astype(np.float32)
        sub_ink = self.ink[iy0:iy1, ix0:ix1]
        sub_rgb = self.ink_rgb[iy0:iy1, ix0:ix1]
        new_ink = np.clip(sub_ink + delta * (1.0 - 0.35 * sub_ink), 0.0, 1.0)
        added = np.maximum(new_ink - sub_ink, 0.0)
        if not np.any(added > 0.0):
            return 0.0
        col = np.asarray(color, dtype=np.float32).reshape(1, 1, 3)
        denom = np.maximum(sub_ink + added, 1e-6)[..., None]
        self.ink_rgb[iy0:iy1, ix0:ix1] = (sub_rgb * sub_ink[..., None] + col * added[..., None]) / denom
        self.ink[iy0:iy1, ix0:ix1] = new_ink
        self.stroke_length_m += math.sqrt(seg_sq)
        self._generation += 1
        return float(added.sum()) * self.texel_area

    def absorb_nl(self, u: float, v: float, radius_m: float, volume_nl: int) -> int:
        """Absorb up to ``volume_nl`` exact int64 nanoliters around ``(u, v)`` [m]; returns exact int64 consumed."""
        vol = int(volume_nl)
        if vol <= 0:
            return 0
        rad = max(float(radius_m), min(self.texel_u, self.texel_v))
        ix0, ix1, iy0, iy1 = self._uv_to_index_bounds(u, u, v, v, rad)
        if ix0 >= ix1 or iy0 >= iy1:
            return 0
        (bu0, bv0), _ = self.uv_bounds
        xs = bu0 + (np.arange(ix0, ix1, dtype=np.float64) + 0.5) * self.texel_u
        ys = bv0 + (np.arange(iy0, iy1, dtype=np.float64) + 0.5) * self.texel_v
        gx, gy = np.meshgrid(xs, ys)
        r2 = (gx - u) ** 2 + (gy - v) ** 2
        inside = r2 <= rad * rad
        if not np.any(inside):
            # Fall back to nearest texel inside canvas if point is within canvas bounds.
            ix = int(np.clip((u - bu0) / self.texel_u, 0, self.n - 1))
            iy = int(np.clip((v - bv0) / self.texel_v, 0, self.n - 1))
            room = max(0, self.capacity_nl - int(self.absorbed_nl[iy, ix]))
            take = min(vol, room)
            if take <= 0:
                return 0
            self.absorbed_nl[iy, ix] += take
            self.wetness[iy, ix] = min(1.0, self.absorbed_nl[iy, ix] / self.capacity_nl)
            self.ledger_nl[0] += take
            self._generation += 1
            return take

        sub_abs = self.absorbed_nl[iy0:iy1, ix0:ix1]
        room = np.maximum(0, self.capacity_nl - sub_abs)
        weights = np.where(inside & (room > 0), np.maximum(0.0, 1.0 - r2 / (rad * rad + 1e-18)), 0.0)
        wsum = float(weights.sum())
        if wsum <= 0.0:
            return 0
        total_room = int(room[weights > 0.0].sum())
        target = min(vol, total_room)
        if target <= 0:
            return 0
        # Exact int64 distribution with deterministic remainder assignment (zero float drift).
        raw = weights * (target / wsum)
        alloc = np.minimum(room, np.floor(raw).astype(np.int64))
        rem = target - int(alloc.sum())
        if rem > 0:
            slack = room - alloc
            order = np.argsort(-(raw - alloc).ravel(), kind='stable')
            flat_alloc = alloc.ravel()
            flat_slack = slack.ravel()
            for idx in order:
                if rem <= 0:
                    break
                s = int(flat_slack[idx])
                if s > 0:
                    add = min(s, rem)
                    flat_alloc[idx] += add
                    rem -= add
        consumed = int(alloc.sum())
        if consumed <= 0:
            return 0
        sub_abs += alloc
        self.wetness[iy0:iy1, ix0:ix1] = np.minimum(1.0, sub_abs.astype(np.float32) / float(self.capacity_nl))
        self.ledger_nl[0] += consumed
        self._generation += 1
        return consumed

    def evaporate(self, dt: float, rate_s: float) -> int:
        """Evaporate liquid at rate ``rate_s`` [1/s] conserving exact int64 nanoliters; returns evaporated nL."""
        if rate_s <= 0.0 or dt <= 0.0:
            return 0
        if not np.any(self.absorbed_nl > 0):
            return 0
        frac = 1.0 - math.exp(-float(rate_s) * float(dt))
        loss = np.floor(self.absorbed_nl * frac).astype(np.int64)
        loss = np.minimum(loss, self.absorbed_nl)
        total = int(loss.sum())
        if total <= 0:
            return 0
        self.absorbed_nl -= loss
        self.wetness[:] = np.minimum(1.0, self.absorbed_nl.astype(np.float32) / float(self.capacity_nl))
        self.ledger_nl[1] += total
        self._generation += 1
        return total

    def diffuse(self, dt: float, wicking_m2_s: float = 0.0, ink_bleed_m2_s: float = 0.0) -> None:
        """Advance capillary wicking (exact int64 conservative) and wetness-gated ink bleeding."""
        if dt <= 0.0 or (wicking_m2_s <= 0.0 and ink_bleed_m2_s <= 0.0):
            return
        dx2 = min(self.texel_u, self.texel_v) ** 2
        changed = False

        # 1. Conservative int64 capillary wicking of absorbed_nl.
        if wicking_m2_s > 0.0 and np.any(self.absorbed_nl > 0):
            r_tot = float(wicking_m2_s) * float(dt) / dx2
            steps = max(1, min(16, int(math.ceil(r_tot / 0.18))))
            alpha = min(0.18, r_tot / steps)
            buf = self.absorbed_nl
            for _ in range(steps):
                # Horizontal fluxes (between x and x+1) in exact int64: positive flux moves right.
                dh = buf[:, :-1] - buf[:, 1:]
                fh = np.trunc(dh * alpha).astype(np.int64)
                # Vertical fluxes (between y and y+1) in exact int64: positive flux moves up.
                dv = buf[:-1, :] - buf[1:, :]
                fv = np.trunc(dv * alpha).astype(np.int64)
                if not np.any(fh) and not np.any(fv):
                    break
                buf[:, :-1] -= fh
                buf[:, 1:] += fh
                buf[:-1, :] -= fv
                buf[1:, :] += fv
                changed = True
            if changed:
                self.wetness[:] = np.minimum(1.0, buf.astype(np.float32) / float(self.capacity_nl))

        # 2. Wetness-gated ink bleeding (diffuses ink & ink_rgb only across wet edges).
        if ink_bleed_m2_s > 0.0 and np.any(self.wetness > 0.02) and np.any(self.ink > 1e-4):
            r_tot = float(ink_bleed_m2_s) * float(dt) / dx2
            steps = max(1, min(16, int(math.ceil(r_tot / 0.18))))
            alpha = min(0.18, r_tot / steps)
            w = self.wetness
            # Edge mobility = min(wetness_a, wetness_b) where wet > 0.02; dry regions have 0 mobility.
            mh = np.where(np.minimum(w[:, :-1], w[:, 1:]) > 0.02,
                          np.minimum(w[:, :-1], w[:, 1:]), 0.0).astype(np.float32) * np.float32(alpha)
            mv = np.where(np.minimum(w[:-1, :], w[1:, :]) > 0.02,
                          np.minimum(w[:-1, :], w[1:, :]), 0.0).astype(np.float32) * np.float32(alpha)
            if np.any(mh > 0.0) or np.any(mv > 0.0):
                ink = self.ink
                mass_rgb = self.ink_rgb * ink[..., None]
                for _ in range(steps):
                    fh = mh * (ink[:, :-1] - ink[:, 1:])
                    fv = mv * (ink[:-1, :] - ink[1:, :])
                    ink[:, :-1] -= fh
                    ink[:, 1:] += fh
                    ink[:-1, :] -= fv
                    ink[1:, :] += fv
                    fh_c = mh[..., None] * (mass_rgb[:, :-1] - mass_rgb[:, 1:])
                    fv_c = mv[..., None] * (mass_rgb[:-1, :] - mass_rgb[1:, :])
                    mass_rgb[:, :-1] -= fh_c
                    mass_rgb[:, 1:] += fh_c
                    mass_rgb[:-1, :] -= fv_c
                    mass_rgb[1:, :] += fv_c
                np.clip(ink, 0.0, 1.0, out=ink)
                valid = ink > 1e-5
                self.ink_rgb[valid] = np.clip(mass_rgb[valid] / ink[valid, None], 0.0, 1.0)
                changed = True

        if changed:
            self._generation += 1

    def sample_wetness_at_uv(self, uv_pts: np.ndarray) -> np.ndarray:
        """Sample ``wetness`` [0, 1] at rest-plane UV points ``[M, 2]`` [m]."""
        pts = np.asarray(uv_pts, dtype=np.float64).reshape(-1, 2)
        (u0, v0), _ = self.uv_bounds
        ix = np.clip(np.floor((pts[:, 0] - u0) / self.texel_u).astype(np.int64), 0, self.n - 1)
        iy = np.clip(np.floor((pts[:, 1] - v0) / self.texel_v).astype(np.int64), 0, self.n - 1)
        return self.wetness[iy, ix].astype(np.float64)

    def render_rgb(self, base_albedo: np.ndarray | None = None, *, side: str = 'front') -> np.ndarray:
        """Composite linear surface albedo + wetness darkening + ink into uint8 [H, W, 3] sRGB (row 0 = top)."""
        if base_albedo is not None:
            albedo = np.asarray(base_albedo, dtype=np.float32)
            if albedo.shape[:2] != (self.n, self.n):
                from PIL import Image
                img = Image.fromarray(np.uint8(np.clip(albedo, 0.0, 1.0) * 255.0)).resize((self.n, self.n))
                albedo = (np.asarray(img, dtype=np.float32) / 255.0) ** 2.2
            else:
                albedo = albedo.copy()
            # base_albedo is expected top-down; flip to match v-up canvas, then flip back at return.
            albedo = albedo[::-1]
        else:
            col = self.base_color if side == 'front' else self.back_color
            albedo = np.broadcast_to(col.reshape(1, 1, 3), (self.n, self.n, 3)).copy()

        w = np.clip(self.wetness, 0.0, 1.0)[..., None]
        if self.darken > 0.0:
            albedo *= (1.0 - self.darken * w)
        if self.tint is not None:
            albedo = albedo * (1.0 - 0.25 * w) + self.tint.reshape(1, 1, 3) * (0.25 * w)

        if side == 'front':
            a = np.clip(self.ink, 0.0, 1.0)[..., None]
        else:
            # Back side shows ink bleed-through modulated by wetness (+ very faint dry show-through).
            a = np.clip(self.ink * (0.14 + self.back_bleed * self.wetness), 0.0, 0.85)[..., None]
        rgb = albedo * (1.0 - a) + self.ink_rgb * a
        # Flip vertically so row 0 = v_max (standard image top-down matching StainTexture & Nyx).
        return np.uint8(np.rint(255.0 * np.clip(rgb[::-1], 0.0, 1.0) ** (1.0 / 2.2)))

    def side_provider(self, side: str = 'front') -> '_CanvasSideTexture':
        return self._front if side == "front" else _CanvasSideTexture(self, side)


class _CanvasSideTexture:
    """Thin ``SurfaceTextureProvider`` view of one side (front or back) of a ``SurfaceCanvas``."""

    def __init__(self, canvas: SurfaceCanvas, side: str, base_albedo=None):
        self.canvas = canvas
        self.side = side
        self.base_albedo = base_albedo
        self._generation = canvas._generation
        self._revision = 0
        self._pixels = canvas.render_rgb(base_albedo, side=side)

    def with_base_albedo(self, base_albedo):
        return _CanvasSideTexture(self.canvas, self.side, base_albedo)

    def _refresh(self):
        if self.canvas._generation != self._generation:
            pixels = self.canvas.render_rgb(self.base_albedo, side=self.side)
            if not np.array_equal(self._pixels, pixels):
                self._pixels = pixels
                self._revision += 1
            self._generation = self.canvas._generation

    @property
    def revision(self) -> int:
        self._refresh()
        return self._revision

    @property
    def uv_bounds(self) -> tuple[tuple[float, float], tuple[float, float]]:
        return self.canvas.uv_bounds

    def render_rgb(self, base_albedo: np.ndarray | None = None) -> np.ndarray:
        if base_albedo is not None:
            return self.canvas.render_rgb(base_albedo, side=self.side)
        self._refresh()
        return self._pixels
