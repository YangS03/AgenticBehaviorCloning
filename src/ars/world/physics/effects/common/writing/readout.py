"""Readouts for contact-driven writing and absorbent wet-surface canvases."""
from __future__ import annotations

import math

import numpy as np

from ars.base.contracts.scene.writing import TargetSpec
from ars.world.physics.effects.common.writing.canvas import NL_PER_ML, SurfaceCanvas


class TargetMatcher:
    """Pre-rasterized target strokes/text on a ``SurfaceCanvas`` for deterministic IoU/F1 legibility checks."""

    def __init__(self, canvas: SurfaceCanvas, spec: TargetSpec):
        self.spec = spec
        self.n = canvas.n
        self.tol_m = float(spec.tolerance_m)
        self.texel_m = 0.5 * (canvas.texel_u + canvas.texel_v)
        dist = self._distance_to_polylines(canvas, spec.resolved_polylines())
        self.target_core = dist <= max(1.5 * self.texel_m, 0.30 * self.tol_m)
        self.target_band = dist <= self.tol_m
        self.core_count = int(self.target_core.sum())
        self.band_count = int(self.target_band.sum())

    @staticmethod
    def _distance_to_polylines(canvas: SurfaceCanvas, polylines) -> np.ndarray:
        n = canvas.n
        (u0, v0), _ = canvas.uv_bounds
        xs = u0 + (np.arange(n, dtype=np.float64) + 0.5) * canvas.texel_u
        ys = v0 + (np.arange(n, dtype=np.float64) + 0.5) * canvas.texel_v
        gx, gy = np.meshgrid(xs, ys)
        best = np.full((n, n), np.inf, dtype=np.float64)
        for line in polylines:
            pts = [(u0 + float(pu) * canvas.du, v0 + float(pv) * canvas.dv) for pu, pv in line]
            for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
                dx, dy = bx - ax, by - ay
                seg_sq = dx * dx + dy * dy
                if seg_sq > 1e-14:
                    t = np.clip(((gx - ax) * dx + (gy - ay) * dy) / seg_sq, 0.0, 1.0)
                    px, py = ax + t * dx, ay + t * dy
                else:
                    px, py = ax, ay
                d = np.hypot(gx - px, gy - py)
                np.minimum(best, d, out=best)
        return best

    def score(self, ink: np.ndarray, threshold: float) -> dict[str, float]:
        written = ink >= float(threshold)
        w_count = int(written.sum())
        if w_count == 0 or self.core_count == 0:
            return dict(target_iou=0.0, target_f1=0.0, target_recall=0.0, target_precision=0.0)
        from scipy.ndimage import distance_transform_edt
        w_dist = distance_transform_edt(~written) * self.texel_m
        written_band = w_dist <= self.tol_m
        precision = float((written & self.target_band).sum()) / float(w_count)
        recall = float((self.target_core & written_band).sum()) / float(self.core_count)
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
        inter = int((written_band & self.target_band).sum())
        union = int((written_band | self.target_band).sum())
        iou = float(inter) / float(union) if union > 0 else 0.0
        return dict(target_iou=iou, target_f1=f1,
                    target_recall=recall, target_precision=precision)


def canvas_readout(canvas: SurfaceCanvas, *, matcher: TargetMatcher | None = None,
                   ink_threshold: float = 0.15, wet_threshold: float = 0.10,
                   tool_ink: dict[str, float | None] | None = None) -> dict[str, object]:
    """Compute scalar metrics for one surface canvas (ink legibility + wetness + exact nL ledger)."""
    total_area = max(float(canvas.atlas.area.sum()), 1e-12)
    ink = canvas.ink
    wet = canvas.wetness
    total_ink = float((ink * canvas.atlas.area).sum())
    inked_frac = float(((ink >= ink_threshold) * canvas.atlas.area).sum() / total_area)
    wet_frac = float(((wet >= wet_threshold) * canvas.atlas.area).sum() / total_area)
    mean_wet = float((wet * canvas.atlas.area).sum() / total_area)
    any_ink = ink > 0.02
    halo = any_ink & (ink < max(0.35, ink_threshold * 1.5))
    bleed_spread = float(halo.sum()) / float(any_ink.sum()) if np.any(any_ink) else 0.0

    row: dict[str, object] = dict(
        total_ink=total_ink,
        inked_fraction=inked_frac,
        stroke_length_m=float(canvas.stroke_length_m),
        wet_fraction=wet_frac,
        mean_wetness=mean_wet,
        absorbed_ml=float(canvas.ledger_nl[0]) / float(NL_PER_ML),
        evaporated_ml=float(canvas.ledger_nl[1]) / float(NL_PER_ML),
        bleed_spread=bleed_spread,
    )
    if matcher is not None:
        row.update(matcher.score(ink, ink_threshold))
    else:
        row.update(target_iou=0.0, target_f1=0.0, target_recall=0.0, target_precision=0.0)
    if tool_ink is not None:
        row['tools'] = {k: (None if v is None else float(v)) for k, v in tool_ink.items()}
    return row
