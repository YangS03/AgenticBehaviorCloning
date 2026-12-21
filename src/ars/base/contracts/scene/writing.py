"""Contact-driven writing and shared absorbent/wet-surface response contracts (SceneConfig.writing).

Pure Python, backend-neutral. A writing surface binds a 2D UV multi-channel surface canvas (ink + wetness +
exact int64 nanoliter ledger) to either a deformable shell (``cloth_uipc``) or a rigid surface. A key display
(``displays``) draws the characters of pressed object-joint keys on the face of a rigid box through the same canvas.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from ars.base.contracts.validate import identifier, number, object_fields, vector


PEN_PRESETS: dict[str, dict[str, object]] = {
    'ballpoint': dict(
        color=(0.05, 0.10, 0.42),
        min_load=0.05,
        reference_load=1.2,
        min_radius_m=0.0014,
        max_radius_m=0.0036,
        rate=2.0,
        v_ref=0.35,
        tilt_min_cos=0.25,
        tilt_widen=0.0,
    ),
    'marker': dict(
        color=(0.04, 0.04, 0.07),
        min_load=0.02,
        reference_load=0.8,
        min_radius_m=0.0030,
        max_radius_m=0.0068,
        rate=3.0,
        v_ref=0.50,
        tilt_min_cos=0.18,
        tilt_widen=0.30,
    ),
    'fountain': dict(
        color=(0.04, 0.08, 0.34),
        min_load=0.03,
        reference_load=1.0,
        min_radius_m=0.0016,
        max_radius_m=0.0044,
        rate=2.4,
        v_ref=0.30,
        tilt_min_cos=0.30,
        tilt_widen=0.15,
    ),
    'pencil': dict(
        color=(0.24, 0.24, 0.26),
        min_load=0.08,
        reference_load=2.0,
        min_radius_m=0.0011,
        max_radius_m=0.0040,
        rate=1.2,
        v_ref=0.35,
        tilt_min_cos=0.12,
        tilt_widen=0.75,
    ),
}

ABSORBENT_PRESETS: dict[str, dict[str, object]] = {
    'paper': dict(
        kind='absorbent',
        darken=0.34,
        bending_soften_min=0.08,
        wicking_m2_s=2.0e-5,
        ink_bleed_m2_s=3.5e-5,
        absorb_rate_s=16.0,
        capacity_ml_per_m2=140.0,
        evaporate_rate_s=0.0,
        back_bleed=0.35,
        contact_radius_m=0.012,
        soften_step=0.15,
    ),
    'tissue': dict(
        kind='absorbent',
        darken=0.40,
        bending_soften_min=0.04,
        wicking_m2_s=4.5e-5,
        ink_bleed_m2_s=6.0e-5,
        absorb_rate_s=24.0,
        capacity_ml_per_m2=260.0,
        evaporate_rate_s=0.0,
        back_bleed=0.55,
        contact_radius_m=0.014,
        soften_step=0.12,
    ),
    'film': dict(
        kind='film',
        darken=0.10,
        bending_soften_min=1.0,
        wicking_m2_s=0.0,
        ink_bleed_m2_s=0.0,
        absorb_rate_s=12.0,
        capacity_ml_per_m2=80.0,
        evaporate_rate_s=0.0,
        back_bleed=0.0,
        contact_radius_m=0.010,
        soften_step=1.0,
    ),
}

SURFACE_CANVAS_METRICS = frozenset({
    'total_ink', 'inked_fraction', 'stroke_length_m',
    'target_iou', 'target_f1', 'target_recall', 'target_precision',
    'wet_fraction', 'mean_wetness', 'absorbed_ml', 'evaporated_ml', 'bleed_spread',
})

# Minimal clean single-stroke vector font (each glyph in [0, 1] x [0, 1], y up).
STROKE_FONT: dict[str, tuple[tuple[tuple[float, float], ...], ...]] = {
    'A': (((0.0, 0.0), (0.5, 1.0), (1.0, 0.0)), ((0.22, 0.36), (0.78, 0.36))),
    'B': (((0.0, 0.0), (0.0, 1.0), (0.72, 1.0), (0.92, 0.85), (0.92, 0.62), (0.72, 0.5), (0.0, 0.5)),
          ((0.72, 0.5), (0.96, 0.35), (0.96, 0.14), (0.72, 0.0), (0.0, 0.0))),
    'C': (((1.0, 0.85), (0.75, 1.0), (0.25, 1.0), (0.0, 0.75), (0.0, 0.25), (0.25, 0.0), (0.75, 0.0), (1.0, 0.15)),),
    'D': (((0.0, 0.0), (0.0, 1.0), (0.65, 1.0), (1.0, 0.75), (1.0, 0.25), (0.65, 0.0), (0.0, 0.0)),),
    'E': (((1.0, 1.0), (0.0, 1.0), (0.0, 0.0), (1.0, 0.0)), ((0.0, 0.5), (0.78, 0.5))),
    'F': (((1.0, 1.0), (0.0, 1.0), (0.0, 0.0)), ((0.0, 0.5), (0.75, 0.5))),
    'G': (((1.0, 0.85), (0.75, 1.0), (0.25, 1.0), (0.0, 0.75), (0.0, 0.25), (0.25, 0.0), (0.85, 0.0), (1.0, 0.2), (1.0, 0.45), (0.55, 0.45)),),
    'H': (((0.0, 0.0), (0.0, 1.0)), ((1.0, 0.0), (1.0, 1.0)), ((0.0, 0.5), (1.0, 0.5))),
    'I': (((0.15, 1.0), (0.85, 1.0)), ((0.5, 1.0), (0.5, 0.0)), ((0.15, 0.0), (0.85, 0.0))),
    'J': (((0.2, 1.0), (0.9, 1.0)), ((0.7, 1.0), (0.7, 0.2), (0.5, 0.0), (0.2, 0.0), (0.0, 0.2))),
    'K': (((0.0, 0.0), (0.0, 1.0)), ((1.0, 1.0), (0.0, 0.45), (1.0, 0.0))),
    'L': (((0.0, 1.0), (0.0, 0.0), (1.0, 0.0)),),
    'M': (((0.0, 0.0), (0.0, 1.0), (0.5, 0.35), (1.0, 1.0), (1.0, 0.0)),),
    'N': (((0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)),),
    'O': (((0.25, 1.0), (0.75, 1.0), (1.0, 0.75), (1.0, 0.25), (0.75, 0.0), (0.25, 0.0), (0.0, 0.25), (0.0, 0.75), (0.25, 1.0)),),
    'P': (((0.0, 0.0), (0.0, 1.0), (0.75, 1.0), (1.0, 0.8), (1.0, 0.62), (0.75, 0.48), (0.0, 0.48)),),
    'R': (((0.0, 0.0), (0.0, 1.0), (0.72, 1.0), (0.98, 0.82), (0.98, 0.62), (0.72, 0.48), (0.0, 0.48)),
          ((0.55, 0.48), (1.0, 0.0))),
    'S': (((0.95, 0.86), (0.72, 1.0), (0.25, 1.0), (0.02, 0.82), (0.08, 0.60), (0.92, 0.40), (0.98, 0.18), (0.75, 0.0), (0.25, 0.0), (0.02, 0.15)),),
    'T': (((0.0, 1.0), (1.0, 1.0)), ((0.5, 1.0), (0.5, 0.0))),
    'U': (((0.0, 1.0), (0.0, 0.22), (0.25, 0.0), (0.75, 0.0), (1.0, 0.22), (1.0, 1.0)),),
    'V': (((0.0, 1.0), (0.5, 0.0), (1.0, 1.0)),),
    'W': (((0.0, 1.0), (0.25, 0.0), (0.5, 0.6), (0.75, 0.0), (1.0, 1.0)),),
    'X': (((0.0, 1.0), (1.0, 0.0)), ((1.0, 1.0), (0.0, 0.0))),
    'Y': (((0.0, 1.0), (0.5, 0.5), (1.0, 1.0)), ((0.5, 0.5), (0.5, 0.0))),
    'Z': (((0.0, 1.0), (1.0, 1.0), (0.0, 0.0), (1.0, 0.0)),),
    '0': (((0.25, 1.0), (0.75, 1.0), (1.0, 0.75), (1.0, 0.25), (0.75, 0.0), (0.25, 0.0), (0.0, 0.25), (0.0, 0.75), (0.25, 1.0)),),
    '1': (((0.25, 0.8), (0.5, 1.0), (0.5, 0.0)), ((0.2, 0.0), (0.8, 0.0))),
    '2': (((0.05, 0.8), (0.3, 1.0), (0.75, 1.0), (0.95, 0.8), (0.95, 0.6), (0.0, 0.0), (1.0, 0.0)),),
    '3': (((0.05, 0.9), (0.3, 1.0), (0.75, 1.0), (0.95, 0.82), (0.95, 0.62), (0.7, 0.5), (0.35, 0.5)),
          ((0.7, 0.5), (0.98, 0.36), (0.98, 0.16), (0.75, 0.0), (0.25, 0.0), (0.02, 0.12))),
    '4': (((0.75, 0.0), (0.75, 1.0), (0.0, 0.3), (1.0, 0.3)),),
    '5': (((0.95, 1.0), (0.1, 1.0), (0.05, 0.55), (0.65, 0.6), (0.95, 0.4), (0.95, 0.18), (0.7, 0.0), (0.25, 0.0), (0.02, 0.12)),),
    '6': (((0.9, 0.9), (0.65, 1.0), (0.3, 1.0), (0.05, 0.75), (0.0, 0.3), (0.2, 0.0), (0.75, 0.0), (1.0, 0.2), (1.0, 0.42),
           (0.75, 0.6), (0.25, 0.6), (0.02, 0.4)),),
    '7': (((0.0, 1.0), (1.0, 1.0), (0.35, 0.0)),),
    '8': (((0.5, 0.52), (0.15, 0.65), (0.12, 0.85), (0.3, 1.0), (0.7, 1.0), (0.88, 0.85), (0.85, 0.65), (0.5, 0.52),
           (0.05, 0.38), (0.02, 0.15), (0.25, 0.0), (0.75, 0.0), (0.98, 0.15), (0.95, 0.38), (0.5, 0.52)),),
    '9': (((0.98, 0.6), (0.75, 0.4), (0.25, 0.4), (0.0, 0.58), (0.0, 0.8), (0.25, 1.0), (0.75, 1.0), (1.0, 0.7), (0.95, 0.25),
           (0.7, 0.0), (0.35, 0.0), (0.1, 0.1)),),
    'Q': (((0.25, 1.0), (0.75, 1.0), (1.0, 0.75), (1.0, 0.25), (0.75, 0.0), (0.25, 0.0), (0.0, 0.25), (0.0, 0.75), (0.25, 1.0)),
          ((0.6, 0.3), (1.0, -0.08))),
    '-': (((0.15, 0.5), (0.85, 0.5)),),
    ' ': (),
}


def text_to_polylines(text: str, box: tuple[float, float, float, float] = (0.18, 0.36, 0.82, 0.64),
                      gap: float = 0.28) -> tuple[tuple[tuple[float, float], ...], ...]:
    """Convert short uppercase text into normalized [0, 1]^2 UV polylines inside ``box=(u0, v0, u1, v1)``."""
    s = text.upper()
    if not s:
        return ()
    u0, v0, u1, v1 = box
    n = len(s)
    total_units = n + gap * max(0, n - 1)
    char_w = (u1 - u0) / total_units
    char_h = v1 - v0
    out = []
    for idx, ch in enumerate(s):
        glyph = STROKE_FONT.get(ch)
        if glyph is None:
            raise ValueError(f'writing target text: unsupported glyph {ch!r}')
        x_off = u0 + idx * (1.0 + gap) * char_w
        for stroke in glyph:
            out.append(tuple((x_off + px * char_w, v0 + py * char_h) for px, py in stroke))
    return tuple(out)


def _unit_vec(v: tuple[float, float, float], where: str) -> tuple[float, float, float]:
    n = math.sqrt(sum(c * c for c in v))
    if n <= 1e-12:
        raise ValueError(f'{where}: zero vector')
    return (v[0] / n, v[1] / n, v[2] / n)


@dataclass(frozen=True)
class WritingTool:
    name: str
    body: str
    tip_local: tuple[float, float, float] = (0.0, 0.0, -0.07)
    axis_local: tuple[float, float, float] = (0.0, 0.0, 1.0)
    preset: str = 'ballpoint'
    color: tuple[float, float, float] = (0.05, 0.10, 0.42)
    min_load: float = 0.05
    reference_load: float = 1.2
    min_radius_m: float = 0.0014
    max_radius_m: float = 0.0036
    rate: float = 2.0
    v_ref: float = 0.35
    tilt_min_cos: float = 0.25
    tilt_widen: float = 0.0
    tip_radius_m: float = 0.015
    ink_capacity: float | None = None

    def __post_init__(self):
        identifier(self.name)
        if not isinstance(self.body, str) or not self.body:
            raise ValueError('writing tool body must be a nonempty string')
        if self.preset not in PEN_PRESETS:
            raise ValueError(f'writing tool preset must be one of {sorted(PEN_PRESETS)}')
        tip = tuple(float(v) for v in vector(self.tip_local, 3, 'writing tool.tip_local'))
        axis = _unit_vec(tuple(float(v) for v in vector(self.axis_local, 3, 'writing tool.axis_local')),
                         'writing tool.axis_local')
        col = tuple(float(v) for v in vector(self.color, 3, 'writing tool.color'))
        if any(c < 0.0 or c > 1.0 for c in col):
            raise ValueError('writing tool color must be in [0, 1]')
        object.__setattr__(self, 'tip_local', tip)
        object.__setattr__(self, 'axis_local', axis)
        object.__setattr__(self, 'color', col)
        number(self.min_load, 'writing tool.min_load', nonnegative=True)
        number(self.reference_load, 'writing tool.reference_load', positive=True)
        if self.reference_load <= self.min_load:
            raise ValueError('writing tool reference_load must exceed min_load')
        number(self.min_radius_m, 'writing tool.min_radius_m', positive=True)
        number(self.max_radius_m, 'writing tool.max_radius_m', positive=True)
        if self.max_radius_m < self.min_radius_m:
            raise ValueError('writing tool max_radius_m must be >= min_radius_m')
        number(self.rate, 'writing tool.rate', positive=True)
        number(self.v_ref, 'writing tool.v_ref', positive=True)
        number(self.tilt_min_cos, 'writing tool.tilt_min_cos', nonnegative=True)
        number(self.tilt_widen, 'writing tool.tilt_widen', nonnegative=True)
        number(self.tip_radius_m, 'writing tool.tip_radius_m', positive=True)
        if self.ink_capacity is not None:
            number(self.ink_capacity, 'writing tool.ink_capacity', positive=True)

    @classmethod
    def from_dict(cls, raw: dict) -> 'WritingTool':
        object_fields(raw, {
            'name', 'body', 'tip_local', 'axis_local', 'preset', 'color',
            'min_load', 'reference_load', 'min_radius_m', 'max_radius_m',
            'rate', 'v_ref', 'tilt_min_cos', 'tilt_widen', 'tip_radius_m', 'ink_capacity',
        }, 'writing tool')
        preset = raw.get('preset', 'ballpoint')
        if preset not in PEN_PRESETS:
            raise ValueError(f'writing tool preset must be one of {sorted(PEN_PRESETS)}')
        merged = {**PEN_PRESETS[preset], **raw, 'preset': preset}
        return cls(**merged)


@dataclass(frozen=True)
class AbsorbentResponse:
    """Material response of a surface canvas to liquid wetness (shared by non-absorbent films and absorbent paper)."""

    kind: str = 'absorbent'  # 'absorbent' | 'film'
    preset: str | None = None
    liquids: tuple[str, ...] = ()
    darken: float = 0.34
    bending_soften_min: float = 0.08
    wicking_m2_s: float = 2.0e-5
    ink_bleed_m2_s: float = 3.5e-5
    absorb_rate_s: float = 16.0
    capacity_ml_per_m2: float = 140.0
    evaporate_rate_s: float = 0.0
    back_bleed: float = 0.35
    contact_radius_m: float = 0.012
    soften_step: float = 0.15
    tint: tuple[float, float, float] | None = None

    def __post_init__(self):
        if self.kind not in ('absorbent', 'film'):
            raise ValueError("absorbent kind must be 'absorbent' or 'film'")
        if self.preset is not None and self.preset not in ABSORBENT_PRESETS:
            raise ValueError(f'absorbent preset must be one of {sorted(ABSORBENT_PRESETS)}')
        object.__setattr__(self, 'liquids', tuple(str(x) for x in self.liquids))
        for k in ('darken', 'back_bleed'):
            v = number(getattr(self, k), f'absorbent.{k}', nonnegative=True)
            if v > 1.0:
                raise ValueError(f'absorbent.{k} must be in [0, 1]')
        smin = number(self.bending_soften_min, 'absorbent.bending_soften_min', positive=True)
        if smin > 1.0:
            raise ValueError('absorbent.bending_soften_min must be in (0, 1]')
        for k in ('wicking_m2_s', 'ink_bleed_m2_s', 'evaporate_rate_s'):
            number(getattr(self, k), f'absorbent.{k}', nonnegative=True)
        for k in ('absorb_rate_s', 'capacity_ml_per_m2', 'contact_radius_m', 'soften_step'):
            number(getattr(self, k), f'absorbent.{k}', positive=True)
        if self.tint is not None:
            col = tuple(float(v) for v in vector(self.tint, 3, 'absorbent.tint'))
            if any(c < 0.0 or c > 1.0 for c in col):
                raise ValueError('absorbent.tint must be in [0, 1]')
            object.__setattr__(self, 'tint', col)

    @classmethod
    def from_dict(cls, raw: dict) -> 'AbsorbentResponse':
        object_fields(raw, {
            'kind', 'preset', 'liquids', 'darken', 'bending_soften_min', 'wicking_m2_s',
            'ink_bleed_m2_s', 'absorb_rate_s', 'capacity_ml_per_m2', 'evaporate_rate_s',
            'back_bleed', 'contact_radius_m', 'soften_step', 'tint',
        }, 'absorbent response')
        preset = raw.get('preset')
        base = dict(ABSORBENT_PRESETS[preset]) if preset is not None and preset in ABSORBENT_PRESETS else {}
        merged = {**base, **raw}
        return cls(**merged)


@dataclass(frozen=True)
class TargetSpec:
    """Target strokes or short text in normalized [0, 1]^2 surface UV space for legibility/IoU readout."""

    text: str | None = None
    box: tuple[float, float, float, float] = (0.18, 0.36, 0.82, 0.64)
    polylines: tuple[tuple[tuple[float, float], ...], ...] = ()
    tolerance_m: float = 0.008

    def __post_init__(self):
        box = tuple(float(v) for v in vector(self.box, 4, 'writing target.box'))
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError('writing target.box must have u0 < u1 and v0 < v1')
        object.__setattr__(self, 'box', box)
        number(self.tolerance_m, 'writing target.tolerance_m', positive=True)
        if self.text is not None:
            if not isinstance(self.text, str) or not self.text.strip():
                raise ValueError('writing target.text must be a nonempty string')
            text_to_polylines(self.text, box)  # validate glyphs
        lines = tuple(tuple(tuple(float(c) for c in vector(pt, 2, 'writing target.polyline')) for pt in line)
                      for line in self.polylines)
        if any(len(line) < 2 for line in lines):
            raise ValueError('each writing target polyline needs at least 2 points')
        object.__setattr__(self, 'polylines', lines)
        if self.text is None and not lines:
            raise ValueError('writing target needs text or polylines')

    def resolved_polylines(self) -> tuple[tuple[tuple[float, float], ...], ...]:
        out = list(self.polylines)
        if self.text is not None:
            out.extend(text_to_polylines(self.text, self.box))
        return tuple(out)

    @classmethod
    def from_dict(cls, raw: dict) -> 'TargetSpec':
        object_fields(raw, {'text', 'box', 'polylines', 'tolerance_m'}, 'writing target')
        return cls(**raw)


@dataclass(frozen=True)
class WritingSurface:
    name: str
    target: str
    target_kind: str = 'cloth_uipc'  # 'cloth_uipc' | 'rigid'
    resolution: int = 256
    base_color: tuple[float, float, float] = (0.96, 0.95, 0.92)
    back_color: tuple[float, float, float] | None = None
    tools: tuple[WritingTool, ...] = ()
    absorbent: AbsorbentResponse | None = None
    target_pattern: TargetSpec | None = None
    ink_threshold: float = 0.15
    wet_threshold: float = 0.10

    def __post_init__(self):
        identifier(self.name)
        if not isinstance(self.target, str) or not self.target:
            raise ValueError('writing surface target must be a nonempty string')
        if self.target_kind not in ('cloth_uipc', 'rigid'):
            raise ValueError("writing surface target_kind must be 'cloth_uipc' or 'rigid'")
        if type(self.resolution) is not int or not (32 <= self.resolution <= 1024):
            raise ValueError('writing surface resolution must be an int in [32, 1024]')
        bc = tuple(float(v) for v in vector(self.base_color, 3, 'writing surface.base_color'))
        if any(c < 0.0 or c > 1.0 for c in bc):
            raise ValueError('writing surface.base_color must be in [0, 1]')
        object.__setattr__(self, 'base_color', bc)
        if self.back_color is not None:
            bk = tuple(float(v) for v in vector(self.back_color, 3, 'writing surface.back_color'))
            if any(c < 0.0 or c > 1.0 for c in bk):
                raise ValueError('writing surface.back_color must be in [0, 1]')
            object.__setattr__(self, 'back_color', bk)
        tools = tuple(t if isinstance(t, WritingTool) else WritingTool.from_dict(t) for t in self.tools)
        if len({t.name for t in tools}) != len(tools):
            raise ValueError('duplicate writing tool name on surface')
        object.__setattr__(self, 'tools', tools)
        if self.absorbent is not None and not isinstance(self.absorbent, AbsorbentResponse):
            object.__setattr__(self, 'absorbent', AbsorbentResponse.from_dict(self.absorbent))
        if self.target_pattern is not None and not isinstance(self.target_pattern, TargetSpec):
            object.__setattr__(self, 'target_pattern', TargetSpec.from_dict(self.target_pattern))
        if not tools and self.absorbent is None:
            raise ValueError('writing surface needs at least one tool or absorbent response')
        number(self.ink_threshold, 'writing surface.ink_threshold', positive=True)
        number(self.wet_threshold, 'writing surface.wet_threshold', positive=True)

    @classmethod
    def from_dict(cls, raw: dict) -> 'WritingSurface':
        object_fields(raw, {
            'name', 'target', 'target_kind', 'resolution', 'base_color', 'back_color',
            'tools', 'absorbent', 'target_pattern', 'ink_threshold', 'wet_threshold',
        }, 'writing surface')
        return cls(**raw)


@dataclass(frozen=True)
class WritingConfig:
    surfaces: tuple[WritingSurface, ...] = ()
    displays: tuple['KeyDisplay', ...] = ()

    def __post_init__(self):
        surfaces = tuple(s if isinstance(s, WritingSurface) else WritingSurface.from_dict(s) for s in self.surfaces)
        displays = tuple(d if isinstance(d, KeyDisplay) else KeyDisplay.from_dict(d) for d in self.displays)
        names = [s.name for s in surfaces] + [d.name for d in displays]
        if len(set(names)) != len(names):
            raise ValueError('writing: duplicate surface or display name')
        object.__setattr__(self, 'surfaces', surfaces)
        object.__setattr__(self, 'displays', displays)

    @classmethod
    def from_dict(cls, raw: dict | list | tuple) -> 'WritingConfig':
        if isinstance(raw, (list, tuple)):
            return cls(surfaces=tuple(raw))
        object_fields(raw, {'surfaces', 'displays'}, 'writing')
        return cls(surfaces=tuple(raw.get('surfaces', ())), displays=tuple(raw.get('displays', ())))


# A box face seen from outside: '+z' is the top, '-y' the side facing -y. Text runs left to right as seen from there,
# upright (+z up on a side face, +y up on a top or bottom face).
DISPLAY_FACES = ('+x', '-x', '+y', '-y', '+z', '-z')
# Key names for characters that are not drawn.
DISPLAY_KEY_NAMES = {'BACKSPACE': '\b', 'SPACE': ' '}


@dataclass(frozen=True)
class KeyDisplay:
    """Key presses shown as text on the face of a rigid box (SceneConfig.writing.displays).

    ``keys`` maps object joints (slide or hinge; '<object>/<joint>') to one character each (A-Z, 0-9, '-', SPACE or
    BACKSPACE). A key goes down when its joint coordinate passes ``pressed`` and stays past it for ``debounce_s``; it
    must come back past ``released`` (between ``pressed`` and rest) before it can go down again. Each press appends its
    character (BACKSPACE removes the last one, at most ``max_chars`` are kept) and the text is drawn left to right in
    ``columns`` character cells on ``face`` of the ``target`` box shape ('<object>/<geom>'). The readout
    ``surface_canvas[name]`` has ``text``, ``presses``, ``held`` and the ``events`` (step, key, char, text), which a
    ``display_text`` goal reads."""
    name: str
    target: str
    keys: tuple[tuple[str, str], ...]
    pressed: float
    released: float
    face: str = ''  # '' = + side of the box's thinnest axis
    debounce_s: float = 0.03
    columns: int = 8
    max_chars: int = 32
    resolution: int = 256
    text_color: tuple[float, float, float] = (0.05, 0.06, 0.08)
    background: tuple[float, float, float] = (0.82, 0.88, 0.96)
    emission: float = 0.0  # >0: the screen also glows with its own image (W/m^2 scale of the renderer's emission)

    def __post_init__(self):
        identifier(self.name)
        if not isinstance(self.target, str) or not self.target:
            raise ValueError(f'writing display {self.name!r}: target must be a nonempty shape label')
        raw = self.keys.items() if isinstance(self.keys, dict) else self.keys
        keys = []
        for row in raw:
            if not isinstance(row, (list, tuple)) or len(row) != 2 or not all(isinstance(v, str) and v for v in row):
                raise ValueError(f'writing display {self.name!r}: keys map joint names to characters')
            joint, char = row
            char = DISPLAY_KEY_NAMES.get(char.upper(), char.upper())
            if char != '\b' and (len(char) != 1 or char not in STROKE_FONT):
                raise ValueError(f'writing display {self.name!r}: key {joint!r} character {row[1]!r} is not one of '
                                 f'{"".join(sorted(STROKE_FONT)).strip()}, SPACE or BACKSPACE')
            keys.append((joint, char))
        if not keys or len({j for j, _ in keys}) != len(keys):
            raise ValueError(f'writing display {self.name!r}: keys must name distinct joints')
        object.__setattr__(self, 'keys', tuple(keys))
        for field in ('pressed', 'released'):
            object.__setattr__(self, field, float(number(getattr(self, field), f'writing display.{field}')))
        if self.pressed == self.released:
            raise ValueError(f'writing display {self.name!r}: released must lie between pressed and the rest position')
        if self.face not in ('',) + DISPLAY_FACES:
            raise ValueError(f'writing display {self.name!r}: face must be one of {DISPLAY_FACES}')
        number(self.debounce_s, 'writing display.debounce_s', nonnegative=True)
        number(self.emission, 'writing display.emission', nonnegative=True)
        for field, low, high in (('columns', 1, 64), ('max_chars', 1, 256), ('resolution', 32, 2048)):
            value = getattr(self, field)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'writing display.{field} must be an int in [{low}, {high}]')
        for field in ('text_color', 'background'):
            color = tuple(float(v) for v in vector(getattr(self, field), 3, f'writing display.{field}'))
            if any(c < 0.0 or c > 1.0 for c in color):
                raise ValueError(f'writing display.{field} must be in [0, 1]')
            object.__setattr__(self, field, color)

    @classmethod
    def from_dict(cls, raw: dict) -> 'KeyDisplay':
        object_fields(raw, {'name', 'target', 'keys', 'pressed', 'released', 'face', 'debounce_s', 'columns',
                            'max_chars', 'resolution', 'text_color', 'background', 'emission'}, 'writing display')
        missing = sorted({'name', 'target', 'keys', 'pressed', 'released'} - raw.keys())
        if missing:
            raise ValueError(f'writing display requires {", ".join(missing)}')
        return cls(**raw)


def parse_writing(data: dict) -> WritingConfig | None:
    raw = data.get('writing')
    if raw is None:
        return None
    cfg = raw if isinstance(raw, WritingConfig) else WritingConfig.from_dict(raw)
    return cfg if cfg.surfaces or cfg.displays else None


def check_writing(config) -> None:
    """Validate SceneConfig.writing references against declared cloths, bodies, statics, and particles."""
    writing = getattr(config, 'writing', None)
    if writing is None:
        return
    if not isinstance(writing, WritingConfig):
        raise ValueError('writing must be a WritingConfig')
    cloth_names = {c.name for c in config.cloth_uipc.cloths} if config.cloth_uipc is not None else set()
    body_names = {b.name for b in config.bodies}
    static_names = {s.name for s in config.statics}
    particle_names = {p.name for p in getattr(config, 'particles', ())}
    for surf in writing.surfaces:
        if surf.target_kind == 'cloth_uipc':
            if surf.target not in cloth_names:
                raise ValueError(f'writing surface {surf.name!r}: cloth_uipc target {surf.target!r} not found')
        else:
            if surf.target not in body_names and surf.target not in static_names:
                raise ValueError(f'writing surface {surf.name!r}: rigid target {surf.target!r} not found')
        if surf.absorbent is not None:
            for liq in surf.absorbent.liquids:
                if liq not in particle_names:
                    raise ValueError(f'writing surface {surf.name!r}: absorbent liquid {liq!r} not found')
    instances = body_names | static_names | {o.name for o in config.objects}
    for display in writing.displays:
        for what, name in (('target', display.target), *(('key', joint) for joint, _ in display.keys)):
            if name.split('/', 1)[0] not in instances:
                raise ValueError(f'writing display {display.name!r}: {what} {name!r} names no scene object or body')
