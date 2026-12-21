"""Rendered image content: is a view lit and informative, or mostly black, flat or uniform? And, advice only, how a
render's tone and colour compare with its source frame (``compare``, ``colour``).

Luma is Rec. 601 of the 8-bit sRGB values, in [0, 1] (as the CAM-03 camera probe), on every STRIDE-th pixel of every
STRIDE-th row. Per image: p99 (99th percentile) and foreground (the share of pixels whose luma differs from the median
by more than MARGIN). An image is uninformative when p99 <= dark_p99_max (mostly black: a small lit lamp in a night
scene lifts p99) or foreground < foreground_min (flat: one value fills nearly all of it, e.g. an unlit wall; a small
object on a lit floor is foreground). A view fails when more than uninformative_frac_max of its rendered frames are
uninformative; a still fails on its own. Limits come from real renders and synthetic edge cases (rubric
thresholds.json VIS-09 holds the same values). Only numpy.
"""

STRIDE = 4
WEIGHTS = (.299, .587, .114)
MARGIN = .02  # luma difference from the median that counts a pixel as foreground (~5 of 255 levels; above video noise)
LIMITS = dict(dark_p99_max=.05, foreground_min=.01, uninformative_frac_max=.5)
GRID = 3  # compare(): cells per side
# colour(): advice-only telemetry of a render against its source frame, never a gate.
CLIP = 250 / 255  # a pixel whose brightest channel reaches this is clipped
CHROMATIC_SAT = .15  # HSV saturation from which a pixel counts as chromatic (with value >= .1)
NEUTRAL_SAT = .1  # below this (with value in [.15, CLIP)) a pixel counts as near-neutral, for white balance
ADVICE = ('light the view (appearance lights; an enclosure such as a closed room blocks the default key light) '
          'or check the camera pose')


def stats(image, stage=None):
    """{p99, foreground} of an RGB(A) image (uint8, or float in [0, 1]).

    ``stage``: optional bool mask (image height x width) of the pixels that show only stage geometry (the default
    stage's textured floor, ``world.render.registry.stage_shapes``). They count as one uniform surface at their mean
    luma, so the measures are those of an untextured floor: a view of empty floor stays flat. The mask may also be given
    at the measuring stride (``STRIDE``-th rows and columns only)."""
    import numpy as np
    luma = _luma(image)
    if stage is not None:
        mask = np.asarray(stage, dtype=bool)
        mask = mask if mask.shape == luma.shape else mask[::STRIDE, ::STRIDE]
        if mask.any():
            luma = np.where(mask, luma[mask].mean(), luma)
    median, p99 = np.quantile(luma, [.5, .99])
    return dict(p99=round(float(p99), 4), foreground=round(float(np.mean(np.abs(luma - median) > MARGIN)), 4))


def tone(image):
    """{mean, std} of an RGB(A) image's luma: its brightness and contrast, to set against the source frames."""
    luma = _luma(image)
    return dict(mean=round(float(luma.mean()), 4), std=round(float(luma.std()), 4))


def _luma(image):
    import numpy as np
    a = np.asarray(image)[::STRIDE, ::STRIDE, :3]
    a = a.astype(np.float32) / 255 if a.dtype == np.uint8 else np.clip(a.astype(np.float32), 0., 1.)
    return a @ np.asarray(WEIGHTS, np.float32)


def compare(render, source, grid=GRID):
    """Tone of a render against a source frame (RGB(A) images of any sizes): luma mean and std of each, their contrast
    ratio (render std / source std) and the render-minus-source mean luma of each cell of a grid x grid split (rows top
    to bottom); the cells line up when both show the same view."""
    import numpy as np
    out = {}
    for key, image in (('render', render), ('source', source)):
        luma = _luma(image)
        rows, cols = np.linspace(0, luma.shape[0], grid + 1).astype(int), np.linspace(0, luma.shape[1], grid + 1).astype(int)
        cells = [[float(luma[rows[i]:rows[i + 1], cols[j]:cols[j + 1]].mean()) for j in range(grid)] for i in range(grid)]
        out[key] = (tone(image), cells)
    (render_tone, render_cells), (source_tone, source_cells) = out['render'], out['source']
    return dict(render=render_tone, source=source_tone,
                contrast_ratio=round(render_tone['std'] / source_tone['std'], 3) if source_tone['std'] else None,
                cells=[[round(r - s, 3) for r, s in zip(rr, ss)] for rr, ss in zip(render_cells, source_cells)],
                colour=colour(render, source))


def colour(render, source):
    """Colour of a render against a source frame (advice only): ``clip_pct`` (percent of pixels whose brightest
    channel is clipped, each image), ``saturation`` (mean HSV saturation of chromatic pixels, each image) and
    ``saturation_ratio`` (render / source), and ``white_balance_shift`` (per channel, the render's near-neutral RGB
    mean over its grey level divided by the source's: [1, 1, 1] is the same white balance; > 1 in R is warmer).
    A measure without pixels to measure is None."""
    import numpy as np
    rows = {}
    for key, image in (('render', render), ('source', source)):
        a = np.asarray(image)[::STRIDE, ::STRIDE, :3]
        a = (a.astype(np.float32) / 255 if a.dtype == np.uint8 else np.clip(a.astype(np.float32), 0., 1.)).reshape(-1, 3)
        top, low = a.max(1), a.min(1)
        sat = (top - low) / np.maximum(top, 1e-6)
        chromatic = (sat >= CHROMATIC_SAT) & (top >= .1)
        neutral = (sat < NEUTRAL_SAT) & (top >= .15) & (top < CLIP)
        mean = a[neutral].mean(0) if neutral.any() else None
        rows[key] = (round(float((top >= CLIP).mean() * 100), 2),
                     round(float(sat[chromatic].mean()), 4) if chromatic.any() else None,
                     mean / mean.mean() if mean is not None and mean.mean() > 0 else None)
    (render_clip, render_sat, render_wb), (source_clip, source_sat, source_wb) = rows['render'], rows['source']
    return dict(clip_pct=dict(render=render_clip, source=source_clip),
                saturation=dict(render=render_sat, source=source_sat),
                saturation_ratio=round(render_sat / source_sat, 3) if render_sat is not None and source_sat else None,
                white_balance_shift=[round(float(r / s), 3) for r, s in zip(render_wb, source_wb)]
                if render_wb is not None and source_wb is not None else None)


def problem(row, limits=LIMITS):
    """Why an image with these stats is uninformative, or None."""
    if row['p99'] <= limits['dark_p99_max']:
        return f"mostly black (luma p99 {row['p99']:.3f} <= {limits['dark_p99_max']})"
    if row['foreground'] < limits['foreground_min']:
        return (f"flat or uniform ({row['foreground']:.2%} of pixels differ from the median luma by more than "
                f"{MARGIN}; fewer than {limits['foreground_min']:.0%})")
    return None


def judge(frames, stills=(), limits=LIMITS):
    """(per-view content, problem texts). frames: {view: [[time_s, p99, foreground], ...]} of the rendered video frames;
    stills: [{view, time_s, p99, foreground}]."""
    views, problems = {}, []
    for view, rows in frames.items():
        bad = [(t, problem(dict(p99=p, foreground=f), limits)) for t, p, f in rows]
        bad = [(t, why) for t, why in bad if why]
        fraction = len(bad) / len(rows) if rows else 0.
        views[view] = dict(frames=len(rows), uninformative=len(bad), fraction=round(fraction, 4),
                           p99_min=min((r[1] for r in rows), default=None),
                           foreground_min=min((r[2] for r in rows), default=None),
                           first_uninformative=dict(time_s=bad[0][0], why=bad[0][1]) if bad else None)
        if fraction > limits['uninformative_frac_max']:
            problems.append(f'{view}: {len(bad)} of {len(rows)} rendered frames are uninformative (more than '
                            f"{limits['uninformative_frac_max']:.0%}; first at {bad[0][0]:.2f} s: {bad[0][1]}); {ADVICE}")
    for row in stills:
        why = problem(row, limits)
        if why:
            problems.append(f"{row['view']} still at {row['time_s']:.2f} s is {why}; {ADVICE}")
    return views, problems
