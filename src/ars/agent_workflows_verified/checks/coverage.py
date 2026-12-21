"""VIS-07: the scene covers every calibrated source camera's view.

Rays through a pixel grid (VIS-07.stride_px) of each camera's earliest frame hit the scene at its initial state:
objects and robots, visual and collision geoms. Planes (the stand-in ground) do not count. Cameras come from the
input calibration, else the recovered video cameras (Workspace.cameras_path); frames are grouped by their `camera`
field (else one camera per frame), and a camera whose frames say extrinsics_verified=false is skipped.
"""
import re

import numpy as np

from ars.agent_workflows_verified.checks.common import V, guarded, scene_input

LEVEL = "model"
HOLES = 5


def views(frames):
    """({camera id: earliest calibrated Frame}, {camera id: skip reason}) of {frame_id: Frame} (Workspace.source_frames)."""
    first, skipped = {}, {}
    order = lambda f: (f.extra.get("t_s", 0.0), f.frame_id)
    for f in frames.values():
        cam = str(f.extra.get("camera", f.frame_id))
        if f.extra.get("extrinsics_verified") is False:
            skipped[cam] = "extrinsics_verified is false"
        elif cam not in first or order(f) < order(first[cam]):
            first[cam] = f
    return first, {k: v for k, v in skipped.items() if k not in first}


def caster(geoms):
    from ars.agent_workflows_verified.scene_tools.rendering.raycast import Caster
    if not geoms:
        return None
    offsets = np.cumsum([0] + [len(g.vertices) for g in geoms[:-1]])
    faces = np.concatenate([g.faces + o for g, o in zip(geoms, offsets)])
    ids = np.concatenate([np.full(len(g.faces), i) for i, g in enumerate(geoms)])
    return Caster(np.concatenate([g.vertices for g in geoms]), faces, ids)


def uncovered(cast, frame, stride):
    """Bool mask (one cell per stride x stride pixels, sampled at its top-left pixel): True where a ray hits nothing."""
    from ars.agent_workflows_verified.scene_tools.rendering.raycast import cast_view
    h, w = -(-frame.height // stride), -(-frame.width // stride)
    if cast is None:
        return np.ones((h, w), bool)
    K = np.array(frame.K, dtype=float)
    K[:2] /= stride
    return np.isnan(cast_view(cast, {"width": w, "height": h, "K": K, "c2w": frame.c2w})[0])


def holes(mask, stride, width, height, limit=HOLES):
    """The largest uncovered regions (8-connected): pixel bbox [x0, y0, x1, y1) and share of the view."""
    from scipy import ndimage
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if not n:
        return []
    sizes = np.bincount(labels.ravel())[1:]
    boxes = ndimage.find_objects(labels)
    out = []
    for i in np.argsort(-sizes, kind="stable")[:limit]:
        ys, xs = boxes[i]
        out.append({"bbox_px": [xs.start * stride, ys.start * stride, min(width, xs.stop * stride), min(height, ys.stop * stride)],
                    "frac": round(float(sizes[i] / mask.size), 4)})
    return out


def check(ctx):
    return guarded("VIS-07", "scene", LEVEL, lambda: _check(ctx))


def _check(ctx):
    from PIL import Image
    from ars.agent_workflows_verified.scene_tools.rendering import geometry
    path = ctx.ws.cameras_path()
    if not path:
        return [V("VIS-07", "scene", "n/a", LEVEL, reason="no source cameras (input calibration or recovered video cameras)")]
    limit, stride = ctx.th("VIS-07", "uncovered_max_frac"), int(ctx.th("VIS-07", "stride_px"))
    cams, skipped = scene_input(f"the camera file {path}", lambda: views(ctx.ws.source_frames()))
    if not cams:
        return [V("VIS-07", "scene", "n/a", LEVEL, measure={"skipped": skipped}, reason="no calibrated source camera: every camera has extrinsics_verified=false")]
    cast = caster(scene_input("the scene geometry", geometry.load, ctx.ws.root, show="all", robots=True).geoms)
    out_dir = ctx.run_dir / "coverage"
    out_dir.mkdir(parents=True, exist_ok=True)
    verdicts = []
    for cam, frame in sorted(cams.items()):
        mask = uncovered(cast, frame, stride)
        frac = float(mask.mean())
        png = out_dir / f"VIS-07_{re.sub(r'[^A-Za-z0-9_.-]', '_', cam)}.png"
        Image.fromarray((mask * 255).astype(np.uint8)).save(png)
        verdicts.append(V("VIS-07", f"scene/{cam}", "pass" if frac <= limit else "fail", LEVEL, threshold=limit,
                          measure={"frame": frame.frame_id, "uncovered_frac": round(frac, 4), "rays": int(mask.size),
                                   "stride_px": stride, "holes": holes(mask, stride, frame.width, frame.height),
                                   "skipped": skipped},
                          evidence={"cameras": str(path), "mask": str(png)}))
    return verdicts
