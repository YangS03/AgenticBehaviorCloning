"""Views from any side with a section box (WORKBENCH ray casting): plans, elevations, under-table and inside-cabinet
cuts, a focus region framed with a scale bar, a source frame beside the view, and walkway numbers on a plan.

One view: ``view_image(geometry, request)``; ``main`` is the ``ars render-view`` command (any scene root, the
committed scene of an agent tool call). Usage and the meaning of every option: docs/specs/offline-render.md.
"""
import argparse
import json
import math
import re
import sys
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ars.agent_workflows_verified.scene_tools.rendering import shots

SIDES = {"top": (0, 0, 1), "bottom": (0, 0, -1), "+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0)}
OPEN = 1.0e6  # a "-" side of the section box
MARGIN_M = 0.3  # around the focus
LEAD_M = 1.0  # orthographic rays start this far in front of the focus box
PERSP_HALF_FOV_DEG = 25.0
MAX_SIDE = 1024
MIN_LABEL_SHARE = 0.002  # objects below this share of the view pixels get no name
# --reach (top views): a person 0.5 m wide standing on floor-level surfaces under a 1.5 m cut
REACH_PX_M, REACH_CUT_M, REACH_BODY_M, REACH_STEP_M, REACH_NEAR_M, REACH_MAX_PX = 0.02, 1.5, 0.5, 0.12, 0.15, 2000
SEAT = re.compile(r"sofa|couch|chair|stool|bench|seat|booth|armchair|bed", re.I)
DOOR = re.compile(r"door|doorway|threshold|entrance|exit", re.I)
FLOOR = re.compile(r"(^|_)floor($|_)|^ground$", re.I)


class ViewError(ValueError):
    """A request the caller reports as one line."""


# ---------------------------------------------------------------- request

def parse_side(text):
    """Unit vector from the scene towards the camera: a side name or DX,DY,DZ."""
    if text in SIDES:
        v = np.array(SIDES[text], float)
    else:
        try:
            v = np.array([float(x) for x in text.split(",")], float)
        except ValueError:
            v = np.zeros(0)
        if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-9:
            raise ViewError(f"view {text!r}: top, bottom, +x, -x, +y, -y or DX,DY,DZ (towards the camera)")
    return v / np.linalg.norm(v)


def parse_box(text):
    """X0,Y0,Z0,X1,Y1,Z1 with '-' for an open side -> (lo, hi)."""
    parts = [p.strip() for p in str(text).split(",")]
    if len(parts) != 6:
        raise ViewError(f"section {text!r}: six values X0,Y0,Z0,X1,Y1,Z1 ('-' = open side)")
    try:
        values = [(-OPEN if i < 3 else OPEN) if p in ("-", "") else float(p) for i, p in enumerate(parts)]
    except ValueError:
        raise ViewError(f"section {text!r}: numbers in metres or '-'") from None
    lo, hi = np.array(values[:3]), np.array(values[3:])
    if np.any(lo >= hi):
        raise ViewError(f"section {text!r}: each lower bound must be below its upper bound")
    return lo, hi


def _numbers(text):
    try:
        values = [float(x) for x in str(text).split(",")]
    except ValueError:
        return None
    return values if len(values) == 6 else None


def _patterns(text):
    return [p.strip() for p in str(text or "").split(",") if p.strip()]


def hide(geometry, patterns):
    """Drop geoms whose object name or "object/geom" label matches a glob; error on a glob that matches nothing."""
    if not patterns:
        return geometry
    unmatched = [p for p in patterns if not any(fnmatchcase(g.object, p) or fnmatchcase(g.label, p) for g in geometry.geoms)]
    if unmatched:
        raise ViewError(f"hide matches no object or object/geom: {', '.join(unmatched)}")
    geometry.geoms = [g for g in geometry.geoms if not any(fnmatchcase(g.object, p) or fnmatchcase(g.label, p) for p in patterns)]
    return geometry


def object_boxes(geometry):
    return {k: v for k, v in geometry.object_aabbs().items() if k != "ground"}


def focus_box(geometry, focus=None, box=None, margin=MARGIN_M):
    """The framed region: the focus objects' bounds (globs) or a given X0,..,Z1 box, clipped to the section box,
    plus margin. Without focus: every shown object."""
    boxes = object_boxes(geometry)
    numbers = _numbers(focus) if focus else None
    if numbers:
        lo, hi = np.array(numbers[:3]), np.array(numbers[3:])
        if np.any(lo >= hi):
            raise ViewError(f"focus {focus!r}: each lower bound must be below its upper bound")
    else:
        pats = _patterns(focus)
        picked = [b for k, b in boxes.items() if not pats or any(fnmatchcase(k, p) for p in pats)]
        if not picked:
            raise ViewError(f"focus {focus!r} matches no shown object" if pats else "nothing to show")
        lo, hi = np.min([b[0] for b in picked], 0), np.max([b[1] for b in picked], 0)
    if box is not None:
        lo, hi = np.maximum(lo, box[0]), np.minimum(hi, box[1])
        if np.any(lo >= hi):
            raise ViewError("the focus region lies outside the section box")
    return lo - margin, hi + margin


# ---------------------------------------------------------------- camera

def basis(side):
    """(look direction, image right, image up) for a camera on `side` of the scene; plans and bottom views keep
    world +Y up in the image, the others world +Z."""
    d = -np.asarray(side, float)
    up = np.array([0.0, 1.0, 0.0]) if abs(d[2]) > 0.9 else np.array([0.0, 0.0, 1.0])
    right = np.cross(d, up)
    right /= np.linalg.norm(right)
    return d, right, np.cross(right, d)


def view_of(side, lo, hi, persp=False, max_side=MAX_SIDE, name="view", depth_bounds=None):
    """A raycast view dict (raycast.camera_rays) framing the box [lo, hi] from `side`. For orthographic views,
    `depth_bounds` (lo, hi) pushes the ray start in front of any scene/section front face along `side`."""
    d, right, up = basis(side)
    centre = (lo + hi) / 2
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    ext_r, ext_u, depth = (float(np.ptp(corners @ a)) for a in (right, up, d))
    px = max(ext_r, ext_u) / max_side
    W, H = max(1, int(math.ceil(ext_r / px))), max(1, int(math.ceil(ext_u / px)))
    R = np.stack([right, -up, d], axis=1)  # OpenCV camera: +X right, +Y down, +Z forward
    c2w = np.eye(4)
    c2w[:3, :3] = R
    out = {"name": name, "width": W, "height": H, "clip_start": 0.0}
    if persp:
        dist = max(ext_r, ext_u) / 2 / math.tan(math.radians(PERSP_HALF_FOV_DEG)) + depth / 2
        f = max(W, H) / 2 / math.tan(math.radians(PERSP_HALF_FOV_DEG))
        c2w[:3, 3] = centre - d * dist
        out.update(K=np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1.0]]), clip_end=dist + depth + 1.0)
    else:
        dlo, dhi = depth_bounds if depth_bounds is not None else (lo, hi)
        dlo, dhi = np.minimum(lo, dlo), np.maximum(hi, dhi)
        dc = np.array([[x, y, z] for x in (dlo[0], dhi[0]) for y in (dlo[1], dhi[1]) for z in (dlo[2], dhi[2])])
        proj = dc @ d
        c_proj = float(centre @ d)
        lead = c_proj - float(proj.min()) + LEAD_M
        span = float(proj.max() - proj.min())
        c2w[:3, 3] = centre - d * lead
        out.update(ortho={"sx": px, "sy": px, "cx": (W - 1) / 2, "cy": (H - 1) / 2}, clip_end=span + 2 * LEAD_M)
    out["c2w"] = c2w
    return out, (px if not persp else None)


# ---------------------------------------------------------------- drawing

def _linear(rgb):
    return (np.asarray(rgb, float) / 255.0) ** 2.2


def hatch(img, cap, period=8):
    """Cut faces (cap pixels) striped diagonally, every other band darkened."""
    H, W = cap.shape
    v, u = np.mgrid[0:H, 0:W]
    dark = cap & (((u + v) // (period // 2)) % 2 == 0)
    out = img.copy()
    out[dark] = (out[dark] * 0.4).astype(np.uint8)
    return out


def nice_length(span):
    """A scale-bar length about a quarter of the span: 1, 2 or 5 times a power of ten (m)."""
    target = max(span / 4, 1e-3)
    p = 10 ** math.floor(math.log10(target))
    return max(m * p for m in (1, 2, 5) if m * p <= target)


def scale_bar(im, m_per_px):
    d = ImageDraw.Draw(im)
    length = nice_length(im.width * m_per_px)
    w = length / m_per_px
    y = im.height - 16
    d.rectangle([10, y, 10 + w, y + 6], fill=(255, 255, 255), outline=(0, 0, 0))
    d.text((16 + w, y - 5), f"{length:g} m", fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))


def title(im, text):
    d = ImageDraw.Draw(im)
    w = int(d.textlength(text)) + 8
    d.rectangle([0, 0, w, 14], fill=(0, 0, 0))
    d.text((4, 1), text, fill=(255, 255, 255))


def beside(frame, frame_label, view, view_label=None):
    """The source frame (left) beside the view (right) at the view's height, each with a label bar."""
    height = view.height
    left = frame.resize((max(1, round(frame.width * height / frame.height)), height), Image.Resampling.BILINEAR)
    bar, gap = 18, 6
    canvas = Image.new("RGB", (left.width + gap + view.width, height + bar), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    for x, image, text in ((0, left, frame_label), (left.width + gap, view, view_label or "")):
        canvas.paste(image, (x, bar))
        d.text((x + 4, 3), text, fill=(0, 0, 0))
    return canvas


# ---------------------------------------------------------------- numbers

def floor_height(geometry):
    if geometry.ground_height is not None:
        return float(geometry.ground_height)
    boxes = object_boxes(geometry)
    floors = [b[1][2] for k, b in boxes.items() if FLOOR.search(k)]
    if floors:
        return float(min(floors))
    return float(min(b[0][2] for b in boxes.values())) if boxes else 0.0


def reach(geometry, caster, obj_of_geom, names):
    """Walkway numbers of a person on the floor: the floor-level surfaces seen from floor + 1.5 m downwards, where a
    0.5 m wide body fits, the largest connected region and its floor area, the narrowest passages on it (5th
    percentile of the free width along the region) and which seats and doors (by object name) it comes within
    0.15 m of."""
    from scipy import ndimage as ndi
    from ars.agent_workflows_verified.scene_tools.rendering import raycast
    boxes = object_boxes(geometry)
    if not boxes:
        raise ViewError("reach: no objects")
    fz = floor_height(geometry)
    lo = np.min([b[0] for b in boxes.values()], 0) - 0.4
    hi = np.max([b[1] for b in boxes.values()], 0) + 0.4
    px = max(REACH_PX_M, float(max(hi[0] - lo[0], hi[1] - lo[1])) / REACH_MAX_PX)
    W, H = int(math.ceil((hi[0] - lo[0]) / px)), int(math.ceil((hi[1] - lo[1]) / px))
    X, Y = np.meshgrid(lo[0] + (np.arange(W) + 0.5) * px, hi[1] - (np.arange(H) + 0.5) * px)
    z0 = fz + REACH_CUT_M
    start_z = z0 + LEAD_M
    origins = np.stack([X.ravel(), Y.ravel(), np.full(X.size, start_z)], 1)
    dirs = np.tile([0.0, 0.0, -1.0], (X.size, 1))
    t, gid, _, cap = caster.cast_box(
        origins, dirs, (-OPEN, -OPEN, fz - 0.5), (OPEN, OPEN, z0), LEAD_M + REACH_CUT_M + 1.0
    )
    t, gid, cap = t.reshape(H, W), gid.reshape(H, W), cap.reshape(H, W)
    hit = t >= 0
    z = np.where(hit, start_z - t, np.nan)
    obj = np.where(hit, obj_of_geom[np.clip(gid, 0, None)], -1)
    walk = hit & (~cap) & (z > fz - 0.3) & (z < fz + REACH_STEP_M)
    r = REACH_BODY_M / 2 / px
    yy, xx = np.mgrid[-int(r) - 1:int(r) + 2, -int(r) - 1:int(r) + 2]
    disk = xx ** 2 + yy ** 2 <= r * r
    fits = ndi.binary_erosion(walk, structure=disk, border_value=0)
    lab, n = ndi.label(fits)
    sizes = ndi.sum(fits, lab, range(1, n + 1)) if n else np.zeros(0)
    region = lab == (int(np.argmax(sizes)) + 1) if n else np.zeros_like(walk)
    covered = ndi.binary_dilation(region, structure=disk) if n else region
    out = {"floor_z": round(fz, 3), "cut_m": REACH_CUT_M, "body_m": REACH_BODY_M,
           "floors_m": {k: [round(float(b[1][0] - b[0][0]), 2), round(float(b[1][1] - b[0][1]), 2)]
                        for k, b in boxes.items() if FLOOR.search(k)},
           "walkable_m2": round(float(walk.sum()) * px * px, 2), "reachable_m2": round(float(covered.sum()) * px * px, 2),
           "regions_m2": [round(float(s) * px * px, 2) for s in sorted(sizes, reverse=True)[:4]]}
    if region.any():
        free = ndi.distance_transform_edt(walk) * px
        ridge = region & (free >= ndi.maximum_filter(free, size=3) - 1e-9)
        widths = 2 * free[ridge if ridge.any() else region]
        out["passage_p5_m"] = round(float(np.percentile(widths, 5)), 2)
    near = ndi.binary_dilation(covered, iterations=max(1, int(round(REACH_NEAR_M / px)))) if region.any() else covered
    seats, doors = {}, {}
    for i, name in enumerate(names):
        if name == "ground" or not (SEAT.search(name) or DOOR.search(name)):
            continue
        mine = obj == i
        (seats if SEAT.search(name) else doors)[name] = bool((near & mine).any()) if mine.any() else False
    out["seats_reached"], out["doors_reached"] = seats, doors
    return out


def reach_line(r):
    missed = [k for k, v in {**r["seats_reached"], **r["doors_reached"]}.items() if not v]
    floors = ", ".join(f"{k} {x:g} x {y:g} m" for k, (x, y) in r["floors_m"].items())
    return (f"reach (0.5 m body, floor z {r['floor_z']:g}): {floors + '; ' if floors else ''}walkable {r['walkable_m2']:g} m2, "
            f"reachable {r['reachable_m2']:g} m2 in {len(r['regions_m2'])} region(s) {r['regions_m2']}"
            + (f", narrowest passages (p5) {r['passage_p5_m']:g} m" if "passage_p5_m" in r else "")
            + f"; not reached: {', '.join(missed) if missed else 'none'}")


# ---------------------------------------------------------------- the view

def view_image(geometry, view="top", persp=False, section=None, focus=None, want_reach=False, max_side=MAX_SIDE,
               name="view"):
    """Render one view of the shown geometry. Returns (PIL RGB image, info dict). Objects get the shots palette,
    shaded by facing; cut faces are hatched; ortho views carry a scale bar; names are written on objects that cover
    at least MIN_LABEL_SHARE of the view."""
    from ars.agent_workflows_verified.scene_tools.rendering import raycast
    if not geometry.geoms:
        raise ViewError("nothing to render (no shown geometry)")
    side = parse_side(view)
    box = parse_box(section) if section else None
    if want_reach and not (view == "top" and not persp):
        raise ViewError("reach needs the orthographic top view (view top)")
    lo, hi = focus_box(geometry, focus, box)
    s_lo, s_hi = geometry.bounds()
    d_bounds = (np.maximum(s_lo, box[0]), np.minimum(s_hi, box[1])) if box is not None else (s_lo, s_hi)
    if np.any(d_bounds[0] >= d_bounds[1]):
        d_bounds = (lo, hi)
    v, m_per_px = view_of(side, lo, hi, persp, max_side, name, depth_bounds=d_bounds)
    names = list(dict.fromkeys(g.object for g in geometry.geoms))
    obj_of_geom = np.array([names.index(g.object) for g in geometry.geoms] + [-1])
    verts, faces, base = [], [], 0
    for g in geometry.geoms:
        verts.append(g.vertices)
        faces.append(g.faces + base)
        base += len(g.vertices)
    face_ids = np.concatenate([np.full(len(g.faces), i) for i, g in enumerate(geometry.geoms)])
    caster = raycast.Caster(np.concatenate(verts), np.concatenate(faces), face_ids)
    if box is not None:
        depth, gid, normals, dirs, cap = raycast.cast_section(caster, v, box)
    else:
        bounds = geometry.bounds()
        eye = v["c2w"][:3, 3]
        cull = bool(np.any(eye < bounds[0]) or np.any(eye > bounds[1]))
        depth, gid, normals, dirs = raycast.cast_view(caster, v, cull)
        cap = np.zeros(gid.shape, bool)
    obj = obj_of_geom[gid]
    colors = np.array([[*_linear(shots.object_color(k)), 1.0] for k in obj_of_geom[:-1]] or [[0.5, 0.5, 0.5, 1.0]])
    img = shots.workbench(depth, gid, normals, dirs, colors)
    img = hatch(img, cap & (gid >= 0))
    edges = shots.boundaries(obj)
    img[edges & (obj >= 0)] = (20, 20, 20)
    counts = np.bincount(obj[obj >= 0], minlength=len(names)) if (obj >= 0).any() else np.zeros(len(names), int)
    big = np.where(np.isin(obj, np.nonzero(counts >= MIN_LABEL_SHARE * obj.size)[0]), obj, -1)
    img = shots.label_objects(img, big, names, "*")
    im = Image.fromarray(img)
    if m_per_px:
        scale_bar(im, m_per_px)
    title(im, f"{view} {'persp' if persp else 'ortho'}" + (f" | section {section}" if section else "")
          + (f" | focus {focus}" if focus else ""))
    info = {"view": view, "persp": bool(persp), "section": section, "focus": focus, "size": [v["width"], v["height"]],
            "m_per_px": round(m_per_px, 5) if m_per_px else None, "frame_box": [lo.round(3).tolist(), hi.round(3).tolist()],
            "cut_face_px": int((cap & (gid >= 0)).sum()),
            "visible": [names[k] for k in np.nonzero(counts)[0] if names[k] != "ground"]}
    if want_reach:
        info["reach"] = reach(geometry, caster, obj_of_geom, names)
    return im, info


# ---------------------------------------------------------------- command

def ensure_agent_dir(scene_root):
    """Create `<scene_root>/.agent/` (refusing symlinks) and add `/.agent/` to Git's info/exclude when in a repo."""
    import subprocess
    root = Path(scene_root).resolve()
    folder = root / ".agent"
    if folder.is_symlink():
        raise ViewError(f".agent/ in {root} must not be a symlink")
    folder.mkdir(exist_ok=True)
    if (root / ".git").exists():
        from ars.base.contracts.scene.repo import git_command
        res = subprocess.run([*git_command(root), "rev-parse", "--git-common-dir"],
                             capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            common = Path(res.stdout.strip())
            if not common.is_absolute():
                common = (root / common).resolve()
            exclude = common / "info" / "exclude"
            exclude.parent.mkdir(parents=True, exist_ok=True)
            lines = exclude.read_text(encoding="utf-8").splitlines() if exclude.is_file() else []
            if "/.agent/" not in lines and ".agent/" not in lines:
                with exclude.open("a", encoding="utf-8") as stream:
                    stream.write(("\n" if lines and lines[-1] else "") + "/.agent/\n")
    return folder


def output_dir(scene_root, out=None):
    """The output folder, always inside the scene root: `out` (a new folder under it) or .agent/renders/<time>/."""
    import datetime
    root = Path(scene_root).resolve()
    if out:
        path = Path(out).resolve()
        if not path.is_relative_to(root):
            raise ViewError(f"out {out} is outside the scene root {root}")
        return path
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    return ensure_agent_dir(root) / "renders" / f"{stamp}_view"


_DASH_VALUE_FLAGS = ("--view", "--section", "--focus")


def normalize_argv(argv):
    """Attach leading-dash values (`--view -x`, `--section -,-,-,-,-,1.5`, `--focus -1,...`) as `--flag=value`."""
    out, i = [], 0
    while i < len(argv):
        if argv[i] in _DASH_VALUE_FLAGS and i + 1 < len(argv) and argv[i + 1].startswith("-") and argv[i + 1] not in ("-h", "--help"):
            out.append(f"{argv[i]}={argv[i + 1]}")
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def add_arguments(p):
    """The view options, shared by render.py shot and ars render-view."""
    p.add_argument("--view", help="side the camera looks from: top|bottom|+x|-x|+y|-y or DX,DY,DZ (towards the camera); "
                                  "orthographic unless --persp")
    p.add_argument("--persp", action="store_true", help="perspective instead of orthographic")
    p.add_argument("--section", metavar="X0,Y0,Z0,X1,Y1,Z1",
                   help="draw only inside this box ('-' = open side); cut faces are hatched")
    p.add_argument("--focus", metavar="GLOB[,GLOB]|X0,Y0,Z0,X1,Y1,Z1",
                   help="frame these objects or this region (+0.3 m)")
    p.add_argument("--reach", action="store_true", help="top view: floor sizes, walkable and reachable floor, narrowest "
                                                       "passages, seats and doors a person does not reach")


def main(argv=None):
    """ars render-view: one view of a scene root's working tree; prints a JSON result."""
    from ars.agent_workflows_verified.scene_tools.rendering import geometry as geo_mod
    p = argparse.ArgumentParser(prog="ars render-view", description=__doc__.split("\n\n")[0])
    p.add_argument("--scene", required=True, help="scene root (the folder of scene.json)")
    p.add_argument("--out", help="output .png inside the scene root (default .agent/renders/<time>_view/view.png)")
    add_arguments(p)
    p.add_argument("--only", help="glob over object names to show")
    p.add_argument("--hide", help="globs (comma-separated) over object names or object/geom labels not drawn")
    p.add_argument("--beside", metavar="IMAGE", help="source frame image put left of the view")
    p.add_argument("--beside-label", default="source frame")
    p.add_argument("--max-side", type=int, default=MAX_SIDE)
    a = p.parse_args(normalize_argv(sys.argv[1:] if argv is None else list(argv)))
    try:
        out = Path(a.out).resolve() if a.out else output_dir(a.scene) / "view.png"
        output_dir(a.scene, out)  # inside the scene root
        if out.suffix.lower() != ".png" or out.exists():
            raise ViewError(f"out {out}: a new .png file")
        try:
            geometry = geo_mod.load(a.scene, show="visual", only=a.only)
        except (ValueError, OSError) as exc:
            raise ViewError(str(exc)) from None
        hide(geometry, _patterns(a.hide))
        im, info = view_image(geometry, a.view or "top", a.persp, a.section, a.focus, a.reach, a.max_side)
        if a.beside:
            with Image.open(a.beside) as frame:
                im = beside(frame.convert("RGB"), a.beside_label, im)
        out.parent.mkdir(parents=True, exist_ok=True)
        im.save(out)
        info.update(image=str(out), image_size=list(im.size), schema="ars.section-view.v1")
        if "reach" in info:
            info["reach_line"] = reach_line(info["reach"])
        print(json.dumps(info))
        return 0
    except ViewError as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}))
        return 2


if __name__ == "__main__":
    sys.exit(main())
