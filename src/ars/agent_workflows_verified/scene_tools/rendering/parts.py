"""Part roles from the sidecars and the part drawings that compare them with a photo (render.py shot --parts,
the checker overlays): outlines coloured by role, handles filled, hinge axes as lines.

A geom's role is the sidecar ``parts`` entry of its own name, else of its body's name (the rule of the checkers).
"""
import json
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ars.base.contracts.robots.part_roles import PART_ROLES as ROLES  # the one role vocabulary
ROLE_COLORS = {"handle": (255, 220, 0), "front": (0, 230, 255), "door": (0, 230, 255), "drawer": (0, 230, 255),
               "panel": (255, 140, 0), "shelf": (255, 140, 0), "carcass": (255, 255, 255), "fixed": (255, 255, 255),
               None: (150, 150, 150)}
HINGE_COLOR = (255, 0, 255)
LEGEND = ("yellow: handle; cyan: door, drawer, front; orange: panel, shelf; white: carcass, fixed; grey: untagged; "
          "magenta: hinge axis (dashed where hidden)")


def sidecar_parts(scene_root):
    """Object name -> sidecar ``parts`` map ({name: role}) for every sidecar in evidence/."""
    out = {}
    for path in sorted((Path(scene_root) / "evidence").glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and isinstance(data.get("object"), str) and isinstance(data.get("parts"), dict):
            out.setdefault(data["object"], {k: v for k, v in data["parts"].items() if isinstance(v, str)})
    return out


def role_of(parts, geom, body):
    """Role of a geom (local name) on a body (local name) from one object's parts map, or None."""
    return parts.get(geom) or parts.get(body)


def selection(text):
    """'all' or a comma list of roles (plus 'hinge') -> set of wanted roles; None for untagged parts is never drawn
    as a fill but always as an outline."""
    wanted = set(ROLES) | {"hinge"} if text in (None, "", "all") else {t.strip() for t in text.split(",") if t.strip()}
    unknown = sorted(wanted - set(ROLES) - {"hinge"})
    if unknown:
        raise ValueError(f"--parts: unknown roles {unknown}; use 'all' or a comma list of {', '.join(ROLES)}, hinge")
    return wanted


def geom_roles(geometry, parts):
    """Role (or None) and part key per geom of ``geometry``; the key separates parts so their seams show."""
    roles, keys = [], []
    for g in geometry.geoms:
        local = g.label.split("/", 1)[1] if "/" in g.label else g.label
        body = g.body.split("/", 1)[1] if "/" in g.body else g.body
        mine = parts.get(g.object, {})
        # unnamed geoms get no role: the checker only looks at named geoms (recon.checks.mj._role_geoms)
        role = role_of(mine, local, body) if "ars_tail" in g.extra else None
        roles.append(role)
        keys.append((g.object, local if mine.get(local) else body))
    index = {k: i for i, k in enumerate(dict.fromkeys(keys))}
    return roles, np.array([index[k] for k in keys] + [-1])


def _boundaries(index):
    b = np.zeros(index.shape, bool)
    d = index[1:, :] != index[:-1, :]
    b[1:, :] |= d
    b[:-1, :] |= d
    d = index[:, 1:] != index[:, :-1]
    b[:, 1:] |= d
    b[:, :-1] |= d
    return b & (index >= 0)


def draw(ref, gid, depth, view, geometry, parts, wanted, only=None):
    """Photo (or other reference) with the shown parts drawn on it: each part's visible outline in its role colour,
    wanted handles filled half-transparent, wanted hinge axes as lines (solid where visible). ``gid`` is the per-pixel
    geom index (-1 for none), ``depth`` the matching z-depth, ``view`` the camera of the shot (recon.rendering.camera)."""
    roles, part_of_geom = geom_roles(geometry, parts)
    keep = np.array([(only is None or fnmatchcase(g.object, only)) and g.object != "ground" for g in geometry.geoms] + [False])
    gid = np.where(keep[gid], gid, -1)
    part = part_of_geom[gid]
    out = (ref.astype(np.float64) * 0.75).astype(np.uint8)  # dimmed so the lines stand out
    role_px = np.array([ROLE_COLORS[r] if r in ROLE_COLORS else ROLE_COLORS[None] for r in roles] + [(0, 0, 0)], np.uint8)
    if "handle" in wanted:
        fill = np.array([r == "handle" for r in roles] + [False])[gid]
        out[fill] = (0.5 * out[fill] + 0.5 * np.array(ROLE_COLORS["handle"])).astype(np.uint8)
    edge = _boundaries(part)
    shown = np.array([(r in wanted) or r is None or r not in ROLES for r in roles] + [False])[gid]
    out[edge & shown] = role_px[gid][edge & shown]
    if "hinge" in wanted:
        out = _hinges(out, depth, view, geometry, only)
    return out


def project_view(view, pts):
    """Pixel coordinates (N, 2) and z-depth (N,) of world points in a shot view (PERSP or ORTHO, see camera_rays)."""
    c2w = np.asarray(view["c2w"], dtype=np.float64)
    local = (np.asarray(pts, dtype=np.float64) - c2w[:3, 3]) @ c2w[:3, :3]
    if view.get("ortho"):
        o = view["ortho"]
        return np.stack([local[:, 0] / o["sx"] + o["cx"], local[:, 1] / o["sy"] + o["cy"]], -1), local[:, 2]
    K = np.asarray(view["K"], dtype=np.float64)
    z = local[:, 2]
    safe = np.where(np.abs(z) < 1e-9, 1e-9, z)
    return np.stack([K[0, 0] * local[:, 0] / safe + K[0, 2], K[1, 1] * local[:, 1] / safe + K[1, 2]], -1), z


def _hinges(img, depth, view, geometry, only):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    H, W = depth.shape
    for axis in geometry.axes:
        if axis["type"] != "hinge" or (only and not fnmatchcase(axis["object"], only)):
            continue
        pts = np.concatenate([g.vertices for g in geometry.geoms if g.body in axis["bodies"]] or [np.zeros((0, 3))])
        if not len(pts):
            continue
        a, n = np.asarray(axis["anchor"]), np.asarray(axis["axis"]) / np.linalg.norm(axis["axis"])
        s = (pts - a) @ n
        seg = a + np.linspace(s.min(), s.max(), 60)[:, None] * n
        uv, z = project_view(view, seg)
        for i in range(len(seg) - 1):
            if z[i] <= 0 or z[i + 1] <= 0:
                continue
            x, y = int(round(uv[i][0])), int(round(uv[i][1]))
            visible = 0 <= x < W and 0 <= y < H and (not np.isfinite(depth[y, x]) or z[i] <= depth[y, x] + 0.03)
            if visible or i % 4 < 2:
                d.line([tuple(uv[i]), tuple(uv[i + 1])], fill=HINGE_COLOR, width=3 if visible else 1)
    return np.asarray(im)
