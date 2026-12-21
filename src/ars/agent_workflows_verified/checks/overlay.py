"""Overlay evidence for visual/human items: model edges (coloured by sidecar part role), hinge axes and
object-region scan points drawn on input photos.

The checker, not the agent, picks the views. Images are evidence for user review; they produce no verdicts.
Source label: checker wireframe projection, not an ARS worker observation.
"""
import time
from pathlib import Path

import numpy as np

from ars.agent_workflows_verified.checks.common import write_module
from ars.agent_workflows_verified.checks.model import HINGE, geom_world_mesh
from ars.agent_workflows_verified.checks.mj import Scene
from ars.agent_workflows_verified.scene_tools.lib import project, sha256_file
from ars.agent_workflows_verified.scene_tools.rendering.parts import HINGE_COLOR, ROLE_COLORS, role_of
from ars.agent_workflows_verified.scene_tools.workspace import dump_json

SCALE = 0.5
UNTAGGED = (40, 255, 80)  # geoms without a part role keep the original green
MAX_AUTO = 6
RULE = ("Frames where every corner of the object region is in front of the camera, ranked by the share of the region's "
        "projected box inside the image times its area; a frame is skipped when its camera is within 0.3 m and 15 degrees "
        "of an already chosen one; up to 6 such frames, plus every frame listed in the sidecar `views`.")


def _edges(m, d, g):
    """Box geoms give their 12 edges; other geoms give their tessellation edges (subsampled)."""
    v, f = geom_world_mesh(m, d, g)
    if int(m.geom_type[g]) == 6:  # mjGEOM_BOX: edges join corners that differ in exactly one local axis
        local = (v - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3)
        pairs = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(~np.isclose(local[i], local[j])) == 1]
        return [(v[i], v[j]) for i, j in pairs]
    e = {tuple(sorted((a, b))) for tri in f for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))}
    return [(v[a], v[b]) for a, b in list(e)[::max(1, len(e) // 300)]]


def _choose(frames, corners, extra):
    scored = []
    for f in frames.values():
        uv, z = project(f.K, f.c2w, corners)
        if np.any(z <= 0.1):
            continue
        lo, hi = uv.min(0), uv.max(0)
        area = float(np.prod(np.clip(hi - lo, 0, None)))
        clipped = float(np.prod(np.clip(np.minimum(hi, [f.width, f.height]) - np.maximum(lo, 0), 0, None)))
        if area <= 0 or clipped <= 0:
            continue
        scored.append((clipped / area * clipped, f))
    scored.sort(key=lambda s: -s[0])
    chosen = []
    for _, f in scored:
        if len(chosen) >= MAX_AUTO:
            break
        if any(np.linalg.norm(f.c2w[:3, 3] - c.c2w[:3, 3]) < 0.3 and
               np.degrees(np.arccos(np.clip(np.dot(f.c2w[:3, 2], c.c2w[:3, 2]), -1, 1))) < 15 for c in chosen):
            continue
        chosen.append(f)
    picked = [(f, "checker") for f in chosen] + [(frames[i], "sidecar") for i in extra if i in frames and frames[i] not in chosen]
    return picked, len(scored)


def run(ctx):
    started = time.monotonic()
    from PIL import Image, ImageDraw
    cfg = ctx.ws.config["inputs"]
    out_dir = ctx.run_dir / "overlays"
    index = {"schema": "scene-recon.overlays.v1", "commit": ctx.commit, "tree": ctx.tree, "rule": RULE, "scale": SCALE,
             "source": "checker wireframe projection (not an ARS worker observation)", "views": []}
    cameras = ctx.ws.cameras_path() if ctx.objects else None
    if not cameras:
        index["note"] = "no objects or no cameras"
        dump_json(out_dir / "index.json", index)
        return write_module(ctx, "overlay", [], index, started), []
    frames = {fid: f for fid, f in ctx.ws.source_frames().items() if f.file}  # frames with an image
    cam_sha = sha256_file(cameras)
    sc = Scene(ctx)
    d = sc.set_state("closed")
    geoms = [g for i in sc.idx.values() for g in i.geom_ids]
    allv = np.concatenate([geom_world_mesh(sc.m, d, g)[0] for g in geoms if geom_world_mesh(sc.m, d, g) is not None])
    lo, hi = allv.min(0), allv.max(0)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    colour, hinges = {}, []
    for obj in ctx.objects:
        idx = sc.idx[obj.name]
        parts = (obj.sidecar or {}).get("parts") or {}
        for gname, g in idx.geoms.items():
            role = role_of(parts, gname, sc.m.body(sc.m.geom_bodyid[g]).name[len(idx.prefix):])
            colour[g] = ROLE_COLORS[role] if role in ROLE_COLORS and role is not None else UNTAGGED
        for jname, j in idx.joints.items():
            if int(sc.m.jnt_type[j]) != HINGE:
                continue
            moving, _ = idx.subtree_geoms(sc.m.body(sc.m.jnt_bodyid[j]).name[len(idx.prefix):])
            pts = [geom_world_mesh(sc.m, d, g) for g in moving]
            pts = np.concatenate([p[0] for p in pts if p is not None] or [np.zeros((0, 3))])
            if len(pts):
                a, n = d.xanchor[j].copy(), d.xaxis[j] / np.linalg.norm(d.xaxis[j])
                s = (pts - a) @ n
                hinges.append((a + s.min() * n, a + s.max() * n))
    edges = [(a, b, colour.get(g, UNTAGGED)) for g in geoms for a, b in _edges(sc.m, d, g)]
    scan_pts = None
    if cfg.get("scan"):
        from ars.agent_workflows_verified.checks.mj import scan_vertices
        sv = scan_vertices(ctx)
        sel = sv[np.all((sv >= lo - 0.02) & (sv <= hi + 0.02), axis=1)]
        rng = np.random.default_rng(0)
        scan_pts = sel[rng.choice(len(sel), size=min(4000, len(sel)), replace=False)] if len(sel) else None
    extra = []
    for obj in ctx.objects:
        extra += [int(k) for k in ((obj.sidecar or {}).get("views") or {}) if str(k).isdigit()]
    picked, qualifying = _choose(frames, corners, extra)
    for f, by in picked:
        photo = Image.open(f.file).convert("RGB")
        size = (int(f.width * SCALE), int(f.height * SCALE))
        photo_small = photo.resize(size)
        over = photo_small.copy()
        draw = ImageDraw.Draw(over)
        if scan_pts is not None:
            uv, z = project(f.K, f.c2w, scan_pts)
            for (u, v), zz in zip(uv * SCALE, z):
                if zz > 0.05:
                    draw.point((u, v), fill=(255, 40, 40))
        for a, b, rgb in edges:
            seg = np.linspace(a, b, 24)
            uv, z = project(f.K, f.c2w, seg)
            for i in range(len(seg) - 1):
                if z[i] > 0.05 and z[i + 1] > 0.05:
                    draw.line([tuple(uv[i] * SCALE), tuple(uv[i + 1] * SCALE)], fill=rgb, width=2)
        for a, b in hinges:
            seg = np.linspace(a, b, 24)
            uv, z = project(f.K, f.c2w, seg)
            for i in range(len(seg) - 1):
                if z[i] > 0.05 and z[i + 1] > 0.05:
                    draw.line([tuple(uv[i] * SCALE), tuple(uv[i + 1] * SCALE)], fill=HINGE_COLOR, width=4)
        name = f"frame_{f.frame_id:06d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        photo_small.save(out_dir / f"{name}_photo.jpg", quality=90)
        over.save(out_dir / f"{name}_overlay.jpg", quality=90)
        index["views"].append({"frame_id": f.frame_id, "selected_by": by, "photo": f"{name}_photo.jpg", "overlay": f"{name}_overlay.jpg",
                               "source_image": f.file, "source_sha256": f.extra.get("sha256"), "resolution": list(size),
                               "original_resolution": [f.width, f.height], "derived_transform": f"uniform resize x{SCALE}",
                               "cameras_sha256": cam_sha, "K": f.K.tolist(), "c2w": f.c2w.tolist()})
    index["qualifying_frames"] = qualifying
    index["not_rendered"] = max(0, qualifying - len([v for v in index["views"] if v["selected_by"] == "checker"]))
    index["legend"] = {"green": "model geometry edges without a part role (closed state)", "yellow": "handle edges",
                       "cyan": "door, drawer and front edges", "orange": "panel and shelf edges", "white": "carcass edges",
                       "magenta": "hinge axes over the moving part", "red": "scan vertices inside the object region"}
    dump_json(out_dir / "index.json", index)
    return write_module(ctx, "overlay", [], index, started), []
