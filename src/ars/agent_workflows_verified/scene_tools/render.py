"""render: look at the scene you are building, from the input cameras or any Blender-style camera.

  render.py shot   [--frame N]... [--camera NAME|all]... [--orbit OBJ[:N]]...
                   [--view top|bottom|+x|-x|+y|-y|DX,DY,DZ [--persp] [--section X0,Y0,Z0,X1,Y1,Z1]
                    [--focus GLOB|X0,..,Z1] [--beside N] [--reach]]
                   [--only GLOB] [--hide GLOB[,GLOB]] [--state closed|open] [--joint OBJ/JOINT=V]...
                   [--show visual|collision|all] [--engine WORKBENCH|NYX] [--samples N] [--percentage P] [--tol M]
                   [--label [GLOB]] [--parts [ROLES]] [--scene S]
  render.py check  [--scene S]                  validate evidence/render.json, list cameras, looks and textures
  render.py camera-from-frame N [--scene S]     the render.json camera entry that reproduces input frame N
  render.py export-blender [selection as shot] [--run] [--scene S]
  render.py ars-appearance [--scene S]           write the ARS front end's appearance profile (refs/look.md)

Renders the working tree (uncommitted edits included). Every shot writes <name>.png (a sheet: reference |
render | outlines | depth vs scan, plus the part drawing with --parts) and <name>_render.png; a --view shot writes
view.png (WORKBENCH, the frame --beside it). Output goes under the scene's own .agent/renders/<time>/; numbers go to
summary.json and a short summary is printed. NYX shots and Blender
exports use fixed inspection lighting (rendering/lights.py), never the scene's lighting. Docs: docs/specs/offline-render.md in the ARS checkout.
"""
from ars.base.process.blender import blender_threads
from ars.base.process.watched import PROGRESS_STALL_S, stall_message, watched_run
import argparse
import datetime
import json
import math
import os
import sys
import time
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np
from PIL import Image

from ars.agent_workflows_verified.scene_tools.rendering import bundle as bundle_mod
from ars.agent_workflows_verified.scene_tools.rendering import camera as cam_mod
from ars.agent_workflows_verified.scene_tools.rendering import geometry as geo_mod
from ars.agent_workflows_verified.scene_tools.rendering import lights as light_mod
from ars.agent_workflows_verified.scene_tools.rendering import looks as looks_mod
from ars.agent_workflows_verified.scene_tools.rendering import parts as parts_mod
from ars.agent_workflows_verified.scene_tools.rendering import section as section_mod
from ars.agent_workflows_verified.scene_tools.rendering import shots
from ars.agent_workflows_verified.scene_tools.rendering import spec as spec_mod
from ars.agent_workflows_verified.scene_tools.rendering import uv as uv_mod
from ars.agent_workflows_verified.scene_tools.workspace import TAIPEI, ReconError, Workspace, dirty, dump_json, head, load_json
from ars.base.contracts.render.appearance import TEXTURE_SLOTS

RENDERING_DIR = Path(__file__).resolve().parent / "rendering"
NYX_MIN_SAMPLES = 8  # floor for the black-output retry (halving the samples per GPU batch)
ARS_APPEARANCE = Path("looks") / "ars_appearance.json"  # under the output root; the front end loads it at start


def _env(ws):
    """Workspace env, refreshed from the env file when it still exists (render keys may be added later)."""
    env = dict(ws.env())
    path = ws.config.get("env_path")
    if path and Path(path).is_file():
        env.update(load_json(path))
    return env


def _frames(ws):
    return ws.source_frames()


def _joints(items):
    out = {}
    for item in items:
        name, _, value = item.partition("=")
        if not value:
            raise ReconError(f"--joint expects OBJ/JOINT=VALUE, got {item!r}")
        out[name] = float(value)
    return out


def _load(args, ws):
    frames = _frames(ws)
    try:
        spec = spec_mod.load(ws.root, frames)
    except spec_mod.SpecError as exc:
        raise ReconError(f"{spec_mod.RENDER_FILE.as_posix()}: {exc}") from None
    if getattr(args, "engine", None):
        spec["render"]["engine"] = args.engine
    if getattr(args, "samples", None):
        spec["render"]["samples"] = args.samples
    return frames, spec, _geometry(args, ws)


def _geometry(args, ws):
    """The scene geometry of the working tree as `args` select it, with its looks attached."""
    try:
        geometry = geo_mod.load(ws.root, show=getattr(args, "show", "visual"), only=getattr(args, "only", None),
                                state=getattr(args, "state", "closed"), joints=_joints(getattr(args, "joint", []) or []),
                                texture_cache=ws.output_root / "render-textures")
        section_mod.hide(geometry, section_mod._patterns(getattr(args, "hide_objects", None)))
    except ValueError as exc:
        raise ReconError(str(exc)) from None
    try:
        look_names = [*geometry.objects, *(["ground"] if geometry.ground_height is not None and "ground" not in geometry.objects else [])]
        geometry.look_problems = looks_mod.attach(geometry, looks_mod.read(ws.root, look_names))
    except looks_mod.LookError as exc:
        raise ReconError(str(exc)) from None
    return geometry


def _object_bounds(geometry, pattern=None):
    boxes = {k: v for k, v in geometry.object_aabbs().items() if k != "ground" and (not pattern or fnmatchcase(k, pattern))}
    if not boxes:
        return None
    return np.min([b[0] for b in boxes.values()], 0), np.max([b[1] for b in boxes.values()], 0)


def select_cameras(args, frames, spec, geometry):
    """Normalized camera dicts for the requested shots (render.json cameras, frames, orbits, top)."""
    cams = []
    by_name = {c["name"]: c for c in spec["cameras"]}
    for name in args.camera or []:
        if name == "all":
            cams += spec["cameras"]
        elif name in by_name:
            cams.append(by_name[name])
        else:
            raise ReconError(f"no camera {name!r} in render.json (have {sorted(by_name) or 'none'})")
    for fid in args.frame or []:
        try:
            cams.append(spec_mod.normalize_camera({"frame": fid}, frames, f"--frame {fid}"))
        except spec_mod.SpecError as exc:
            raise ReconError(str(exc)) from None
    for item in args.orbit or []:
        pattern, _, n = item.partition(":")
        box = _object_bounds(geometry, None if pattern in ("", "scene") else pattern)
        if box is None:
            raise ReconError(f"--orbit {pattern!r} matches no shown object")
        cams += shots.orbit_cameras(pattern or "scene", *box, n=int(n or 4))
    if not cams and not getattr(args, "view", None):
        cams = list(spec["cameras"])
        if not cams:
            box = _object_bounds(geometry) or (np.full(3, -1.0), np.full(3, 1.0))
            cams = [shots.top_camera(*box)] + shots.orbit_cameras("scene", *box, n=4)
    seen = {}
    for c in cams:  # unique file names
        seen[c["name"]] = seen.get(c["name"], -1) + 1
        if seen[c["name"]]:
            c["name"] = f"{c['name']}_{seen[c['name']]}"
    return cams


def _out_dir(ws, engine):
    """<scene root>/.agent/renders/<time>_<engine>/: always under the scene the render shows (ignored by Git)."""
    stamp = datetime.datetime.now(TAIPEI).strftime("%Y%m%d_%H%M%S_%f")[:-3]
    try:
        agent = section_mod.ensure_agent_dir(ws.root)
    except section_mod.ViewError as exc:
        raise ReconError(str(exc)) from None
    out = agent / "renders" / f"{stamp}_{engine.lower()}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _run_nyx(env, job, stall_s=PROGRESS_STALL_S):
    """Run the Nyx worker; on all-black output rerun in a new process with half the samples.

    A GPU batch longer than about 2 s returns black (Windows GPU watchdog), and Nyx's fixed seed makes repeated
    batches identical, so fewer samples per batch is the only lever. ``requested_samples`` keeps the original.
    """
    python = env.get("render_python")
    if not python:
        raise ReconError("env config has no render_python (the gs-nyx interpreter); use --engine WORKBENCH")
    clean = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    spec = load_json(job)
    requested = spec["samples"]
    while True:
        result = watched_run([python, "-B", str(RENDERING_DIR / "nyx_engine.py"), str(job)],
                             env=clean, stall_s=stall_s, relay=True)
        if result.ended:
            raise ReconError(f"Nyx job {job}: {stall_message(result.ended)}")
        if result.returncode:
            tail = (result.stderr or result.stdout).strip().splitlines()[-6:]
            raise ReconError(f"NYX render failed (exit {result.returncode}, job {job}): " + " | ".join(tail))
        info = load_json(Path(job).parent / "result.json")
        if not any(c["black"] for c in info["cameras"]) or spec["samples"] <= NYX_MIN_SAMPLES:
            info["requested_samples"] = requested
            return info
        spec["samples"] = max(NYX_MIN_SAMPLES, spec["samples"] // 2)
        Path(job).write_text(json.dumps(spec, indent=1), encoding="utf-8")


def _photo(ws, frame, W, H):
    path = Path(frame.file) if frame.file else None  # Workspace.source_frames: absolute, or "" without an image
    if path is None or not path.is_file():
        return None
    return np.asarray(Image.open(path).convert("RGB").resize((W, H), Image.Resampling.BILINEAR))


def aggregate(stats_per_view):
    """Per object over views: visible pixels, and beyond_tol / median_abs_m weighted by the pixels the scan also hit."""
    totals = {}
    for stats in stats_per_view:
        for name, s in stats.items():
            t = totals.setdefault(name, {"pixels": 0, "both": 0, "beyond": 0.0, "abs": 0.0})
            both = s["pixels"] * s["scan_coverage"]
            t["pixels"] += s["pixels"]
            if "median_abs_m" in s:
                t["both"] += both
                t["beyond"] += s["beyond_tol"] * both
                t["abs"] += s["median_abs_m"] * both
    return {n: {"pixels": t["pixels"], "beyond_tol": round(t["beyond"] / t["both"], 3) if t["both"] else None,
                "median_abs_m": round(t["abs"] / t["both"], 4) if t["both"] else None} for n, t in totals.items()}


def _view_pixels(views):
    return sum(w * h for w, h in (v["size"] for v in views)) or 1


def _off(o):
    return f"{o['beyond_tol']:.0%} off" if o["beyond_tol"] is not None else "no scan behind"


def cmd_shot(args):
    summary, lines = shot(args)
    print("\n".join(lines[:10]))


def shot(args, record_args=None, trigger=None):
    """Render the selected cameras; return (summary, terminal lines). record_args/trigger go into the render event."""
    t0 = time.time()
    extra = [f"--{k}" for k in ("persp", "section", "focus", "beside", "reach") if getattr(args, k, None) not in (None, False)]
    if extra and not getattr(args, "view", None):
        raise ReconError(f"{', '.join(extra)} need --view")
    ws = Workspace.find(args.scene)
    env = _env(ws)
    frames, spec, geometry = _load(args, ws)
    if not geometry.geoms:
        raise ReconError("nothing to render (no shown geometry)")
    cams = select_cameras(args, frames, spec, geometry)
    targets = geometry.targets()
    label = getattr(args, "label", None)
    wanted = None
    if getattr(args, "parts", None) is not None:
        try:
            wanted = parts_mod.selection(args.parts)
        except ValueError as exc:
            raise ReconError(str(exc)) from None
        roles = parts_mod.sidecar_parts(ws.root)
    pct = args.percentage or spec["render"]["resolution_percentage"]
    views = [cam_mod.view(c, pct, targets) for c in cams]
    engine = spec["render"]["engine"]
    out = _out_dir(ws, engine)
    names = [n for n in geometry.objects if any(g.object == n for g in geometry.geoms)]
    scan, per_view, notes, nyx_info, tol = None, [], list(geometry.look_problems), None, args.tol
    if cams:
        from ars.agent_workflows_verified.scene_tools.rendering import raycast
        obj_of_geom = np.array([names.index(g.object) if g.object in names else -1 for g in geometry.geoms] + [-1])
        mats = bundle_mod.materials(geometry)
        colors = np.array([m["base_color"] for m in mats])
        face_ids = np.concatenate([np.full(len(g.faces), i) for i, g in enumerate(geometry.geoms)])
        verts, faces, base = [], [], 0
        for g in geometry.geoms:
            verts.append(g.vertices)
            faces.append(g.faces + base)
            base += len(g.vertices)
        model = raycast.Caster(np.concatenate(verts), np.concatenate(faces), face_ids)
        textures = _face_textures(geometry, mats)
        scan_path = ws.config["inputs"].get("scan")
        if scan_path and Path(scan_path).is_file() and not args.no_scan:
            from ars.agent_workflows_verified.scene_tools.lib import load_scan
            sv, sf = load_scan(scan_path)
            scan = raycast.Caster(sv, sf, np.zeros(len(sf), dtype=np.int64))
        beauty = {}
        if engine == "NYX":
            notes += _material_notes(geometry, mats)
            try:
                job = bundle_mod.nyx_job(out / "nyx", bundle_mod.groups(geometry, mats), views, spec)
            except ValueError as exc:
                raise ReconError(str(exc)) from None
            nyx_info = _run_nyx(env, job)
            black = [row["name"] for row in nyx_info["cameras"] if row.get("black")]
            if black:
                notes.insert(0, f"NYX output all black for {', '.join(black)} at {nyx_info['samples']} samples: the GPU "
                                "render failed (see docs/specs/offline-render.md)")
            elif nyx_info["samples"] < nyx_info["requested_samples"]:
                notes.insert(0, f"NYX rendered with {nyx_info['samples']} samples instead of {nyx_info['requested_samples']}: "
                                "a GPU batch longer than about 2 s comes back black, so it was rerun with fewer samples; "
                                "lower render.samples, resolution_percentage or the number of cameras per run to skip the retries")
            for row in nyx_info["cameras"]:
                beauty[row["name"]] = np.asarray(Image.open(row["out"]).convert("RGB"))
        room = _object_bounds(geometry)
        for cam, view in zip(cams, views):
            eye = np.asarray(view["c2w"])[:3, 3]
            # Outside the objects' bounding box: back faces are skipped so rooms and the scan read as a dollhouse.
            cull = room is not None and bool(np.any(eye < room[0]) or np.any(eye > room[1]))
            depth, gid, normals, dirs, *hit_corners = raycast.cast_view(model, view, cull, corners=textures is not None)
            obj_index = obj_of_geom[gid]
            render = beauty.get(view["name"])
            if render is None:
                albedo = _albedo(textures, colors, gid, *hit_corners) if textures is not None else None
                render = shots.workbench(depth, gid, normals, dirs, colors, albedo=albedo)
            scan_depth = None
            if scan is not None:
                scan_depth, sid, sn, sd = raycast.cast_view(scan, view, cull)
            frame = frames.get(cam.get("frame")) if "frame" in cam else None
            photo = _photo(ws, frame, view["width"], view["height"]) if frame else None
            if photo is not None:
                ref, ref_name = photo, f"photo frame {frame.frame_id}"
            elif scan_depth is not None:
                ref, ref_name = shots.workbench(scan_depth, sid, sn, sd, np.array([[0.75, 0.75, 0.75]])), "scan"
            else:
                ref, ref_name = np.zeros_like(render), "no reference"
            tiles = [(ref_name, ref), (f"render {engine}", render), ("outlines on " + ref_name, shots.outline(ref, obj_index))]
            stats = {}
            if scan_depth is not None:
                tiles.append((f"model - scan depth (blue: model in front, red: behind, +-{2 * tol:g} m)",
                              shots.depth_diff_image(depth, scan_depth, tol, obj_index)))
                stats = shots.object_stats(depth, scan_depth, obj_index, names, tol)
            if wanted is not None:
                tiles.append((f"parts on {ref_name}: yellow handle, cyan door/drawer/front, orange panel/shelf, "
                              "white carcass, magenta hinge axis",
                              parts_mod.draw(ref, gid, depth, view, geometry, roles, wanted)))
            if label:
                tiles = [(n, shots.label_objects(t, obj_index, names, label)) if i >= 2 else (n, t)
                         for i, (n, t) in enumerate(tiles)]
            visible = sorted({int(k) for k in np.unique(obj_index) if k >= 0})
            Image.fromarray(shots.sheet(tiles, [(k, names[k]) for k in visible])).save(out / f"{view['name']}.png")
            Image.fromarray(render).save(out / f"{view['name']}_render.png")
            row = {"name": view["name"], "sheet": str(out / f"{view['name']}.png"), "size": [view["width"], view["height"]],
                   "frame": cam.get("frame"), "backface_cull": cull, "objects": stats, "visible": [names[k] for k in visible]}
            per_view.append(row)
    shown = _view_shots(args, ws, frames, geometry, out) if getattr(args, "view", None) else []
    objects = aggregate(v["objects"] for v in per_view)
    summary = {"engine": engine, "out": str(out), "commit": head(ws.root), "dirty": bool(dirty(ws.root)),
               "percentage": pct, "tol_m": tol, "state": args.state, "joints": geometry.joints, "show": args.show,
               "label": label, "parts": sorted(wanted) if wanted is not None else None,
               "views": per_view + shown, "objects": objects, "conversion_notes": notes, "nyx": nyx_info,
               "seconds": round(time.time() - t0, 2)}
    if engine == "NYX":
        summary["lighting"] = light_mod.LABEL
    dump_json(out / "summary.json", summary)
    ws.append({"kind": "render", "status": "ok", "base": summary["commit"], "dirty": summary["dirty"], "engine": engine,
               "args": record_args or sys.argv[1:], "out": str(out), "views": len(views) + len(shown), "seconds": summary["seconds"],
               **({"trigger": trigger} if trigger else {})})
    head_line = (f"render {engine}: {len(views)} view(s) in {summary['seconds']}s -> {out}" if views else
                 f"render: {len(shown)} WORKBENCH view(s) in {summary['seconds']}s -> {out}")
    lines = [head_line + ("  (working tree has uncommitted edits)" if summary["dirty"] else "")]
    if engine == "NYX":
        lines.append(f"lighting: {light_mod.LABEL}")
    if per_view:
        lines.append("sheets: " + ", ".join(f"{v['name']}.png" for v in per_view[:6]) + (" ..." if len(per_view) > 6 else ""))
    for v in shown:
        lines.append(f"view: {Path(v['sheet']).name} ({v['view']} {'persp' if v['persp'] else 'ortho'}"
                     + (f", {v['m_per_px'] * 1000:.1f} mm/px" if v["m_per_px"] else "") + f", cut faces {v['cut_face_px']} px)")
        if "reach" in v:
            lines.append(section_mod.reach_line(v["reach"]))
    if scan is not None and objects:
        # largest first: small objects (prints, lamps) are often fully off and would crowd out the furniture
        px = _view_pixels(per_view)
        largest = sorted(objects.items(), key=lambda kv: -kv[1]["pixels"])[:6]
        lines.append(f"largest objects first (share of view pixels, share of their pixels with |model-scan| > {tol:g} m): "
                     + "; ".join(f"{n} {o['pixels'] / px:.1%}, {_off(o)}" for n, o in largest))
    elif scan is None and per_view:
        lines.append("no scan depth comparison (no scan input or --no-scan)")
    unseen = [n for n in names if n not in objects and not any(n in v["visible"] for v in per_view + shown)]
    if unseen:
        lines.append(f"not visible in any view: {', '.join(unseen[:8])}")
    for note in notes[:3]:
        lines.append(f"note: {note}")
    lines.append(f"details: {out / 'summary.json'}")
    return summary, lines


def _view_shots(args, ws, frames, geometry, out):
    """The --view image (rendering/section.py; WORKBENCH whatever the engine), with input frame --beside it."""
    try:
        image, info = section_mod.view_image(geometry, args.view, args.persp, args.section, args.focus, args.reach)
    except section_mod.ViewError as exc:
        raise ReconError(str(exc)) from None
    if args.beside is not None:
        frame = frames.get(args.beside)
        if frame is None or not frame.file or not Path(frame.file).is_file():
            raise ReconError(f"--beside {args.beside}: no input frame image with that id (have {sorted(frames)[:12]})")
        with Image.open(frame.file) as photo:
            image = section_mod.beside(photo.convert("RGB"), f"input frame {args.beside}", image)
    path = out / "view.png"
    image.save(path)
    return [{"name": "view", "sheet": str(path), "frame": args.beside, "objects": {}, **info}]


def _face_textures(geometry, mats):
    """Per model triangle (geoms concatenated in order): texture index (-1: none) and corner UVs; None when no
    geom is textured."""
    files, index, uvs = [], [], []
    for g, m in zip(geometry.geoms, mats):
        texture = m.get("base_color_texture")
        if not texture:
            index.append(np.full(len(g.faces), -1))
            uvs.append(np.zeros((len(g.faces), 3, 2)))
            continue
        if texture["file"] not in files:
            files.append(texture["file"])
        index.append(np.full(len(g.faces), files.index(texture["file"])))
        uvs.append(uv_mod.corner_uvs(g, texture))
    return (files, np.concatenate(index), np.concatenate(uvs)) if files else None


def _albedo(textures, colors, gid, face, weights):
    """WORKBENCH albedo HxWx3: material colour, times the texture at the hit point on textured triangles."""
    files, tex_of_face, corner_uv = textures
    albedo = np.asarray(colors, float)[np.clip(gid, 0, None)][..., :3]
    hit = face >= 0
    tex = np.where(hit, tex_of_face[np.clip(face, 0, None)], -1)
    for k, file in enumerate(files):
        sel = tex == k
        if sel.any():
            uv = (corner_uv[face[sel]] * weights[sel][:, :, None]).sum(1)
            albedo[sel] = albedo[sel] * uv_mod.sample(file, uv)
    return albedo


CHECK_FRAMES = 8  # input frames rendered after a commit, at most
CHECK_PERCENTAGE = 25  # resolution of that render
CHECK_LINES = 12  # objects listed, largest first
CHECK_TOL = 0.03  # m, the shot default


def modelling_frames(ws, frames):
    """Object name -> input frames from its sidecar's "views" ("build" before "check"), known frames only."""
    out = {}
    for path in sorted((ws.root / "evidence").glob("*.json")):
        try:
            data = load_json(path)
        except ValueError:
            continue
        if not isinstance(data, dict) or not isinstance(data.get("object"), str) or data["object"] in out:
            continue
        views = data.get("views") if isinstance(data.get("views"), dict) else {}
        ids = [int(k) for k in views if str(k).strip().isdigit() and int(k) in frames]
        out[data["object"]] = sorted(ids, key=lambda f: (views.get(str(f), views.get(f)) != "build", f))
    return out


def commit_check(ws, names):
    """After a commit: WORKBENCH shot of the changed objects' modelling frames; terminal lines, largest object first.

    An object's numbers come only from its own modelling frames. The previous result per object is kept in
    <output root>/renders/commit_check.json and shown when the frames are the same.
    """
    frames = _frames(ws)
    scan = ws.config["inputs"].get("scan")
    if not frames or not (scan and Path(scan).is_file()):
        return ["deviation check skipped: no input cameras or no scan"]
    by_object = modelling_frames(ws, frames)
    want = {n: by_object.get(n, []) for n in names}
    chosen = []
    for i in range(max(map(len, want.values()), default=0)):  # every object's first frame before anyone's second
        for n in names:
            if i < len(want[n]) and want[n][i] not in chosen and len(chosen) < CHECK_FRAMES:
                chosen.append(want[n][i])
    missing = [n for n in names if not want[n]]
    lines = []
    if chosen:
        argv = ["shot", *[a for f in chosen for a in ("--frame", str(f))], "--engine", "WORKBENCH",
                "--percentage", str(CHECK_PERCENTAGE)]
        args = argparse.Namespace(frame=chosen, camera=None, orbit=None, only=None, state="closed", joint=[],
                                  show="visual", engine="WORKBENCH", samples=None, percentage=CHECK_PERCENTAGE,
                                  tol=CHECK_TOL, no_scan=False, scene=str(ws.root))
        summary, _ = shot(args, record_args=argv, trigger="commit")
        history_path = ws.output_root / "renders" / "commit_check.json"
        try:
            history = load_json(history_path) if history_path.is_file() else {}
        except ValueError:
            history = {}
        rows = []
        for n in names:
            views = [v for v in summary["views"] if v["frame"] in want[n]]
            if not views:
                continue
            o = aggregate({n: v["objects"][n]} for v in views if n in v["objects"])
            used = [v["frame"] for v in views]
            if n not in o:
                rows.append((0, f"  {n}: not visible in frames {','.join(map(str, used))}"))
                continue
            o, share = o[n], o[n]["pixels"] / _view_pixels(views)
            before = history.get(n)
            was = (f" (before: {before['beyond_tol']:.0%} off, commit {before['commit'][:8]})"
                   if before and before.get("frames") == used and before.get("beyond_tol") is not None else "")
            median = f", median {o['median_abs_m']:.3f} m" if o["median_abs_m"] is not None else ""
            rows.append((share, f"  {n}: frames {','.join(map(str, used))}: {share:.1%} of view, {_off(o)}{median}{was}"))
            history[n] = {"commit": summary["commit"], "frames": used, "beyond_tol": o["beyond_tol"],
                          "median_abs_m": o["median_abs_m"]}
        dump_json(history_path, history)
        lines += [f"  note: {n}" for n in summary["conversion_notes"] if n.startswith(looks_mod.LOOK_DIR.as_posix())]
        skipped = [n for n in names if want[n] and not any(v["frame"] in want[n] for v in summary["views"])]
        lines.append(f"deviation of changed objects on their modelling frames (WORKBENCH {CHECK_PERCENTAGE:g}%, "
                     f"|model-scan| > {CHECK_TOL:g} m, {summary['seconds']}s): sheets in {summary['out']}")
        rows.sort(key=lambda r: -r[0])
        lines += [text for _, text in rows[:CHECK_LINES]]
        if len(rows) > CHECK_LINES:
            lines.append(f"  +{len(rows) - CHECK_LINES} more objects in {Path(summary['out']) / 'summary.json'}")
        if skipped:
            lines.append(f"  frames not rendered (at most {CHECK_FRAMES} per commit): {', '.join(skipped[:8])}"
                         + (f" +{len(skipped) - 8} more" if len(skipped) > 8 else ""))
    if missing:
        lines.append(f"no modelling frames (sidecar \"views\") for: {', '.join(missing[:8])}"
                     + (f" +{len(missing) - 8} more" if len(missing) > 8 else ""))
    return lines


DARK_TINT = 0.5  # mean linear base_color below which a colour texture is likely darkened twice
DARK_TINT_LINES = 8


def _dark_tints(geometry):
    """Advice only (no look problem, no status change): materials whose dark linear base_color multiplies a colour
    texture, with the texture's mean linear colour and the product (texture-wide, before UVs, light and tone)."""
    means, found = {}, {}
    for g in geometry.geoms:
        t = g.look.get("base_color_texture")
        factor = tuple(float(c) for c in g.look.get("base_color", (1., 1., 1.)))
        if t and sum(factor) / 3 < DARK_TINT:
            if t["file"] not in means:  # once per texture file in this call
                means[t["file"]] = [float(c) for c in uv_mod.mean_linear(t["file"])]
            mean = means[t["file"]]
            found.setdefault((g.object, g.extra.get("look"), t["path"], factor), [mean, 0])[1] += 1
    rows = sorted(((sum(f * m for f, m in zip(key[3], mean)) / 3, key, mean, n) for key, (mean, n) in found.items()),
                  key=lambda r: r[0])
    fmt = lambda v: "[" + ", ".join(f"{c:.3f}" for c in v) + "]"
    lines = [f"  dark tint (advice): {obj}/{mat}: base_color {fmt(factor)} x {path} mean {fmt(mean)} = "
             f"{fmt([f * m for f, m in zip(factor, mean)])} on {n} geom(s)"
             for _, (obj, mat, path, factor), mean, n in rows[:DARK_TINT_LINES]]
    if len(rows) > DARK_TINT_LINES:
        lines.append(f"  +{len(rows) - DARK_TINT_LINES} more dark tints")
    if lines:
        lines.append("  (if the texture already has the colour, try base_color [1, 1, 1] and compare a NYX still to the source)")
    return lines


def cmd_check(args):
    ws = Workspace.find(args.scene)
    env = _env(ws)
    frames, spec, geometry = _load(args, ws)
    targets = geometry.targets()
    path = ws.root / spec_mod.RENDER_FILE
    lines = [f"{spec_mod.RENDER_FILE.as_posix()}: " + ("ok" if path.is_file() else "absent (defaults)")
             + f"; engine {spec['render']['engine']}, {len(spec['cameras'])} camera(s)"]
    for c in spec["cameras"]:
        v = cam_mod.view(c, spec["render"]["resolution_percentage"], targets)
        if "K" in v:
            fov = 2 * math.degrees(math.atan(v["height"] / 2 / v["K"][1, 1]))
            lines.append(f"  camera {c['name']}: PERSP {v['width']}x{v['height']} vfov {fov:.1f} deg at "
                         f"{[round(x, 3) for x in c['location']]}" + (f" (frame {c['frame']})" if "frame" in c else ""))
        else:
            lines.append(f"  camera {c['name']}: ORTHO {v['width']}x{v['height']} scale {c['ortho_scale']:g} m")
    lines.append(f"  lighting (NYX, export-blender): {light_mod.LABEL}")
    looks = sorted({g.object for g in geometry.geoms if g.look})
    lines.append(f"  looks ({looks_mod.LOOK_DIR.as_posix()}): " + (", ".join(looks) if looks else "none"))
    textures = {}
    for g in geometry.geoms:
        for slot in TEXTURE_SLOTS:
            if g.look.get(slot):
                t = g.look[slot]
                textures.setdefault((t["path"], slot, t["projection"], *t["tile_m"]), []).append((g, t))
    for (path, slot, *_), items in textures.items():
        geoms, t = [g for g, _ in items], items[0][1]
        with Image.open(t["file"]) as im:
            size = im.size
        tile = "" if t["projection"] == "mesh" else (f", tile {t['tile_m'][0]:g} x {t['tile_m'][1]:g} m (texel "
                                                     f"{1000 * t['tile_m'][0] / size[0]:.2g} x {1000 * t['tile_m'][1] / size[1]:.2g} mm)")
        kind = "" if slot == "base_color_texture" else f" ({slot})"
        lines.append(f"  texture {path}{kind}: {size[0]}x{size[1]} px, {t['projection']}{tile} on {len(geoms)} geom(s)")
    lines += _dark_tints(geometry)
    lines += [f"  look problem: {n}" for n in geometry.look_problems]
    lines.append("  engines: WORKBENCH ok; NYX " + ("configured" if env.get("render_python") else "not configured (no render_python)")
                 + "; Blender " + ("configured" if env.get("blender") else "not configured"))
    print("\n".join(lines))


def cmd_camera_from_frame(args):
    ws = Workspace.find(args.scene)
    frames = _frames(ws)
    if args.frame_id not in frames:
        raise ReconError(f"unknown frame {args.frame_id}")
    f = frames[args.frame_id]
    fields = cam_mod.from_frame(f.K, f.c2w, f.width, f.height)
    fields = {k: (round(v, 6) if isinstance(v, float) else [round(x, 6) for x in v] if isinstance(v, list) else v)
              for k, v in fields.items()}
    print(json.dumps({"short": {"name": f"frame_{f.frame_id}", "frame": f.frame_id},
                      "expanded": {"name": f"frame_{f.frame_id}", **fields}}, indent=1))


def _verify_blend(blender, out):
    """Reopen the saved .blend in a fresh Blender process; verify.json records what it contains."""
    report = out / "verify.json"
    command = [blender, *blender_threads(), "-b", str(out / "scene.blend"), "--factory-startup", "--python-exit-code", "1",
               "-P", str(RENDERING_DIR / "blender_verify.py"), "--", str(report)]
    result = watched_run(command, relay=True)
    if result.ended:
        raise ReconError(stall_message(result.ended))
    if result.returncode or not report.is_file():
        (out / "verify.log").write_text(result.stdout + "\n--- stderr ---\n" + result.stderr, encoding="utf-8")
        raise ReconError(f"reopening {out / 'scene.blend'} in Blender failed; log: {out / 'verify.log'}")
    v = load_json(report)
    hidden = [c["name"] for c in v["collections"] if c["hide_viewport"] and c["hide_render"]]
    return (f"reopened in a new Blender: units {v['units']['system']} x{v['units']['scale_length']:g}, {len(v['cameras'])} camera(s), "
            f"{len(v['lights'])} light(s), {v['meshes']} mesh(es), hidden collections: {', '.join(hidden) or 'none'}, "
            f"external files: {', '.join(v['external_files']) or 'none'} ({report})")


def _material_notes(geometry, mats=None):
    """What the engines drop: MJCF textures MuJoCo maps differently (mean colour, as ARS); alpha in NYX (pass
    ``mats``). gs-nyx 0.1.9 stores an opacity but renders the surface opaque, so it is not sent."""
    def few(labels):
        return f"{len(labels)} geom(s): " + ", ".join(labels[:6]) + (" ..." if len(labels) > 6 else "")
    notes = []
    fallback = [f"{g.label} ({g.extra['texture_fallback']})" for g in geometry.geoms if "texture_fallback" in g.extra]
    if fallback:
        notes.append(f"MJCF textures shown as their mean colour times rgba (as in ARS): {few(fallback)}")
    clear = [g.label for g, m in zip(geometry.geoms, mats or []) if m["alpha"] < 1]
    if clear:
        notes.append(f"alpha < 1 is rendered opaque by NYX (export-blender keeps it): {few(clear)}")
    return notes


def cmd_export_blender(args):
    ws = Workspace.find(args.scene)
    env = _env(ws)
    frames, spec, geometry = _load(args, ws)
    cams = select_cameras(args, frames, spec, geometry)
    mats = bundle_mod.materials(geometry)
    out = _out_dir(ws, "blender")
    pct = args.percentage or spec["render"]["resolution_percentage"]
    unmatched = [h for h in args.hide if not any(bundle_mod.hidden_geom(g, [h]) for g in geometry.geoms)]
    if unmatched:
        raise ReconError(f"--hide matches no object or object/geom: {', '.join(unmatched)}")
    path = bundle_mod.blender_bundle(out, bundle_mod.groups(geometry, mats, by_object=True, hide=args.hide), cams, spec,
                                     geometry.targets(), pct)
    lines = [f"bundle: {path}", f"lighting: {light_mod.LABEL}"] + [f"note: {n}" for n in geometry.look_problems + _material_notes(geometry)]
    hidden = [g.label for g in geometry.geoms if bundle_mod.hidden_geom(g, args.hide)]
    if hidden:
        lines.append(f"hidden in Blender (viewport and render), {len(hidden)} geoms: {', '.join(hidden[:8])}"
                     + (" ..." if len(hidden) > 8 else ""))
    blender = env.get("blender")
    if blender:
        # without --python-exit-code a failing script still exits 0; outputs are checked as well
        command = [blender, *blender_threads(), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(RENDERING_DIR / "blender_scene.py"),
                   "--", str(path), "--save", str(out / "scene.blend")] + (["--render", str(out / "cycles")] if args.run else [])
        log = out / "blender.log"
        # Blender writes straight into the log so progress can be followed while it runs
        lines.append(f"running Blender, live log: {log}" + (" (Cycles renders can take minutes)" if args.run else ""))
        print("\n".join(lines), flush=True)
        lines = []
        with open(log, "w", encoding="utf-8", buffering=1) as stream:
            result = watched_run(command, combined=True, on_line=stream.write, relay=True)
        if result.ended:
            raise ReconError(f"{stall_message(result.ended)}; log: {log}")
        missing = [] if (out / "scene.blend").is_file() else ["scene.blend"]
        if args.run:
            missing += [f"cycles/{c['name']}.png" for c in cams if not (out / "cycles" / f"{c['name']}.png").is_file()]
        if result.returncode or missing:
            raise ReconError(f"Blender failed (exit {result.returncode}; missing {', '.join(missing) or 'nothing'}); log: {log}")
        lines.append(f"blend: {out / 'scene.blend'}" + (f"; renders: {out / 'cycles'}" if args.run else ""))
        lines.append(_verify_blend(blender, out))
    else:
        lines.append(f"no blender in env config; run: blender -b --factory-startup -P {RENDERING_DIR / 'blender_scene.py'} "
                     f"-- {path} --save scene.blend")
    print("\n".join(lines))


def ars_appearance(ws, path=None):
    """Write the ARS render-appearance profile of the working tree (closed state, shown geoms, materials as the
    renders use them); returns (path, profile, expected ARS label -> material, notes)."""
    # Geometry and looks only: the render sidecar and the input-video cameras are no inputs of the profile (VIS-05).
    geometry = _geometry(argparse.Namespace(show="visual", only=None, state="closed", joint=[]), ws)
    try:
        profile, expected, notes = looks_mod.ars_profile(geometry, bundle_mod.materials(geometry))
    except looks_mod.LookError as exc:
        raise ReconError(str(exc)) from None
    path = Path(path) if path else ws.output_root / ARS_APPEARANCE
    dump_json(path, profile)
    return path, profile, expected, geometry.look_problems + notes


def cmd_ars_appearance(args):
    from ars.base.contracts.scene.config import implicit_ground_height
    ws = Workspace.find(args.scene)
    path, profile, expected, notes = ars_appearance(ws)
    scene = load_json(ws.scene_json)
    look_names = [o["name"] for o in scene["objects"]]
    if implicit_ground_height(scene) is not None and "ground" not in look_names:
        look_names.append("ground")
    looks = sorted(looks_mod.read(ws.root, look_names))
    print("\n".join([f"ARS appearance: {path} ({len(profile['materials'])} rules for {len(expected)} shapes; "
                     f"look files: {', '.join(looks) or 'none'})"] + [f"note: {n}" for n in notes]
                    + ["the front end loads it when it starts (view.py start / rec.py); restart a running one to apply"]))


def _selection(p):
    p.add_argument("--frame", type=int, action="append", help="input frame id (exact input camera)")
    p.add_argument("--camera", action="append", help="camera name from render.json, or 'all'")
    p.add_argument("--orbit", action="append", help="OBJ[:N]: N views around an object (glob) or 'scene'")
    p.add_argument("--only", help="glob over object names to show")
    p.add_argument("--state", default="closed", choices=["closed", "open"])
    p.add_argument("--joint", action="append", help="OBJ/JOINT=VALUE (rad or m), applied last")
    p.add_argument("--show", default="visual", choices=list(geo_mod.SHOW))
    p.add_argument("--engine", choices=list(spec_mod.ENGINES))
    p.add_argument("--samples", type=int)
    p.add_argument("--percentage", type=float, help="resolution percentage (default render.resolution_percentage)")
    p.add_argument("--scene")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="render", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("shot")
    _selection(p)
    section_mod.add_arguments(p)
    p.add_argument("--beside", type=int, metavar="FRAME_ID", help="with --view: this input frame left of the view")
    p.add_argument("--hide", dest="hide_objects", metavar="GLOB[,GLOB]",
                   help="globs over object names or object/geom labels not drawn")
    p.add_argument("--tol", type=float, default=0.03, help="depth tolerance (m) for the scan comparison")
    p.add_argument("--no-scan", action="store_true")
    p.add_argument("--label", nargs="?", const="*", metavar="GLOB",
                   help="write object names on the outline, depth and parts images (all objects, or those matching GLOB)")
    p.add_argument("--parts", nargs="?", const="all", metavar="ROLES",
                   help="add an image of the sidecar part roles and hinge axes on the reference: 'all' or e.g. handle,front,hinge")
    p.set_defaults(func=cmd_shot)
    p = sub.add_parser("check")
    p.add_argument("--scene")
    p.set_defaults(func=cmd_check)
    p = sub.add_parser("camera-from-frame")
    p.add_argument("frame_id", type=int)
    p.add_argument("--scene")
    p.set_defaults(func=cmd_camera_from_frame)
    p = sub.add_parser("export-blender")
    _selection(p)
    p.add_argument("--run", action="store_true", help="also render every camera with Blender")
    p.add_argument("--hide", action="append", default=[], help="glob over object names or object/geom labels hidden in Blender (e.g. a ceiling)")
    p.set_defaults(func=cmd_export_blender)
    p = sub.add_parser("ars-appearance")
    p.add_argument("--scene")
    p.set_defaults(func=cmd_ars_appearance)
    args = parser.parse_args(section_mod.normalize_argv(sys.argv[1:] if argv is None else list(argv)))
    try:
        args.func(args)
    except ReconError as exc:
        print(f"render: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
