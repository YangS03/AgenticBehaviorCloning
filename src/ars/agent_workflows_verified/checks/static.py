"""Static checks: sidecar coverage, naming, inputs, paths, collision inventory, look files and look coverage (GEN,
FRM-03, COL-01/05, ART-11/12, PHY-05, ARS-04, VIS-04, VIS-11)."""
import json
import math
from fnmatch import fnmatchcase
import posixpath
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from ars.agent_workflows_verified.checks.common import (NO_JOINT, SceneInputError, V, guarded, scene_input,
                                                        write_module)
from ars.agent_workflows_verified.scene_tools.lib import sha256_file
from ars.agent_workflows_verified.scene_tools.workspace import ReconError, checked_root, git, load_json, show_many
from ars.agent_workflows_verified.profiles import replays

PARAM_ATTRS = ("pos", "quat", "euler", "size", "fromto", "axis", "range", "mass", "density", "friction",
               "damping", "frictionloss", "armature")
LEVELS = {"measured", "observed", "inferred", "prior", "assumed"}
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")


def _elements(entry):
    """Authored MJCF elements (includes expanded): list of (tag, name, attrib, parent body name)."""
    out = []

    def walk(node, path, body):
        for child in node:
            if child.tag == "include":
                walk(ET.parse(path.parent / child.attrib["file"]).getroot(), path.parent / child.attrib["file"], body)
                continue
            name = child.get("name")
            out.append((child.tag, name, dict(child.attrib), body))
            walk(child, path, name if child.tag == "body" else body)

    walk(ET.parse(entry).getroot(), Path(entry), None)
    return out


def parameters(entry):
    """Sidecar keys every explicit numeric attribute of a named element requires."""
    keys, unnamed = [], []
    for tag, name, attrib, body in _elements(entry):
        if tag not in ("body", "geom", "joint", "inertial", "site"):
            continue
        present = [a for a in PARAM_ATTRS if a in attrib]
        if not present:
            continue
        owner = f"{body}.inertial" if tag == "inertial" else name
        if tag == "inertial" and body is None or tag != "inertial" and not name:
            unnamed.append(tag)
            continue
        keys += [f"{owner}.{a}" for a in present]
    return keys, unnamed


def expand_parameters(params, keys):
    expanded, unmatched = {}, []
    for pattern, value in params.items():
        matches = [pattern] if pattern in keys else [key for key in keys if fnmatchcase(key, pattern)]
        if not matches:
            unmatched.append(pattern)
        for key in matches:
            expanded.setdefault(key, []).append(value)
    return expanded, unmatched


def _volume_deficit(m, g):
    import trimesh
    from ars.agent_workflows_verified.checks.model import geom_local_mesh
    mesh = trimesh.Trimesh(*geom_local_mesh(m, g))
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        return 1.0
    return abs(1 - abs(mesh.volume) / mesh.convex_hull.volume)


def _rolling_friction(m, name):
    from ars.agent_workflows_verified.checks.model import FREE, G, is_collision
    # Plain ints: on Linux mujoco builds a numpy int geom_type never matches an mjtGeom member inside `in`.
    types = {int(G.mjGEOM_SPHERE), int(G.mjGEOM_CAPSULE), int(G.mjGEOM_CYLINDER)}
    roots = {m.body_rootid[m.jnt_bodyid[j]] for j in range(m.njnt) if m.jnt_type[j] == FREE}
    geoms = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] in roots
             and is_collision(m, g) and int(m.geom_type[g]) in types]
    if not geoms:
        return V("PHY-10", name, "n/a", "model", reason="no free body with a roll-capable primitive")
    bad = [{"body": m.body(m.geom_bodyid[g]).name, "geom": m.geom(g).name} for g in geoms
           if m.geom_condim[g] < 6 or m.geom_friction[g, 2] <= 0]
    return V("PHY-10", name, "fail" if bad else "pass", "model", measure={"missing_rolling_friction": bad})


def check_object(ctx, obj, events, frames, *, repo_top=None):
    out, detail = [], {}
    side = obj.sidecar or {}
    params = side.get("params", {}) if isinstance(side.get("params"), dict) else {}
    keys, unnamed = parameters(obj.entry)
    elements = _elements(obj.entry)
    named = {(t, n) for t, n, _, _ in elements if n}
    detail["parameters"] = keys

    # GEN-02 coverage and orphans
    def gen02():
        if obj.sidecar is None:
            return [V("GEN-02", obj.name, "fail", "model", reason="no evidence/<object>.json sidecar with this object name")]
        expanded, unmatched = expand_parameters(params, keys)
        missing = [k for k in keys if k not in expanded]
        bad = [k for k, v in params.items() if not isinstance(v, dict) or v.get("level") not in LEVELS]
        names = {n for _, n in named}
        orphans = [k for k in params if k.split(".")[0] not in names and not any(c in k for c in "*?[")]
        orphans += [k for k in unmatched if any(c in k for c in "*?[")]
        verdict = "pass" if not (missing or bad or orphans or unnamed) else "fail"
        return [V("GEN-02", obj.name, verdict, "model", measure={"parameters": len(keys), "missing": missing[:20],
                  "n_missing": len(missing), "bad_level": bad[:20], "orphans": orphans[:20], "unnamed_elements": unnamed},
                  evidence=str(obj.sidecar_path))]
    out += guarded("GEN-02", obj.name, "model", gen02)

    # GEN-03a measured parameters cite a resolvable source and state uncertainty
    def gen03a():
        seqs = {e["seq"] for e in events}
        problems = []
        for key, value in params.items():
            if not isinstance(value, dict) or value.get("level") != "measured":
                continue
            source = str(value.get("source", ""))
            m = re.fullmatch(r"evt-(\d+)", source)
            fm = re.fullmatch(r"(?:frame[:_])?(\d+)", source)
            resolved = (m and int(m[1]) in seqs) or (fm and not m and int(fm[1]) in frames)
            has_unc = any(isinstance(value.get(k), (int, float)) for k in ("uncertainty_m", "uncertainty_deg", "uncertainty"))
            if not resolved or not has_unc:
                problems.append({"key": key, "source": source, "resolved": bool(resolved), "uncertainty": has_unc})
        measured = sum(1 for v in params.values() if isinstance(v, dict) and v.get("level") == "measured")
        return [V("GEN-03a", obj.name, "pass" if not problems else "fail", "model",
                  measure={"measured": measured, "problems": problems[:20], "n_problems": len(problems)}, evidence=str(obj.sidecar_path))]
    out += guarded("GEN-03a", obj.name, "model", gen03a) if obj.sidecar else [V("GEN-03a", obj.name, "fail", "model", reason="no sidecar")]

    # FRM-03 element naming within the object
    def frm03():
        problems = []
        for kind in ("body", "geom", "joint"):
            names = [n for t, n, _, _ in elements if t == kind]
            if any(n is None for n in names):
                problems.append(f"unnamed {kind}")
            dup = {n for n in names if n and names.count(n) > 1}
            if dup:
                problems.append(f"duplicate {kind} names {sorted(dup)}")
        if not NAME.match(obj.name):
            problems.append(f"object id {obj.name!r} does not match [A-Za-z][A-Za-z0-9_]*")
        return [V("FRM-03", obj.name, "pass" if not problems else "fail", "model", measure=problems or None)]
    out += guarded("FRM-03", obj.name, "model", frm03)

    # Compiled-model checks
    def compiled():
        import mujoco
        from ars.agent_workflows_verified.checks.model import FREE, HINGE, SLIDE, load_spec, is_collision, is_visual
        res = []
        m = load_spec(obj.entry).compile()
        visual_only = side.get("visual_only", {}) if isinstance(side.get("visual_only"), dict) else {}
        col_count, mesh_col = 0, []
        for b in range(1, m.nbody):
            geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
            vis = [g for g in geoms if is_visual(m, g)]
            col = [g for g in geoms if is_collision(m, g)]
            bname = m.body(b).name
            target = f"{obj.name}/{bname}"
            if vis and not col:
                ok = bool(visual_only.get(bname))
                res.append(V("COL-01", target, "pass" if ok else "fail", "model",
                             reason=None if ok else "visual geometry without collision geometry and no visual_only reason"))
            else:
                res.append(V("COL-01", target, "pass", "model", measure={"visual": len(vis), "collision": len(col)}))
            res[-1]["report_only"] = True  # per-link inventory; the seal checks task objects below
            col_count += len(col)
            mesh_col += [g for g in col if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        limit = ctx.th("COL-05", "max_convex_pieces")
        res.append(_rolling_friction(m, obj.name))
        tol = ctx.th("COL-05", "volume_deficit_max_frac")
        deficits = {m.geom(g).name: float(_volume_deficit(m, g)) for g in mesh_col}
        ok = col_count <= limit and all(value <= tol for value in deficits.values())
        res.append(V("COL-05", obj.name, "pass" if ok else "fail", "model",
                     measure={"collision_geoms": col_count, "volume_deficit_frac": deficits},
                     threshold={"max_convex_pieces": limit, "volume_deficit_max_frac": tol}))
        # ARS-02 joint types (the import half is decided by checks/ars.py)
        bad = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] not in (FREE, HINGE, SLIDE)]
        detail["joint_types_ok"] = not bad
        initial = next(o for o in ctx.scene["objects"] if o["name"] == obj.name).get("initial_joints", {})
        conflicts = []
        for j in range(m.njnt):
            if m.jnt_type[j] not in (HINGE, SLIDE):
                continue
            name = m.joint(j).name
            ref = float(m.qpos0[m.jnt_qposadr[j]])
            value = initial.get(name)
            if ref != 0 and (value is None or not math.isclose(ref, value, abs_tol=1e-12)):
                conflicts.append(f"joint {name}: ref={ref:g}, initial_joints={value!r}")
        if conflicts:
            res.append(V("ARS-02", obj.name, "unknown", "model",
                         reason="Non-zero ref diagnostic: " + "; ".join(conflicts) +
                                ". initial_joints are absolute; avoid non-zero ref on object joints."))
        # ART-11 / ART-12 per joint
        authored = {n: a for t, n, a, _ in elements if t == "joint"}
        for j in range(m.njnt):
            if m.jnt_type[j] not in (HINGE, SLIDE):
                continue
            jn = m.joint(j).name
            target = f"{obj.name}/{jn}"
            entries = {k: params.get(f"{jn}.{k}") for k in ("pos", "axis", "range")}
            missing = [k for k, v in entries.items() if not isinstance(v, dict) or v.get("level") not in LEVELS]
            no_cue = [k for k, v in entries.items() if isinstance(v, dict) and v.get("level") == "inferred" and not v.get("cue")]
            res.append(V("ART-11", target, "pass" if not (missing or no_cue) else "fail", "model",
                         measure={"untagged": missing, "inferred_without_cue": no_cue}))
            attrib = authored.get(jn, {})
            problems = [f"{k} not set explicitly" for k in ("damping", "frictionloss") if k not in attrib]
            problems += [f"{k} not tagged prior" for k in ("damping", "frictionloss")
                         if k in attrib and (params.get(f"{jn}.{k}") or {}).get("level") != "prior"]
            res.append(V("ART-12", target, "pass" if not problems else "fail", "model", measure=problems or None))
        if not any(m.jnt_type[j] in (HINGE, SLIDE) for j in range(m.njnt)):
            res += [V(item, obj.name, "n/a", "model", reason=NO_JOINT) for item in ("ART-11", "ART-12")]
        # PHY-05 friction per collision geom
        geom_attrib = {n: a for t, n, a, _ in elements if t == "geom"}
        for g in range(m.ngeom):
            if not is_collision(m, g):
                continue
            gn = m.geom(g).name
            entry = params.get(f"{gn}.friction") or {}
            problems = []
            if "friction" not in geom_attrib.get(gn, {}):
                problems.append("friction not set explicitly")
            if not problems and (entry.get("level") != "prior" or not entry.get("material")):
                res.append(V("PHY-05", f"{obj.name}/{m.body(m.geom_bodyid[g]).name}", "unknown", "model",
                             measure={"geom": gn}, reason="missing sidecar material prior for friction"))
                continue
            res.append(V("PHY-05", f"{obj.name}/{m.body(m.geom_bodyid[g]).name}", "pass" if not problems else "fail", "model",
                         measure={"geom": gn, "problems": problems} if problems else {"geom": gn}))
        return res
    out += guarded("COL-05", obj.name, "model", compiled)

    # ARS-04 asset paths and source location
    def ars04():
        problems = []
        for tag, _, attrib, _ in elements:
            if "file" in attrib and tag in ("mesh", "texture", "hfield", "skin"):
                ref = Path(attrib["file"])
                if ref.is_absolute() or ".." in ref.parts:
                    problems.append(f"{tag} file {attrib['file']} is not model-relative")
        root = ctx.ws.root
        top = repo_top() if repo_top is not None else Path(git(root, "rev-parse", "--show-toplevel")).resolve()
        if top != root.resolve():
            problems.append(f"source root {root} is not the top of its own Git repository")
        ars_repo = Path(ctx.ws.config["ars"]["src"]).parent.resolve() if ctx.ws.config["ars"].get("src") else None
        if ars_repo and root.resolve().is_relative_to(ars_repo):
            problems.append(f"source root is inside the ARS repository {ars_repo}")
        return [V("ARS-04", obj.name, "pass" if not problems else "fail", "model", measure=problems or None)]
    out += guarded("ARS-04", obj.name, "model", ars04)
    return out, detail


def _robot_pack_files(root, manifest, source_root, tracked):
    yield manifest.as_posix()
    if manifest.as_posix() not in tracked or not (root / manifest).is_file():
        return
    metadata = load_json(root / manifest)
    if source_root is None:
        yield (manifest.parent / metadata["definition"]).as_posix()
        return
    yield (manifest.parent / metadata["semantics"]).as_posix()
    yield manifest.with_name("part.json").as_posix()
    source = Path(source_root)
    entry = Path(metadata["entry"])
    provenance = manifest.with_name("provenance.json")
    if (root / provenance).is_file():
        yield provenance.as_posix()
        for name in load_json(root / provenance)["files"]:
            yield (source / name).as_posix()
    else:
        # Without a file manifest, seal copies the model directory (bundle._copy_pack).
        model = source / entry.parts[0]
        yield from (name for name in tracked if Path(name).is_relative_to(model))


def inventory(ctx, *, tracked=None):
    problems = []
    for root in (ctx.ws.output_root, ctx.ws.output_root / "cache"):
        try:
            checked_root(root)
        except ReconError as exc:
            problems.append(str(exc))
    tracked = tracked() if tracked is not None else git(ctx.ws.root, "ls-files").splitlines()
    allowed = {"scene.json", ".gitignore", ".gitattributes"}
    for obj in ctx.objects:
        rel_pack = obj.pack.relative_to(ctx.ws.root.resolve()).as_posix() if obj.pack.is_relative_to(ctx.ws.root.resolve()) else None
        if rel_pack:
            allowed |= {rel_pack, (Path(rel_pack).parent / obj.manifest["semantics"]).as_posix()}
    video = ctx.ws.root / "evidence/video.json"
    if video.is_file():
        data = load_json(video)
        refs = [row.get("mask") for row in data.get("comparisons") or []]
        if not replays(ctx.ws.profile):
            refs.extend(data.get("indexes") or [])
        root = ctx.ws.root.resolve()
        for ref in refs:
            if not isinstance(ref, dict) or not ref.get("path"):  # its form is what the video checks report
                continue
            path = (root / ref["path"]).resolve()
            if path.is_relative_to(root):
                allowed.add(path.relative_to(root).as_posix())
    from ars.base.contracts.scene.repo import EVIDENCE_FILES, cited_evidence

    def sidecar(name):
        try:
            return (ctx.ws.root / name).read_bytes()
        except OSError:
            return b""
    cited = cited_evidence(tracked, sidecar)  # evidence/files/<hash>/ copies a sidecar names; the folder is one copy
    allowed |= {f for f in tracked if f.startswith(EVIDENCE_FILES) and f.split("/")[2] in cited}
    hdr = ((ctx.scene.get("lighting") or {}).get("environment") or {}).get("hdr")
    if isinstance(hdr, str) and not hdr.startswith("${"):  # scene-relative; ${ARS_CATALOGUE_ROOT}/... lies outside the repo
        allowed.add(posixpath.normpath(hdr.replace("\\", "/")))
    allowed.add("log.md")  # the process log (GEN-07)
    final = ctx.ws.root / "evidence" / "final" / "final_render.json"
    if final.is_file():  # the final render record names its committed summaries and stills (VIS-10)
        try:
            record = load_json(final)
            names = [*(record.get("renders") or []),
                     *(row.get(key) for row in record.get("comparisons") or [] for key in ("still", "side_by_side"))]
        except (ValueError, AttributeError):
            names = []
        allowed |= {n for n in names if isinstance(n, str) and n.startswith("evidence/final/")}
    from ars.agent_workflows_verified.scene_tools import final_video
    seal = ctx.ws.root / final_video.RECORD
    if seal.is_file():  # the seal render (VIS-09): its record, per-camera videos and summaries, and tiled overview
        try:
            record = load_json(seal)
            names = [*(row.get(key) for row in record.get("videos") or [] for key in ("video", "summary")),
                     (record.get("tile") or {}).get("video")]
        except (ValueError, AttributeError):
            names = []
        allowed |= {final_video.RECORD} | {final_video.DIR + n for n in names if isinstance(n, str) and "/" not in n}
    from ars.agent_workflows_verified.scene_tools import final_stills
    stills_rec = ctx.ws.root / final_stills.RECORD
    if stills_rec.is_file():  # the scene-mode seal stills (VIS-09): stills, side-by-sides, contact sheet and summary
        try:
            record = load_json(stills_rec)
            names = [record.get("summary"), (record.get("contact_sheet") or {}).get("file"),
                     *(row.get("still") for row in record.get("stills") or []),
                     *(row.get("side_by_side") for row in record.get("side_by_side") or [])]
        except (ValueError, AttributeError):
            names = []
        allowed |= {final_stills.RECORD} | {final_stills.DIR + n for n in names if isinstance(n, str) and "/" not in n}
    from ars.agent_workflows_verified.scene_tools.rendering import looks as looks_mod
    look_dir = ctx.ws.root / looks_mod.LOOK_DIR
    for path in sorted(look_dir.glob("*.json")) if look_dir.is_dir() else []:  # look files may name texture images
        try:
            names = looks_mod.texture_paths(load_json(path))
        except ValueError:
            names = []
        allowed |= {posixpath.normpath(n.replace("\\", "/")) for n in names}  # scene-root relative
    model_dirs = {o.model_dir for o in ctx.objects}
    for key in ("robots", "model_robots"):
        for robot in ctx.scene.get(key, []):
            for member in (robot, *robot.get("attachments", [])):
                if pack := member.get("pack"):
                    allowed.update(_robot_pack_files(ctx.ws.root, Path(pack), robot.get("source_root"), tracked))
            for sensor in robot.get("sensors", []):
                folder = Path(sensor["source_root"])
                provenance = ctx.ws.root / folder / "provenance.json"
                if provenance.is_file():
                    allowed.update((folder / name).as_posix() for name in load_json(provenance)["files"])
                    allowed.update((folder / name).as_posix() for name in
                                   ("manifest.json", "part.json", "procedural.json", "provenance.json", "semantics.json", "sensor.json"))
    allowed |= robot_pack_files(ctx, set(tracked))
    stray = [f for f in tracked if f not in allowed and f.split("/")[0] not in model_dirs
             and not (f.startswith("evidence/") and f.endswith(".json"))]
    problems += [f"unreferenced file {f}" for f in stray[:20]]
    return [dict(V("GEN-06", "revision", "pass" if not problems else "fail", "model", measure=problems or None), report_only=True)]


def robot_pack_files(ctx, tracked):
    """The tracked files a scene robot's pack references (GEN-06, M40): its manifest (`pack`) and every tracked file a
    string in that manifest, or in a JSON or MJCF/URDF file it references in turn (file/filename/href attributes, compiler
    meshdir/texturedir/assetdir), names relative to the referencing file."""
    found, queue = set(), []
    for key in ("robots", "model_robots"):
        for robot in ctx.scene.get(key, []) or ():
            pack = robot.get("pack") if isinstance(robot, dict) else None
            if isinstance(pack, str) and not pack.startswith("${"):
                queue.append(posixpath.normpath(pack.replace("\\", "/")))
    while queue:
        name = queue.pop()
        if name in found or name not in tracked:
            continue
        found.add(name)
        strings, bases = [], [posixpath.dirname(name)]
        if name.endswith(".json"):
            try:
                stack = [load_json(ctx.ws.root / name)]
            except (OSError, ValueError):
                continue
            while stack:
                value = stack.pop()
                if isinstance(value, dict):
                    stack.extend(value.values())
                elif isinstance(value, list):
                    stack.extend(value)
                elif isinstance(value, str) and value and len(value) < 400:
                    strings.append(value)
        elif name.endswith((".xml", ".urdf", ".mjcf")):
            try:
                root = ET.parse(ctx.ws.root / name).getroot()
            except (OSError, ET.ParseError):
                continue
            for element in root.iter():
                strings += [v for k, v in element.attrib.items() if k in ("file", "filename", "href")]
                if element.tag == "compiler":
                    bases += [posixpath.join(bases[0], element.attrib[k]) for k in ("meshdir", "texturedir", "assetdir")
                              if k in element.attrib]
        for text in strings:
            for base in bases:
                ref = posixpath.normpath(posixpath.join(base, text.replace("\\", "/")))
                if ref in tracked:
                    queue.append(ref)
    return found


_BLOB_MODES = (b"100644", b"100755", b"120000")


def _plain_repo_path(path):
    """Whether `path` is a normalized repo-relative tree key (no leading /, no ./ or ../) that `_commit_trees` indexes."""
    return bool(path) and "\n" not in path and "\r" not in path and not path.startswith("/") and not {".", ".."} & set(path.split("/"))


def _commit_trees(root):
    """Past commits (HEAD excluded, in `git rev-list HEAD` order) and each commit's `{path: blob_sha}` map,
    reconstructed from one `git log --raw` walk over the commit DAG."""
    raw = git(root, "log", "--raw", "--diff-merges=first-parent", "--no-show-signature", "--root", "--no-renames", "--no-abbrev", "-z",
              "--format=format:C%x00%H%x00%P", "HEAD", "--", binary=True)
    if not raw:
        return [], {}
    tokens = raw.split(b"\x00")
    order, parent1, diffs = [], {}, {}
    i, n = 0, len(tokens)
    while i < n:
        if not tokens[i]:
            i += 1
            continue
        assert tokens[i] == b"C", f"unexpected git log --raw token: {tokens[i]!r}"
        commit = tokens[i + 1].decode("ascii")
        rest = tokens[i + 2]
        i += 3
        entries = []
        if b"\n:" in rest:
            parents_b, meta = rest.split(b"\n", 1)
            while True:
                path = tokens[i].decode("utf-8", errors="surrogateescape")
                i += 1
                entries.append((meta, path))
                if i < n and tokens[i].startswith(b":"):
                    meta = tokens[i]
                    i += 1
                else:
                    break
        else:
            parents_b = rest
        # --diff-merges=first-parent: one block per merge commit, the diff against parent 1 (whatever log.diffMerges says).
        if commit not in diffs:
            parents = parents_b.decode("ascii").split()
            order.append(commit)
            parent1[commit] = parents[0] if parents else None
            diffs[commit] = entries

    trees = {}
    for start in order:
        if start in trees:
            continue
        chain = []
        cur = start
        while cur is not None and cur not in trees:
            chain.append(cur)
            cur = parent1[cur]
        for c in reversed(chain):
            p = parent1[c]
            base = trees[p] if p is not None else {}
            changes = diffs[c]
            if not changes:
                trees[c] = base
                continue
            tree = dict(base)
            for meta, path in changes:
                parts = meta[1:].split(b" ")
                new_mode, new_sha, status = parts[1], parts[3], parts[4]
                if status == b"D" or new_mode not in _BLOB_MODES:
                    tree.pop(path, None)
                else:
                    tree[path] = new_sha.decode("ascii")
            trees[c] = tree
    return order[1:], trees


def check_revision(ctx, events, *, tracked=None):
    out = []
    cfg = ctx.ws.config

    def gen01():
        path = ctx.ws.output_root / "runs" / cfg["scene_id"] / f"replay-{ctx.tree[:12]}.json"
        if not path.is_file():
            return [V("GEN-01", "revision", "unknown", "model", reason="no replay report for this tree; run `rec replay`")]
        report = load_json(path)
        ok = report.get("status") == "IDENTICAL" and report.get("final_tree") == ctx.tree
        return [V("GEN-01", "revision", "pass" if ok else "fail", "model", measure={"status": report.get("status"),
                  "first_divergence": report.get("first_divergence")}, evidence=str(path))]
    out += guarded("GEN-01", "revision", "model", gen01)

    def gen04():
        manifest = Path(cfg["inputs"]["manifest"])
        changed = []
        if sha256_file(manifest) != cfg["inputs"]["manifest_sha256"]:
            changed.append("manifest itself")
        man = load_json(manifest)
        for item in man["files"]:
            path = manifest.parent / item["path"]
            if not path.is_file() or sha256_file(path) != item["sha256"]:
                changed.append(item["path"])
        return [V("GEN-04", "revision", "pass" if not changed else "fail", "model",
                  measure={"files": len(man["files"]), "changed": changed[:20], "n_changed": len(changed)}, evidence=str(manifest))]
    out += guarded("GEN-04", "revision", "model", gen04)

    def gen05():
        gt = [Path(p) for p in cfg.get("ground_truth", [])]
        if not gt:
            return [V("GEN-05", "revision", "unknown", "model", reason="no ground-truth or held-out location declared at rec init; the check would be vacuous")]
        hits = []
        for e in events:
            for value in list(e.get("args") or []) + list((e.get("inputs") or {}).keys()):
                p = Path(str(value))
                if p.is_absolute() and any(p.resolve().is_relative_to(g) for g in gt):
                    hits.append({"seq": e["seq"], "path": str(p)})
        return [V("GEN-05", "revision", "pass" if not hits else "fail", "model", measure={"hits": hits[:20]},
                  reason="weak guarantee: only paths recorded in the trajectory are covered")]
    out += guarded("GEN-05", "revision", "model", gen05)

    out += guarded("GEN-06", "revision", "model", lambda: inventory(ctx, tracked=tracked))

    def frm03_history():
        problems = {o.name: [] for o in ctx.objects}
        current = {o.name: o.manifest["id"] for o in ctx.objects}
        names = [o.name for o in ctx.objects]
        for name in {n for n in names if names.count(n) > 1}:
            problems[name].append("duplicate object id")
        if not current:
            return []
        commits, trees = _commit_trees(ctx.ws.root)
        if not commits:
            return [V("FRM-03", name, "pass" if not p else "fail", "model", measure=p or None) for name, p in problems.items()]
        known_packs = {Path(item["pack"]).as_posix() for item in ctx.scene.get("objects", [])
                       if item.get("name") in current and item.get("pack")}
        initial = []
        for commit in commits:
            tree = trees[commit]
            if "scene.json" in tree:
                initial.append(tree["scene.json"])
            for p in known_packs:
                if p in tree:
                    initial.append(tree[p])
        blobs = show_many(ctx.ws.root, initial)
        scenes = {}
        for sha in {trees[c]["scene.json"] for c in commits if "scene.json" in trees[c]}:
            text = blobs.get(sha)
            if text is None:
                continue
            try:
                scenes[sha] = json.loads(text)
            except ValueError:
                continue
        extra = []
        for commit in commits:
            tree = trees[commit]
            scene = scenes.get(tree.get("scene.json"))
            if scene is None:
                continue
            for item in scene.get("objects", []):
                if item["name"] in current:
                    pack_path = Path(item["pack"]).as_posix()
                    if pack_path in tree:
                        sha = tree[pack_path]
                        if sha not in blobs:
                            extra.append(sha)
                    elif not _plain_repo_path(pack_path):
                        extra.append(f"{commit}:{pack_path}")
        if extra:
            blobs.update(show_many(ctx.ws.root, extra))
        parsed_packs = {}
        for commit in commits:
            tree = trees[commit]
            scene = scenes.get(tree.get("scene.json"))
            if scene is None:
                continue
            for item in scene.get("objects", []):
                if item["name"] in current:
                    pack_path = Path(item["pack"]).as_posix()
                    key = tree.get(pack_path)
                    if key is None:
                        if _plain_repo_path(pack_path):
                            continue
                        key = f"{commit}:{pack_path}"
                    if key not in parsed_packs:
                        text = blobs.get(key)
                        if text is None:
                            parsed_packs[key] = None
                        else:
                            try:
                                parsed_packs[key] = json.loads(text)
                            except ValueError:
                                parsed_packs[key] = None
                    old = parsed_packs[key]
                    if old is None:
                        continue
                    if old.get("id") != current[item["name"]]:
                        problems[item["name"]].append(f"{item['name']} referred to pack {old.get('id')} in {commit[:12]}")
        return [V("FRM-03", name, "pass" if not p else "fail", "model", measure=p or None) for name, p in problems.items()]
    out += guarded("FRM-03", "revision", "model", frm03_history)
    return out


def check_looks(ctx, *, load_geometry=None, tracked=None):
    """VIS-04: each look file is valid, its texture images are committed, and every assignment reaches a shown
    geom of its object (closed state)."""
    from ars.agent_workflows_verified.scene_tools.rendering import geometry as geo_mod
    from ars.agent_workflows_verified.scene_tools.rendering import looks as looks_mod
    from ars.base.contracts.render.appearance import TEXTURE_SLOTS
    folder = ctx.ws.root / looks_mod.LOOK_DIR
    files = {p.stem: p for p in sorted(folder.glob("*.json"))} if folder.is_dir() else {}
    shown = []

    def one(obj):
        if obj.name not in files:
            return [V("VIS-04", obj.name, "n/a", "model", reason=f"no {looks_mod.LOOK_DIR.as_posix()}/{obj.name}.json")]
        where = (looks_mod.LOOK_DIR / files[obj.name].name).as_posix()
        try:
            look = looks_mod.normalize(load_json(files[obj.name]), obj.name, where, ctx.ws.root)
        except ValueError as exc:  # LookError, or JSON that does not parse
            return [V("VIS-04", obj.name, "fail", "model", evidence=where, reason=str(exc))]
        if not shown:
            shown.append(scene_input("the scene geometry", load_geometry or (lambda: geo_mod.load(ctx.ws.root))))
            shown.append(set(tracked() if tracked is not None else git(ctx.ws.root, "ls-files").splitlines()))
        problems = looks_mod.attach(shown[0], {obj.name: look})
        slots = [m[slot] for m in look["materials"].values() for slot in TEXTURE_SLOTS if slot in m]
        textures = sorted({t["path"] for t in slots})  # scene-root relative, as written
        problems += [f"{where}: texture {r} is not committed" for r in sorted({t["repo_path"] for t in slots}) if r not in shown[1]]
        reached = {}
        for g in shown[0].geoms:
            if g.object == obj.name and "look" in g.extra:
                reached[g.extra["look"]] = reached.get(g.extra["look"], 0) + 1
        return [V("VIS-04", obj.name, "pass" if not problems else "fail", "model", evidence=where,
                  measure={"shown_geoms_per_material": reached, "textures": textures}, reason="; ".join(problems) or None)]
    from types import SimpleNamespace
    from ars.base.contracts.scene.config import implicit_ground_height
    out = []
    for obj in ctx.objects:
        out += guarded("VIS-04", obj.name, "model", lambda obj=obj: one(obj))
    if implicit_ground_height(ctx.scene) is not None and "ground" in files and all(o.name != "ground" for o in ctx.objects):
        ground_obj = SimpleNamespace(name="ground")
        out += guarded("VIS-04", "ground", "model", lambda: one(ground_obj))
    return out


# VIS-11: the large background surfaces that should not be one flat colour.
SURFACE_NAMES = re.compile(r"wall|floor|ceiling", re.I)
PLAIN_FIELDS = {"base_color", "alpha", "alpha_mode"}


def check_look_coverage(ctx, *, load_geometry=None):
    """VIS-11 per object, over its shown geoms (closed state) with their look applied: geoms of at least area_min_m2
    with only a colour (no look file material, no texture, no PBR field); walls, floors, ceilings and geoms of at least
    flat_area_min_m2 without a colour texture. The look file's metallic values are reported (metallic_max), not judged."""
    from ars.agent_workflows_verified.scene_tools.rendering import geometry as geo_mod
    from ars.agent_workflows_verified.scene_tools.rendering import looks as looks_mod
    import numpy as np
    area_min, flat_min = ctx.th("VIS-11", "area_min_m2"), ctx.th("VIS-11", "flat_area_min_m2")
    folder = ctx.ws.root / looks_mod.LOOK_DIR
    looks = {}
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else ():
        try:
            looks[path.stem] = looks_mod.normalize(load_json(path), path.stem, (looks_mod.LOOK_DIR / path.name).as_posix(),
                                                   ctx.ws.root)
        except ValueError:  # VIS-04 names it; the object counts as having no look
            pass
    geometry = scene_input("the scene geometry", load_geometry or (lambda: geo_mod.load(ctx.ws.root)))
    looks_mod.attach(geometry, looks)
    by_object = {}
    for g in geometry.geoms:
        by_object.setdefault(g.object, []).append(g)
    from types import SimpleNamespace
    targets = list(ctx.objects)
    if geometry.ground_height is not None and "ground" in looks and all(o.name != "ground" for o in targets):
        targets.append(SimpleNamespace(name="ground"))
    out = []
    for obj in targets:
        bare, flat, metal, areas = [], [], [], {}
        for g in by_object.get(obj.name, []):
            tri = g.vertices[g.faces]
            area = float(0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum())
            source = g.source or {}
            fields = {**source.get("fields", {}), **g.look}
            textured = "base_color_texture" in fields or "path" in source
            name = g.label.split("/", 1)[1] if "/" in g.label else g.label
            areas[name] = round(area, 3)
            if area >= area_min and not g.look and not textured and not set(fields) - PLAIN_FIELDS:
                bare.append(name)
            if not textured and (area >= flat_min or SURFACE_NAMES.search(f"{obj.name}/{name}")):
                flat.append(name)
            metal.append(float(fields.get("metallic", 0.)))
        problems = []
        if bare:
            problems.append(f"{len(bare)} geoms of {area_min} m2 or more show only a colour (no look): {', '.join(bare[:6])}")
        if flat:
            problems.append(f"large surface in one flat colour (no colour texture): {', '.join(flat[:6])}")
        out.append(V("VIS-11", obj.name, "fail" if problems else "pass", "model",
                     measure={"bare_geoms": bare, "flat_geoms": flat, "metallic_max": max(metal) if metal else None},
                     threshold={"area_min_m2": area_min, "flat_area_min_m2": flat_min},
                     evidence=(looks_mod.LOOK_DIR / f"{obj.name}.json").as_posix() if obj.name in looks else None,
                     reason="; ".join(problems) or None))
    return out


def task_collisions(ctx):
    from ars.agent_workflows_verified.checks import scope
    from ars.agent_workflows_verified.checks.final import trial_states
    from ars.agent_workflows_verified.checks.model import is_collision, is_visual, load_spec
    goals, _ = scope.goals(ctx)
    names = {label.split("/", 1)[0] for goal in goals for label in scope.labels(goal)}
    names.update(name for state in trial_states(ctx) for name in state.get("run_health", {}).get("robot_touched", []))
    rows = []
    for obj in ctx.objects:
        if obj.name in names:
            try:
                model = scene_input(f"the MJCF of {obj.name}", lambda: load_spec(obj.entry).compile())
            except SceneInputError as exc:
                rows.append(V("COL-01", obj.name, "fail", "model", reason=str(exc)))
                continue
            collision = {model.geom_bodyid[g] for g in range(model.ngeom) if is_collision(model, g)}
            visual = {model.geom_bodyid[g] for g in range(model.ngeom) if is_visual(model, g)}
            missing = [model.body(int(b)).name for b in sorted(visual - collision)]
            count = sum(is_collision(model, g) for g in range(model.ngeom))
            rows.append(V("COL-01", obj.name, "pass" if count and not missing else "fail", "model",
                          measure={"collision_geoms": count, "visual_links_without_collision": missing}))
    return rows


def run(ctx):
    started = time.monotonic()
    events = ctx.ws.events()
    frames = set()
    cameras = ctx.ws.cameras_path()
    if cameras:
        frames = {int(f["frame_id"]) for f in load_json(cameras)["frames"]}
    geom_cache, tracked_cache, top_cache = [], [], []

    def load_geometry():
        if not geom_cache:
            from ars.agent_workflows_verified.scene_tools.rendering import geometry as geo_mod
            geom_cache.append(geo_mod.load(ctx.ws.root))
        return geom_cache[0]

    def tracked_files():
        if not tracked_cache:
            tracked_cache.append(git(ctx.ws.root, "ls-files").splitlines())
        return tracked_cache[0]

    def repo_top():
        if not top_cache:
            top_cache.append(Path(git(ctx.ws.root, "rev-parse", "--show-toplevel")).resolve())
        return top_cache[0]

    from ars.agent_workflows_verified.checks.interactivity import check_reachable_static
    verdicts = check_revision(ctx, events, tracked=tracked_files) + check_looks(ctx, load_geometry=load_geometry, tracked=tracked_files)
    details = {}
    verdicts += guarded("VIS-11", "scene", "model", lambda: check_look_coverage(ctx, load_geometry=load_geometry))
    verdicts += guarded("PHY-04", "scene", "model", lambda: check_reachable_static(ctx))
    for obj in ctx.objects:
        v, d = check_object(ctx, obj, events, frames, repo_top=repo_top)
        verdicts += v
        details[obj.name] = d
    return write_module(ctx, "static", verdicts, details, started), verdicts

