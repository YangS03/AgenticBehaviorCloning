"""Pinned-rubric video evidence checks (build tier; all evidence is privileged).

evidence/video.json: indexes [{path, sha256}], cameras {path, sha256},
frames [{frame, sha256, t_s, usage, visible, excluded}], correspondences
[{point, xyz, observations:[{frame, uv}]}], scale [{source, known_m,
modeled_m, level, cue, uncertainty_m, frames}], camera_evidence {level, cue, source},
comparisons [{frame, object, mask:{path,sha256,level,cue}, segmentation:
{path,sha256}, label, camera_sha256, scene_sha256, state, joint?, value?}].
usage records modeling, fitting or historical held_out roles, without exclusive access.
All source frames may participate in reconstruction. state maps object/joint to radians/metres.
Joint observations live in object sidecars as openings[joint]:
[{frame, value, unit, level, cue}]. Mask exclusions must name their reason.
"""
import time
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PIL import Image

from ars.agent_workflows_verified.checks import coverage, reuse
from ars.agent_workflows_verified.flows.human2sim.checks import human
from ars.agent_workflows_verified.checks.common import Missing, SceneInputError, Unmeasured, V, guarded, write_module
from ars.agent_workflows_verified.scene_tools.lib import load_estimates, project, sha256_file
from ars.base.contracts.scene.repo import resolve_reference
from ars.agent_workflows_verified.scene_tools.workspace import checked_evidence_file, load_json
from ars.agent_workflows_verified.profiles import replays


def required(data, key):
    if key not in data or data[key] is None:
        raise Missing(f"missing {key}")
    return data[key]


def nonempty(data, key):
    value = required(data, key)
    if not value:
        raise Missing(f"no {key} evidence")
    return value


def file_ref(ctx, ref):
    path = resolve_reference(ctx.ws.root, required(ref, "path"))
    if not path.is_file():
        raise Missing(f"missing evidence file {path}")
    return checked_evidence_file(ctx.ws.root, path, required(ref, "sha256"))


def evidence(ctx, name):
    path = (ctx.run_dir / "inputs" / "task.json" if name == "task"
            else ctx.ws.root / "evidence" / f"{name}.json")
    if not path.is_file():
        raise Missing(f"missing {path}")
    return load_json(path)


def inferred(row):
    return required(row, "level") == "inferred" and bool(nonempty(row, "cue"))


def source_frames(ctx, data):
    inputs = required(ctx.ws.config, "inputs")
    manifest = Path(required(inputs, "manifest"))
    if sha256_file(manifest) != required(inputs, "manifest_sha256"):
        raise ValueError("input manifest hash mismatch")
    input_root = Path(required(inputs, "root")).resolve()
    files = {}
    for entry in load_json(manifest)["files"]:
        source = (manifest.parent / entry["path"]).resolve()
        if source.is_relative_to(input_root):
            files[source] = entry["sha256"]
    rows = {}
    if replays(getattr(ctx.ws, "profile", None) or "video-task"):
        path = Path(inputs['cameras'])
        if sha256_file(path) != files.get(path.resolve()):raise ValueError('input camera hash mismatch')
        for camera in load_json(path)['frames']:
            source = (path.parent/camera['file']).resolve()
            digest = sha256_file(source)
            if files.get(source) != digest:raise ValueError('recorded frame hash mismatch')
            fid = int(camera['frame_id'])
            rows[fid, digest] = dict(frame=fid, sha256=digest, t_s=camera['t_s'], camera=camera['camera'])
        return rows
    for ref in nonempty(data, "indexes"):
        path = file_ref(ctx, ref)
        index = load_json(path)
        video = index["video"]
        source = (input_root / video["file"]).resolve()
        if index["schema"] != "scene-recon.video.v1":
            raise ValueError(f"frame index {ref['path']} is not a scene-recon.video.v1 index")
        if source not in files:  # an index rewritten to name a copied ego.mp4
            videos = sorted(p.relative_to(input_root).as_posix() for p in files if p.suffix.lower() in ('.mp4', '.mov', '.mkv'))
            raise ValueError(f"frame index {ref['path']}: video.file {video['file']!r} is not an input video "
                             f"({', '.join(videos)}); keep video.file as `video frames` wrote it (the path under the input "
                             "root), without copying or renaming the video")
        if files[source] != video["sha256"]:
            raise ValueError(f"frame index {ref['path']}: video sha256 differs from the input manifest")
        if sha256_file(source) != video["sha256"]:
            raise ValueError("source video hash mismatch")
        for row in index["frames"]:
            if sha256_file(path.parent / row["file"]) != row["sha256"]:
                raise ValueError("video frame hash mismatch")
            rows[(row["frame"], row["sha256"])] = {**row, "video_sha256": video["sha256"]}
    return rows


def frame_index(ctx, data):
    rows = source_frames(ctx, data)
    for row in nonempty(data, "frames"):
        found = rows.get((row["frame"], row["sha256"]))
        if found is None or found["t_s"] != row["t_s"]:
            raise ValueError("selected frame does not match video index")
    return rows


def cameras(ctx, data):
    frame_index(ctx, data)
    # one reader with compare_frames [N, "estimated"]: identity (sha256, t_s) comes from data["frames"] by frame_id
    result = load_estimates(file_ref(ctx, required(data, "cameras")), data["frames"])
    for row in data["frames"]:
        if result.get(row["frame"]) is None:
            raise Missing(f"missing recovered camera for frame {row['frame']}")
    return result


def _measured(ctx, item, target, key, measure, good, accepts):
    limit, unmeasured = None, None
    try:
        limit = ctx.th(item, key)
    except Unmeasured as exc:
        unmeasured = str(exc)
    except Missing as exc:
        return [V(item, target, "unknown", "model", measure=measure, reason=str(exc))]
    if measure.get("missing") or measure.get("invalid"):
        return [V(item, target, "unknown", "model", measure=measure, threshold=limit,
                  reason="incomplete visual evidence; available measurements retained")]
    if unmeasured:
        return [V(item, target, "pass" if good else "fail", "model", measure=measure, reason=unmeasured)]
    return [V(item, target, "pass" if good and accepts(limit) else "fail", "model",
              measure=measure, threshold=limit)]


def reprojection(observations, selected):
    """CAM-01 measure (the error is reported, never judged by size): per selected frame with
    observations its count, median and max px; overall median/max; the worst frames; selected frames without any."""
    by_frame = {}
    for row in observations:
        by_frame.setdefault(row["frame"], []).append(row["error_px"])
    per_frame = [dict(frame=f, observations=len(e), median_px=round(float(np.median(e)), 2), max_px=round(max(e), 2))
                 for f, e in sorted(by_frame.items())]
    errors = [row["error_px"] for row in observations]
    worst = sorted(per_frame, key=lambda r: -r["max_px"])[:3]
    summary = dict(points=len({row["point"] for row in observations}), observations=len(errors),
                   median_px=round(float(np.median(errors)), 2), max_px=round(max(errors), 2),
                   per_frame=per_frame, worst_frames=[r["frame"] for r in worst],
                   frames_without_observations=sorted(set(selected) - set(by_frame)))
    line = (f"reprojection (reported, not judged): median {summary['median_px']:.2f} px, max {summary['max_px']:.2f} px "
            f"over {len(errors)} observations of {summary['points']} points on {len(by_frame)}/{len(selected)} selected "
            "frames; worst frames " + ", ".join(f"{r['frame']} (max {r['max_px']:.2f}, median {r['median_px']:.2f} px)"
                                                for r in worst))
    line += "; improve the worst frames (more well-spread points, re-estimate) when these errors are large"
    return summary, line


def camera_check(ctx, data, item):
    if item == "CAM-02":
        frame_index(ctx, data)
        rows = nonempty(data, "scale")
        for i, row in enumerate(rows):
            if not isinstance(row, dict) or not isinstance(row.get("source"), str) or not row["source"]:
                raise SceneInputError(f"scale[{i}].source must name the scale cue")
        if len({r["source"] for r in rows}) < 2:
            raise Missing("need two independent scale sources (D15)")
        good = all(inferred(r) and required(r, "uncertainty_m") >= 0 for r in rows)
        good &= all(set(nonempty(r, "frames")) <= {f["frame"] for f in data["frames"]} for r in rows)
        errors = [abs(r["modeled_m"] / r["known_m"] - 1) * 100 for r in rows]
        key = "size_error_max_pct"
        measure = {"errors": errors, "sources": rows}
    else:
        cams = cameras(ctx, data)
        evidence = required(data, "camera_evidence")
        if not isinstance(evidence, dict) or not isinstance(evidence.get("source"), str) or not evidence["source"]:
            raise Missing("camera_evidence.source must name a trajectory event")
        good = inferred(evidence)
        source = evidence["source"]
        if not reuse.event(ctx, source):
            raise Missing("camera recovery trajectory source does not resolve")
        selected = {r["frame"] for r in data["frames"]}
        errors, observations = [], []
        for point in nonempty(data, "correspondences"):
            obs = nonempty(point, "observations")
            if len({o["frame"] for o in obs}) < 2:
                raise Missing("correspondence must span keyframes")
            for row in obs:
                if row["frame"] not in selected:
                    raise ValueError("correspondence does not reference a selected source frame")
                cam = cams[row["frame"]]
                uv, depth = project(cam.K, cam.c2w, [point["xyz"]])
                good &= bool(depth[0] > 0)
                error = float(np.linalg.norm(uv[0] - row["uv"]))
                errors.append(error)
                observations.append({**row, "point": point.get("point"), "error_px": error})
        good &= bool(np.isfinite(errors).all())
        summary, line = reprojection(observations, selected)
        measure = {"errors": errors, "observations": observations,
                   "used_frames": sorted({o["frame"] for o in observations}), **summary}
        # No threshold: the verdict judges the evidence (inferred camera evidence, points in front of the cameras,
        # finite errors), never the error size; `report` carries the numbers into the check summary and scorecard.
        return [dict(V(item, "scene", "pass" if good else "fail", "model", measure=measure), report=line)]
    good &= bool(np.isfinite(errors).all())
    return _measured(ctx, item, "scene", key, measure, good, lambda limit: max(errors) <= limit)


def iou(ctx, data, row, *, details=False):
    cam = cameras(ctx, data)[row["frame"]]
    if required(row, "camera_sha256") != data["cameras"]["sha256"] or required(row, "scene_sha256") != sha256_file(ctx.ws.scene_json):
        raise ValueError("comparison camera/scene identity mismatch")
    required(row, "state")
    mask_ref = required(row, "mask")
    if not inferred(mask_ref):
        raise ValueError("agent mask must be inferred")
    with Image.open(file_ref(ctx, mask_ref)) as image:
        mask = np.asarray(image.convert("L")) > 0
    segmentation = file_ref(ctx, required(row, "segmentation"))
    label = required(row, "label")
    with np.load(segmentation, allow_pickle=False) as archive:
        if "seg" not in archive:
            raise Missing("missing segmentation array seg")
        rendered = archive["seg"] == label
    if mask.shape != rendered.shape or mask.shape != (cam.height, cam.width):
        raise ValueError("mask/segmentation/camera dimensions differ")
    union = np.count_nonzero(mask | rendered)
    if not union:
        raise Missing("empty mask and silhouette")
    value = float(np.count_nonzero(mask & rendered) / union)
    if details:
        from ars.agent_workflows_verified.scene_tools.compare import compare_masks
        return {**compare_masks(mask, rendered), 'iou': value}
    return value


def visual_check(ctx, data, item, target):
    frame_index(ctx, data)
    selected = data["frames"]
    comparisons = required(data, "comparisons")
    values, measured, missing, invalid = [], [], [], []
    indexed = []
    for index, row in enumerate(comparisons):
        if not isinstance(row, dict):
            invalid.append({"comparison_index": index, "reason": "comparison must be an object"})
        elif any(key not in row or row[key] is None for key in ("frame", "object")):
            invalid.append({"comparison_index": index, "reason": "missing comparison frame/object"})
        else:
            indexed.append(row)
    for frame in selected:
        visible = required(frame, "visible")
        excluded = required(frame, "excluded")
        if not isinstance(excluded, dict):
            raise SceneInputError(f"frame {frame['frame']}.excluded must map object names to reasons")
        for obj in ctx.objects:
            if item == "VIS-01" and obj.name != target:
                continue
            identity = {"frame": frame["frame"], "object": obj.name}
            if obj.name not in visible:
                if not excluded.get(obj.name):
                    missing.append({**identity, "reason": "visibility not recorded"})
                continue
            matches = [r for r in indexed if r["frame"] == frame["frame"] and r["object"] == obj.name and "joint" not in r]
            if not matches:
                missing.append({**identity, "reason": "missing silhouette"})
            for row in matches:
                try:
                    metric = (iou(ctx, data, row, details=True) if replays(getattr(ctx.ws, "profile", None) or "video-task")
                              else {'iou': iou(ctx, data, row)})
                    value = metric['iou']
                except Missing as exc:
                    missing.append({**identity, "reason": str(exc)})
                except (ValueError, OSError, BadZipFile) as exc:
                    invalid.append({**identity, "reason": str(exc)})
                else:
                    values.append(value)
                    measured.append({**identity, **metric, "mask": row["mask"], "state": row["state"]})
    if not values and not missing and not invalid:
        missing.append({"reason": "no visible object comparisons"})
    measure = {"iou": values, "comparisons": measured, "missing": missing, "invalid": invalid,
               "held_out": [f["frame"] for f in selected if f.get("usage") == "held_out"]}
    # VIS-01 is a report (rubric v2): the measures go to the scorecard, never a verdict on them.
    incomplete = missing or invalid or not values
    return [dict(V(item, target, "unknown" if incomplete else "pass", "model", measure=measure,
                   reason="incomplete visual evidence; available measurements reported" if incomplete else None),
                 report_only=True)]


def silhouette_limit(ctx):
    """SIL.iou_min, or (None, why) while it is unmeasured (a null threshold: the IoUs are reported, not judged)."""
    try:
        return ctx.th("SIL", "iou_min"), None
    except Unmeasured as exc:
        return None, str(exc)


def _shape(ctx, visual):
    """VIS-08 from the VIS-01 measures: every visible object silhouette on the keyframes not used for fitting (the
    held_out ones; every keyframe when none is held out) meets SIL.iou_min."""
    measure = visual["measure"]
    if measure and measure.get("held_out"):
        kept = set(measure["held_out"])
        rows = [r for r in measure["comparisons"] if r["frame"] in kept]
        measure = dict(measure, iou=[r["iou"] for r in rows], comparisons=rows,
                       missing=[r for r in measure["missing"] if r.get("frame", next(iter(kept))) in kept],
                       invalid=[r for r in measure["invalid"] if r.get("frame", next(iter(kept))) in kept])
    limit, unmeasured = silhouette_limit(ctx)
    complete = bool(measure and measure["iou"] and not (measure["invalid"] or measure["missing"]))
    if unmeasured:
        verdict, reason = "n/a", f"unmeasured threshold: reported only ({unmeasured})"
    elif measure and any(value < limit for value in measure["iou"]):
        verdict, reason = "fail", None
    elif complete:
        verdict, reason = "pass", None
    else:
        verdict, reason = "unknown", visual["reason"] if not measure else "incomplete silhouette evidence"
    return V("VIS-08", visual["target"], verdict, "model", measure=measure, threshold=limit, reason=reason)


def inventory_check(ctx, item):
    """INV-01: every inventory object whose role is touched, driven or support is a scene object with the same id.
    INV-04: every inventory object whose physics lists `fixed` is a scene object with the same id."""
    from ars.agent_workflows_verified.flows.human2sim.checks.human import inventory_ids
    inventory = inventory_ids(ctx)
    names = {o.name for o in ctx.objects}
    if item == "INV-01":
        wanted = sorted(i for i, row in inventory.items() if row.get("role") in ("touched", "driven", "support"))
    else:
        def fixed(physics):
            if isinstance(physics, str):
                return physics == "fixed"
            if isinstance(physics, dict):
                return physics.get("fixed") is True or "fixed" in physics.values()
            return isinstance(physics, list) and "fixed" in physics
        wanted = sorted(i for i, row in inventory.items() if fixed(row.get("physics")))
    absent = [i for i in wanted if i not in names]
    measure = {"inventory_objects": len(wanted), "not_in_scene": absent[:20]}
    return [V(item, "scene", "fail" if absent else "pass", "model", measure=measure,
              reason=("inventory objects with no scene object of the same id: " + ", ".join(absent[:8])) if absent else None)]


def articulation_check(ctx, data, obj, joint, item):
    frame_index(ctx, data)
    target = f"{obj.name}/{joint['name']}"
    rows = nonempty((obj.sidecar or {}).get("openings", {}), joint["name"])
    frames = {f["frame"] for f in data["frames"]}
    good, values = True, []
    for row in rows:
        good &= inferred(row) and row["frame"] in frames
        good &= row["unit"] == ("rad" if joint["type"] == 3 else "m")
        if item == "ART-14":
            if not joint["limited"]:
                raise Missing("joint range is not bounded")
            good &= bool(np.isfinite(row["value"]) and joint["range"][0] <= row["value"] <= joint["range"][1])
            if row.get("kind") in ("rotate", "translate"):  # the recorded motion matches the joint type
                good &= (row["kind"] == "rotate") == (joint["type"] == 3)
            values.append(row["value"])
        else:
            matches = [c for c in nonempty(data, "comparisons") if isinstance(c, dict) and c.get("joint") == joint["name"]
                       and c["object"] == obj.name and c["frame"] == row["frame"]]
            if not matches:
                raise Missing(f"missing opening silhouette for {target} frame {row['frame']}")
            for comp in matches:
                state = required(comp, "state")
                value = required(state, target) if isinstance(state, dict) else required(comp, "value")
                good &= value == row["value"]
                values.append(iou(ctx, data, comp))
    limit = joint["range"]
    if item == "ART-13":
        limit, unmeasured = silhouette_limit(ctx)
        if unmeasured:
            return [V(item, target, "n/a", "model", measure=values, reason=f"unmeasured threshold: reported only ({unmeasured})")]
        good &= min(values) >= limit
    return [V(item, target, "pass" if good else "fail", "model", measure=values, threshold=limit)]


def run(ctx):
    started = time.monotonic()
    def check(item, target, fn):
        return guarded(item, target, "model", lambda: fn(evidence(ctx, "video")))
    verdicts = []
    for item in ("CAM-01", "CAM-02"):
        verdicts += check(item, "scene", lambda data, item=item: camera_check(ctx, data, item))
    for obj in ctx.objects:
        verdicts += check("VIS-01", obj.name, lambda data, obj=obj: visual_check(ctx, data, "VIS-01", obj.name))
        verdicts.append(_shape(ctx, verdicts[-1]))
        for item in ("ART-13", "ART-14"):
            def joints(data, obj=obj, item=item):
                from ars.agent_workflows_verified.checks.model import ObjectModel
                model = ObjectModel(obj)
                if not model.joints:
                    return [V(item, obj.name, "n/a", "model", reason="object has no articulated joints")]
                return [v for joint in model.joints for v in guarded(item, f"{obj.name}/{joint['name']}", "model",
                        lambda joint=joint: articulation_check(ctx, data, obj, joint, item))]
            verdicts += check(item, obj.name, joints)
    na = set(ctx.rubric.not_applicable(ctx.ws.profile)) if getattr(ctx, "rubric", None) is not None else set()
    listed = {item["id"] for item in getattr(ctx, "items", ())}
    for item in ("INV-01", "INV-04"):
        if item in listed and item not in na:
            verdicts += guarded(item, "scene", "model", lambda item=item: inventory_check(ctx, item))
    verdicts += coverage.check(ctx)
    verdicts += human.check(ctx, lambda: evidence(ctx, "video"))
    return write_module(ctx, "video", verdicts, {"evidence": "evidence/video.json"}, started), verdicts
