"""GEN-07, VIS-09, VIS-10, PHY-09 and the EFF effect items (checks/effects.py): the process log, the ray-traced look
comparison, the final render (refs/look.md) and the trial's run health.

PHY-09 (seal): the trial's run health rows graded by the runtime's health grader (ars.base.sim.health). Only a
non-finite state fails (the first step that had one); every other flag (penetration, speed, cloth stretch, overflow)
is the framework's bar and passes with a `report` line, as does the peak contact depth. Rubric threshold keys
(thresholds.json PHY-09) map to the grader's (HEALTH_KEYS); report-only keys never reach it.

log.md (scene root): "## Understanding" with the agent's text; per finished trial n, "## Trial n: <state>" holding the
driver line ("> driver: run <episode id>; ...") and the agent's text; "## Appearance <n>" per look round (compared,
differed, changed; the latest names what still differs).
evidence/final/final_render.json (ars.recon-final-render.v1, the agent's): renders [ars.recording-video.v1 summaries]
and comparisons [{frame, camera, still, side_by_side}], all paths scene-relative under evidence/final/.
evidence/final/video/final_video.json (ars.recon-final-video.v1, the driver's seal render, scene_tools/final_video.py):
the final video, one mp4 and summary per full-video camera (final_video.full_video_cameras), rendered with
final_video.SETTINGS.
VIS-10 (pre-trial and seal): comparison stills come from ray-traced render summaries, beside source frames. Replay frame IDs and cameras come
from the input cameras.json; a recorded camera is the designated camera recorded_camera_id(camera). VIS-09
(seal): the seal render covers exactly the overview and robot-mounted cameras with the fixed settings and size, at the
speed final_video.speed gives for the trial duration (file names video_name), renders the successful trial's samples
(T driver_trial.samples or T replay.samples) and a scene revision whose look equals this commit's (only
RECORD_CHANGES differ after it), as does every summary the comparisons use. The final videos' rendered frames (their
summaries' content_frames) and every comparison still (decoded) pass the image content limits
(base.contracts.render.image_content, thresholds VIS-09 content_*): no view mostly black, flat or uniform. Before the seal
stage renders, VIS-09 is unknown.
The driver publishes T `attempts` [{trial, episode_id, state, reason, driver_only?}]; a driver-only trial (a confirmation
replay) needs no agent entry. A final video whose every rendered frame is black (luma p99 0) is a renderer failure:
VIS-09 says so as a framework error, never the agent's. Items the profile marks n/a are not written.
"""
import hashlib
import json
import re
import subprocess
import time

from ars.agent_workflows_verified.scene_tools.video_cache import RECORD_CHANGES
from ars.agent_workflows_verified.scene_tools import final_video
from ars.agent_workflows_verified.checks.common import V, Missing, guarded, write_module
from ars.base.contracts.render import image_content
from ars.base.contracts.agent.recon_log import agent_text, build_log, sections
from ars.agent_workflows_verified.checks.video import evidence, file_ref, source_frames
from ars.agent_workflows_verified.driver.replay import replay_samples
from ars.base.records.samples import read_samples
from ars.agent_workflows_verified.scene_tools.workspace import git, load_json
from ars.agent_workflows_verified.profiles import replays

ITEMS = ("GEN-07", "VIS-09", "VIS-10")
FINAL = "evidence/final/"
RECORD = FINAL + "final_render.json"


def log_sections(ctx):
    path = ctx.ws.root / "log.md"
    if not path.is_file():
        return None
    return sections(path.read_text(encoding="utf-8", errors="replace"))


def trial_heading(found, number):
    return next((title for title in found if re.fullmatch(rf"Trial {number}(:.*)?", title)), None)


def task_inputs(ctx):
    try:
        return evidence(ctx, "task")
    except Missing:
        return {}


def check_log(ctx, minimum, trial):
    found, problems, depth = build_log(ctx.ws.root, ctx.commit, minimum, git)
    attempts = task_inputs(ctx).get("attempts")
    for row in attempts or []:
        if row.get("driver_only"):  # the driver ran it alone: its own line is the whole entry
            continue
        title = trial_heading(found, row["trial"])
        if title is None:
            problems.append(f"no ## Trial {row['trial']} entry")
            continue
        if not any(f"run {row.get('episode_id')};" in line for line in found[title][0]):
            problems.append(f"Trial {row['trial']}: driver line for run {row.get('episode_id')} missing")
        if not found[title][1]:
            problems.append(f"Trial {row['trial']}: missing agent entry")
        elif not agent_text(found, title, minimum):
            depth.append(f"Trial {row['trial']}: agent text shorter than {minimum} characters")
    rows = [V("GEN-07", "revision", "fail" if problems else "pass", "model", threshold={"entry_chars_min": minimum},
              measure={"problems": problems[:10], "trials": len(attempts or [])}, evidence="log.md")]
    if depth:
        rows.append(dict(V("GEN-07", "revision/entry depth", "fail", "model", measure=depth,
                           threshold={"entry_chars_min": minimum}, evidence="log.md"), report_only=True))
    return rows


def committed(ctx, relative, problems, what):
    """A file under evidence/final/ committed at this revision; None (with a problem) otherwise."""
    if not isinstance(relative, str) or not relative.startswith(FINAL) or ".." in relative.split("/"):
        problems.append(f"{what} {relative!r} is not a path under {FINAL}")
        return None
    path = ctx.ws.root / relative
    if not path.is_file():
        problems.append(f"{what} {relative} is missing")
        return None
    return path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def final_record(ctx):
    path = ctx.ws.root / RECORD
    if not path.is_file():
        return None
    data = load_json(path)
    if not isinstance(data, dict) or data.get("schema") != "ars.recon-final-render.v1":
        raise ValueError(f"{RECORD} schema must be ars.recon-final-render.v1")
    return data


def trial_samples(ctx):
    data = task_inputs(ctx)
    ref = (data.get("driver_trial") or {}).get("samples") or (data.get("replay") or {}).get("samples") or {}
    return ref.get("sha256")


def render_summaries(ctx, record, problems):
    """[(path, summary)] of the committed ray-traced ars.recording-video.v1 summaries the record lists."""
    from ars.base.contracts.render.optical import ray_traced
    rows = []
    for relative in record.get("renders") or []:
        path = committed(ctx, relative, problems, "render summary")
        if path is None:
            continue
        summary = load_json(path)
        if not isinstance(summary, dict) or summary.get("schema") != "ars.recording-video.v1":
            problems.append(f"{relative}: not an ars.recording-video.v1 summary")
        elif not ray_traced(summary.get("renderer")):
            problems.append(f"{relative}: renderer {summary.get('renderer')!r} is not ray-traced")
        else:
            rows.append((relative, summary))
    if not rows:
        problems.append("no ray-traced render summaries")
    return rows


def changed_since(ctx, commit):
    """Paths changed between the rendered scene commit and this one that a render shows; None if unknown."""
    if not isinstance(commit, str) or not commit:
        return None
    try:
        names = git(ctx.ws.root, "diff", "--name-only", commit, ctx.commit, "--").splitlines()
    except Exception:  # an unknown or foreign commit
        return None
    return [name for name in names if name and not RECORD_CHANGES.fullmatch(name)]


def content_limits(ctx):
    return {key: ctx.th("VIS-09", "content_" + key) for key in image_content.LIMITS}


def still_problem(path, relative, view, limits, content=None):
    """Why a committed still is uninformative, or None. ``content``: the render summary's measures of this still
    (they leave the default stage floor out, which the PNG alone cannot), else the PNG is measured."""
    import numpy as np
    from PIL import Image
    if content is None:
        with Image.open(path) as image:
            content = image_content.stats(np.asarray(image.convert("RGB")))
    why = image_content.problem(content, limits)
    return None if why is None else f"{view} still {relative} is {why}; {image_content.ADVICE}"


def look_problem(ctx, relative, summary):
    """Why a render summary does not show this commit's look, or None."""
    changed = changed_since(ctx, (summary.get("provenance") or {}).get("commit"))
    if changed is None:
        return f"{relative}: no scene commit of this repository in provenance"
    return f"{relative}: rendered before look changes in {changed[:3]}" if changed else None


def seal_videos(ctx, expected, problems):
    """[(path, summary)] of the seal render's per-camera videos (final_video.RECORD); None before the seal renders."""
    path = ctx.ws.root / final_video.RECORD
    if not path.is_file():
        return None
    record = load_json(path)
    if not isinstance(record, dict) or record.get("schema") != final_video.SCHEMA:
        problems.append(f"{final_video.RECORD} schema must be {final_video.SCHEMA}")
        return []
    full = final_video.full_video_cameras(ctx.scene, ctx.ws.root)
    if any(width is None for _, width, _ in full):
        command, env = ctx.ws.ars_command()
        probe = ("import json,sys; from pathlib import Path; from ars.base.project.loading import load_project; "
                 "from ars.agent_workflows_verified.scene_tools.final_video import full_video_cameras; "
                 "p=Path(sys.argv[1]); print(json.dumps(full_video_cameras(json.loads(p.read_bytes()), p.parent, load_project)))")
        output = subprocess.check_output([command[0], '-B', '-c', probe, str(ctx.ws.scene_json)], text=True, env=env)
        full = json.loads(output)
    problems.extend(final_video.input_problems(record, full, expected))
    if partial := final_video.incomplete_text(record):
        problems.append(f"seal render: {partial}")
    lapse = record.get("speed")
    rows = []
    for row in record.get("videos") or []:
        video = committed(ctx, final_video.DIR + str(row.get("video")), problems, "seal video")
        summary_path = committed(ctx, final_video.DIR + str(row.get("summary")), problems, "seal video summary")
        if video is None or summary_path is None:
            continue
        summary = load_json(summary_path)
        relative = final_video.DIR + row["summary"]
        if (summary.get("video_sha256") != sha256(video) or summary.get("renderer") != record.get("renderer")
                or summary.get("speed") != lapse):
            problems.append(f"{relative}: does not describe {row['video']} rendered with {record.get('renderer')} at x{lapse}")
        elif why := look_problem(ctx, relative, summary):
            problems.append(why + "; the seal stage renders again")
        else:
            rows.append((relative, summary))
    return rows


def check_render(ctx, record, limits):
    """VIS-09: the seal render (final_video.RECORD) and the comparison stills of ``record`` (final_render.json)."""
    problems = []
    expected = trial_samples(ctx)
    if expected is None:
        problems.append("the trial samples hash is not published in the check-run inputs")
    finals = seal_videos(ctx, expected, problems)
    if finals is None:
        return [V("VIS-09", "scene", "unknown", "ars", reason=f"no {final_video.RECORD} yet: the seal stage renders "
                  "the final video of the successful trial")]
    listed = []  # the comparisons' summaries; a record without any is VIS-10's fail
    renders = render_summaries(ctx, record, listed) if record is not None else []
    problems += [text for text in listed if text != "no ray-traced render summaries"]
    for relative, summary in renders:
        if why := look_problem(ctx, relative, summary):
            problems.append(why + "; render again")
        if summary.get("samples_sha256") not in (None, expected):
            problems.append(f"{relative}: rendered samples are not the successful trial's samples")
    # Only black frames (luma p99 0) in every view of the final video: the renderer failed, not the agent's lighting.
    blank = bool(finals) and all(black(s.get("content_frames")) for _, s in finals)
    for relative, summary in finals:
        if not isinstance(summary.get("content_frames"), dict):
            problems.append(f"{relative}: no image content measures (content_frames); render again")
        elif not blank:
            problems += [f"{relative}: {text}" for text in image_content.judge(summary["content_frames"], (), limits)[1]]
    stills = {(row.get("view"), row.get("sha256")): row.get("content") for _, s in renders for row in s.get("stills") or []}
    for i, row in enumerate((record or {}).get("comparisons") or []):
        still = committed(ctx, row.get("still"), problems, f"comparisons[{i}].still")
        if still is not None and (row.get("camera"), sha256(still)) not in stills:
            problems.append(f"comparisons[{i}].still is not a {row.get('camera')} still of a render summary")
        elif still is not None and not blank and (why := still_problem(still, row["still"], row.get("camera"), limits,
                                                                       stills.get((row.get("camera"), sha256(still))))):
            problems.append(why)
    content = {relative: {view: row["fraction"] for view, row in image_content.judge(s["content_frames"], (), limits)[0].items()}
               for relative, s in finals if isinstance(s.get("content_frames"), dict)}
    row = V("VIS-09", "scene", "fail" if problems else "pass", "ars", threshold={"content": limits},
            measure={"problems": sorted(set(problems))[:10],
                     "renderers": sorted({s.get("renderer") for _, s in renders + finals}),
                     "uninformative_fraction": content}, evidence=final_video.RECORD)
    if blank and not problems:  # a framework diagnostic (checks/common.py framework_error), never the agent's fail
        row = dict(row, verdict="fail", framework_error=True,
                   reason="renderer failed: every rendered frame of the final video is black (luma p99 0 in every view)")
    return [row]


def black(frames):
    """Whether rendered content measures ({view: [[time_s, p99, foreground], ...]}) show only black frames."""
    return (isinstance(frames, dict) and bool(frames)
            and all(rows and all(row[1] == 0 for row in rows) for rows in frames.values()))


def check_alignment(ctx, record, minimum, chars):
    if record is None:
        return [V("VIS-10", "scene", "fail", "model", reason=f"missing {RECORD} comparisons: render designated "
                  "cameras with ars_recording_render (no samples) and compare with source frames")]
    problems = []
    rows = record.get("comparisons") or []
    distinct = len({row["frame"] for row in rows if row.get("frame") is not None})
    if distinct < minimum:
        problems.append(f"{distinct} distinct comparison frames; at least {minimum}")
    stills = {(row.get("view"), row.get("sha256")) for _, s in render_summaries(ctx, record, problems)
              for row in s.get("stills") or []}
    cameras = {c.get("id") for c in (ctx.scene.get("camera_rig") or {}).get("cameras") or []}
    video = ctx.ws.root / "evidence" / "video.json"
    replay = replays(getattr(ctx.ws, "profile", None))
    if replay:
        from ars.base.contracts.render.camera import recorded_camera_id
        frames = {row["frame"]: recorded_camera_id(row["camera"]) for row in source_frames(ctx, {}).values()}
    else:
        frames = {f.get("frame") for f in load_json(video).get("frames") or []} if video.is_file() else None
    for i, row in enumerate(rows):
        if row.get("camera") not in cameras:
            problems.append(f"comparisons[{i}].camera {row.get('camera')!r} is not a designated camera")
        if row.get("frame") is None or (frames is not None and row.get("frame") not in frames):
            problems.append(f"comparisons[{i}].frame {row.get('frame')!r} is not a reference frame")
        elif replay and row.get("camera") != frames[row["frame"]]:
            problems.append(f"comparisons[{i}].frame {row['frame']} belongs to camera {frames[row['frame']]!r}")
        still = committed(ctx, row.get("still"), problems, f"comparisons[{i}].still")
        if still is not None and (row.get("camera"), sha256(still)) not in stills:
            problems.append(f"comparisons[{i}].still is not a {row.get('camera')} still of a ray-traced render")
        committed(ctx, row.get("side_by_side"), problems, f"comparisons[{i}].side_by_side")
    found = log_sections(ctx) or {}
    depth = []
    if not any(re.fullmatch(r"Appearance( \d+)?(:.*)?", title) and agent_text(found, title, chars) for title in found):
        depth.append("log.md has no ## Appearance entry naming what was compared and what still differs")
    result = [V("VIS-10", "scene", "fail" if problems else "pass", "model", threshold={"comparisons_min": minimum},
              measure={"problems": sorted(set(problems))[:10], "comparisons": len(rows)}, evidence=RECORD)]
    depth += [f"frame {row.get('frame')}: {row['appearance_difference']}" for row in rows if row.get("appearance_difference")]
    if depth:
        result.append(dict(V("VIS-10", "scene/appearance", "fail", "model", reason="; ".join(depth)), report_only=True))
    return result


def trial_states(ctx):
    path = ctx.run_dir / 'inputs/task.json'
    data = load_json(path) if path.is_file() else {}
    states = []
    if data.get('replay', {}).get('report'):
        report_path = file_ref(ctx, data['replay']['report'])
        states = [s['state'] for s in replay_samples(report_path)]
    elif data.get('driver_trial'):
        states = read_samples(file_ref(ctx, data['driver_trial']['samples']))
    return states


# Rubric PHY-09 threshold key -> the health grader's (ars.base.sim.health.Thresholds) where the names differ; keys in
# REPORT_KEYS are the checker's own report limits and never reach the grader.
HEALTH_KEYS = {'penetration_flag_m': 'penetration_fail_m', 'speed_flag_mps': 'speed_fail_mps',
               'cloth_stretch_flag': 'cloth_stretch_fail'}
REPORT_KEYS = frozenset({'peak_penetration_report_m'})


def _run_health(ctx):
    states = trial_states(ctx)
    rows = [s.get('run_health') for s in states]
    if not any(r is not None for r in rows):
        return [V('PHY-09', 'scene', 'unknown', "ars", reason='trial states carry no run_health rows')]
    thresholds = {k: ctx.th('PHY-09', k) for k in ctx.thresholds['PHY-09']}
    grader = {HEALTH_KEYS.get(k, k): v for k, v in thresholds.items() if k not in REPORT_KEYS}
    command, env = ctx.ws.ars_command()
    command[-1] = 'ars.world.physics.core.execution.health'
    result = subprocess.run(command, input=json.dumps(dict(rows=rows, thresholds=grader)),
                            capture_output=True, text=True, env=env, check=True)
    report = json.loads(result.stdout)
    severity, flags, first = report['severity'], report['flags'], report['first_failure']
    if first is not None and 'joint' in first:
        joints = {i: name for s in states for robot in s.get('model_robots', []) for name, i in robot['coordinates'].items()}
        first['joint'] = joints.get(first['joint'], first['joint'])
    measures = report['measures']
    if not report['samples']:
        return [V('PHY-09', 'scene', 'unknown', "ars", reason='trial states carry no run_health rows')]
    if 'NONFINITE' in flags:  # the scene's: a non-finite state (EFF-01 names the body)
        step = (first or {}).get('step')
        return [V('PHY-09', 'scene', 'fail', "ars", measure=measures, threshold=thresholds,
                  reason=f'non-finite state from step {step}; {severity}: {flags}; first {first}')]
    notes = [] if severity == 'OK' else [f'{severity}: {flags}; first {first} (framework bar, not judged)']
    depth = measures.get('max_contact_depth_m')
    if depth is not None:
        notes.append(f"peak contact depth {depth:.4f} m" + (
            f" (above {thresholds['peak_penetration_report_m']} m)" if depth > thresholds['peak_penetration_report_m'] else ''))
    row = V('PHY-09', 'scene', 'pass', "ars", measure=measures, threshold=thresholds)
    return [dict(row, report='; '.join(notes)) if notes else row]


def package(ctx):
    """GEN-06 (seal): package_errors over the committed files, the scan seal repeats."""
    from ars.base.contracts.scene.repo import PACKAGE_RULE, package_errors
    files = git(ctx.ws.root, "ls-files", "-z").split("\0")
    try:
        errors = package_errors(ctx.ws.root, ctx.scene, filter(None, files))
    except (ValueError, OSError) as exc:
        errors = [str(exc)]
    return [V("GEN-06", "revision/package", "fail" if errors else "pass", "model", measure=errors,
              reason=PACKAGE_RULE if errors else None)]


def _trial_skipped(ctx):
    """Reason string when the trial stage did not run (published by seal.publish_trial), else None."""
    return (task_inputs(ctx).get("stage_skipped") or {}).get("trial")


def check_stills_render(ctx, record, limits):
    """VIS-09 when no trial ran (scene-only seal): validate committed settled static renders under evidence/final/stills/."""
    from ars.agent_workflows_verified.scene_tools import final_stills
    path = ctx.ws.root / final_stills.RECORD
    if not path.is_file():
        return [V("VIS-09", "scene", "unknown", "ars",
                  reason="the seal stage has not rendered the scene-mode final stills yet (evidence/final/stills/)")]
    try:
        stills_rec = load_json(path)
    except ValueError as exc:
        return [V("VIS-09", "scene", "fail", "ars", reason=f"unreadable {final_stills.RECORD}: {exc}")]
    problems = []
    if stills_rec.get("schema") != final_stills.SCHEMA:
        problems.append(f"bad schema {stills_rec.get('schema')!r}")
    if not stills_rec.get("ray_traced"):
        problems.append(f"renderer {stills_rec.get('renderer')!r} is not ray traced")
    stills = stills_rec.get("stills") or []
    if not stills:
        problems.append("no rendered stills listed")
    folder = ctx.ws.root / final_stills.DIR
    for row in stills:
        name = row.get("still")
        if not name or not (folder / name).is_file():
            problems.append(f"missing still {name!r}")
            continue
        content = row.get("content") or {}
        if content.get("p99", 1.0) <= 0.01:
            problems.append(f"view {row.get('view')}: image is black (p99={content.get('p99')})")
    sheet = (stills_rec.get("contact_sheet") or {}).get("file")
    if not sheet or not (folder / sheet).is_file():
        problems.append("missing contact_sheet.png")
    for row in stills_rec.get("side_by_side") or []:
        name = row.get("side_by_side")
        if not name or not (folder / name).is_file():
            problems.append(f"missing side-by-side {name!r}")
    measure = {
        "renderer": stills_rec.get("renderer"),
        "profile": stills_rec.get("profile"),
        "stills": len(stills),
        "side_by_side": len(stills_rec.get("side_by_side") or []),
        "contact_sheet": sheet,
        "problems": problems[:10],
    }
    return [V("VIS-09", "scene", "fail" if problems else "pass", "ars",
              measure=measure, reason="; ".join(problems[:5]) if problems else None)]


def run(ctx):
    started = time.monotonic()
    listed = {item["id"] for item in ctx.items}
    na = ctx.rubric.not_applicable(ctx.ws.profile)
    from ars.agent_workflows_verified import profiles
    trial = profiles.load(ctx.ws.profile)["trial"]
    skipped_trial = _trial_skipped(ctx)
    verdicts = []
    if "GEN-07" in listed and "GEN-07" not in na:
        verdicts += guarded("GEN-07", "revision", "model", lambda: check_log(ctx, ctx.th("GEN-07", "entry_chars_min"), trial))
    if getattr(ctx, "phase", "all") == "all":
        # A crash here is GEN-06 unknown; GEN-07/VIS-09/VIS-10 below still get their verdicts.
        verdicts += guarded("GEN-06", "revision/package", "model", lambda: package(ctx))
        from ars.agent_workflows_verified.checks.static import inventory, task_collisions
        if "static" not in ctx.modules:
            verdicts += guarded("GEN-06", "revision", "model", lambda: inventory(ctx))
        verdicts += guarded("COL-01", "scene", "model", lambda: task_collisions(ctx))
        if "PHY-09" in listed and "PHY-09" not in na:
            if skipped_trial:
                verdicts.append(V("PHY-09", "scene", "n/a", "ars", reason=skipped_trial))
            else:
                verdicts += guarded("PHY-09", "scene", "ars", lambda: _run_health(ctx))
        from ars.agent_workflows_verified.checks import effects
        verdicts += effects.run(ctx, listed - set(na), skipped_trial)
    record = None
    try:
        record = final_record(ctx)
    except ValueError as exc:
        verdicts += [V(item, "scene", "fail", "ars", reason=str(exc)) for item in ("VIS-09", "VIS-10")
                     if item in listed and item not in na]
        return write_module(ctx, "final", verdicts, {}, started), verdicts
    if "VIS-09" in listed and "VIS-09" not in na:
        if trial == "none" or skipped_trial:
            verdicts += guarded("VIS-09", "scene", "ars", lambda: check_stills_render(ctx, record, content_limits(ctx)))
        else:
            verdicts += guarded("VIS-09", "scene", "ars", lambda: check_render(ctx, record, content_limits(ctx)))
    if "VIS-10" in listed and "VIS-10" not in na:
        verdicts += guarded("VIS-10", "scene", "model", lambda: check_alignment(
            ctx, record, ctx.th("VIS-10", "comparisons_min"), ctx.th("GEN-07", "entry_chars_min")))
    details = {"record": record, "log_sections": sorted(log_sections(ctx) or {})}
    return write_module(ctx, "final", verdicts, details, started), verdicts
