"""Scene-mode final static renders (rubric VIS-09 in scene mode): the driver renders them at seal time of the
settled scene with final-quality ray tracing (OVRTX reference when available, else Nyx, recording which).

Deliverables committed under ``evidence/final/stills/`` (and copied into ``seal/renders/``):
- one settled PNG still per designated camera and per video viewpoint (estimated cameras from ``evidence/video.json``);
- one side-by-side JPEG pairing each view that has a matching source video frame beside that frame;
- one contact sheet PNG (``contact_sheet.png``) showing all rendered views in one image;
- ``final_stills.json`` (``ars.recon-final-stills.v1``) recording renderer/profile/choice/fallback, settle metadata,
  stills, side-by-side pairs, contact sheet, and the ``ars.recording-video.v1`` render summary.

agent_workflows may not import runtime or world renderers: the CLI entry point (``ars.front.cli.main``) injects
``render_recording``, ``load_project``, ``compile_scene``, and ``host_choice``.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from ars.agent_workflows_verified.scene_tools import final_video

SCHEMA = 'ars.recon-final-stills.v1'
DIR = 'evidence/final/stills/'  # scene-relative home of the scene-mode seal render
RECORD = DIR + 'final_stills.json'
SUMMARY = 'render_summary.json'
CONTACT_SHEET = 'contact_sheet.png'
SETTLE_S = 1.0  # settle duration before capturing the static renders
SIZE = [960, 720]  # box every still fits into keeping its aspect
PAIR_HEIGHT = 540  # px per side-by-side panel
CELL_SIZE = (640, 480)  # px per contact-sheet cell
MAX_VIDEO_VIEWPOINTS = 8  # cap extra video viewpoints so rendering and contact sheet stay crisp
VIDEO_SUFFIXES = ('.mp4', '.mov', '.mkv')


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _git(cwd, *args):
    from ars.base.contracts.scene.repo import git_command
    return subprocess.run([*git_command(cwd, '-c', 'core.autocrlf=false', '-c', 'core.safecrlf=false'), *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def _profile_settings(name):
    base = final_video.profile_settings(name)
    return dict(renderers=base['renderers'], options=dict(base['options']), size=list(SIZE))


def _evenly_spaced(items, limit):
    if len(items) <= limit:
        return list(items)
    if limit <= 1:
        return [items[0]]
    step = (len(items) - 1) / (limit - 1)
    chosen = []
    for i in range(limit):
        item = items[round(i * step)]
        if item not in chosen:
            chosen.append(item)
    return chosen


def _video_viewpoints(scene_root, designated_from_frames, max_views=MAX_VIDEO_VIEWPOINTS):
    """Build render-only pinhole camera rows for video viewpoints recorded in evidence/video.json `cameras`.
    Returns (extra_cameras, frame_by_view) excluding frames already covered by a designated camera's from_frame."""
    from scipy.spatial.transform import Rotation
    from ars.base.contracts.render.camera import Camera
    from ars.base.contracts.render.camera_estimates import read_estimates
    from ars.base.contracts.scene.repo import resolve_reference
    scene_root = Path(scene_root)
    video_path = scene_root / 'evidence' / 'video.json'
    if not video_path.is_file():
        return [], {}
    try:
        evidence = json.loads(video_path.read_text(encoding='utf-8'))
        ref = evidence.get('cameras')
        path = resolve_reference(scene_root, ref['path']) if isinstance(ref, dict) and isinstance(ref.get('path'), str) else None
        rows = read_estimates(path, evidence.get('frames') or ()) if path and path.is_file() else {}
    except (OSError, ValueError, TypeError, KeyError):
        return [], {}
    candidates = sorted(n for n in rows if n not in designated_from_frames)
    selected = _evenly_spaced(candidates, max_views)
    extra, frame_by_view = [], {}
    for number in selected:
        row = rows[number]
        try:
            k, pose = np.asarray(row['K']), np.asarray(row['c2w'])
            scale = min(1., 2048 / max(row['width'], row['height']))
            q = Rotation.from_matrix(pose[:3, :3]).as_quat()
            cam_id = f'video_frame_{number}'
            camera = dict(
                id=cam_id, model='pinhole',
                width=max(1, round(row['width'] * scale)),
                height=max(1, round(row['height'] * scale)),
                intrinsics={key: float(k[i, j] * scale) for key, (i, j) in
                            dict(fx=(0, 0), fy=(1, 1), cx=(0, 2), cy=(1, 2)).items()},
                mount=dict(kind='world', position=[float(x) for x in pose[:3, 3]],
                           quaternion=[float(x) for x in q / np.linalg.norm(q)]),
            )
            Camera.from_dict(camera)
        except (KeyError, TypeError, ValueError):
            continue
        extra.append(camera)
        frame_by_view[cam_id] = int(number)
    return extra, frame_by_view


def _designated_from_frames(scene_root):
    """{camera_id: frame_number} from evidence/video.json embodiment.cameras."""
    video_path = Path(scene_root) / 'evidence' / 'video.json'
    if not video_path.is_file():
        return {}
    try:
        rows = (json.loads(video_path.read_text(encoding='utf-8')).get('embodiment') or {}).get('cameras') or []
    except (OSError, ValueError, TypeError):
        return {}
    out = {}
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get('id'), str) and isinstance(row.get('from_frame'), int):
            out[row['id']] = row['from_frame']
    return out


def _source_video(scene_root, inputs_dir=None):
    """Locate the single source video from inputs_dir or .recon/workspace.json; None when absent."""
    roots = []
    if inputs_dir is not None:
        roots.append(Path(inputs_dir))
    ws_path = Path(scene_root) / '.recon' / 'workspace.json'
    if ws_path.is_file():
        try:
            inp = (json.loads(ws_path.read_text(encoding='utf-8')).get('inputs') or {}).get('root')
            if inp:
                roots.append(Path(inp))
        except (OSError, ValueError, TypeError):
            pass
    for root in roots:
        if not root.is_dir():
            continue
        videos = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES)
        if videos:
            return videos[0]
    return None


def _extracted_frames(scene_root):
    """{frame_number: (t_s, path)} from extracted video frame indexes (.recon/video/*/index.json)."""
    scene_root = Path(scene_root)
    out = {}
    for index in sorted((scene_root / '.recon' / 'video').glob('*/index.json')):
        try:
            data = json.loads(index.read_text(encoding='utf-8'))
            for row in data.get('frames') or []:
                num = row.get('frame')
                fpath = index.parent / row['file']
                if isinstance(num, int) and fpath.is_file():
                    out[num] = (float(row.get('t_s', 0.0)), fpath)
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return out


def _load_source_frames(scene_root, numbers, inputs_dir=None):
    """{number: (t_s, PIL RGB Image)} from extracted frames first, then decoded from the source video."""
    from PIL import Image
    wanted = sorted({int(n) for n in numbers if n is not None})
    if not wanted:
        return {}
    out = {}
    extracted = _extracted_frames(scene_root)
    for num in wanted:
        if num in extracted:
            t_s, fpath = extracted[num]
            try:
                with Image.open(fpath) as img:
                    out[num] = (t_s, img.convert('RGB'))
            except OSError:
                pass
    missing = set(wanted) - set(out)
    if not missing:
        return out
    video = _source_video(scene_root, inputs_dir)
    if video is None:
        return out
    try:
        import av
        origin = None
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            for idx, frame in enumerate(container.decode(stream)):
                t = float(frame.pts * frame.time_base) if frame.pts is not None and frame.time_base else 0.0
                if origin is None:
                    origin = t
                if idx in missing:
                    out[idx] = (t - origin, frame.to_image().convert('RGB'))
                    missing.discard(idx)
                    if not missing:
                        break
    except Exception:  # noqa: BLE001 - missing source frames stay omitted; callers record what matched
        pass
    return out


def _label_bar(image, text, bar_h=28):
    from PIL import Image, ImageDraw
    canvas = Image.new('RGB', (image.width, image.height + bar_h), (24, 24, 24))
    canvas.paste(image, (0, bar_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), text, fill=(235, 235, 235))
    return canvas


def beside_image(source, rendered, left_label, right_label, height=PAIR_HEIGHT):
    """Side-by-side PIL RGB image (source left, rendered right) scaled to `height` with header labels."""
    from PIL import Image

    def fit(img):
        w = max(1, round(img.width * height / img.height))
        return img.resize((w, height), Image.Resampling.LANCZOS)

    left = _label_bar(fit(source), left_label)
    right = _label_bar(fit(rendered), right_label)
    gap = 6
    out = Image.new('RGB', (left.width + gap + right.width, max(left.height, right.height)), (16, 16, 16))
    out.paste(left, (0, 0))
    out.paste(right, (left.width + gap, 0))
    return out


def build_contact_sheet(entries, header, out_path, cell_size=CELL_SIZE):
    """Compose one contact-sheet PNG containing every rendered view in a clean labeled grid."""
    from PIL import Image, ImageDraw
    cell_w, cell_h = cell_size
    bar_h, pad, top_h = 26, 10, 36
    cols = 1 if len(entries) == 1 else 2 if len(entries) <= 4 else 3
    rows = math.ceil(len(entries) / cols)
    total_w = pad + cols * (cell_w + pad)
    total_h = top_h + pad + rows * (cell_h + bar_h + pad)
    sheet = Image.new('RGB', (total_w, total_h), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 10), header, fill=(240, 240, 240))
    for idx, (label, path) in enumerate(entries):
        r, c = divmod(idx, cols)
        x = pad + c * (cell_w + pad)
        y = top_h + pad + r * (cell_h + bar_h + pad)
        draw.rectangle([x, y, x + cell_w, y + bar_h + cell_h], fill=(32, 32, 32))
        draw.text((x + 6, y + 6), label, fill=(230, 230, 230))
        with Image.open(path) as img:
            rgb = img.convert('RGB')
            scale = min(cell_w / rgb.width, cell_h / rgb.height)
            nw, nh = max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))
            resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
            sheet.paste(resized, (x + (cell_w - nw) // 2, y + bar_h + (cell_h - nh) // 2))
    sheet.save(out_path, format='PNG')
    return [sheet.width, sheet.height]


def settle_scene(scene_json, samples_out, *, load_project, compile_scene, describe_articulations, device='cuda:0', cache=None, settle_s=SETTLE_S):
    """Compile the scene, step for `settle_s` seconds, write a 1-sample settled snapshot, and return (settle_s, finite)."""
    from ars.base.records.samples import write_samples
    config, _ = load_project(scene_json)
    execution = compile_scene(config, device=device, use_cuda_graph=False, cache=cache, warmup=False)
    try:
        hz = float(getattr(config, 'control_hz', 60.0) or 60.0)
        steps = max(0, round(float(settle_s) * hz))
        if steps > 0:
            execution.step(steps)
        snap = execution.snapshot()
        snap['articulations'] = describe_articulations(execution)
    finally:
        execution.close()
    finite = bool(np.all(np.isfinite(np.asarray(snap['body_q'], dtype=np.float64))))
    if finite and 'particle_q' in snap and snap['particle_q'] is not None:
        finite = bool(np.all(np.isfinite(np.asarray(snap['particle_q'], dtype=np.float64))))
    write_samples(samples_out, [snap])
    return float(settle_s), finite


def _merge_summaries(raw, view_ids):
    """Combine render_recording's per-view summaries ({view: summary}) into one summary dict."""
    if isinstance(raw, dict) and 'stills' in raw:
        return raw
    per_view = [raw[v] for v in view_ids if isinstance(raw, dict) and v in raw]
    if not per_view:
        raise RuntimeError('render_recording returned no view summaries')
    merged = dict(per_view[0])
    merged['cameras'] = list(view_ids)
    merged['stills'] = [row for item in per_view for row in (item.get('stills') or [])]
    warnings, problems = [], []
    for item in per_view:
        for w in item.get('warnings') or ():
            if w not in warnings:
                warnings.append(w)
        for p in item.get('problems') or ():
            if p not in problems:
                problems.append(p)
    merged['warnings'] = warnings
    merged['problems'] = problems
    merged['status'] = 'FAIL' if problems else 'PASS'
    return merged


def _blank_views(stills):
    """View ids whose rendered still is missing or effectively black (p99 <= 0.01)."""
    bad = []
    for row in stills:
        path = row.get('path')
        content = row.get('content') or {}
        if not path or not Path(path).is_file() or float(content.get('p99', 1.0)) <= 0.01:
            bad.append(row.get('view', '?'))
    return bad


PART_COMMAND = ('-B', '-m', 'ars', 'render-stills', '--part')
ATTEMPT_TIMEOUT_S = 120  # bound non-final attempts (e.g. OVRTX hangs) so fallback to Nyx runs promptly


def child_command():
    """Subprocess command for isolated renderer attempts: ``ars render-stills --part``."""
    return (sys.executable, *(('-I',) if sys.flags.isolated else ()), *PART_COMMAND)


def render_part(spec_path, *, render_recording):
    """Child side of _run_attempt: run render_recording for one renderer attempt and write <spec>.result."""
    spec_path = Path(spec_path)
    result_path = Path(str(spec_path) + '.result')
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    try:
        raw = render_recording(
            Path(spec['samples']) if spec.get('samples') else None,
            {k: Path(v) for k, v in spec['out_map'].items()},
            scene=Path(spec['scene']),
            scene_commit=spec.get('scene_commit'),
            renderer=spec['renderer'],
            options=spec.get('options'),
            stills=[0.0],
            video=False,
            cameras=spec['cameras'],
            extra_cameras=spec.get('extra_cameras') or None,
            size=tuple(spec['size']),
            device=spec['device'],
            cache=Path(spec['cache']) if spec.get('cache') else None,
            overlay=False,
            heights=spec.get('heights'),
        )
    except Exception as error:  # noqa: BLE001 - reported back to parent for fallback
        result_path.write_text(json.dumps(dict(kind='error', error=f'{type(error).__name__}: {error}'[:1000])),
                               encoding='utf-8')
        return 1
    result_path.write_text(json.dumps(dict(kind='ok', summary=raw)), encoding='utf-8')
    return 0


def _run_attempt(render_recording, part_command, attempt_dir, *, samples_path, render_out, scene_json, commit,
                 renderer, options, view_ids, extra_cameras, size, device, cache, heights, timeout_s):
    """Run one render_recording attempt in-process or in an isolated child process with an optional timeout."""
    if part_command is None:
        return render_recording(
            samples_path, render_out, scene=scene_json, scene_commit=commit, renderer=renderer,
            options=options, stills=[0.0], video=False, cameras=view_ids,
            extra_cameras=extra_cameras or None, size=size, device=device,
            cache=cache, overlay=False, heights=heights)
    attempt_dir.mkdir(parents=True, exist_ok=True)
    spec_path = attempt_dir / 'attempt-spec.json'
    result_path = Path(str(spec_path) + '.result')
    spec = dict(
        samples=str(samples_path) if samples_path is not None else None,
        out_map={k: str(v) for k, v in render_out.items()},
        scene=str(scene_json),
        scene_commit=commit,
        renderer=renderer,
        options=options,
        cameras=list(view_ids),
        extra_cameras=list(extra_cameras) if extra_cameras else None,
        size=list(size),
        device=str(device),
        cache=str(cache) if cache is not None else None,
        heights=dict(heights),
    )
    spec_path.write_text(json.dumps(spec, indent=1), encoding='utf-8')
    try:
        completed = subprocess.run([*map(str, part_command), str(spec_path)], timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f'{renderer} timed out after {timeout_s:g}s') from exc
    result = json.loads(result_path.read_text(encoding='utf-8')) if result_path.is_file() else None
    if completed.returncode == 0 and isinstance(result, dict) and result.get('kind') == 'ok':
        return result['summary']
    if isinstance(result, dict) and result.get('error'):
        raise RuntimeError(result['error'])
    raise RuntimeError(f'{renderer} child exited {completed.returncode} without a result')


def render(scene_json, out, *, render_recording, load_project=None, compile_scene=None, describe_articulations=None, commit=None, device='cuda:0',
           cache=None, inputs_dir=None, profile=final_video.AUTO, host_choice=None, settle_s=SETTLE_S,
           source_root=None, part_command=None, attempt_timeout_s=ATTEMPT_TIMEOUT_S, settled_out=None):
    """Render settled final-quality stills for every designated camera and video viewpoint, side-by-side pairs against
    matching video source frames, and one contact sheet. Writes `final_stills.json` into `out` and returns the record."""
    from PIL import Image
    from ars.base.contracts.render.image_content import colour as colour_compare
    scene_json = Path(scene_json).resolve()
    scene_dir = scene_json.parent
    evidence_root = Path(source_root).resolve() if source_root is not None else scene_dir
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'final_stills.json').exists():
        raise ValueError(f'{out} already holds final stills')

    choice = None
    if profile == final_video.AUTO:
        profile, note = final_video.host_profile(device, host_choice)
        choice = dict(requested=final_video.AUTO, profile=profile, note=note)
        print(f'final stills: profile auto -> {profile}' + (f' ({note})' if note else ''), file=sys.stderr)
    settings = _profile_settings(profile)
    started = time.perf_counter()

    scene = json.loads(scene_json.read_text(encoding='utf-8'))
    rig = final_video.scene_cameras(scene, load_project, scene_json)
    designated_from = _designated_from_frames(evidence_root)
    extra_cameras, vp_frames = _video_viewpoints(evidence_root, set(designated_from.values()))

    views = []  # [(view_id, kind, width, height, frame_or_None)]
    if rig:
        for cam, w, h in rig:
            views.append((cam, 'designated', *((w, h) if w else settings['size']), designated_from.get(cam)))
    else:
        views.append(('overview', 'overview', settings['size'][0], settings['size'][1], None))
    for cam in extra_cameras:
        views.append((cam['id'], 'video_viewpoint', int(cam['width']), int(cam['height']), vp_frames[cam['id']]))

    view_ids = [v[0] for v in views]

    with tempfile.TemporaryDirectory(prefix='stills-work-', dir=out, ignore_cleanup_errors=True) as work:
        work = Path(work)
        samples_path = None
        actual_settle_s, settle_finite = 0.0, True
        if compile_scene is not None and load_project is not None and settle_s > 0:
            samples_path = work / 'settled-samples.npz'
            actual_settle_s, settle_finite = settle_scene(
                scene_json, samples_path, load_project=load_project, compile_scene=compile_scene,
                describe_articulations=describe_articulations, device=device, cache=cache, settle_s=settle_s)
            if settled_out is not None and samples_path.is_file():
                dst_settled = Path(settled_out)
                dst_settled.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(samples_path, dst_settled)
        attempts = [(profile, name, settings) for name in settings['renderers']]
        if profile != 'nyx':
            nyx_settings = _profile_settings('nyx')
            attempts.extend(('nyx', name, nyx_settings) for name in nyx_settings['renderers'])
        fallback = []
        summary = None
        active_profile, active_renderer, active_settings = None, None, None
        for idx, (cand_profile, cand_renderer, cand_settings) in enumerate(attempts):
            cand_heights = {v[0]: final_video.fitted(v[2], v[3], cand_settings['size'])[0] for v in views}
            attempt_dir = work / f'attempt-{idx}-{cand_renderer}'
            # Pass a per-view output mapping so views with mixed aspect ratios/heights render in one pass.
            render_out = {v: attempt_dir / f'{v}.mp4' for v in view_ids}
            has_more = idx + 1 < len(attempts)
            try:
                raw = _run_attempt(
                    render_recording, part_command, attempt_dir, samples_path=samples_path, render_out=render_out,
                    scene_json=scene_json, commit=commit, renderer=cand_renderer, options=cand_settings['options'],
                    view_ids=view_ids, extra_cameras=extra_cameras, size=cand_settings['size'], device=device,
                    cache=cache, heights=cand_heights, timeout_s=attempt_timeout_s if has_more else None)
                cand_summary = _merge_summaries(raw, view_ids)
                stills_list = cand_summary.get('stills') or []
                blank = _blank_views(stills_list) if stills_list else list(view_ids)
                if blank and idx + 1 < len(attempts):
                    raise RuntimeError(f"blank or missing stills from {cand_renderer}: {', '.join(blank[:4])}")
                summary = cand_summary
                active_profile, active_renderer, active_settings = cand_profile, cand_renderer, cand_settings
                break
            except Exception as error:  # noqa: BLE001 - fall back to next renderer
                fallback.append(dict(profile=cand_profile, renderer=cand_renderer,
                                     error=f'{type(error).__name__}: {str(error)[:240]}'))
                if idx + 1 == len(attempts):
                    raise

        stills_by_view = {row['view']: row for row in summary.get('stills') or []}
        still_rows = []
        summary_stills = []
        for view_id, kind, _, _, frame_num in views:
            row = stills_by_view.get(view_id)
            if row is None or not Path(row['path']).is_file():
                continue
            dst_name = f'{view_id}.png'
            dst = out / dst_name
            shutil.copy2(row['path'], dst)
            with Image.open(dst) as img:
                size = [img.width, img.height]
            sha = _sha256(dst)
            still_rows.append(dict(view=view_id, kind=kind, frame=frame_num, still=dst_name, sha256=sha,
                                   size=size, content=row.get('content')))
            summary_stills.append(dict(row, path=dst_name, sha256=sha))

        clean_summary = dict(summary, video=None, video_sha256=None, samples=None, samples_sha256=None,
                             scene='scene.json', stills=summary_stills)
        if isinstance(clean_summary.get('provenance'), dict):
            clean_summary['provenance'] = {k: v for k, v in clean_summary['provenance'].items() if k != 'source'}
            if commit:
                clean_summary['provenance']['commit'] = commit
        (out / SUMMARY).write_text(json.dumps(clean_summary, indent=1) + '\n', encoding='utf-8')

        pair_targets = [(row, row['frame']) for row in still_rows if row['frame'] is not None]
        if not pair_targets and still_rows:
            pair_targets = [(still_rows[0], 0)]
        source_frames = _load_source_frames(evidence_root, [f for _, f in pair_targets], inputs_dir=inputs_dir)
        sbs_rows = []
        for row, frame_num in pair_targets:
            if frame_num not in source_frames:
                continue
            t_s, src_img = source_frames[frame_num]
            with Image.open(out / row['still']) as r_img:
                ren_rgb = r_img.convert('RGB')
            pair = beside_image(
                src_img, ren_rgb,
                f'source frame {frame_num} ({t_s:.2f} s)',
                f"{row['view']} ({active_renderer})",
            )
            sbs_name = f"side_by_side_{row['view']}_frame{frame_num}.jpg"
            sbs_path = out / sbs_name
            pair.save(sbs_path, format='JPEG', quality=92)
            sbs_rows.append(dict(
                view=row['view'], frame=frame_num, t_s=round(float(t_s), 3),
                still=row['still'], side_by_side=sbs_name, sha256=_sha256(sbs_path),
                size=[pair.width, pair.height],
                colour=colour_compare(np.asarray(ren_rgb), np.asarray(src_img)),
            ))

        sheet_entries = [
            (f"{r['view']} ({r['kind']}" + (f", frame {r['frame']})" if r['frame'] is not None else ')'),
             out / r['still'])
            for r in still_rows
        ]
        sheet_size = None
        if sheet_entries:
            header = (f"scene {(commit or 'working')[:12]} | renderer: {active_renderer} ({active_profile}) | "
                      f"settled {actual_settle_s:g}s | {len(sheet_entries)} views")
            sheet_size = build_contact_sheet(sheet_entries, header, out / CONTACT_SHEET)

    record = dict(
        schema=SCHEMA,
        scene_commit=commit,
        settle_s=actual_settle_s,
        settle_finite=settle_finite,
        profile=active_profile,
        renderer=active_renderer,
        ray_traced=bool(clean_summary.get('ray_traced')),
        renderer_choice=choice,
        fallback=fallback,
        settings=active_settings,
        summary=SUMMARY,
        stills=still_rows,
        side_by_side=sbs_rows,
        contact_sheet=dict(file=CONTACT_SHEET, sha256=_sha256(out / CONTACT_SHEET),
                           size=sheet_size, views=[r['view'] for r in still_rows]) if sheet_size else None,
        wall_s=round(time.perf_counter() - started, 3),
    )
    (out / 'final_stills.json').write_text(json.dumps(record, indent=1) + '\n', encoding='utf-8')
    return record


def scene_relative(scene_root):
    """Rewrite summary/provenance paths under evidence/final/stills/ to scene-relative (no host paths)."""
    folder = Path(scene_root) / DIR
    summary_path = folder / SUMMARY
    if summary_path.is_file():
        data = json.loads(summary_path.read_text(encoding='utf-8'))
        data.update(scene='scene.json', samples=None, samples_sha256=None, video=None, video_sha256=None)
        if isinstance(data.get('provenance'), dict):
            data['provenance'].pop('source', None)
        for row in data.get('stills') or []:
            if isinstance(row.get('path'), str):
                row['path'] = Path(row['path']).name
        summary_path.write_text(json.dumps(data, indent=1) + '\n', encoding='utf-8')


def main(argv=None, *, render_recording, load_project=None, compile_scene=None, describe_articulations=None, host_choice=None, part_command=None):
    """`ars render-stills`: render settled final stills, side-by-side pairs, and contact sheet for a scene."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ['--part']:
        return render_part(argv[1], render_recording=render_recording)
    parser = argparse.ArgumentParser(prog='ars render-stills', description=(
        'Render settled final-quality stills for every designated camera and video viewpoint, side-by-side pairs '
        'against source video frames, and one contact sheet.'))
    parser.add_argument('scene', type=Path, help='scene repository directory or scene.json')
    parser.add_argument('--out', type=Path, required=True, help='new or empty output directory')
    parser.add_argument('--commit', help='scene commit to render (default: HEAD)')
    parser.add_argument('--inputs', type=Path, help='input directory containing the source video')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--settle-s', type=float, default=SETTLE_S)
    parser.add_argument('--settled-out', type=Path, help='optional path outside --out to save settled-samples.npz')
    parser.add_argument('--profile', choices=(final_video.AUTO, *final_video.PROFILES), default=final_video.AUTO)
    args = parser.parse_args(argv)
    repo = args.scene.parent if args.scene.is_file() else args.scene
    repo = repo.resolve()
    commit = args.commit or (_git(repo, 'rev-parse', 'HEAD') if (repo / '.git').exists() else None)
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='scene-stills-', dir=args.out, ignore_cleanup_errors=True) as work:
        if commit and (repo / '.git').exists():
            clone = Path(work) / 'scene'
            _git(work, 'clone', '-q', '--shared', '--no-checkout', str(repo), str(clone))
            _git(clone, 'checkout', '-q', '--detach', commit)
            scene_json = clone / 'scene.json'
        else:
            scene_json = repo / 'scene.json'
        record = render(
            scene_json, args.out, render_recording=render_recording, load_project=load_project,
            compile_scene=compile_scene, describe_articulations=describe_articulations, commit=commit, device=args.device,
            cache=Path(os.environ.get('ARS_CACHE_ROOT') or Path(work) / 'cache'),
            inputs_dir=args.inputs, profile=args.profile, host_choice=host_choice,
            settle_s=args.settle_s, source_root=repo, settled_out=args.settled_out,
            part_command=child_command() if part_command is None else part_command,
        )
    print(json.dumps(dict(
        out=str(args.out), renderer=record['renderer'], profile=record['profile'],
        settle_s=record['settle_s'], settle_finite=record['settle_finite'],
        stills=[r['still'] for r in record['stills']],
        side_by_side=[r['side_by_side'] for r in record['side_by_side']],
        contact_sheet=(record.get('contact_sheet') or {}).get('file'),
        wall_s=record['wall_s'],
    )))
    return 0

