"""The final trial video (rubric VIS-09): the driver renders it at seal time from the successful trial's samples, with
the fixed settings below, so every sealed scene gets the same high-quality video; the agent renders
only look stills and comparisons (VIS-10).

One H.264 mp4 per full-video camera (full_video_cameras: overview and robot-mounted cameras; a camera placed to match
a source keyframe keeps only its VIS-10 stills while another camera gives the overview) fitted into SETTINGS size with its own aspect and field of view (no
overlay), each with its ``ars.recording-video.v1`` summary (app.runtime.media.recording), all rendered in one pass over
the samples (one scene compile, every camera per renderer call), plus an optional tiled overview composed from those
videos (no second render). A trial longer than SETTINGS max_video_s plays as a time-lapse (``speed``): every file name
carries its speed, ``<camera>_x<speed>.mp4`` and ``tile_x<speed>.mp4`` (``x1`` in real time; video_name).
``final_video.json`` (``ars.recon-final-video.v1``) beside them lists the settings used, the speed and the trial duration it
follows from, the samples and scene commit rendered, every camera's video and summary (paths relative to the record) and the wall time.
The seal stage writes them under the scene's ``evidence/final/video/`` and commits them (pipeline ``_final_video``);
``python -m ars render-final <run dir> --out <dir>`` renders an existing run again with the same settings, read-only
on the run. agent_workflows may not import runtime or robots: the entry point (ars.front.cli.main) injects the recording renderer
(app.runtime.media.recording.render_recording) and the H.264 writer (base.project.media.Video).

`ars render-final` renders in child processes (``part_command``; render_chunked): the frames are cut into chunks
(chunk_ranges, about PART_VIEW_FRAMES camera frames per process) and each child renders one chunk of every camera into
closed, playable mp4 segments, so a native renderer crash (OVRTX "Out of resource descriptors", a GPU access violation)
loses one chunk, never the run. A crashed chunk is rendered again one camera per process (CAMERA_RETRIES more tries
each); a renderer that raises (it cannot draw here) or keeps crashing hands over to the next renderer of the profile
(an OVRTX profile ends in Nyx) in fresh processes, which also keeps OVRTX's usd-core DLLs out of the Nyx process. The
segments of a camera are joined without re-encoding (concat_segments). When no renderer completes every camera, the
renderer with the most frames is kept: complete cameras as usual, a camera with a contiguous rendered prefix as a
shorter playable video, and the record lists every such camera under ``incomplete`` (frames, expected, reason); a
camera without frames has no file. Nothing unplayable is ever left as a final video. ``attempts`` logs every child
(renderer, chunk, cameras, exit, outcome).
"""
from ars.agent_workflows_verified.scene_tools.tile_layout import tile_layout
from ars.base.contracts.render.camera import FINAL_VIDEO_BOX, final_camera_size, fitted, size_problem
from ars.base.process.watched import emit_progress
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

SCHEMA = 'ars.recon-final-video.v1'
DIR = 'evidence/final/video/'  # scene-relative home of the seal render
RECORD = DIR + 'final_video.json'
# The one place the final video's quality is set. renderers: tried in order; the first that renders on this host is
# used for every camera (nyx_reference: RefPathTracer; nyx_fast: FastPathTracer, the best other Nyx mode). size: the box
# every camera video fits into keeping its aspect (fitted); encoder: the per-camera videos; tile: the overview's frame size
# and encoder (veryfast at crf 19: SSIM and PSNR against the unencoded tile at least those of medium at crf 23, ~3x
# faster, ~35% larger). max_video_s: the longest final video; a longer trial plays faster.
SETTINGS = dict(renderers=('nyx_reference', 'nyx_fast'), options=dict(spp=32, denoise=True, transmission=True), fps=30, max_video_s=120,
                size=list(FINAL_VIDEO_BOX), encoder=dict(crf=23, preset='medium'),
                tile=dict(size=(1280, 720), encoder=dict(crf=19, preset='veryfast')))
# Named render profiles for `ars render-final --profile` (and the VIS-09 seal check). 'auto' (default): the host's
# choice (world.render.registry.host_choice: 'ovrtx' where OVRTX runs with >= SMALL_VRAM_GB and a driver with OptiX,
# 'ovrtx_small' on smaller GPUs or older drivers, else 'nyx', with its note in the record's renderer_choice). 'nyx':
# SETTINGS. 'ovrtx': OVRTX path tracer, 64 spp. 'ovrtx_small': OVRTX real time, 1 spp + DLSS, for 6 GB GPUs (RTX 3060
# Laptop at 640x360: ~2.2 GB peak, 30 ms/frame, beside a live Newton sim). An OVRTX profile falls back to
# 'nyx' with a note when OVRTX cannot draw the scene here (not installed, too little VRAM,
# stains or polish). 'auto' also skips OVRTX for a scene whose textures change while it runs (a screen, ink), which
# OVRTX draws still; a named OVRTX profile draws it as asked.
AUTO = 'auto'
PROFILES = {
    'nyx': SETTINGS,
    'ovrtx_small': dict(SETTINGS, renderers=('ovrtx_fast',),
                        options=dict(spp=1, denoise=True, passes=1, sky_dome=True)),
    'ovrtx': dict(SETTINGS, renderers=('ovrtx_reference',),
                  options=dict(spp=64, denoise=True, passes=1, sky_dome=True)),
}


def profile_settings(name='nyx'):
    """Settings dictionary for a named final-video profile in PROFILES."""
    if name not in PROFILES:
        raise ValueError(f'VIS-09: {unknown_profile(name)}')
    return PROFILES[name]


def unknown_profile(name):
    return f"seal render: unknown profile {name!r}; choose one of {sorted(PROFILES)}"


def host_profile(device='cuda:0', host_choice=None):
    """(profile, note) that the 'auto' profile renders with on this host: ``host_choice`` (world.render.registry's,
    injected by the entry point: agent_workflows may not import the renderers) picks it; without one, 'nyx'."""
    if host_choice is None:
        return 'nyx', 'no host renderer choice given'
    choice = host_choice(ordinal=int(device.split(':')[1]) if str(device).startswith('cuda:') else 0)
    return choice.final, choice.note
ROBOT_MOUNTS = ('robot_site', 'sensor')  # camera_rig mount kinds bound to a robot (ars_robot_bind_sensor)


def speed(duration_s, max_s=SETTINGS['max_video_s']):
    """Recorded seconds per video second for a trial of ``duration_s``: 1 (real time) when it fits in ``max_s``, else the
    smallest multiple of 0.1 that does (so the file name tag is the exact speed)."""
    return 1. if duration_s <= max_s else math.ceil(round(duration_s / max_s * 10, 6)) / 10


def video_name(view, speed):
    """File name of a final video: the camera id (or 'tile') and its speed, e.g. ``front_x5.3.mp4``, ``front_x1.mp4``."""
    return f'{view}_x{speed:g}.mp4'


def trial_duration(samples):
    """Recorded seconds of a samples file on the recording timeline (resets add their gap), read from time_s only."""
    from ars.base.records.samples import read_samples, timeline
    return float(timeline(read_samples(samples, keys=('time_s', 'generation')))[-1])


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def scene_cameras(scene, load_project=None, scene_json=None):
    """[(id, width, height)] of the designated cameras of ``scene`` (a scene.json dict), in rig order. A camera mounted
    on a robot sensor (mount kind 'sensor') has no size in its row: the robot's sensor spec has it. ``load_project``
    (the runtime's scene loader, base.project.loading, injected: agent_workflows may not import it) resolves it from
    ``scene_json`` the way the runtime does; without it, or for a sensor camera it leaves unsized, width and height are
    None."""
    rows = (scene.get('camera_rig') or {}).get('cameras') or []
    resolved = {}
    if load_project is not None and any('width' not in c for c in rows):
        rig = load_project(scene_json)[0].camera_rig
        resolved = {c.id: (c.width, c.height) for c in rig.cameras} if rig else {}
    return [(c['id'], *((int(c['width']), int(c['height'])) if 'width' in c else resolved.get(c['id'], (None, None))))
            for c in rows]


def camera_roles(scene, root):
    """{id: role} of the designated cameras of ``scene`` (a scene.json dict) in scene repository ``root``: 'wrist' when
    its mount is bound to a robot, else 'overview' or 'keyframe'. evidence/video.json embodiment.cameras from_frame
    records where a camera was placed from (HUM-05: every world camera has from_frame or placed), not what it is for:
    a camera placed from a source frame is still a view of the scene. It is a 'keyframe' view (only its VIS-10 stills)
    only while a camera not placed from a frame gives the overview; when every scene camera was placed from a frame,
    they are the overview. Unreadable evidence leaves no keyframe camera, so an unclear camera is rendered rather than
    lost."""
    try:
        video = json.loads((Path(root) / 'evidence' / 'video.json').read_text(encoding='utf-8'))
        rows = (video.get('embodiment') or {}).get('cameras') or []
        keyframe = {row.get('id') for row in rows if isinstance(row, dict) and 'from_frame' in row}
    except (OSError, ValueError, AttributeError):
        keyframe = set()
    cameras = (scene.get('camera_rig') or {}).get('cameras') or []
    scene_views = [c['id'] for c in cameras if (c.get('mount') or {}).get('kind') not in ROBOT_MOUNTS]
    if all(camera in keyframe for camera in scene_views):
        keyframe = set()
    return {c['id']: 'wrist' if (c.get('mount') or {}).get('kind') in ROBOT_MOUNTS
            else 'keyframe' if c['id'] in keyframe else 'overview'
            for c in cameras}


def full_video_cameras(scene, root, load_project=None):
    """[(id, width, height)] of the cameras the seal renders a full video of (camera_roles overview and wrist); sizes
    as scene_cameras gives them for the scene.json in ``root``."""
    roles = camera_roles(scene, root)
    return [row for row in scene_cameras(scene, load_project, Path(root) / 'scene.json') if roles[row[0]] != 'keyframe']


def missing_video(root):
    """Why scene repository ``root`` holds no complete final video (no readable RECORD, a listed video absent, or
    cameras the render left incomplete), else None."""
    try:
        record = json.loads((Path(root) / RECORD).read_text(encoding='utf-8'))
        videos = record['videos']
        absent = [row['video'] for row in videos if not (Path(root) / DIR / row['video']).is_file()]
    except (OSError, ValueError, KeyError, TypeError) as error:
        return f'{RECORD} unreadable: {type(error).__name__}: {error}'
    return (f'{RECORD} lists no video' if not videos else f'videos missing: {absent}' if absent
            else incomplete_text(record))


def incomplete_text(record):
    """'final video incomplete: ...' for a record whose render left cameras short or missing (``incomplete``), else
    None."""
    rows = (record or {}).get('incomplete') or []
    if not rows:
        return None
    return 'final video incomplete: ' + '; '.join(
        f"{row.get('camera')} {row.get('frames')}/{row.get('expected')} frames ({row.get('reason')})" for row in rows)[:900]


def camera_set_problem(actual, expected):
    return f"seal render: cameras {actual}, not the overview and robot-mounted cameras {expected}; use the full camera set"


def input_problems(record, full, expected):
    """VIS-09 rules shared by the final render plan and the published record."""
    problems = []
    profile_name = record.get("profile") or "nyx"
    settings = PROFILES.get(profile_name)
    if settings is None:
        problems.append(unknown_profile(profile_name))
        settings = SETTINGS
    if record.get("renderer") not in settings["renderers"]:
        problems.append(f"seal render: renderer {record.get('renderer')!r} is not one of {list(settings['renderers'])}")
    used = record.get("settings") or {}
    for key in ("options", "fps", "max_video_s", "size", "encoder"):
        if used.get(key) != settings[key]:
            problems.append(f"seal render: {key} {used.get(key)!r}, not the seal setting {settings[key]!r}")
    duration, lapse = record.get("trial_duration_s"), record.get("speed")
    if not isinstance(duration, (int, float)) or lapse != speed(duration, settings["max_video_s"]):
        problems.append(f"seal render: speed {lapse!r} is not the speed of a {duration!r} s trial in at most "
                        f"{settings['max_video_s']} s")
    if record.get("samples_sha256") != expected:
        problems.append("seal render: rendered samples are not the successful trial's samples")
    cameras = [camera for camera, _, _ in full]
    requested = [row.get("camera") for row in record.get("videos") or []]
    if requested != cameras:
        problems.append(camera_set_problem(requested, cameras))
    sizes = {camera: fitted(width, height, settings["size"])[1] for camera, width, height in full if width}
    for row in record.get("videos") or []:
        camera = row.get("camera")
        if isinstance(lapse, (int, float)) and row.get("video") != video_name(camera, lapse):
            problems.append(f"seal render: {row.get('video')!r} is not named {video_name(camera, lapse)!r}")
        if camera in sizes and (why := size_problem(camera, row.get("size"), sizes[camera])):
            problems.append(why)
    return [text if ';' in text else text + '; use the successful trial and its seal render settings'
            for text in problems]


def render(scene_json, samples, out, *, render_recording, video_writer, load_project=None, commit=None, device='cuda:0',
           cache=None, cameras=None, tile=True, profile=AUTO, host_choice=None, part_command=None,
           segment_cache=None, expected_samples=None):
    """Render ``samples`` of ``scene_json`` (at scene repository ``commit`` when given) into the new or emptied directory
    ``out`` and write its ``final_video.json``; returns the record. ``cameras``: designated camera ids (default the
    full_video_cameras). ``part_command``: the command that renders one part spec in a child process (render-final:
    ``ars render-final --part``; render_chunked); None renders in this process with ``render_recording`` (one pass,
    a renderer that raises falls back to the next)."""
    choice = None
    if profile == AUTO:
        profile, note = host_profile(device, host_choice)
        choice = dict(requested=AUTO, profile=profile, note=note)
        print(f'final video: profile auto -> {profile}' + (f' ({note})' if note else ''), file=sys.stderr)
    settings = profile_settings(profile)
    started = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob('*.mp4*')) or (out / 'final_video.json').exists():
        raise ValueError(f'{out} already holds a final video')
    scene = json.loads(Path(scene_json).read_text(encoding='utf-8'))
    rig = scene_cameras(scene, load_project, scene_json)
    roles = camera_roles(scene, Path(scene_json).parent)
    full = [row for row in rig if roles[row[0]] != 'keyframe']
    chosen = full if cameras is None else [row for row in rig if row[0] in cameras]
    if cameras is not None and sorted(cameras) != sorted(row[0] for row in chosen):
        raise ValueError('VIS-09: ' + camera_set_problem(cameras, [row[0] for row in full]))
    for camera, width, _ in chosen:
        if width is None:  # a sensor camera whose size nothing resolved: fitted into the box at the box aspect
            print(f'final video: camera {camera} has no resolved size; using {settings["size"]}', file=sys.stderr)
    chosen = [(camera, *((width, height) if width else settings['size'])) for camera, width, height in chosen]
    if not chosen:
        raise ValueError('VIS-09: ' + (camera_set_problem([], [row[0] for row in full]) if full
                                      else 'no designated camera to render; add an overview or robot-mounted camera'))
    # Every camera in one pass over the samples (one scene compile, one renderer, every view per backend call), each
    # written to its own video at its fitted height.
    attempts = [(profile, name, settings) for name in settings['renderers']]
    if profile != 'nyx':
        attempts.extend(('nyx', name, SETTINGS) for name in SETTINGS['renderers'])
    fallback, extra = [], {}
    duration = trial_duration(samples)
    lapse = speed(duration, settings['max_video_s'])
    samples_sha = _sha256(samples)
    expected = samples_sha if expected_samples is None else expected_samples
    for candidate, renderer, config in attempts:
        videos = [dict(camera=name, video=video_name(name, lapse), size=final_camera_size(name, width, height, config['size']))
                  for name, width, height in chosen]
        plan = dict(profile=candidate, renderer=renderer, settings=config, speed=lapse, trial_duration_s=duration,
                    videos=videos, samples_sha256=samples_sha)
        if problems := input_problems(plan, full, expected):
            raise ValueError('VIS-09: ' + '; '.join(problems))
    paths = {camera: out / video_name(camera, lapse) for camera, _, _ in chosen}
    live = {'live_textures': True} if choice is not None else {}  # the host's choice, not a person's (PROFILES)
    clock = time.perf_counter()
    if part_command is not None:  # child processes, chunk by chunk (module docstring)
        summaries, (active_profile, active_renderer, active_settings), fallback, extra = render_chunked(
            part_command, samples, scene_json, commit, chosen, paths, attempts, lapse, device=device, cache=cache,
            video_writer=video_writer, segment_cache=segment_cache, samples_sha=samples_sha, **live)
        paths = {camera: path for camera, path in paths.items() if camera in summaries}
        attempts = ()
    for index, (active_profile, active_renderer, active_settings) in enumerate(attempts):
        clock = time.perf_counter()
        try:
            summaries = render_recording(samples, paths, scene=scene_json, scene_commit=commit, renderer=active_renderer,
                                         options=active_settings['options'], fps=active_settings['fps'], speed=lapse,
                                         size=active_settings['size'], device=device, cache=cache, overlay=False,
                                         encoder=active_settings['encoder'], **live,
                                         heights={camera: fitted(width, height, active_settings['size'])[0]
                                                  for camera, width, height in chosen})
            break
        except Exception as error:  # noqa: BLE001 - this renderer cannot draw here: the next one, then the error
            if index + 1 == len(attempts):
                raise
            note = f'{active_renderer}: {type(error).__name__}: {error}'[:500]
            fallback.append(note)
            if attempts[index + 1][0] != active_profile:
                print(f'final video: {note}; falling back to {attempts[index + 1][0]}', file=sys.stderr)
            for leftover in out.glob('*.mp4*'):
                leftover.unlink()
    rendered = round(time.perf_counter() - clock, 1)  # the one pass: every camera's wall time
    videos = [dict(camera=camera, video=path.name, summary=path.name + '.json', size=summaries[camera]['size'],
                   frames=summaries[camera]['frames'], video_sha256=summaries[camera]['video_sha256'],
                   status=summaries[camera]['status'], render_fps=summaries[camera]['render_fps'], wall_s=rendered)
              for camera, path in paths.items()]
    overview = None
    if tile and len(videos) > 1:
        tile_path = out / video_name('tile', lapse)
        compose_tile([out / row['video'] for row in videos], [row['camera'] for row in videos], tile_path, video_writer,
                     active_settings)
        overview = dict(video=tile_path.name, sha256=_sha256(tile_path), encoder=active_settings['tile']['encoder'])
    first = json.loads((out / videos[0]['summary']).read_text(encoding='utf-8'))
    record = dict(schema=SCHEMA, renderer=active_renderer, fallback=fallback,
                  settings=dict(options=first['options'], fps=active_settings['fps'],
                                max_video_s=active_settings['max_video_s'], size=active_settings['size'],
                                encoder=active_settings['encoder']),
                  speed=lapse, trial_duration_s=duration,
                  samples_sha256=first['samples_sha256'], scene_commit=commit, videos=videos, tile=overview,
                  duration_s=first['duration_s'], wall_s=round(time.perf_counter() - started, 1), **extra)
    if active_profile != 'nyx':
        record['profile'] = active_profile
    if choice is not None:
        record['renderer_choice'] = choice
    (out / 'final_video.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    return record


PARTS = '.parts'  # out/.parts/: the child processes' segments, removed when the videos are joined
PART_VIEW_FRAMES = 7200  # camera frames one child renders (12 cameras: 600 frames a chunk; 1 camera: CHUNK_MAX)
CHUNK_MIN, CHUNK_MAX = 150, 1800  # frames a chunk; a process start (compile, renderer) costs ~10-60 s
CAMERA_RETRIES = 2  # more tries, one camera per process, of a chunk that crashed


def frame_total(times, fps, lapse):
    """Video frames of a recording timeline ``times`` at ``fps`` and ``lapse`` (app.runtime.media.recording
    frame_indices' count)."""
    return int(math.floor((times[-1] - times[0]) * fps / lapse + 1e-9)) + 1


def chunk_ranges(total, cameras):
    """[(first, end)] frame ranges of a ``total``-frame video of ``cameras`` cameras, one child process each."""
    size = max(CHUNK_MIN, min(CHUNK_MAX, PART_VIEW_FRAMES // max(1, cameras)))
    return [(first, min(total, first + size)) for first in range(0, total, size)]


def playable_frames(path):
    """Video frames of an mp4 a reader can open (demuxed packets), else None (absent, truncated, no index)."""
    import av
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            return sum(1 for packet in container.demux(stream) if packet.size)
    except (OSError, ValueError, IndexError, av.FFmpegError):
        return None


def concat_segments(parts, out, video_writer=None, fps=30, encoder=None):
    """Join closed mp4 ``parts`` (same size and encoder settings) into ``out`` without re-encoding: every part's packets
    shifted by the frames before it. Parts whose codec headers differ are decoded and encoded again with
    ``video_writer`` (``encoder`` settings)."""
    import av
    parts = [Path(p) for p in parts]
    if len(parts) == 1:
        shutil.copyfile(parts[0], out)
        return
    with av.open(str(parts[0])) as first:
        extradata = first.streams.video[0].codec_context.extradata
    same = True
    for part in parts[1:]:
        with av.open(str(part)) as other:
            same = same and other.streams.video[0].codec_context.extradata == extradata
    if not same:
        if video_writer is None:
            raise ValueError(f'segments of {out.name} differ in codec headers and no writer re-encodes them')
        writer = None
        try:
            for part in parts:
                with av.open(str(part)) as source:
                    for frame in source.decode(video=0):
                        if writer is None:
                            writer = video_writer(out, (frame.width, frame.height), fps, **(encoder or {}))
                        writer.write(frame.reformat(format='yuv420p'))
        finally:
            if writer is not None:
                writer.close()
        return
    with av.open(str(out), 'w', format='mp4') as sink:
        stream, offset = None, 0
        for part in parts:
            with av.open(str(part)) as source:
                src = source.streams.video[0]
                if stream is None:
                    stream = sink.add_stream_from_template(src)
                tick = int(round(1 / (src.average_rate * src.time_base))) if src.average_rate else 1
                last = None
                for packet in source.demux(src):
                    if packet.dts is None or not packet.size:  # the demuxer's flush packet
                        continue
                    packet.pts += offset
                    packet.dts += offset
                    last = packet.pts if last is None else max(last, packet.pts)
                    packet.stream = stream
                    sink.mux(packet)
                offset = (last + tick) if last is not None else offset


def merge_summaries(rows, path, times):
    """The ``ars.recording-video.v1`` summary of one camera video joined from chunk summaries ``rows`` (in order),
    written beside ``path``: frames, samples and content measures of every chunk, content judged over all of them."""
    from ars.base.contracts.render import image_content
    summary = dict(rows[0])
    view = summary['cameras'][0]
    content_frames = {view: [row for part in rows for row in (part.get('content_frames') or {}).get(view, [])]}
    content, problems = image_content.judge(content_frames)
    for key in ('mean', 'std'):
        values = [(part['content']['views'][view].get(key), part['frames']) for part in rows
                  if ((part.get('content') or {}).get('views') or {}).get(view, {}).get(key) is not None]
        if values and view in content:
            content[view][key] = round(sum(v * n for v, n in values) / max(1, sum(n for _, n in values)), 4)
    frame_samples = [index for part in rows for index in part.get('frame_samples') or []]
    render_s = sum((part.get('timings') or {}).get('render_s') or 0. for part in rows)
    renders = sum(part.get('renders') or 0 for part in rows)
    summary.update(video=str(path), video_sha256=_sha256(path), frames=len(frame_samples), renders=renders,
                   frame_samples=frame_samples, content_frames=content_frames,
                   content=dict(summary.get('content') or {}, views=content), problems=problems,
                   status='FAIL' if problems else 'PASS', parts=len(rows),
                   duration_s=float(times[frame_samples[-1]] - times[frame_samples[0]]) if frame_samples else 0.,
                   render_fps=(renders - len(rows)) / render_s if render_s else None,
                   timings=dict(parts=[part.get('timings') for part in rows]))
    Path(str(path) + '.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    return {k: v for k, v in summary.items() if k not in ('frame_samples', 'content_frames')}


def run_part(part_command, spec, folder):
    """Render one part (spec: cameras, chunk, renderer) in a child process; returns (outcome, exit code, note):
    'ok' (every segment playable with its frames), 'error' (the renderer raised: the child's error file) or 'crash'
    (the child died without one, or wrote unplayable segments)."""
    folder.mkdir(parents=True, exist_ok=True)
    spec_path = folder / f"part-{spec['chunk']:03d}-{'-'.join(spec['paths'])[:60]}-{time.time_ns()}.json"
    spec_path.write_text(json.dumps(spec, indent=1), encoding='utf-8')
    result_path = Path(str(spec_path) + '.result')
    code = subprocess.run([*map(str, part_command), str(spec_path)]).returncode
    result = json.loads(result_path.read_text(encoding='utf-8')) if result_path.is_file() else None
    if result is not None and result.get('kind') == 'error':
        return 'error', code, result.get('error')
    expected = spec['frames']
    broken = [camera for camera, path in spec['paths'].items() if playable_frames(path) != expected]
    if code == 0 and result is not None and not broken:
        return 'ok', code, None
    return 'crash', code, f'exit {code}' + (f'; unplayable or short segments {broken}' if broken else '')


def render_part(spec_path, *, render_recording):
    """Child side of run_part: render the spec's cameras over its frame range into its segment paths; writes
    ``<spec>.result`` ('ok', or 'error' with the exception) and exits non-zero on an error."""
    spec = json.loads(Path(spec_path).read_text(encoding='utf-8'))
    result_path = Path(str(spec_path) + '.result')
    try:
        render_recording(spec['samples'], {camera: Path(path) for camera, path in spec['paths'].items()},
                         scene=spec['scene'], scene_commit=spec['commit'], renderer=spec['renderer'],
                         options=spec['options'], fps=spec['fps'], speed=spec['speed'], size=spec['size'],
                         device=spec['device'], cache=spec['cache'], overlay=False, encoder=spec['encoder'],
                         heights=spec['heights'], start=spec['start'], end=spec['end'],
                         live_textures=spec['live_textures'])
    except Exception as error:  # noqa: BLE001 - reported to the parent, which tries the next renderer
        result_path.write_text(json.dumps(dict(kind='error', error=f'{type(error).__name__}: {error}'[:1000])),
                               encoding='utf-8')
        raise
    result_path.write_text(json.dumps(dict(kind='ok')), encoding='utf-8')
    return 0


def render_chunked(part_command, samples, scene_json, commit, chosen, paths, attempts, lapse, *, device, cache,
                   video_writer, segment_cache=None, samples_sha=None, live_textures=False):
    """Render every camera of ``chosen`` into ``paths`` chunk by chunk in child processes (module docstring); returns
    ({camera: summary} of the published videos, (profile, renderer, settings) published, fallback notes, record
    fields: ``chunks``, ``attempts`` and, when a camera is short or missing, ``incomplete``)."""
    from ars.base.records.samples import read_samples, timeline
    out = next(iter(paths.values())).parent
    from ars.agent_workflows_verified.scene_tools import video_cache
    keys = {}
    if segment_cache and commit:
        keys = video_cache.camera_keys(scene_json, commit, samples_sha, _git)
    parts_root = out / PARTS
    shutil.rmtree(parts_root, ignore_errors=True)
    times = timeline(read_samples(samples, keys=('time_s', 'generation')))
    cameras = [camera for camera, _, _ in chosen]
    fallback, log, outcomes = [], [], []
    for index, (profile, renderer, settings) in enumerate(attempts):
        total = frame_total(times, settings['fps'], lapse)
        chunks = chunk_ranges(total, len(cameras))
        heights = {camera: fitted(width, height, settings['size'])[0] for camera, width, height in chosen}
        segments = {camera: [] for camera in cameras}  # contiguous rendered chunks: (segment, summary)
        stopped = {}  # camera -> why this renderer gave up on it

        def entry(camera, first, end):
            key = video_cache.digest([keys[camera], profile, renderer, settings, device, heights[camera],
                                      lapse, first, end, *(['live_textures'] if live_textures else [])])
            return Path(segment_cache) / key

        def part(group, number, first, end):
            folder = parts_root / f'{index}-{renderer}' / f'{number:03d}-{len(group)}-{time.time_ns()}'
            spec = dict(samples=str(samples), scene=str(scene_json), commit=commit, renderer=renderer,
                        options=settings['options'], fps=settings['fps'], speed=lapse, size=settings['size'],
                        device=device, cache=None if cache is None else str(cache), encoder=settings['encoder'],
                        live_textures=live_textures,
                        heights={camera: heights[camera] for camera in group}, chunk=number, frames=end - first,
                        start=float(times[0] + first * lapse / settings['fps']),
                        end=None if end == total else float(times[0] + (end - 1) * lapse / settings['fps']),
                        paths={camera: str(folder / video_name(camera, lapse)) for camera in group})
            print(f'final video: {renderer} chunk {number + 1}/{len(chunks)} frames {first}-{end - 1} '
                  f'cameras {group}', file=sys.stderr, flush=True)
            outcome, code, note = run_part(part_command, spec, folder)
            log.append(dict(renderer=renderer, chunk=number, cameras=list(group), exit=code, outcome=outcome,
                            **({'note': note[:300]} if note else {})))
            if outcome == 'ok':
                for camera in group:
                    path = Path(spec['paths'][camera])
                    summary = json.loads(Path(str(path) + '.json').read_text(encoding='utf-8'))
                    segments[camera].append((path, summary))
                    if keys:
                        video_cache.publish(entry(camera, first, end), path, summary)
            elif outcome == 'crash':
                print(f'final video: {renderer} chunk {number + 1} cameras {group} crashed ({note})', file=sys.stderr,
                      flush=True)
            return outcome, note

        for number, (first, end) in enumerate(chunks):
            group = [camera for camera in cameras if camera not in stopped]
            if not group:
                break
            hits = []
            for camera in group if keys else ():
                folder = entry(camera, first, end)
                if folder.is_dir():
                    summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
                    summary['rendered_commit'] = (summary.get('provenance') or {}).get('commit')
                    summary.update(scene=str(scene_json), samples=str(samples),
                                   provenance=dict(used='scene', source=str(scene_json), commit=commit))
                    segments[camera].append((folder / 'video.mp4', summary))
                    hits.append(camera)
            if hits:
                log.append(dict(renderer=renderer, chunk=number, cameras=hits, outcome='cached'))
                group = [camera for camera in group if camera not in hits]
            if not group:
                continue
            outcome, note = part(group, number, first, end)
            if outcome == 'error':  # the renderer cannot draw this scene here: the next renderer
                stopped.update({camera: f'{renderer}: {note}' for camera in group})
            elif outcome == 'crash':  # a native crash: this chunk again, one camera per process
                for camera in group:
                    for _ in range(1 + CAMERA_RETRIES):
                        outcome, note = part([camera], number, first, end)
                        if outcome != 'crash':
                            break
                    if outcome == 'error':
                        stopped[camera] = f'{renderer}: {note}'
                    elif outcome == 'crash':
                        stopped[camera] = f'{renderer}: crashed {1 + CAMERA_RETRIES} times one camera per process ({note})'
        outcomes.append(dict(index=index, attempt=(profile, renderer, settings), segments=segments, stopped=stopped,
                             expected=total, frames=sum(s['frames'] for rows in segments.values() for _, s in rows)))
        if not stopped:
            break
        why = sorted(set(stopped.values()))
        fallback.append('; '.join(why)[:500])
        if index + 1 < len(attempts):
            print(f'final video: {fallback[-1]}; falling back to {attempts[index + 1][1]}', file=sys.stderr, flush=True)
    best = next((o for o in outcomes if not o['stopped']), None) or max(outcomes, key=lambda o: o['frames'])
    if not best['frames']:
        shutil.rmtree(parts_root, ignore_errors=True)
        raise RuntimeError('final video: no renderer rendered any frame: ' + ' | '.join(fallback))
    summaries, incomplete = {}, []
    profile, renderer, settings = best['attempt']
    for camera in cameras:
        rows = best['segments'][camera]
        frames = sum(summary['frames'] for _, summary in rows)
        if rows:
            concat_segments([path for path, _ in rows], paths[camera], video_writer, settings['fps'], settings['encoder'])
            if playable_frames(paths[camera]) != frames:
                raise RuntimeError(f'final video: joined {paths[camera].name} does not play its {frames} frames')
            summaries[camera] = merge_summaries([summary for _, summary in rows], paths[camera], times)
        if frames != best['expected']:
            incomplete.append(dict(camera=camera, frames=frames, expected=best['expected'],
                                   reason=best['stopped'].get(camera, 'not rendered')))
    shutil.rmtree(parts_root, ignore_errors=True)
    if best is not outcomes[-1] or best['stopped']:
        fallback.append(f'kept {renderer}: the most rendered frames ({best["frames"]})')
    ranges = chunk_ranges(best['expected'], len(cameras))
    extra = dict(chunks=dict(frames=ranges[0][1], count=len(ranges)), attempts=log)
    if incomplete:
        extra['incomplete'] = incomplete
        print(f'final video: {incomplete_text(extra)}', file=sys.stderr, flush=True)
    return summaries, (profile, renderer, settings), fallback, extra


def compose_tile(videos, names, out, video_writer, settings=SETTINGS):
    """One overview mp4: every camera video scaled (bicubic) into a grid cell, centred, with its id; a camera whose
    video ends early holds its last frame. Composed in the videos' own YUV 4:2:0: each decoded frame is scaled to its
    cell and its planes pasted into one canvas frame (cell offsets and sizes even), the labels drawn once and blended
    in, and the canvas handed to the writer as a frame (no RGB round trip; encoder: settings tile.encoder)."""
    import av
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    width, height = settings['tile']['size']
    font = ImageFont.load_default(size=16)
    luma = np.full((height, width), 16, dtype=np.uint8)  # video-range black
    chroma = np.full((2, height // 2, width // 2), 128, dtype=np.uint8)
    containers = [av.open(str(path)) for path in videos]
    writer = video_writer(out, (width, height), settings['fps'], **settings['tile']['encoder'])
    try:
        cells = []
        streams = [container.streams.video[0] for container in containers]
        layout = tile_layout([(s.width, s.height) for s in streams], width, height)
        for i, (container, stream, (x, y, w, h)) in enumerate(zip(containers, streams, layout)):
            stream.thread_type = 'AUTO'
            label = Image.new('RGBA', (w, h))
            ImageDraw.Draw(label).text((8, 6), names[i], fill=(255, 255, 255, 255), font=font, stroke_width=2,
                                       stroke_fill=(0, 0, 0, 255))
            left, top, right, bottom = label.getbbox() or (0, 0, 2, 2)
            left, top = left // 2 * 2, top // 2 * 2
            right, bottom = min(w, right + right % 2), min(h, bottom + bottom % 2)
            label = np.asarray(label.crop((left, top, right, bottom)))
            planes = _yuv420(av, label[..., :3])
            alpha = label[..., 3].astype(np.float32) / 255
            alpha = (alpha, alpha.reshape(alpha.shape[0] // 2, 2, -1, 2).mean(axis=(1, 3)))
            cells.append((container.decode(stream), (w, h), (x, y), (left, top), planes, alpha))
        started, done = time.monotonic(), 0
        while True:
            fresh = False
            for frames, (w, h), (x, y), (left, top), planes, alpha in cells:
                frame = next(frames, None)
                if frame is None:  # this camera ended: its cell keeps the last frame
                    continue
                fresh = True
                scaled = _yuv420(av, frame.reformat(width=w, height=h, format='yuv420p', interpolation='BICUBIC'))
                for k, (canvas, plane, mark) in enumerate(zip((luma, *chroma), scaled, planes)):
                    d = 1 if k == 0 else 2
                    region = canvas[y // d:(y + h) // d, x // d:(x + w) // d]
                    region[:] = plane
                    at = region[top // d:top // d + mark.shape[0], left // d:left // d + mark.shape[1]]
                    a = alpha[min(k, 1)]
                    at[:] = (at * (1 - a) + mark * a + .5).astype(np.uint8)
            if not fresh:
                break
            writer.write(av.VideoFrame.from_ndarray(
                np.concatenate([luma.ravel(), chroma.ravel()]).reshape(height * 3 // 2, width), format='yuv420p'))
            done += 1
            emit_progress('tile frame', done, None, started)
    finally:
        writer.close()
        for container in containers:
            container.close()


def _yuv420(av, image):
    """(Y, U, V) planes of an even-sized RGB array or a yuv420p VideoFrame."""
    import numpy as np
    if not isinstance(image, av.VideoFrame):
        image = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format='rgb24').reformat(format='yuv420p')
    h, w = image.height, image.width
    flat = image.to_ndarray().reshape(-1)
    return (flat[:h * w].reshape(h, w), flat[h * w:h * w * 5 // 4].reshape(h // 2, w // 2),
            flat[h * w * 5 // 4:].reshape(h // 2, w // 2))


def scene_relative(scene_root):
    """Point the committed seal render's per-camera summaries (scene_root/DIR) at scene files, as ars_scene_write_records
    does for the agent's records, so the seal packages them (GEN-06): the video by its committed path, the scene as
    scene.json, the samples as the copy the scene committed under evidence/final/ (same sha256) or none."""
    scene_root = Path(scene_root)
    final = scene_root / 'evidence' / 'final'
    committed = {hashlib.sha256(path.read_bytes()).hexdigest(): path.relative_to(scene_root).as_posix()
                 for path in final.glob('*.npz')}
    for path in sorted((scene_root / DIR).glob('*.mp4.json')):
        summary = json.loads(path.read_text(encoding='utf-8'))
        summary.update(video=DIR + Path(summary['video']).name, scene='scene.json',
                       samples=committed.get(summary.get('samples_sha256')))
        if isinstance(summary.get('provenance'), dict):
            summary['provenance']['source'] = 'scene.json'
        path.write_text(json.dumps(summary, indent=1), encoding='utf-8')


def _run_inputs(run):
    """(scene repository, commit, samples) of the successful trial of a pipeline run: ``run`` is the pipeline's out
    directory (stages/recon.json), its parent, or a recon stage directory (workspace/); a scene repository itself gives
    (repository, None, None)."""
    run = Path(run)
    if (run / 'scene.json').is_file() and (run / '.git').exists():
        return run, None, None, None
    for candidate in (run, run / 'out'):
        marker = candidate / 'stages' / 'recon.json'
        if marker.is_file():
            record = json.loads(marker.read_text(encoding='utf-8'))
            result = record.get('result') or {}
            workspace = Path(record['log_dir']) / 'workspace'
            break
    else:
        if not (run / 'workspace').is_dir():
            raise ValueError(f'{run}: no stages/recon.json, out/stages/recon.json or workspace/')
        result, workspace = {}, run / 'workspace'
    trial = result.get('trial') or _last_success(workspace)
    samples = trial_samples(trial)
    committed = workspace / 'scene' / 'evidence' / 'final' / samples.name
    if not samples.is_file() and committed.is_file():  # run cleanup removed the step data; the scene keeps a copy
        samples = committed
    seal_record = workspace / 'scene' / RECORD
    expected = trial.get('samples_sha256')
    if expected is None and result and seal_record.is_file():
        expected = json.loads(seal_record.read_text(encoding='utf-8')).get('samples_sha256')
    return workspace / 'scene', result.get('commit'), samples, expected


def run_inputs(run):
    return _run_inputs(run)[:3]


def _last_success(workspace):
    for path in sorted(Path(workspace).glob('trial-[0-9][0-9][0-9][0-9].json'), reverse=True):
        trial = json.loads(path.read_text(encoding='utf-8'))
        if (trial.get('outcome') or {}).get('state') == 'succeeded':
            return trial
    raise ValueError(f'{workspace}: no successful trial')


def trial_samples(trial):
    """The samples file of a trial record: an agent trial's samples_path, a replay's report-named samples."""
    if trial.get('samples_path'):
        return Path(trial['samples_path'])
    report = Path(trial['replay_path'])
    return report.parent / json.loads(report.read_text(encoding='utf-8'))['samples']['file']


def _git(cwd, *args):
    # Byte-exact trees like scene_repo._run: pack_sha256 hashes manifest bytes, and a clone does not inherit the scene
    # repository's local core.autocrlf=false (a system autocrlf=true on Windows checks manifests out as CRLF).
    from ars.base.contracts.scene.repo import git_command
    return subprocess.run([*git_command(cwd, '-c', 'core.autocrlf=false', '-c', 'core.safecrlf=false'), *args],
                          check=True, capture_output=True, text=True).stdout.strip()


PART_COMMAND = ('-B', '-m', 'ars', 'render-final', '--part')  # after sys.executable: one part spec (render_part)
INCOMPLETE_EXIT = 3  # render-final rendered and recorded a final video with cameras short or missing


def child_command():
    """The part command of this interpreter (render() ``part_command``): ``ars render-final --part``."""
    return (sys.executable, *(('-I',) if sys.flags.isolated else ()), *PART_COMMAND)


def main(argv=None, *, render_recording, video_writer, load_project=None, host_choice=None, part_command=None):
    """`ars render-final`; ``part_command`` (the CLI: child_command()) renders in child processes, None in this one."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ['--part']:  # hidden: a child of render_chunked
        return render_part(argv[1], render_recording=render_recording)
    parser = argparse.ArgumentParser(prog='ars render-final', description=(
        'Render the final video of a finished run again as the seal does, with the settings of a render profile '
        '(--profile), into --out; the run directory is only read.'))
    parser.add_argument('run', type=Path, help='pipeline out directory (or its parent), a recon stage directory, or a scene repository')
    parser.add_argument('--out', type=Path, required=True, help='new or empty output directory')
    parser.add_argument('--segment-cache', type=Path, help='reuse completed camera segments in this stage directory')
    parser.add_argument('--samples-sha256', help='expected digest from the successful trial')
    parser.add_argument('--commit', help='scene commit (default: the recon result commit, else the scene HEAD)')
    parser.add_argument('--samples', type=Path, help='samples file (default: the successful trial samples)')
    parser.add_argument('--camera', action='append', help='designated camera id (default: the overview and robot-mounted cameras)')
    parser.add_argument('--no-tile', action='store_true')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--profile', default=AUTO,
                        help='render profile: auto (default: the host choice, as the seal), nyx, ovrtx (path traced) or '
                             'ovrtx_small (real time, 6 GB GPUs); falls back to nyx where OVRTX cannot draw the scene')
    args = parser.parse_args(argv)
    repo, commit, samples, expected = _run_inputs(args.run)
    if args.samples is None and samples is None:
        parser.error('a scene repository needs --samples')
    expected = expected or (_sha256(samples) if samples is not None else args.samples_sha256)
    if not expected:
        parser.error("VIS-09: no successful trial samples digest; supply --samples-sha256 for a standalone scene")
    commit = args.commit or commit or _git(repo, 'rev-parse', 'HEAD')
    args.out.mkdir(parents=True, exist_ok=True)
    # A shared clone of the scene repository at the commit, outside the run: the run directory is never written.
    with tempfile.TemporaryDirectory(prefix='scene-', dir=args.out, ignore_cleanup_errors=True) as work:
        clone = Path(work) / 'scene'
        _git(work, 'clone', '-q', '--shared', '--no-checkout', str(repo), str(clone))
        _git(clone, 'checkout', '-q', '--detach', commit)
        record = render(clone / 'scene.json', args.samples or samples, args.out, render_recording=render_recording,
                        video_writer=video_writer, load_project=load_project, commit=commit, device=args.device,
                        cache=Path(os.environ.get('ARS_CACHE_ROOT') or Path(work) / 'cache'), cameras=args.camera,
                        tile=not args.no_tile, profile=args.profile, host_choice=host_choice,
                        part_command=part_command, segment_cache=args.segment_cache or args.out.parent / '.final-video-cache',
                        expected_samples=expected)
    # render() wrote the record; it names no host path, since the seal commits it into the scene repository (GEN-06).
    # The run and repository this render came from are only printed.
    print(json.dumps(dict(out=str(args.out), run=str(args.run), scene_repository=str(repo), renderer=record['renderer'],
                          wall_s=record['wall_s'], incomplete=record.get('incomplete'),
                          videos=[row['video'] for row in record['videos']], tile=record['tile'])))
    return INCOMPLETE_EXIT if record.get('incomplete') else 0

