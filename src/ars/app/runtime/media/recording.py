"""Recorded run -> H.264 video through the workbench's own renderers (``registry.renderers()``).

The scene is compiled once; each frame writes the recorded body poses and particle positions into a render-only state
(``world.physics.core.render_export.RecordedPoses``) and renders every view in one backend call. Views are the workbench's:
its free view framed by the workbench ``frame()`` rule (45 degree vertical field of view) over the robots and the
bodies that move in the recording (``overview``), and the scene's designated cameras by id at the panel height
(renderers that only take a field of view get a centred principal point, as when the workbench looks through a
camera). Renderer options and the appearance (``registry.appearance``: the default stage, the scene's ``lighting`` and look
files, and a selected profile) are the ones the workbench stream applies.

Video time is recorded sim time; a reset (generation change or time going back) adds ``reset_gap_s``. Frame k
shows the newest sample at or before ``start + k * speed / fps``. A video frame that crosses a reset is a cut: renderers
with temporal history (``reset_history``: OVRTX's DLSS / denoiser) drop it first, so the new segment does not smear
the old one in. Stills are the plain panels (no overlay) of the sample shown at given video seconds, one PNG per view;
a still drawn after any other frame starts without history too. The summary hashes the samples, the video and every
still, and says whether the renderer is ray-traced (``registry.RendererSpec.ray_traced``). Without a recording
(``source`` None) the scene's start state (compiled initial body poses) is the one sample: stills at 0 s, no video.

Every rendered view image is measured (``base.contracts.render.image_content``): ``content_frames`` holds per view the luma p99 and
foreground share of each rendered video frame, each still row its own (``content``, with the luma mean and std),
``content`` the per-view result (with the view's mean luma mean and std).
A video view whose rendered frames are mostly uninformative (mostly black, flat or uniform) sets ``status`` FAIL with
``problems``; stills are measured only (the recon seal check VIS-09 judges the stills it uses as comparisons).
Shapes the default stage's own rules style (its floor texture) are left out of the measures
(``registry.stage_shapes``, located per pixel by a ``newton_warp`` segment render), so an empty floor stays flat.

``view``: ``final`` (the delivery look, the chosen renderer) or ``physics`` (``world.render.physics_view``: every
collider in a colour per body, mismatches with the final view marked; composed from ``newton_warp``, never ray traced).
``check_geometry`` adds ``geometry`` (``world.render.geometry_check``: visual vs collision per body at the first frame,
from every view) and its ``warnings``, which never change ``status``.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

from ars.base.contracts.physics.effects import effect
from ars.base.process.watched import emit_progress
from ars.base.records.samples import resets as sample_resets, timeline as sample_times
from ars.world.render.cameras import local_corners, quat_rotate

OVERVIEW = 'overview'
LINK_SCHEMA = 'ars.recording-scene.v1'
BAR = 22  # overlay rows above the panels
VIEWS = ('final', 'physics')  # the delivery look; what collides, drawn for clarity (physics_view)


def find_samples(source):
    source = Path(source)
    if source.is_file():
        return source
    found = sorted(source.glob('*samples.npz'))
    if len(found) != 1:
        raise ValueError(f'RECORDING_AMBIGUOUS: {source} holds {len(found)} samples files {[p.name for p in found]}; pass one')
    return found[0]


def forgets_history(shown, index, cuts, still=False):
    """Whether the frame of sample ``index`` drawn after sample ``shown`` (None: nothing drawn yet) starts without
    the renderer's temporal history: a video frame across a cut (a reset in ``cuts`` after ``shown``, at or before
    ``index``), and every still drawn after another frame."""
    if shown is None:
        return False
    return still or bool(np.any((np.asarray(cuts) > shown) & (np.asarray(cuts) <= index)))


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def timeline(samples, reset_gap_s=.25):
    """Video seconds of each sample, as an array (``ars.base.records.samples.timeline``)."""
    return np.asarray(sample_times(samples, reset_gap_s))


def frame_indices(times, fps, speed=1., start=None, end=None):
    """Sample index shown by each video frame (``speed`` recorded seconds per video second)."""
    start = times[0] if start is None else start
    end = times[-1] if end is None else min(end, times[-1])
    count = int(math.floor((end - start) * fps / speed + 1e-9)) + 1
    wanted = start + np.arange(count) * speed / fps
    return np.maximum(np.searchsorted(times, wanted + 1e-9, side='right') - 1, 0)


def _scene_from_link(link, directory, cache):
    """Scene file of a recording link: the commit it ran on when the scene repository was clean, else the
    run's immutable definition (packs referenced at their recorded paths)."""
    from ars.base.project.scene_repo import SceneRepo
    definition = Path(directory) / link['definition']
    if link.get('commit') and not link.get('dirty'):
        return SceneRepo.open(link['source']).materialise(link['commit'], cache / 'recording-scenes'), dict(link, used='commit')
    return definition, dict(link, used='definition')


def resolve_scene(samples_path, sample, *, scene=None, scene_commit=None, cache):
    """(scene file, provenance) for a recording: explicit ``scene`` > the episode's ``-scene.json`` link > the run's
    revision whose config matches (``scene_commit`` materialises that revision's scene repository instead)."""
    from ars.base.project.scene_repo import SceneRepo
    if scene is not None:
        if scene_commit:
            return SceneRepo.open(scene).materialise(scene_commit, cache / 'recording-scenes'), dict(used='scene', source=str(scene), commit=scene_commit)
        return Path(scene), dict(used='scene', source=str(scene))
    directory = samples_path.parent
    link = directory / samples_path.name.replace('-samples.npz', '-scene.json')
    if link.is_file():
        return _scene_from_link(json.loads(link.read_text(encoding='utf-8')), directory, cache)
    for path in sorted(directory.glob('revision-*-source.json'), reverse=True):
        revision = json.loads(path.read_text(encoding='utf-8'))
        if revision['config_sha256'] == sample['config_sha256']:
            if scene_commit:
                return (SceneRepo.open(revision['source']).materialise(scene_commit, cache / 'recording-scenes'),
                        dict(used='commit', source=revision['source'], commit=scene_commit, config_sha256=revision['config_sha256']))
            return Path(revision['definition']), dict(used='definition', definition=revision['definition'], config_sha256=revision['config_sha256'])
    raise ValueError(f'RECORDING_SCENE_UNKNOWN: no scene link or revision with config {sample["config_sha256"][:12]} beside '
                     f'{samples_path}; pass --scene')


def overview_pose(scene, robot_prefixes, body_q, frames=32, particle_q=None):
    """Workbench ``frame()`` over the robots and moving bodies of a recording: centre of their bounds, eye at
    centre + (1, -1.5, 0.9) * max(0.4, bounds diagonal)."""
    body_q = np.asarray(body_q)
    body_q = body_q.reshape(len(body_q), -1, 7)
    moving = set(np.flatnonzero(np.ptp(body_q[:, :, :3], axis=0).max(1) > .01))
    bodies = moving | {i for i, label in enumerate(scene.body_labels) if label.startswith(robot_prefixes)}
    shapes = [s for s in scene.visual_shapes() if s.body in bodies and s.type not in ('PLANE', 'HFIELD')]
    if not shapes:
        shapes = [s for s in scene.visual_shapes() if s.type not in ('PLANE', 'HFIELD')]
    points = [] if particle_q is None else [particle_q.reshape(-1, 3)]
    for shape in shapes:
        corners = local_corners(scene, shape)
        local = np.asarray(shape.local_pose)
        corners = np.array([quat_rotate(local[3:], c) for c in corners]) + local[:3]
        for row in body_q[np.linspace(0, len(body_q) - 1, min(frames, len(body_q))).astype(int)] if shape.body >= 0 else [None]:
            pose = row[shape.body] if row is not None else None
            points.append(corners if pose is None else np.array([quat_rotate(pose[3:], c) for c in corners]) + pose[:3])
    points = np.concatenate(points)
    low, high = points.min(0), points.max(0)
    centre, size = (low + high) / 2, max(.4, float(np.linalg.norm(high - low)))
    from ars.world.render.cameras import look_at_matrix
    return look_at_matrix(centre + np.array([1., -1.5, .9]) * size, centre)


def _view(width, height, fx, fy, cx, cy, matrix, options):
    return dict(width=width, height=height, intrinsics=dict(fx=fx, fy=fy, cx=cx, cy=cy),
                world_from_optical=np.asarray(matrix, dtype=np.float64).tolist(), options=options)


def _even(image):
    h, w = image.shape[:2]
    return np.pad(image, ((0, h % 2), (0, w % 2), (0, 0)))


def render_recording(source, out, *, renderer='auto', **settings):
    """_render_recording, with the one runtime fallback of the host's default renderer: when ``renderer`` is 'auto'
    or 'check' (render.registry.PURPOSES) and the renderer chosen for it cannot start here (contract.RendererStartError:
    a failed import, a missing native library, a failed construction), the render is redone with the Nyx renderer of
    that purpose and the summary's ``renderer_choice`` names the failure. A named renderer reports it instead."""
    from ars.world.render.contract import RendererStartError
    from ars.world.render.registry import NYX, PURPOSES
    try:
        return _render_recording(source, out, renderer=renderer, **settings)
    except RendererStartError as error:
        if renderer not in PURPOSES:
            raise
        nyx = NYX[PURPOSES[renderer]]
        note = f'{error}'[:400]
        print(f'renderer {renderer}: {note}; drawing with {nyx}', file=sys.stderr)
        return _render_recording(source, out, renderer=nyx, **settings,
                                 fallback=dict(requested=renderer, renderer=nyx, note=f'chosen renderer failed to start: {note}'))


def _render_recording(source, out, *, scene=None, scene_commit=None, renderer='auto', options=None, cameras=None,
                      fps=30, speed=1., size=(640, 400), start=None, end=None, device='cuda:0', cache=None,
                      appearance=None, reset_gap_s=.25, stills=(), video=True, view='final', check_geometry=False,
                      overlay=True, encoder=None, heights=None, extra_cameras=(), fallback=None, live_textures=False):
    """Write ``out`` (H.264 mp4) and ``out``.json (frames, timing, scene provenance, frame -> sample index).

    ``out`` may instead map view names to paths ({view: path}): the views render in the same pass (one compile, one
    backend call per frame) and each is written to its own mp4 and summary, at its ``heights`` entry (default the
    panel height); the return is then {view: summary}.

    ``stills``: video seconds of the recorded timeline; each writes ``<out stem>-<view>-<seconds>s.png`` per view.
    ``video=False`` writes only the stills and the summary.

    ``renderer``: a registry id, or a purpose of render.registry.PURPOSES: 'auto' (default; stills and videos) or
    'check' (lighting and look checks): render.registry.choose picks OVRTX or Nyx for this host and scene and the
    summary's ``renderer_choice`` says which and why. ``fallback``: the renderer_choice of a redone render
    (render_recording). ``live_textures``: refuse a named renderer that cannot draw the scene's changing textures
    (render.registry.texture_issue), as 'auto' does; else it draws them still.

    ``cameras``: view names in panel order, ``overview`` and designated camera ids (default: overview, then every
    designated camera; with an ``out`` mapping its keys). ``size``: the overview panel; designated cameras render at
    its height with their own aspect. ``extra_cameras``: camera-rig rows (``ars.camera-rig.v1`` cameras) added to the
    scene's rig for this render only, e.g. a source frame's estimated camera; name them in ``cameras`` to draw them.
    ``start``/``end``: video seconds of the recorded timeline. ``overlay`` False writes the plain panels (no time bar
    or view names); ``encoder``: H.264 settings {crf, preset} (default crf 22, preset fast). ``source`` None renders the start state of ``scene``
    (stills only). Raises ValueError with the renderer's reason code
    when it cannot draw this scene or a view on this host."""
    from PIL import Image, ImageDraw, ImageFont
    from ars.base.records.artifacts import artifact_home, checked_root
    from ars.base.contracts.render.camera import recording_width
    from ars.base.contracts.render import image_content
    from ars.base.contracts.render.appearance import APPEARANCE_ENV
    from ars.base.records.samples import read_samples
    from ars.world.physics.core.render_export import RecordedPoses
    from ars.base.project.loading import load_project
    from ars.base.project.media import Video
    from ars.world.render.cameras import bind_camera_rig, camera_poses_from_bodies
    from ars.world.render.contract import pinhole_view
    from ars.world.render.registry import (DEFAULT, PURPOSES, appearance as scene_appearance, choose, renderers,
                                           segment_renderer, stage_shapes, texture_issue)
    from ars.world.render.scene import render_scene
    from ars.world.scene.compiler import compile_scene

    if view not in VIEWS:
        raise ValueError(f'VIEW_UNKNOWN: {view!r}; one of {VIEWS}')
    split = isinstance(out, dict)
    physics = view == 'physics'
    if physics:  # composed from newton_warp segment + depth renders
        renderer, options = 'newton_warp', None
    timings = {}
    clock = time.perf_counter()
    cache = checked_root(cache or os.environ.get('ARS_CACHE_ROOT') or artifact_home()['path'] / 'cache')
    stills = [float(seconds) for seconds in stills]
    if source is None:  # the scene's start state, read after compiling
        if scene is None:
            raise ValueError('SCENE_REQUIRED: a samples file, or a scene to render in its start state')
        samples_path, samples, video, stills = None, None, False, [0.]
        scene_path, provenance = resolve_scene(None, None, scene=scene, scene_commit=scene_commit, cache=cache)
    else:
        samples_path = find_samples(source)
        samples = read_samples(samples_path, array_keys=('particle_q', 'particle_qd'))
        scene_path, provenance = resolve_scene(samples_path, samples[0], scene=scene, scene_commit=scene_commit, cache=cache)
        times = timeline(samples, reset_gap_s)
        indices = frame_indices(times, fps, speed, start, end)
        outside = [seconds for seconds in stills if not times[0] <= seconds <= times[-1]]
        if outside:
            raise ValueError(f'STILL_OUT_OF_RANGE: {outside}; the recorded timeline is {times[0]:g}..{times[-1]:g} s')
    timings['read_s'] = time.perf_counter() - clock

    specs = renderers()
    choice = fallback  # renderer 'auto' or 'check' (registry.PURPOSES): resolved by registry.choose once compiled

    def resolve(renderer):
        if renderer not in specs and renderer.startswith('ovrtx_'):  # a known id this host cannot offer
            raise ValueError(f'OVRTX_UNAVAILABLE: {renderer} is not installed or is switched off here; this host offers '
                             f'{sorted(specs)} or {" / ".join(PURPOSES)}')
        if renderer not in specs:
            raise ValueError(f'RENDERER_UNKNOWN: {renderer}; this host offers {sorted(specs)} or {" / ".join(PURPOSES)}')
        resolved = specs[renderer].resolve_options(options or {})
        if isinstance(resolved, str):
            raise ValueError(f'{resolved}: {renderer} options {options}')
        return specs[renderer], resolved
    if renderer not in PURPOSES:
        spec, resolved = resolve(renderer)
    workdir = tempfile.TemporaryDirectory(prefix='ars-recording-', ignore_cleanup_errors=True)
    profile = provenance.pop('appearance', None)  # the profile the recorded run's editor rendered with
    previous = os.environ.get(APPEARANCE_ENV)
    shown_appearance = (str(appearance) if appearance is not None else 'recording link' if profile is not None
                        else previous or 'default stage')
    if appearance is None and profile is not None:
        appearance = Path(workdir.name) / 'appearance.json'
        appearance.write_text(json.dumps(profile), encoding='utf-8')
    if appearance is not None:
        os.environ[APPEARANCE_ENV] = str(appearance)
    clock = time.perf_counter()
    config, _ = load_project(scene_path)
    shown_appearance += ''.join(f' + scene {name}' for name in ('lighting', 'looks') if getattr(config, name))
    # Only poses are drawn (the start state or recorded samples): no warmup control blocks, and no solver options (they
    # never change geometry, and a backend-only one such as MuJoCo C speculative contacts must not block a GPU render).
    from dataclasses import replace
    execution = compile_scene(replace(config, solver_options=None), device=device, use_cuda_graph=False, cache=cache,
                              warmup=False)
    backends, masker, physical, render_warnings, writers = [], [], [], [], []  # masker: newton_warp segment renderer locating the default stage floor
    try:
        timings['compile_s'] = time.perf_counter() - clock
        if samples and config.cuts_topology:
            execution.restore_geometry(samples[0]["cut_history"])
        description = render_scene(execution)
        poses = RecordedPoses(execution)
        if samples is None:
            samples = [execution.snapshot()]
            times, indices = timeline(samples), np.zeros(1, dtype=int)
        if list(description.body_labels) != list(samples[0]['body_names']):
            raise ValueError(f'RECORDING_SCENE_MISMATCH: the bodies of {scene_path} ({len(description.body_labels)}) '
                             f'differ from the recording ({len(samples[0]["body_names"])})')
        if renderer in PURPOSES:  # the one choice rule: OVRTX where the host and the scene allow it, else Nyx
            requested = renderer
            renderer, note = choose(execution, PURPOSES[requested], registry=specs, device=device)
            choice = dict(requested=requested, renderer=renderer, note=note)
            print(f'renderer {requested}: {renderer}' + (f' ({note})' if note else ''), file=sys.stderr)
            spec, resolved = resolve(renderer)
        # A named renderer: the same availability rule choose applies.
        reason = spec.availability(execution) or (texture_issue(spec, execution) if live_textures else None)
        if reason is not None:
            raise ValueError(f'{reason}: renderer {renderer} cannot draw {scene_path} on {device}')
        if extra_cameras:  # this render's own cameras; the scene and its rig stay as committed
            from ars.base.contracts.render.camera import Camera, CameraRig
            rows = (*(config.camera_rig.cameras if config.camera_rig else ()), *(Camera.from_dict(row) for row in extra_cameras))
            ids = [c.id for c in rows]
            if len(set(ids)) != len(ids):  # one id per slot, or a view would draw another camera's pose
                raise ValueError(f'CAMERA_DUPLICATE: {sorted({i for i in ids if ids.count(i) > 1})}')
            # Built directly, not by CameraRig.from_dict: the rig's MAX_PIXELS budget is for the scene's own cameras,
            # and a render-only camera never joins it (the render sets its own panel size).
            config = replace(config, camera_rig=CameraRig(rows))
        rig = {c.id: c for c in (config.camera_rig.cameras if config.camera_rig else ())}
        names = list(out) if split else list(cameras or dict.fromkeys([OVERVIEW, *rig]))
        unknown = [n for n in names if n != OVERVIEW and n not in rig]
        if unknown:
            raise ValueError(f'CAMERA_UNKNOWN: {unknown}; scene cameras are {[OVERVIEW, *rig]}')
        body_q = [np.asarray(s['body_q'], dtype=np.float64) for s in samples]
        particle_q = None
        particle_flags = None
        effect_q = None
        p_spans = (description.particle_surfaces + description.particle_splats + description.particle_tubes
                   + tuple((name, start, end) for name, source, start, end, *_ in description.strands if source == 'particle'))
        e_spans = (description.effect_surfaces
                   + tuple((name, start, end) for name, source, start, end, *_ in description.strands if source == 'effect'))
        if p_spans:
            if any('particle_q' not in sample for sample in samples):
                raise ValueError('RECORDING_SCENE_MISMATCH: recording lacks particle positions')
            # One array per sample: cutting a cable adds vertices, so samples after a cut hold more positions; the
            # samples of the first sample's pieces must match the scene drawn for them.
            particle_q = [np.asarray(sample['particle_q'], dtype=np.float32) for sample in samples]
            count = max(row[2] for row in p_spans)
            if any(q.shape != (count, 3) for q, sample in zip(particle_q, samples)
                   if sample.get('cut_history', []) == samples[0].get('cut_history', [])):
                raise ValueError('RECORDING_SCENE_MISMATCH: particle positions differ from scene')
            if all('particle_flags' in sample for sample in samples):
                particle_flags = [np.asarray(sample['particle_flags'], dtype=np.int32) for sample in samples]
        if e_spans:
            key = 'effect_q' if (p_spans or 'effect_q' in samples[0]) else 'particle_q'
            if any(key not in sample for sample in samples):
                raise ValueError('RECORDING_SCENE_MISMATCH: recording lacks effect vertex positions')
            effect_q = [np.asarray(sample[key], dtype=np.float32) for sample in samples]
            count = max(row[2] for row in e_spans)
            if any(q.shape != (count, 3) for q, sample in zip(effect_q, samples)
                   if sample.get('cut_history', []) == samples[0].get('cut_history', [])):
                raise ValueError('RECORDING_SCENE_MISMATCH: effect vertex positions differ from scene')
        width = size[0]
        views = []
        for name in names:
            height = (heights or {}).get(name, size[1])
            camera = rig.get(name)
            w = recording_width(name, camera.width if camera else None, camera.height if camera else None, height, width)
            if camera is None:
                f = (height / 2) / math.tan(math.radians(45) / 2)
                frame_pts = []
                if particle_q is not None:
                    for i in indices:
                        pts = particle_q[i]
                        if particle_flags is not None:
                            pts = pts[(particle_flags[i] & 1) != 0]
                        if len(pts):
                            frame_pts.append(pts)
                if effect_q is not None:
                    frame_pts.extend(effect_q[i] for i in indices)
                matrix = overview_pose(description, tuple(b.instance + '/' for b in execution.model_bindings), [body_q[i] for i in indices
                                       if samples[i]["body_names"] == samples[0]["body_names"]] or [body_q[0]],
                                       particle_q=np.concatenate(frame_pts) if frame_pts else None)
                views.append(_view(w, height, f, f, (w - 1) / 2, (height - 1) / 2, matrix, resolved))
                continue
            if physics and camera.lens:
                raise ValueError(f'VIEW_UNSUPPORTED: the physics view draws pinhole cameras; {name} is a fisheye')
            drawn = camera.view(w, height)
            if spec.capabilities.intrinsics == 'centered_square' and not camera.lens:  # as the workbench looks through a camera
                drawn['intrinsics'].update(cx=(w - 1) / 2, cy=(height - 1) / 2)
            views.append(dict(drawn, world_from_optical=np.eye(4).tolist(), options=resolved))
        bound = bind_camera_rig(execution, config.camera_rig) if rig else ()
        slots = {name: i for i, name in enumerate(rig)}
        for name, view in zip(names, views):
            issue = spec.view_issue(view)
            if issue is not None:
                raise ValueError(f'{issue}: renderer {renderer} cannot draw camera {name} ({view["intrinsics"]})')
        clock = time.perf_counter()
        limit = spec.capabilities.max_views_per_call
        groups = [list(range(len(views)))] if limit == 0 or limit >= len(views) else [[i] for i in range(len(views))]
        def open_backends():
            if physics:
                from ars.world.render.physics_view import PhysicsView
                physical.append(PhysicsView(execution, render_scene(execution)))
                return
            for _ in groups:
                backend = spec.create(execution, workdir.name)
                if hasattr(backend, 'cache_dir'):
                    backend.cache_dir = cache
                backends.append(backend)

        open_backends()
        stage = np.asarray(sorted(() if physics else stage_shapes(description, scene_appearance(execution))), dtype=np.int64)

        def open_masker():
            if len(stage):
                masker.append(segment_renderer(execution))
        open_masker()
        font = ImageFont.load_default(size=14)
        bar = BAR if overlay else 0
        # One video per target: the panels of its views side by side (an ``out`` mapping: one view each).
        targets = ([(Path(out[name]), [i]) for i, name in enumerate(names)] if split
                   else [(Path(out), list(range(len(views))))])
        if video and not split and len({v['height'] for v in views}) > 1:
            raise ValueError(f'VIEW_UNSUPPORTED: one video needs one panel height ({heights})')
        sizes, writers, last = [], [], [None] * len(targets)
        for path, group in targets:
            path.parent.mkdir(parents=True, exist_ok=True)
            w, h = sum(views[i]['width'] for i in group), views[group[0]]['height']
            sizes.append((w + w % 2, h + bar + h % 2))
            writers.append(Video(path, sizes[-1], fps, **(encoder or {})) if video else None)
        timings['setup_s'] = time.perf_counter() - clock

        def emit(images, masks, index):  # encoder thread: measures, overlay and H.264 of one frame while the next renders
            if images is not None:
                for name, image, mask in zip(names, images, masks):
                    row = image_content.stats(image, mask)
                    content_frames[name].append([round(float(times[index]), 4), row['p99'], row['foreground']])
                    tones[name].append(image_content.tone(image))
            list(writing.map(lambda k: write(k, images, index), range(len(targets))))  # one thread per video

        def write(k, images, index):
            (_, group), frame_size = targets[k], sizes[k]
            if images is not None:
                sample = samples[index]
                canvas = Image.new('RGB', frame_size)
                canvas.paste(Image.fromarray(np.concatenate([images[i] for i in group], axis=1)), (0, bar))
                if overlay:
                    draw = ImageDraw.Draw(canvas)
                    draw.text((6, 3), f't {times[index]:7.2f} s   step {sample["step"]}   gen {sample.get("generation", 0)}   '
                                      f'x{speed:g}   {"physics view" if physics else renderer}', fill=(255, 255, 255), font=font)
                    x = 0
                    for i in group:
                        draw.text((x + 6, BAR + 4), names[i], fill=(255, 230, 80), font=font, stroke_width=2,
                                  stroke_fill=(0, 0, 0))
                        x += views[i]['width']
                last[k] = np.asarray(canvas)
            writers[k].write(last[k])

        lighting = None

        def draw(index):
            nonlocal poses, bound, lighting
            if config.cuts_topology and execution.geometry.history != samples[index]['cut_history']:
                for backend in backends + masker + physical:
                    backend.close()
                backends.clear()
                masker.clear()
                physical.clear()
                execution.restore_geometry(samples[index]['cut_history'])
                poses = RecordedPoses(execution)
                bound = bind_camera_rig(execution, config.camera_rig) if rig else ()
                open_backends()
                open_masker()
            writing = effect(execution, 'writing')
            if writing:
                for display in writing.displays:
                    text = samples[index]['surface_canvas'][display.spec.name]['text']
                    if text != display.text:
                        display.text = text
                        display.draw()
            wiping = effect(execution, 'wiping')
            if wiping:
                import base64
                import zlib
                for field in wiping.render().values():
                    row = samples[index]['surface_state'][field.spec['name']]
                    raw = zlib.decompress(base64.b64decode(row['mask']))
                    mask = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 255
                            if 'revision' in row else np.frombuffer(raw, dtype=np.float32))
                    mask = mask.reshape(field.initial.shape)
                    color = None
                    if 'color' in row and field.has_color_map:
                        raw_c = zlib.decompress(base64.b64decode(row['color']))
                        color = (np.frombuffer(raw_c, dtype=np.uint8).astype(np.float32) / 255).reshape((*field.initial.shape, 3))
                    if not np.array_equal(mask, field.mask) or (color is not None and not np.array_equal(color, field.color_map)):
                        field.restore(mask, color=color)
            place(index)
            for backend in backends:  # object look (Nyx) from the recorded state, never by re-running scripts
                backend.set_object_states(samples[index].get('object_states', {}))
            images = [None] * len(views)
            for backend, group in zip(backends, groups):
                job = backend.render(poses.state, [pinhole_view(views[i]) for i in group], frozenset({'color'}))
                for i, result in zip(group, backend.finish(job)):
                    images[i] = np.asarray(result['color'])
            if lighting is None and renderer == 'nyx_fast' and backends:
                try:
                    lighting = dict(sample=int(index), **backends[0].lighting_diagnostic())
                except Exception as exc:
                    # A diagnostic failure must not discard the rendered still or change its status.
                    lighting = dict(sample=int(index), unavailable=str(exc))
            for i, view in enumerate(views if physical else ()):
                images[i] = physical[0].render(poses.state, pinhole_view(view))
            masks = [None] * len(views)
            for i, view in enumerate(views if masker else ()):  # at the measures' pixel stride only
                segment = masker[0].render(poses.state, [pinhole_view(strided(view))], frozenset({'segment'}))[0]['segment']
                masks[i] = np.isin(segment, stage)
            return images, masks

        def strided(view):  # the view sampled at image_content.STRIDE: its pixel (r, c) is the full view's (r*S, c*S)
            step, k = image_content.STRIDE, view['intrinsics']
            return dict(view, width=-(-view['width'] // step), height=-(-view['height'] // step),
                        intrinsics=dict(k, fx=k['fx'] / step, fy=k['fy'] / step, cx=k['cx'] / step, cy=k['cy'] / step))

        def place(index):  # recorded poses and the mounted cameras' poses at sample index
            poses.set(body_q[index], particle_q[index] if particle_q is not None else None,
                      effect_q=effect_q[index] if effect_q is not None else None,
                      particle_flags=particle_flags[index] if particle_flags is not None else None)
            mounted = [matrix for _, matrix in camera_poses_from_bodies(bound, body_q[index])]
            for name, view in zip(names, views):
                if name in slots:
                    view['world_from_optical'] = mounted[slots[name]].tolist()
                    view['near_m'] = bound[slots[name]].near_m

        geometry = None
        if check_geometry:
            from ars.world.render import geometry_check
            first = int(indices[0]) if video else int(frame_indices(times, 1., 1., stills[0], stills[0])[0])
            place(first)
            silhouette = geometry_check.silhouettes(execution, description, poses.state, [pinhole_view(v) for v in views])
            geometry = dict(geometry_check.check(description, body_q[first], silhouette, names), sample=first)

        cuts = np.asarray(sample_resets(samples) if samples else [], dtype=np.int64)
        render_times, shown, pending = [], None, None

        def forget_history():
            for backend in backends:
                getattr(backend, 'reset_history', lambda: None)()

        content_frames, tones = {name: [] for name in names}, {name: [] for name in names}
        encoder, writing = ThreadPoolExecutor(1), ThreadPoolExecutor(len(targets))
        clock = time.perf_counter()
        render_started = time.monotonic()
        try:
            for number, index in enumerate(indices if video else ()):
                images = masks = None
                if index != shown:
                    if forgets_history(shown, index, cuts):
                        forget_history()
                    started = time.perf_counter()
                    images, masks = draw(index)
                    render_times.append(time.perf_counter() - started)
                    shown = index
                if pending is not None:
                    pending.result()
                pending = encoder.submit(emit, images, masks, index)
                emit_progress("frame", number + 1, len(indices), render_started)
                if number == 0:  # the first frame builds the renderer's scene (Nyx: torch import, scene load)
                    timings['first_frame_s'], clock = time.perf_counter() - clock, time.perf_counter()
            if pending is not None:
                pending.result()
        finally:
            encoder.shutdown()
            writing.shutdown()
        for writer in writers:
            if writer is not None:
                writer.close()
        timings['frames_s'] = time.perf_counter() - clock  # every frame after the first, overlay and encoding included
        timings['render_s'] = sum(render_times[1:])
        still_rows = []
        homes = {names[i]: path for path, group in targets for i in group}
        for number, seconds in enumerate(stills, 1):
            index = int(frame_indices(times, 1., 1., seconds, seconds)[0])
            if forgets_history(shown, index, cuts, still=True):
                forget_history()
            shown = index
            for name, image, mask in zip(names, *draw(index)):
                path = homes[name].with_name(f'{homes[name].stem}-{name}-{seconds:.2f}s.png')
                Image.fromarray(np.asarray(image)[..., :3]).save(path)
                still_rows.append(dict(view=name, time_s=float(seconds), sample=index, step=samples[index]['step'],
                                       path=str(path), sha256=_sha256(path),
                                       content={**image_content.stats(image, mask), **image_content.tone(image)}))
            emit_progress("still", number, len(stills), render_started)
        for backend in backends:
            for key, value in backend.notes.items():
                field, reason = key if isinstance(key, tuple) else (key, value)
                msg = f'{renderer}: {field}: {reason}'
                if msg not in render_warnings:
                    render_warnings.append(msg)
    except BaseException:
        for writer in writers:  # a failed render leaves no open file (render_recording may redo it at the same path)
            if writer is not None:
                try:
                    writer.close()
                except Exception:  # noqa: BLE001 - the render's own error is the one reported
                    pass
        raise
    finally:
        for backend in backends + masker + physical:
            backend.close()
        execution.close()
        workdir.cleanup()
        if appearance is not None:
            if previous is None:
                del os.environ[APPEARANCE_ENV]
            else:
                os.environ[APPEARANCE_ENV] = previous
    summaries = {}
    for (path, group), frame_size in zip(targets, sizes):
        shown_names = [names[i] for i in group]
        frames = {name: content_frames[name] for name in shown_names}
        content, problems = image_content.judge(frames if video else {})
        for name, view in content.items():  # the view's tone over its rendered frames (luma mean and std, averaged)
            if tones.get(name):
                view.update({key: round(float(np.mean([row[key] for row in tones[name]])), 4) for key in ('mean', 'std')})
        summary = dict(schema='ars.recording-video.v1', video=str(path) if video else None,
                       video_sha256=_sha256(path) if video else None, samples=str(samples_path) if samples_path else None,
                       samples_sha256=_sha256(samples_path) if samples_path else None, scene=str(scene_path),
                       provenance=provenance, renderer=renderer, ray_traced=spec.ray_traced, options=resolved, device=device,
                       appearance=shown_appearance,
                       cameras=shown_names, size=list(frame_size), fps=fps, speed=speed, frames=len(indices) if video else 0,
                       renders=len(render_times), stills=[row for row in still_rows if row['view'] in shown_names],
                       duration_s=float(times[indices[-1]] - times[indices[0]]),
                       render_fps=(len(render_times) - 1) / timings['render_s'] if timings['render_s'] else None,
                       video_fps=(len(indices) - 1) / timings['frames_s'] if video and len(indices) > 1 else None,
                       timings=timings, frame_samples=indices.tolist(),
                       content=dict(limits=image_content.LIMITS, views=content), content_frames=frames if video else {},
                       view='physics' if physics else 'final', geometry=geometry, warnings=[*(geometry['warnings'] if geometry else ()), *render_warnings],
                       problems=problems, status='FAIL' if problems else 'PASS')
        if lighting is not None:
            summary['lighting_diagnostic'] = lighting
        if choice is not None:
            summary['renderer_choice'] = choice
        Path(str(path) + '.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
        summaries[shown_names[0] if split else None] = {k: v for k, v in summary.items()
                                                        if k not in ('frame_samples', 'content_frames')}
    return summaries if split else summaries[None]
