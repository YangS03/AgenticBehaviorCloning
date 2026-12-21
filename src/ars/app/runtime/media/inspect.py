"""What cameras see of a recorded run or a scene's start state, measured on newton_warp segmentation. Numbers only;
the caller decides what they mean.

One call compiles the scene once and renders every chosen view at every chosen sample:

- views: designated cameras by id (their own intrinsics, scaled to ``height``) and proposed cameras
  ``{id, eye, target, fov_deg (vertical, default 60), width, height}`` that need no scene edit;
- samples: indices into the recording (negative from the end), every ``every``-th sample, and ``moments``
  ``{name, sample, objects}`` (the caller's Goal first-hold samples); without ``at``/``every`` visibility takes
  about 24 samples over the run. Without a recording the start state is sample 0.

Objects are groups of shown shapes: a scene instance (shape labels ``<instance>/...``) or ``<instance>/<pattern>``
(fnmatch on the rest of the shape label). Occluders are named by instance, robots by ``<robot>/<link>``. Measures:

- ``visibility``: per object, view and sample the pixels the object covers rendered alone (``projected_px``), the
  ones it keeps in the full render (``visible_px``, ``visible_frac``) and what covers the rest (``occluders``);
  per object and sample the best view, and the worst of those over the samples;
- ``coverage``: per view and sample the image fraction hit by modelled geometry, by planes and by robots, the empty
  (clear colour) fraction on a coarse grid, and per view one PNG of the samples side by side with empty pixels magenta;
- ``change``: per moment and view, from the start of its interval (the latest earlier moment, else sample 0) to the
  moment, inside the union of the moment objects' visible masks: the fraction of changed pixels (shape, colour or depth differs beyond the tolerances given),
  the mean colour and depth change, and one PNG of the before/after crops;
- ``aabb``: per object and sample its world bounds (shape corner boxes).
"""
from dataclasses import replace
from fnmatch import fnmatch
import math
import os
from pathlib import Path

import numpy as np

SCHEMA = 'ars.view-inspect.v1'
MEASURES = ('visibility', 'coverage', 'change', 'aabb')
GRID = (6, 8)  # coverage grid rows, columns
EMPTY = (255, 0, 255)
DEFAULT_SAMPLES = 24
TOLERANCES = dict(colour=24 / 255, depth_m=.005)


def _instance(description, shape):
    """The scene instance a shape belongs to: its label prefix, or its body's for root bodies (labels without a path)."""
    if '/' in shape.label or shape.body < 0:
        return shape.label.split('/', 1)[0] or 'world'
    return description.body_labels[shape.body].split('/', 1)[0]


def _owner_names(description, robots):
    names = []
    for shape in description.shapes:
        instance = _instance(description, shape)
        if instance in robots and shape.body >= 0:
            instance += '/' + description.body_labels[shape.body].rsplit('/', 1)[-1]
        names.append(instance)
    return names


def _members(description, spec):
    instance, _, pattern = spec.partition('/')
    return {s.index for s in description.shapes if s.visual and _instance(description, s) == instance
            and (not pattern or fnmatch(s.label.split('/', 1)[-1], pattern) or (s.body >= 0 and description.body_labels[s.body] == spec))}


def _only(description, shapes):
    from ars.world.render.scene import shapes_only
    return replace(shapes_only(description), shapes=tuple(replace(s, visual=s.visual and s.index in shapes) for s in description.shapes))


def _round(value, digits=4):
    return None if value is None else round(float(value), digits)


def _view(width, height, fx, fy, cx, cy):
    return dict(width=int(width), height=int(height), intrinsics=dict(fx=fx, fy=fy, cx=cx, cy=cy), options={})


def _views(request, rig, height):
    """[(id, kind, view, camera or None)] for the designated and proposed cameras of the request."""
    from ars.world.render.cameras import look_at_matrix
    out = []
    names = request.get('cameras')
    for name in (list(rig) if names is None else names):
        if name not in rig:
            raise ValueError(f'CAMERA_UNKNOWN: {name}; designated cameras are {list(rig)}')
        camera = rig[name]
        fx, fy, cx, cy = camera.calibration()
        s = min(1., height / camera.height)
        out.append((name, 'designated', {**camera.view(), **_view(round(camera.width * s), round(camera.height * s), fx * s,
                                                                  fy * s, (cx + .5) * s - .5, (cy + .5) * s - .5)}, camera))
    for item in request.get('views') or ():
        width, h = int(item.get('width', 320)), int(item.get('height', 240))
        f = (h / 2) / math.tan(math.radians(float(item.get('fov_deg', 60))) / 2)
        view = _view(width, h, f, f, (width - 1) / 2, (h - 1) / 2)
        view['world_from_optical'] = look_at_matrix(item['eye'], item['target']).tolist()
        out.append((str(item['id']), 'proposed', view, None))
    if not out and set(request['measures']) - {'aabb'}:
        raise ValueError('NO_VIEWS: the scene has no designated cameras; propose views')
    return out


def _before(moment, moments):
    """The sample a moment's interval starts at: the latest earlier moment, else the first sample."""
    return max([m['sample'] for m in moments if m.get('sample') is not None and m['sample'] < moment['sample']], default=0)


def _selection(request, count, moments):
    picked = {}
    for index in request.get('at') or ():
        picked.setdefault(int(index) % count, [])
    every = request.get('every')
    if every is None and not picked:  # visibility covers the whole run by default, the rest its ends or the moments
        every = (max(1, math.ceil(count / DEFAULT_SAMPLES)) if 'visibility' in request['measures']
                 else None if moments else count - 1 or 1)
    if every:
        for index in [*range(0, count, int(every)), count - 1]:
            picked.setdefault(index, [])
    for moment in moments:
        if moment.get('sample') is not None:
            picked.setdefault(moment['sample'], []).append(moment['name'])
            if 'change' in request['measures']:
                picked.setdefault(_before(moment, moments), [])
    return sorted(picked), picked


def _bounds(description, shapes, body_q):
    from ars.world.render.cameras import local_corners, quat_rotate
    points = []
    for shape in description.shapes:
        if shape.index not in shapes or shape.type in ('PLANE', 'HFIELD'):
            continue
        local = np.asarray(shape.local_pose)
        corners = np.array([quat_rotate(local[3:], c) for c in local_corners(description, shape)]) + local[:3]
        if shape.body >= 0:
            pose = body_q[shape.body]
            corners = np.array([quat_rotate(pose[3:], c) for c in corners]) + pose[:3]
        points.append(corners)
    if not points:
        return None
    points = np.concatenate(points)
    return [np.round(points.min(0), 4).tolist(), np.round(points.max(0), 4).tolist()]


def _crop(images, mask, pad=8):
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    top, bottom = max(rows[0] - pad, 0), min(rows[-1] + pad + 1, mask.shape[0])
    left, right = max(cols[0] - pad, 0), min(cols[-1] + pad + 1, mask.shape[1])
    return np.concatenate([image[top:bottom, left:right] for image in images], axis=1)


def inspect(request, goal_moments=None):
    """Run one request (module docstring; fields scene, scene_commit, samples, cameras, views, height, at, every, goals,
    objects, measures, tolerances, out, device, cache). ``goal_moments(goals, samples, articulations)`` turns
    ``goals`` into moments (the caller evaluates Goals; this layer renders only)."""
    from PIL import Image
    from ars.base.records.artifacts import artifact_home, checked_root
    from ars.base.records.samples import read_samples
    from ars.world.physics.core.render_export import RecordedPoses
    from ars.base.project.loading import load_project
    from ars.app.runtime.control.articulation import describe_articulations
    from ars.world.render.cameras import bind_camera_rig, camera_poses_from_bodies
    from ars.world.render.contract import pinhole_view
    from ars.app.runtime.media.recording import find_samples, resolve_scene
    from ars.world.render.registry import RENDERERS, newton_create
    from ars.world.render.scene import render_scene
    from ars.world.scene.compiler import compile_scene

    measures = request.setdefault('measures', list(MEASURES))
    unknown = sorted(set(measures) - set(MEASURES))
    if unknown:
        raise ValueError(f'MEASURE_UNKNOWN: {unknown}; measures are {list(MEASURES)}')
    tolerances = {**TOLERANCES, **(request.get('tolerances') or {})}
    cache = checked_root(request.get('cache') or os.environ.get('ARS_CACHE_ROOT') or artifact_home()['path'] / 'cache')
    out = Path(request['out']) if request.get('out') else None
    samples_path = find_samples(request['samples']) if request.get('samples') else None
    samples = read_samples(samples_path) if samples_path else None
    scene_path, provenance = resolve_scene(samples_path, samples[0] if samples else None, scene=request.get('scene'),
                                           scene_commit=request.get('scene_commit'), cache=cache)
    config, _ = load_project(scene_path)
    execution = compile_scene(config, device=request.get('device', 'cuda:0'), use_cuda_graph=False, cache=cache,
                              warmup=False)  # reads poses only, never steps
    renderers = []
    try:
        reason = RENDERERS['newton_warp'].availability(execution)
        if reason is not None:
            raise ValueError(f'{reason}: newton_warp cannot draw {scene_path}')
        if samples and config.cuts_topology:
            execution.restore_geometry(samples[0]['cut_history'])
        description = render_scene(execution)
        if samples is None:
            samples = [execution.snapshot()]
        elif list(description.body_labels) != list(samples[0]['body_names']):
            raise ValueError(f'RECORDING_SCENE_MISMATCH: the bodies of {scene_path} differ from the recording')
        robots = {b.instance for b in execution.model_bindings}
        owners = _owner_names(description, robots)
        moments = goal_moments(request['goals'], samples, describe_articulations(execution)) if request.get('goals') else []
        instances = sorted({o.split('/', 1)[0] for s, o in zip(description.shapes, owners) if s.type != 'PLANE'} - robots - {'world'})
        objects = request.get('objects') or sorted({o for m in moments for o in m.get('objects', ())}) or instances
        rig = {c.id: c for c in (config.camera_rig.cameras if config.camera_rig else ())}
        views = _views(request, rig, int(request.get('height', 240)))
        designated = [camera for _, _, _, camera in views if camera is not None]
        chosen, labels = _selection(request, len(samples), moments)
        names = []
        matched = set()

        def setup(description):
            for renderer in renderers:
                renderer.close()
            renderers.clear()
            owners = _owner_names(description, robots)
            names.extend(sorted(set(owners) - set(names)))
            owner_of = np.full(max(s.index for s in description.shapes) + 2, -1, dtype=np.int64)
            for shape, owner in zip(description.shapes, owners):
                owner_of[shape.index] = names.index(owner)
            planes = {s.index for s in description.shapes if s.visual and s.type == 'PLANE'}
            robot_shapes = {s.index for s,o in zip(description.shapes, owners) if o.split('/',1)[0] in robots}
            groups = {spec: _members(description, spec) for spec in objects}
            matched.update(spec for spec, shapes in groups.items() if shapes)
            bound = bind_camera_rig(execution, replace(config.camera_rig, cameras=tuple(designated))) if designated else ()
            full = newton_create(execution, None, description)
            renderers.append(full)
            alone = {}
            if 'visibility' in measures:
                for spec, shapes in groups.items():
                    if shapes:
                        alone[spec] = newton_create(execution,None,_only(description,shapes))
                        renderers.append(alone[spec])
                    else:
                        alone[spec] = None
            return RecordedPoses(execution), bound, full, alone, groups, planes, robot_shapes, owner_of

        def render(renderer, view):
            frame, = renderer.finish(renderer.render(poses.state, [pinhole_view(view)], frozenset({'color', 'depth_z', 'segment'})))
            return frame

        frames, visibility, coverage, aabb = {}, [], [], []
        history = None
        for index in chosen:
            sample = samples[index]
            recorded = sample.get('cut_history', [])
            if history != recorded:
                if config.cuts_topology:
                    execution.restore_geometry(recorded)
                description = render_scene(execution)
                poses,bound,full,alone,groups,planes,robot_shapes,owner_of = setup(description)
                history = recorded
            if list(description.body_labels) != sample['body_names']:
                raise ValueError(f'RECORDING_SCENE_MISMATCH: body names differ at sample {index}')
            body_q = np.asarray(sample['body_q'],dtype=np.float64).reshape(-1,7)
            poses.set(body_q)
            mounted = iter(camera_poses_from_bodies(bound, body_q))
            for name, kind, view, camera in views:
                if camera is not None:
                    view['world_from_optical'] = np.asarray(next(mounted)[1]).tolist()
                frame = render(full, view)
                segment = np.asarray(frame['segment'])
                owner = np.where(segment >= 0, owner_of[np.clip(segment, 0, None)], -1)
                frames[index, name] = frame, owner
                for spec, renderer in alone.items():
                    projected = (np.asarray(render(renderer, view)['segment']) >= 0 if renderer is not None
                                 else np.zeros(segment.shape, dtype=bool))
                    total = int(projected.sum())
                    kept = projected & np.isin(segment, list(groups[spec]))
                    by = np.bincount(owner[projected & ~kept] + 1, minlength=len(names) + 1)
                    occluders = sorted(((names[i - 1] if i else 'none', int(n)) for i, n in enumerate(by) if n), key=lambda r: -r[1])
                    visibility.append(dict(object=spec, view=name, sample=index, projected_px=total, visible_px=int(kept.sum()),
                                           visible_frac=_round(kept.sum() / total) if total else None,
                                           occluders=[dict(by=o, frac=_round(n / total)) for o, n in occluders[:4]]))
                if 'coverage' in measures:
                    hit = segment >= 0
                    rows, cols = GRID
                    h, w = hit.shape
                    grid = [[_round(1 - hit[r * h // rows:(r + 1) * h // rows, c * w // cols:(c + 1) * w // cols].mean(), 2)
                             for c in range(cols)] for r in range(rows)]
                    coverage.append(dict(view=name, sample=index, modelled_frac=_round(hit.mean()), empty_frac=_round(1 - hit.mean()),
                                         plane_frac=_round(np.isin(segment, list(planes)).mean()),
                                         robot_frac=_round(np.isin(segment, list(robot_shapes)).mean()), empty_grid=grid))
            if 'aabb' in measures:
                for spec, shapes in groups.items():
                    aabb.append(dict(object=spec, sample=index, bounds=_bounds(description, shapes, body_q) if shapes else None))

        empty = sorted(set(objects)-matched)
        if empty:
            raise ValueError(f'OBJECT_UNKNOWN: {empty} match no shown shape; scene instances are {instances}')
        result = dict(schema=SCHEMA, scene=str(scene_path), provenance=provenance, samples=str(samples_path) if samples_path else None,
                      views=[dict(id=n, kind=k, width=v['width'], height=v['height']) for n, k, v, _ in views],
                      frames=[dict(sample=i, step=samples[i].get('step'), time_s=_round(samples[i].get('time_s')), moments=labels[i])
                              for i in chosen], objects=objects, measures=measures, moments=moments)
        if 'visibility' in measures:
            worst = []
            for spec in objects:
                best = [max((r for r in visibility if r['object'] == spec and r['sample'] == i),
                            key=lambda r: -1 if r['visible_frac'] is None else r['visible_frac']) for i in chosen]
                seen = [r for r in best if r['visible_frac'] is not None]
                low = min(seen, key=lambda r: r['visible_frac']) if seen else None
                worst.append(dict(object=spec, best_view_min_frac=low and low['visible_frac'], at_sample=low and low['sample'],
                                  view=low and low['view'], unseen_samples=[r['sample'] for r in best if r['visible_frac'] is None]))
            summary = []
            for spec in objects:
                for name, *_ in views:
                    rows = [r for r in visibility if r['object'] == spec and r['view'] == name]
                    seen = [r for r in rows if r['visible_frac'] is not None]
                    low = min(seen, key=lambda r: r['visible_frac']) if seen else None
                    summary.append(dict(object=spec, view=name, min_frac=low and low['visible_frac'], at_sample=low and low['sample'],
                                        mean_frac=_round(np.mean([r['visible_frac'] for r in seen])) if seen else None,
                                        unseen=len(rows) - len(seen), occluders_at_min=low['occluders'] if low else []))
            marked = {m['sample'] for m in moments}
            result.update(visibility=visibility, summary=summary, worst=worst,
                          at_moments=[r for r in visibility if r['sample'] in marked])
        if 'coverage' in measures:
            result['coverage'] = coverage
            if out is not None:
                out.mkdir(parents=True, exist_ok=True)
                result['coverage_images'] = []
                for name, *_ in views:
                    tiles = []
                    for index in chosen:
                        frame, owner = frames[index, name]
                        tile = np.asarray(frame['color'])[..., :3].copy()
                        tile[np.asarray(frame['segment']) < 0] = EMPTY
                        tiles.append(tile)
                    path = out / f'coverage-{name}.png'
                    Image.fromarray(np.concatenate(tiles, axis=1)).save(path)
                    result['coverage_images'].append(dict(view=name, samples=chosen, path=str(path)))
        if 'change' in measures:
            change = []
            for moment in moments:
                after = moment.get('sample')
                if not after:
                    change.append(dict(moment=moment['name'], sample=after, reason='holds at the first sample' if after == 0 else 'never holds'))
                    continue
                ids = [names.index(o) for o in names if any(o == s or o.startswith(s + '/') for s in moment['objects'])]
                for name, *_ in views:
                    before = _before(moment, moments)
                    (first, before_owner), (second, after_owner) = frames[before, name], frames[after, name]
                    union = np.isin(before_owner, ids) | np.isin(after_owner, ids)
                    row = dict(moment=moment['name'], view=name, before=before, sample=after, union_px=int(union.sum()))
                    if union.any():
                        a, b = (np.asarray(f['color'], dtype=np.float64)[..., :3] / 255 for f in (first, second))
                        da, db = np.asarray(first['depth_z']), np.asarray(second['depth_z'])
                        sa, sb = np.asarray(first['segment']), np.asarray(second['segment'])
                        colour = np.abs(a - b).max(-1)
                        hits = (sa >= 0) & (sb >= 0)  # depth compares surfaces only, never the empty background
                        both = union & hits
                        segment_change = (before_owner != after_owner) if samples[before].get('cut_history') != samples[after].get('cut_history') else (sa != sb)
                        changed = segment_change | (colour > tolerances['colour']) | (hits & (np.abs(da - db) > tolerances['depth_m']))
                        row.update(changed_frac=_round((changed & union).sum() / union.sum()), colour_change=_round(np.abs(a - b)[union].mean()),
                                   depth_change_m=_round(np.abs(da - db)[both].mean()) if both.any() else None)
                        if out is not None:
                            out.mkdir(parents=True, exist_ok=True)
                            path = out / f'change-{moment["name"]}-{name}.png'
                            Image.fromarray(_crop([np.asarray(first['color'])[..., :3], np.asarray(second['color'])[..., :3]], union)).save(path)
                            row['crops'] = str(path)
                    change.append(row)
            result.update(change=change, tolerances=tolerances)
        if 'aabb' in measures:
            result['aabb'] = aabb
        return result
    finally:
        for renderer in renderers:
            renderer.close()
        execution.close()

