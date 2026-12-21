"""Capture all RGB-D cameras (a fisheye camera: colour only) at one owner-thread state boundary."""
import hashlib
from ars.base.contracts.render.camera import CameraRig
from ars.base.records.png import encode_rgb


def _soft_shapes(rows, backend, state, camera, frame, matrix, count):
    """The frame's shape image with every particle, cloth and soft-body pixel (Newton gives all of them one id below 0)
    as shape ``count + row`` of the ``rows`` of ``particle_reflectance``."""
    import numpy as np
    shape, depth = frame['segment'].copy(), frame['depth_z']
    v, u = np.nonzero((shape < 0) & (depth > 0))
    owner = 0
    if len({albedo for *_, albedo in rows}) > 1:
        fx, fy, cx, cy = camera.calibration()
        z = depth[v, u]
        points = np.stack(((u - cx) / fx * z, (v - cy) / fy * z, z), axis=1)
        owner = backend.nearest_span(state, [row[:2] for row in rows], points @ matrix[:3, :3].T + matrix[:3, 3])
    shape[v, u] = count + owner
    return shape


def _sensor_depth(execution, backend, state, camera, frame, matrix, rig_sha256, sequence):
    import torch
    import warp as wp
    from ars.world.render.scene import particle_reflectance, render_scene, shape_reflectance
    from ars.world.render.sensor.depth import DepthSensorModel, reflectance_tables
    colors = wp.to_torch(backend.tiled.shape_color)
    device = colors.device
    seed = lambda text: int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big')
    model = DepthSensorModel(camera.resolved_model, camera.width, camera.height, camera.calibration()[0], device=device,
                             seed=seed(f'{rig_sha256}:{camera.id}'))
    generator = torch.Generator(device=device).manual_seed(seed(f'{rig_sha256}:{camera.id}:{sequence}'))
    ideal = torch.as_tensor(frame['depth_z'], device=device)[None]
    rgb = torch.as_tensor(frame['color'], device=device)[None]
    description = render_scene(execution)
    rows = particle_reflectance(execution, description, backend.extra_rows)
    ir, texture = reflectance_tables(len(colors), shape_reflectance(execution, description, device), device)
    seg = _soft_shapes(rows, backend, state, camera, frame, matrix, len(colors)) if rows else frame['segment']
    # The particle sets follow the model's shapes in the tables.
    reflectance = (torch.cat((ir, ir.new_tensor([albedo for *_, albedo in rows]))),
                   torch.cat((texture, texture.new_ones(len(rows)))))
    colors = torch.cat((colors, colors.new_zeros(len(rows), 3)))
    return model.from_render(ideal, torch.as_tensor(seg, device=device)[None], colors, rgb, generator,
                             reflectance)[0].cpu().numpy()


def capture_many(execution, context, rig_value, sequence, *, backend=None, views=None, worker_session_id=None, together=False):
    import numpy as np
    from ars.world.render.capture import capture_many as capture_frames
    from ars.world.render.registry import RENDERERS
    from ars.world.render.cameras import bind_camera_rig, resolve_camera_poses
    rig = CameraRig.from_dict(rig_value, execution.config.model_robots)
    bound = bind_camera_rig(execution, rig)
    owned = backend is None
    if owned:
        backend = RENDERERS['newton_warp'].create(execution, context.temporary / f'observation-{sequence:08d}')
        views = [dict(c.view(), options={}) for c in rig.cameras]
    outputs = frozenset({'color', 'depth_z'} if owned else {'color'})
    if owned and any(c.depth_model for c in rig.cameras):
        outputs |= {'segment'}
    try:
        # No physics step may run between pose resolution, rendering and snapshot capture.
        with execution.read_state() as state:
            resolved = resolve_camera_poses(bound, state)
            frames = capture_frames(backend, state,
                                    [dict(view, world_from_optical=matrix, near_m=item.near_m)
                                     for (_, matrix), view, item in zip(resolved, views, bound)],
                                    outputs, together=together)
            images = {camera.id: dict(rgb=frame['color'], **({'depth': frame['depth_z']} if owned and not camera.lens else {}))
                      for (camera, _), frame in zip(resolved, frames)}
            for (camera, matrix), frame in zip(resolved, frames):
                if owned and camera.depth_model:
                    images[camera.id].update(depth_ideal=frame['depth_z'],
                        depth=_sensor_depth(execution, backend, state, camera, frame, matrix, rig.sha256, sequence))
            snapshot = execution.snapshot()
    finally:
        if owned:
            backend.close()
    if context is None:
        return images, snapshot
    if worker_session_id is not None:
        labels = dict(step=snapshot['step'], generation=snapshot['generation'], worker_session_id=worker_session_id)
        results = []
        for camera in rig.cameras:
            rgb = images[camera.id]['rgb']
            raw = encode_rgb(camera.width, camera.height, rgb.tobytes())
            name = f'designated-{sequence:08d}-{camera.id}.png'
            with (context.path / name).open('xb') as stream:stream.write(raw)
            results.append(dict(camera=camera.id, **labels, width=camera.width, height=camera.height,
                                image=dict(file=name, mime_type='image/png', sha256=hashlib.sha256(raw).hexdigest())))
        return dict(cameras=results), snapshot
    prefix = f'observation-{sequence:08d}'
    cameras = {}
    for camera, matrix in resolved:
        files = {}
        for channel in images[camera.id]:
            name = prefix + '-' + camera.id + '-' + channel + ('.png' if channel == 'rgb' else '.npz')
            target = context.path / name
            with target.open('xb') as stream:
                if channel == 'rgb':
                    stream.write(encode_rgb(camera.width, camera.height, images[camera.id]['rgb'].tobytes()))
                else:
                    np.savez_compressed(stream, depth=images[camera.id][channel])
            files[channel] = dict(file=name, sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        fx, fy, cx, cy = camera.calibration()
        cameras[camera.id] = dict(width=camera.width, height=camera.height,
            intrinsics=[[fx, 0., cx], [0., fy, cy], [0., 0., 1.]],
            world_from_optical=matrix.tolist(), files=files, **{k: v for k, v in camera.view().items() if k == 'lens'})
    observation = dict(schema='ars.camera-observation.v1', identity=context.identity(),
        capture_id=prefix, origin='worker_newton_tiled', rig=rig.to_dict(), rig_sha256=rig.sha256,
        cameras=cameras, **{k: snapshot[k] for k in ('generation', 'step', 'time_s', 'world_id', 'config_sha256')})
    # CommandService publishes the manifest only after attaching its durable state frame.
    return observation, snapshot


class KeptRenderer:
    """The renderer of the last designated capture, kept for the next one. Building it (scene files, textures, the
    renderer itself) takes most of a capture; it draws any later state of the same execution and generation.
    ``device``: the execution's; ``use``: which renderer draws and why (camera_use), before the first capture the planned one."""

    def __init__(self, use=None, device='cuda:0'):
        self.key = self.built = None
        self.use, self.device = use, device

    def take(self, key, build):
        if self.key != key:
            self.close()
            self.built, self.key = build(), key
        return self.built

    def close(self):
        built, self.built, self.key = self.built, None, None
        if built is not None:
            built[0].close()


def camera_use(execution, views, renderer_id, create=lambda spec: None, device='cuda:0'):
    """(what `create` made, spec or None, record) of the first candidate that draws `views` and starts. The record:
    requested, renderer (None: none can), note (why it is not the requested one, and what it does not draw)."""
    from ars.world.render.registry import RENDERERS, candidates, texture_issue
    from ars.world.render.contract import RendererStartError
    order, note = candidates(execution, renderer_id, device)
    notes = [note] if note else []
    for name in order:
        spec = RENDERERS[name]
        reason = spec.availability(execution) or next(filter(None, map(spec.view_issue, views)), None)
        if reason is None:
            try:
                made = create(spec)
            except RendererStartError as error:
                reason = str(error)[:400]
            else:
                lost = texture_issue(spec, execution)
                return made, spec, dict(requested=renderer_id, renderer=name, note='; '.join([*notes, *([lost] if lost else [])]))
        if name == order[0]:   # the others only stand in for it
            notes.append(f'{name} cannot draw here ({reason})')
    return None, None, dict(requested=renderer_id, renderer=None, note='; '.join(notes))


def _designated_renderer(execution, views, renderer_id, workdir, device):
    """(renderer, its spec, names it cannot draw, camera_use record) for `views`: `renderer_id`, else another that
    supports the scene."""
    from ars.world.render.registry import RENDERERS
    renderer, spec, use = camera_use(execution, views, renderer_id, lambda spec: spec.create(execution, workdir), device)
    if spec is not None:
        return renderer, spec, [], use
    from ars.world.render.scene import clear_surfaces, render_scene
    scene = render_scene(execution)
    missing = clear_surfaces(execution) + [row[0] for row in scene.surface_fluid_meshes]
    missing += [name for name, _, _, triangles, _ in scene.particle_surfaces if not len(triangles)]
    spec = RENDERERS['newton_warp']
    if not missing:
        raise ValueError(spec.availability(execution) or 'no renderer supports designated views')
    use.update(renderer=spec.id, note='; '.join(filter(None, (use['note'], 'not drawn: ' + ', '.join(missing)))))
    return spec.create(execution, workdir), spec, missing, use


def capture_designated(execution, context, names, sequence, worker_session_id, *, renderer_id=None, kept=None):
    """Render scene-declared RGB cameras at one owner boundary; return no world poses. `kept`: a KeptRenderer whose
    owner closes it; without one the renderer lives for this call."""
    from ars.world.render.registry import CAMERA_RENDERERS
    rig = execution.config.camera_rig
    if rig is None:raise ValueError('scene has no designated cameras')
    cameras = {camera.id: camera for camera in rig.cameras}
    if set(names) - cameras.keys():raise ValueError('unknown designated camera')
    selected = CameraRig(tuple(cameras[name] for name in names))
    renderer_id = execution.config.camera_renderer if renderer_id is None else renderer_id
    if renderer_id not in CAMERA_RENDERERS:raise ValueError('unknown camera renderer: ' + renderer_id)
    views = [c.view() for c in selected.cameras]
    workdir = context.temporary / f'designated-{sequence:08d}'
    held = kept or KeptRenderer()
    try:
        renderer, spec, missing, use = held.take((id(execution), execution.generation, renderer_id, tuple(names)),
                                            lambda: _designated_renderer(execution, views, renderer_id, workdir, held.device))
        held.use = dict(use, captured=True)
        for view in views:
            view['options'] = spec.resolve_options({})
        data, state = capture_many(execution, context, selected.to_dict(), sequence,
                                   backend=renderer, views=views, worker_session_id=worker_session_id,
                                   together=spec.capabilities.max_views_per_call == 0)
    except BaseException:
        held.close()
        raise
    if held is not kept:
        held.close()
    if missing:
        for row in data['cameras']:
            row['missing'] = missing
    return data, state


def bound_lidars(config):
    """LiDAR streams of the sensor packs bound on scene robots: `<robot>_<binding>_<stream>` (the camera rig row id
    convention) -> (robot, binding, stream, sensor spec)."""
    from pathlib import Path
    from ars.world.robots.parts.sensors.pack import read_sensor_spec
    found = {}
    for robot in config.model_robots:
        for attachment in robot.attachments:
            if attachment.sensor_sha256:
                spec = read_sensor_spec(Path(attachment.source_root))
                for stream, value in spec['streams'].items():
                    if value['kind'] == 'lidar':
                        found[f'{robot.name}_{attachment.name}_{stream}'] = (robot.name, attachment.name, stream, spec)
    return found


def scan_text(spec, stream):
    """The scan pattern and range of a LiDAR stream in one line."""
    from ars.base.contracts.robots.lidar import lidar_model
    scan, model = lidar_model(spec, stream)
    if scan['kind'] == 'spinning':
        low, high = min(scan['elevations_deg']), max(scan['elevations_deg'])
        text = (f"spinning, {len(scan['elevations_deg'])} channels x {scan['columns']} columns, azimuth "
                f"{scan['azimuth_fov_deg'][0]:g}..{scan['azimuth_fov_deg'][1]:g} deg, elevation {low:g}..{high:g} deg")
    else:
        low, high = scan['elevation_fov_deg']
        text = (f"non-repetitive, {round(scan['points_per_second'] / scan['frame_rate_hz'])} points per frame, "
                f"elevation {low:g}..{high:g} deg")
    return f"{text}, {scan['frame_rate_hz']:g} Hz, range {model['min_range_m']:g}..{model['r1']:g} m at reflectivity " \
           f"{model['rho1']:g}, {max(model['max_range_m'].values()):g} m at the higher one"


def capture_lidars(execution, context, names, sequence, worker_session_id):
    """One scan of each named bound LiDAR (all when `names` is empty) at one owner boundary, through a newton_warp
    scene renderer without the LiDAR's own housing (its renderer's `lidar_scan`) at the site pose cameras bind. Each
    scan is one .npz in the worker folder: measured `range` and `reflectivity` (0 = no return), beam `direction`
    (LiDAR frame), `ring`, `time`, and the privileged ideal channel `range_ideal`, `entity` (index into `entities`,
    -1 = miss) and `world_from_lidar`; the agent tool decides what a session sees."""
    from dataclasses import replace
    from types import SimpleNamespace
    import numpy as np
    from ars.base.contracts.render.camera import CameraMount
    from ars.world.render.cameras import bind_camera_rig, resolve_camera_poses
    from ars.world.render.registry import segment_renderer
    from ars.world.render.scene import particle_reflectance, render_scene, shape_reflectance
    lidars = bound_lidars(execution.config)
    if not lidars:raise ValueError('no LiDAR is bound on a scene robot (ars_robot_bind_sensor with a LiDAR pack)')
    unknown = sorted(set(names) - lidars.keys())
    if unknown:raise ValueError(f'unknown LiDAR {unknown}; bound: {sorted(lidars)}')
    chosen = names or sorted(lidars)
    mounts = [CameraMount('robot_site', (0., 0., 0.), (0., 0., 0., 1.), robot, binding + '__' + spec['streams'][stream]['site'])
              for robot, binding, stream, spec in (lidars[name] for name in chosen)]
    bound = bind_camera_rig(execution, SimpleNamespace(cameras=[SimpleNamespace(mount=mount) for mount in mounts]))
    description = render_scene(execution)
    labels = {shape.index: (description.body_labels[shape.body] if shape.body >= 0 else shape.label).split('/', 1)[0] or 'world'
              for shape in description.shapes}  # scene body or robot instance name; world-fixed shapes by their own label
    entities = sorted(set(labels.values()))
    entity_of = np.full(max(labels) + 2, -1, np.int32)  # shape index + 1 -> entity (-1 = miss)
    for index, label in labels.items():
        entity_of[index + 1] = entities.index(label)
    reflectance = shape_reflectance(execution, description, 'cpu')
    renderers = []
    try:
        for name, item in zip(chosen, bound):
            housing = lidars[name][1] + '__'
            shapes = tuple(replace(s, visual=False) if s.body == item.body_index and s.label.rsplit('/', 1)[-1].startswith(housing)
                           else s for s in description.shapes)
            renderers.append(segment_renderer(execution, replace(description, shapes=shapes, key=description.key + (name,))))
        with execution.read_state() as state:
            poses = resolve_camera_poses(bound, state)
            scans = [renderer.lidar_scan(state, lidars[name][3], lidars[name][2], matrix, sequence, reflectance,
                                         particle_reflectance(execution, description, renderer.extra_rows))
                     for name, renderer, (_, matrix) in zip(chosen, renderers, poses)]
            snapshot = execution.snapshot()
    finally:
        for renderer in renderers:
            renderer.close()
    rows = []
    for name, (_, matrix), scan in zip(chosen, poses, scans):
        robot, binding, stream, spec = lidars[name]
        file = f'lidar-{sequence:08d}-{name}.npz'
        with (context.path / file).open('xb') as target:
            np.savez_compressed(target, range=scan['range'], reflectivity=scan['reflectivity'], direction=scan['direction'],
                                ring=scan['ring'], time=scan['time'], range_ideal=scan['range_ideal'],
                                entity=entity_of[scan['shape'] + 1], entities=np.array(entities), world_from_lidar=matrix)
        rows.append(dict(lidar=name, pack=spec['pack'].rsplit('/', 1)[-1], stream=stream, pattern=scan_text(spec, stream),
                         beams=scan['beams'], step=snapshot['step'], time_s=snapshot['time_s'],
                         generation=snapshot['generation'], worker_session_id=worker_session_id,
                         file=dict(file=file, sha256=hashlib.sha256((context.path / file).read_bytes()).hexdigest())))
    return dict(lidars=rows), snapshot
