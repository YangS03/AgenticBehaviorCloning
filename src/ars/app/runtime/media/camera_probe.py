"""Designated-camera measures of a compiled scene at its current state (checks ROB-06, CAM-03; the mount fields of the removed CAM-04 are still measured).

`measure` binds the scene's camera rig, renders every camera once with newton_warp (colour, depth and segment) and
writes <out>/<id>.png. Per camera it returns the image measures and the pixels of each body in view (body_pixels,
from the segment image: {body label: pixels}); per robot arm (a fixed-base TCP frame of
ars.world.robots.tcp.descriptors) the cameras on a body rigidly attached to the TCP body (no joint between them, fixed joints
followed), where the TCP projects in each, and the image fraction nearer than the TCP (the gripper itself). The checks'
cameras probe calls it on a CPU compile; the editor worker's check world calls it on its own execution.
"""
import json
from pathlib import Path

import numpy as np


def image_measures(rgb, depth, near_m, closer_than=None):
    """Luma mean and std in [0, 1] (Rec. 601 of the 8-bit RGB), the fraction of pixels whose depth hit lies within
    near_m of the lens, the hit fraction and, given closer_than (m), the fraction of pixels hit nearer than it."""
    luma = (np.asarray(rgb, dtype=np.float64)[..., :3] / 255.0) @ np.array([0.299, 0.587, 0.114])
    depth = np.asarray(depth, dtype=np.float64)
    hit = np.isfinite(depth) & (depth > 0)
    out = {"luma_mean": float(luma.mean()), "luma_std": float(luma.std()),
           "near_fraction": float((hit & (depth < near_m)).mean()), "hit_fraction": float(hit.mean())}
    if closer_than is not None:
        out["closer_fraction"] = float((hit & (depth < closer_than)).mean())
    return out


def ray_distance(view, depth):
    """Distance along each pixel's ray (m) of a fisheye ``view``'s depth along the optical axis; 0 stays a miss."""
    from ars.world.render.fisheye.projection import unproject
    v, u = np.indices(depth.shape)
    rays, _ = unproject(view, np.stack([u.ravel(), v.ravel()], axis=-1))
    return depth / np.maximum(rays[:, 2].reshape(depth.shape), 1e-6)


def body_pixels(segment, shape_body, labels):
    """{body label: pixels} of a segment image (shape index per pixel, -1 = miss); world-static shapes are left out."""
    seg = np.asarray(segment).ravel()
    shape_body = np.asarray(shape_body)
    bodies = shape_body[seg[(seg >= 0) & (seg < len(shape_body))]]
    counts = np.bincount(bodies[bodies >= 0], minlength=len(labels))
    return {labels[i]: int(counts[i]) for i in np.flatnonzero(counts)}


def measure(execution, scene, out, near_m, no_rig):
    """{cameras, arms, unsupported} of `execution` (compiled from the scene config `scene`); `no_rig` is the
    `unsupported` text of a scene without designated cameras."""
    import newton
    from ars.world.render.fisheye.projection import project
    from ars.base.records.png import encode_rgb
    from ars.world.robots.tcp import descriptors
    from ars.world.render.cameras import bind_camera_rig, pose_matrix, resolve_camera_poses
    from ars.world.render.registry import RENDERERS
    from ars.world.render.capture import capture_many
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    result = {'cameras': [], 'arms': [], 'unsupported': None}
    model = execution.model
    up = {int(c): (int(p), int(t)) for c, p, t in zip(model.joint_child.numpy(), model.joint_parent.numpy(), model.joint_type.numpy())}

    def rigid_root(body):
        while body in up and up[body][1] == int(newton.JointType.FIXED) and up[body][0] >= 0:
            body = up[body][0]
        return body
    arms = descriptors(execution)
    rig = scene.camera_rig
    issue = None if rig is not None and rig.cameras else no_rig
    if issue is None:
        try:
            bound = bind_camera_rig(execution, rig)
        except ValueError as exc:
            issue = str(exc)
    if issue is None:
        issue = RENDERERS['newton_warp'].availability(execution)
    if issue:
        result['unsupported'] = issue
        return result
    views = [dict(c.view(), options={}) for c in rig.cameras]
    labels = execution.snapshot()['body_names']  # the published body labels (no extra Newton reads here)
    backend = RENDERERS['newton_warp'].create(execution, out)
    try:
        with execution.read_state() as state:
            resolved = resolve_camera_poses(bound, state)
            frames = capture_many(backend, state, [dict(view, world_from_optical=matrix)
                                                   for (_, matrix), view in zip(resolved, views)], frozenset({'color', 'depth_z', 'segment'}))
            bodies = state.body_q.numpy()
    finally:
        backend.close()
    tcps = []
    for arm in arms:
        body = bodies[arm['body_index']]
        local = arm['local_pose']
        tcps.append((pose_matrix(body[:3], body[3:]) @ pose_matrix(local[:3], local[3:]))[:3, 3])
    rows = {}
    shape_body = model.shape_body.numpy()
    owners = np.array([rigid_root(int(b)) for b in shape_body])
    for item, (camera, matrix), frame in zip(bound, resolved, frames):
        rgb, depth = np.asarray(frame['color']), np.asarray(frame['depth_z'])
        if camera.lens:  # off the axis of a wide lens only the distance along the ray says how close a surface is
            depth = ray_distance(camera.view(), depth)
        image = out / (camera.id + '.png')
        image.write_bytes(encode_rgb(camera.width, camera.height, np.ascontiguousarray(rgb[..., :3], dtype=np.uint8).tobytes()))
        rows[camera.id] = (item, matrix, rgb, depth)
        own = {}
        if item.body_index >= 0:
            shapes = np.flatnonzero(owners == rigid_root(item.body_index))
            own['mount_fraction'] = float(np.isin(frame['segment'], shapes).mean())
        own['body_pixels'] = body_pixels(frame['segment'], shape_body, labels)
        result['cameras'].append(dict(**own, id=camera.id, mount=camera.mount.kind, instance=camera.mount.instance,
            site=camera.mount.site, image=str(image), **image_measures(rgb, depth, near_m)))
    for arm, tcp in zip(arms, tcps):
        robot = next(r for r in scene.model_robots if r.name == arm['instance'])
        binding = next(b for b in execution.model_bindings if b.instance == robot.name)
        semantic = binding.semantics
        sites = [stream['site'] for sensor in semantic.get('embedded_sensors', {}).values() for stream in sensor['streams'].values()]
        for a in robot.attachments:
            path = Path(a.pack).with_name('sensor.json')
            if path.exists():
                sites.extend(a.name+'__'+s['site'] for s in json.loads(path.read_text())['streams'].values())
        has_camera = any(owners[binding.sites[s]] == rigid_root(arm['body_index']) for s in sites)
        mounted = []
        for item, matrix, rgb, depth in rows.values():
            if item.body_index < 0 or rigid_root(item.body_index) != rigid_root(arm['body_index']):
                continue
            x, y, z = (np.linalg.inv(matrix) @ np.append(tcp, 1.0))[:3]
            (at,), (seen,) = project(item.camera.view(), [[x, y, z]])
            pixel = [float(v) for v in at] if seen else None
            inside = bool(pixel and 0 <= pixel[0] < item.camera.width and 0 <= pixel[1] < item.camera.height)
            reach = float(np.linalg.norm([x, y, z])) if item.camera.lens else float(z)
            measures = image_measures(rgb, depth, near_m, closer_than=reach if seen else None)
            mounted.append(dict(camera=item.camera.id, mount=item.camera.mount.kind, tcp_depth_m=float(z), tcp_pixel=pixel, tcp_in_view=inside,
                                closer_fraction=measures.get('closer_fraction')))
        result['arms'].append(dict(instance=arm['instance'], tcp=arm['tcp'], site=arm['site'], has_camera=has_camera, cameras=mounted))
    return result
