# SPDX-License-Identifier: Apache-2.0
"""Camera math and mounts: pinhole transform helpers, then mount resolution against this model and pose
evaluation on a borrowed state."""
from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass
import numpy as np


def xform_from_matrix(m: np.ndarray) -> np.ndarray:
    """Extract translation and a unit xyzw quaternion from a camera transform."""
    matrix = np.asarray(m, dtype=np.float64)
    rotation = matrix[:3, :3]
    diagonal = rotation.diagonal()
    quaternion = np.empty(4)
    trace = diagonal.sum()
    if trace > 0:
        factor = .5 / np.sqrt(1 + trace)
        skew = rotation - rotation.T
        quaternion[:3] = skew[[2, 0, 1], [1, 2, 0]] * factor
        quaternion[3] = .25 / factor
    else:
        axis = diagonal.argmax()
        next_axis = (axis + 1) % 3
        last_axis = (axis + 2) % 3
        squared = 1 + diagonal[axis] - diagonal[next_axis] - diagonal[last_axis]
        scale = 2 * np.sqrt(max(squared, 1e-12))
        quaternion[axis] = scale * .25
        for other in (next_axis, last_axis):
            quaternion[other] = (rotation[other, axis] + rotation[axis, other]) / scale
        quaternion[3] = (rotation[last_axis, next_axis] - rotation[next_axis, last_axis]) / scale
    return np.concatenate((matrix[:3, 3], quaternion / np.linalg.norm(quaternion)))

def look_at_matrix(eye: Sequence[float], target: Sequence[float], up: Sequence[float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    """Camera-to-world transform with right, down and forward as its columns."""
    origin = np.asarray(eye, dtype=np.float64)
    sight = np.subtract(np.asarray(target, dtype=np.float64), origin)
    distance = np.linalg.norm(sight)
    z = np.array((0., 0., -1.)) if distance < 1e-12 else sight / distance
    vertical = np.asarray(up, dtype=np.float64)
    alignment = z @ (vertical / np.linalg.norm(vertical))
    reference = (0., 1., 0.) if abs(alignment) > .999 else vertical
    x = np.cross(z, reference)
    x /= np.linalg.norm(x)
    axes = np.column_stack((x, np.cross(z, x), z, origin))
    return np.vstack((axes, (0., 0., 0., 1.)))


DEFAULT_NEAR_M = .01  # renderer near clip of a view without a housing of its own (contract.pinhole_view)


@dataclass(frozen=True)
class BoundCamera:
    camera: object
    body_index: int
    body_from_optical: object
    near_m: float = DEFAULT_NEAR_M  # clears the camera's own sensor housing (own_housing_near)


def local_corners(scene, shape):
    from ars.world.render.scene import tessellate
    if shape.type in ('MESH', 'CONVEX_MESH'):
        vertices = np.asarray(scene.meshes[shape.index].vertices) * np.asarray(shape.scale)
    else:
        vertices = tessellate(shape.type, shape.scale)[0]
    low, high = vertices.min(0), vertices.max(0)
    return np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])


def quat_rotate(q, v):
    x, y, z, w = q
    u = np.array([x, y, z])
    return v + 2. * np.cross(u, np.cross(u, v) + w * v)


def own_housing_near(description, body_index, prefix, body_from_optical, margin=.001):
    """Near clip (m) that puts the shown shapes of a camera's own sensor binding behind the image plane.

    Vendor optical frames sit inside the housing (the ZED Mini left optical frame is 21.8 mm behind its front face), so
    a pinhole there draws the lens bore and the inside of its own case, which a real camera never images. Own shapes are
    the shown shapes on the mount body whose geom names start with the binding prefix (``<binding>__``, the composer's
    naming); the clip is their largest optical depth plus ``margin``, never below DEFAULT_NEAR_M."""
    optical_from_body = np.linalg.inv(body_from_optical)
    near = DEFAULT_NEAR_M
    for shape in description.visual_shapes():
        if shape.body != body_index or not shape.label.rsplit('/', 1)[-1].startswith(prefix):
            continue
        if shape.type in ('MESH', 'CONVEX_MESH'):
            local = np.asarray(description.meshes[shape.index].vertices, dtype=np.float64) * np.asarray(shape.scale)
        else:
            local = local_corners(description, shape)
        points = pose_matrix(shape.local_pose[:3], shape.local_pose[3:]) @ np.c_[local, np.ones(len(local))].T
        near = max(near, float((optical_from_body @ points)[2].max()) + margin)
    return near


def sensor_binding_prefix(config, instance, site):
    """<binding>__ when site belongs to a sensor bound on robot instance, else ''.

    A sensor binding (scene robots[i].sensors[]) is lowered to a ModelAttachment that carries sensor_sha256;
    other composed parts (hands, grippers, fixtures) also name their sites <part>__* but are not a camera's housing,
    so a camera on a hand palm keeps DEFAULT_NEAR_M and still sees the fingers."""
    robot = next((r for r in config.model_robots if r.name == instance), None)
    for attachment in robot.attachments if robot else ():
        if attachment.sensor_sha256 and site.startswith(attachment.name + '__'):
            return attachment.name + '__'
    return ''


def pose_matrix(position, quaternion):
    import numpy as np
    x, y, z, w = quaternion
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                       [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                       [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    result[:3, 3] = position
    return result


def _site_frame(bindings, shape_body, shape_transform, mount, world):
    """(body index, body-from-site matrix) of a robot_site/sensor mount's site in ``world``. Imported sites are
    shapes; their finalized body-local transforms (``shape_transform``, numpy) are the site frames."""
    matches = [b for b in bindings if b.instance == mount.instance and b.world_id == world]
    if len(matches) != 1 or mount.site not in matches[0].sites:
        raise ValueError('unknown camera instance/site: ' + mount.instance + '/' + mount.site)
    shape_index = matches[0].sites[mount.site]
    site = shape_transform[shape_index]
    return int(shape_body[shape_index]), pose_matrix(site[:3], site[3:])


def bind_world_cameras(execution, camera):
    """Mount of ``camera`` in every world of a batched execution: ``(bodies, body_from_optical)``, the mount body
    index per world (int32, -1 = a world-fixed camera) and the body-from-optical matrix shared by all worlds (worlds
    are copies of one scene). World 0 is the binding ``bind_camera_rig`` makes for a single-world execution."""
    model = execution.model
    local = pose_matrix(camera.mount.position, camera.mount.quaternion)
    if camera.mount.kind not in ('robot_site', 'sensor'):
        return np.full(model.world_count, -1, np.int32), local
    shape_body, shape_transform = model.shape_body.numpy(), model.shape_transform.numpy()
    frames = [_site_frame(execution.model_bindings, shape_body, shape_transform, camera.mount, world)
              for world in range(model.world_count)]
    if any(not np.allclose(frame, frames[0][1], atol=1e-6) for _, frame in frames):
        raise ValueError(f'camera {camera.id}: its site frame differs between worlds')
    return np.array([body for body, _ in frames], np.int32), frames[0][1] @ local


def bind_camera_rig(execution, rig, *, cache=None, display=False):
    """Validate the entire rig before allocating images or writing artifacts."""
    model = execution.model
    if cache is not None and cache.model_identity is model and cache.rig is rig:
        return cache.bound
    from ars.world.render.scene import single_surface_world
    reason = single_surface_world(execution)
    if reason:
        if display:return None  # optional editor overlay; capture retains the strict scene boundary
        raise ValueError(reason)
    result = []
    for camera in rig.cameras:
        mount = camera.mount
        local = pose_matrix(mount.position, mount.quaternion)
        body_index, near = -1, DEFAULT_NEAR_M
        if mount.kind in ('robot_site', 'sensor'):
            body_index, site = _site_frame(execution.model_bindings, model.shape_body.numpy(),
                                           model.shape_transform.numpy(), mount, 0)
            local = site @ local
            prefix = sensor_binding_prefix(execution.config, mount.instance, mount.site)
            if prefix:  # a site of a bound sensor pack: clip that pack's own housing
                from ars.world.render.scene import render_scene
                near = own_housing_near(render_scene(execution), body_index, prefix, local)
        result.append(BoundCamera(camera, body_index, local, near))
    bound=tuple(result)
    if cache is not None:cache.model_identity,cache.rig,cache.bound=model,rig,bound
    return bound


def resolve_camera_poses(bound, state):
    bodies = state.body_q.numpy() if any(b.body_index >= 0 for b in bound) else None
    return camera_poses_from_bodies(bound, bodies)


def camera_poses_from_bodies(bound, bodies):
    """Resolve optical-to-world matrices from an existing host snapshot (no device readback)."""
    result = []
    for item in bound:
        matrix = item.body_from_optical.copy()
        if item.body_index >= 0:
            body = bodies[item.body_index]
            matrix = pose_matrix(body[:3], body[3:]) @ matrix
        result.append((item.camera, matrix))
    return tuple(result)


class CameraPoseResolver:
    """Static mount bindings owned by the render adapter, reused for host display samples."""
    def __init__(self):
        self.model_identity=None
        self.rig=None
        self.bound=()

    def resolve(self, execution, bodies):
        rig=execution.config.camera_rig
        bound=bind_camera_rig(execution,rig,cache=self,display=True)
        if bound is None:return {camera.id:{'unavailable':'UNSUPPORTED_SCENE'} for camera in rig.cameras}
        return {camera.id:{'world_from_optical':matrix.tolist()}
                for camera,matrix in camera_poses_from_bodies(bound,bodies)}
