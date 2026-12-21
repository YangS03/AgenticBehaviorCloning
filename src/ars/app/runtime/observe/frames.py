"""Read-only description of every coordinate frame of a single-world scene (the worker's `frame_tree` read).

The model's bodies, joints, sites, TCP sites, statics (geoms on request) and reset pose are ars.world.physics.probes.frames; this
adds the camera rig mounts (optical frames, ars.world.render.cameras). The caller places bodies with a body_q: the
published state's (live) or `reference_body_q`. Metres, xyzw quaternions (ars.base.contracts.world_frame)."""
from ars.world.physics.probes.frames import model_frames

SCHEMA = 'ars.frames.v1'


def describe_frames(execution, geoms=False):
    """{schema, units, bodies, robots, attached, reference_body_q, unavailable}: plain JSON data."""
    out = dict(schema=SCHEMA, units=dict(length='m', quaternion='xyzw', camera='optical axes: x right, y down, z forward'),
               **model_frames(execution, geoms), unavailable=[])
    rig = getattr(execution.config, 'camera_rig', None)
    if rig is not None and rig.cameras:
        from ars.world.render.cameras import bind_camera_rig, xform_from_matrix
        try:
            bound = bind_camera_rig(execution, rig, display=True)
        except ValueError as error:
            bound, reason = None, str(error)
        else:
            reason = 'this scene has no single render surface world'
        if bound is None:
            out['unavailable'].append('cameras: ' + reason)
        for item in bound or ():
            out['attached'].append(dict(kind='camera', label=item.camera.id, body=item.body_index,
                                        local=[float(v) for v in xform_from_matrix(item.body_from_optical)]))
    return out
