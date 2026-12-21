# SPDX-License-Identifier: Apache-2.0
"""Collision-only finalized Newton geometry for the existing SuperDex host."""
import numpy as np


def collision_shapes(model):
    """Preserve shape identity and local frames; never mirror visual-only assets."""
    import newton
    import trimesh

    kinds = {newton.GeoType.PLANE: 'plane', newton.GeoType.SPHERE: 'sphere',
             newton.GeoType.BOX: 'box', newton.GeoType.CAPSULE: 'capsule',
             newton.GeoType.CYLINDER: 'cylinder', newton.GeoType.CONE: 'cone',
             newton.GeoType.MESH: 'mesh', newton.GeoType.CONVEX_MESH: 'mesh'}
    flags = model.shape_flags.numpy()
    types = model.shape_type.numpy()
    scales = model.shape_scale.numpy()
    transforms = model.shape_transform.numpy()
    bodies = model.shape_body.numpy()
    friction = model.shape_material_mu.numpy()
    for index, flag in enumerate(flags):
        if not int(flag) & int(newton.ShapeFlags.COLLIDE_SHAPES) or int(flag) & int(newton.ShapeFlags.SITE):
            continue
        kind = kinds.get(int(types[index]))
        if kind is None:
            raise ValueError(f'unsupported host collision shape {index}: {int(types[index])}')
        scale = scales[index].astype(np.float64)
        local = transforms[index].astype(np.float64)
        if not np.isfinite(scale).all() or not np.isfinite(local).all():
            raise ValueError(f'nonfinite host collision shape {index}')
        record = dict(shape=index, body=int(bodies[index]), kind=kind, scale=scale,
                      local=local, mu=float(friction[index]))
        mesh = None
        if kind == 'box':
            mesh = trimesh.creation.box(extents=2.0*scale)
        elif kind == 'capsule':
            mesh = trimesh.creation.capsule(radius=float(scale[0]), height=2.0*float(scale[1]), count=(12,12))
        elif kind == 'cylinder':
            mesh = trimesh.creation.cylinder(radius=float(scale[0]), height=2.0*float(scale[1]), sections=24)
        elif kind == 'cone':
            mesh = trimesh.creation.cone(radius=float(scale[0]), height=2.0*float(scale[1]), sections=24)
            mesh.apply_translation((0.,0.,-float(scale[1])))
        elif kind == 'mesh':
            source = model.shape_source[index]
            if source is None:
                raise ValueError(f'missing mesh source for host collision shape {index}')
            vertices = np.asarray(getattr(source.vertices,'numpy',lambda:source.vertices)(),dtype=np.float64)
            faces = np.asarray(getattr(source.indices,'numpy',lambda:source.indices)(),dtype=np.int64).reshape(-1,3)
            mesh = trimesh.Trimesh(vertices=vertices*scale,faces=faces,process=False)
        if mesh is not None:
            vertices = np.asarray(mesh.vertices,dtype=np.float64)
            faces = np.asarray(mesh.faces,dtype=np.int64).reshape(-1,3)
            if (not len(vertices) or not len(faces) or not np.isfinite(vertices).all()
                    or faces.min()<0 or faces.max()>=len(vertices)):
                raise ValueError(f'invalid mesh for host collision shape {index}')
            record.update(vertices=vertices,faces=faces)
        yield record


def build_mirrors(physics, scene, model):
    """Exact primitives where supported, a fixed tessellation otherwise."""
    mirrors = []
    for record in collision_shapes(model):
        kind = record['kind']
        if kind == 'plane':
            shape = physics.create_plane_shape(normal=[0.,0.,1.],distance=0.)
            collider = physics.ColliderType.AUTO
        elif kind == 'sphere':
            shape = physics.create_sphere_shape(center=[0.,0.,0.],radius=float(record['scale'][0]))
            collider = physics.ColliderType.AUTO
        else:
            shape = physics.create_tri_mesh_shape(coordinates=record['vertices'].ravel(),
                                                 connectivity=record['faces'].astype(np.int32).ravel())
            collider = physics.ColliderType.BOX if kind == 'box' else physics.ColliderType.SDF
        local = record['local']
        contact = physics.ContactParams(coulomb_friction_coefficient=record['mu'],
                                        penalty_smoothing_half_distance=5e-4,friction_falloff_vel=1e-2)
        actor = scene.create_rigid_actor(name=f"mirror:{record['shape']}",layer='mirror',shape=shape,
                                        is_static=True,collider_type=collider,
                                        world_from_local=physics.TransformRT(rotation=physics.Quaternion(*local[3:].tolist()),
                                                                            translation=local[:3].tolist()),contact=contact)
        mirrors.append(dict(actor=actor,body=record['body'],local=local,prev=local.copy(),shape=record['shape']))
    return mirrors
