# SPDX-License-Identifier: Apache-2.0
"""Membrane-grid construction preserving reference mass and topology semantics."""


def build_cloths(builder,cloths):
    import warp as wp
    from ars.world.assets.shapes.shell import cloth_surface, prism_slab
    spans=[]
    for cloth in cloths:
        start=builder.particle_count
        if cloth.slab is not None:
            vertices, faces = cloth_surface(cloth)
            slab, tets = prism_slab(vertices, faces, cloth.slab.thickness)
            builder.add_soft_mesh(pos=wp.vec3(*cloth.position), rot=wp.quat(*cloth.quaternion),
                scale=1., vel=wp.vec3(0.), vertices=[wp.vec3(*[float(c) for c in v]) for v in slab],
                indices=[int(i) for i in tets.reshape(-1)], density=cloth.areal_density/cloth.slab.thickness,
                k_mu=cloth.slab.core_shear_modulus, k_lambda=cloth.slab.core_lame_lambda,
                k_damp=cloth.slab.core_damping, tri_ke=cloth.tri_ke, tri_ka=cloth.tri_ka,
                tri_kd=cloth.tri_kd, edge_ke=cloth.edge_ke, edge_kd=cloth.edge_kd,
                particle_radius=cloth.particle_radius, label=cloth.name)
            spans.append((cloth.name, start, builder.particle_count))
            continue
        if cloth.surface is not None:
            vertices, faces = cloth_surface(cloth)
            builder.add_cloth_mesh(pos=wp.vec3(*cloth.position), rot=wp.quat(*cloth.quaternion),
                scale=1., vel=wp.vec3(0.), vertices=[wp.vec3(*[float(c) for c in v]) for v in vertices],
                indices=[int(i) for i in faces.reshape(-1)], density=cloth.areal_density,
                tri_ke=cloth.tri_ke, tri_ka=cloth.tri_ka, tri_kd=cloth.tri_kd,
                edge_ke=cloth.edge_ke, edge_kd=cloth.edge_kd, particle_radius=cloth.particle_radius, label=cloth.name)
            spans.append((cloth.name, start, builder.particle_count))
            continue
        nx,ny=cloth.cells;length,width=cloth.size
        builder.add_cloth_grid(pos=wp.vec3(*cloth.position),rot=wp.quat(*cloth.quaternion),vel=wp.vec3(0.),
            dim_x=nx,dim_y=ny,cell_x=length/nx,cell_y=width/ny,
            mass=cloth.areal_density*length*width/((nx+1)*(ny+1)),
            tri_ke=cloth.tri_ke,tri_ka=cloth.tri_ka,tri_kd=cloth.tri_kd,
            edge_ke=cloth.edge_ke,edge_kd=cloth.edge_kd,particle_radius=cloth.particle_radius,label=cloth.name)
        spans.append((cloth.name,start,builder.particle_count))
    return tuple(spans)


def apply_rest_angles(model,cloths,spans):
    if not cloths:return
    on_edge=model.edge_indices.numpy()[:,2]
    rest=model.edge_rest_angle.numpy()
    for cloth,(_,start,end) in zip(cloths,spans,strict=True):
        if cloth.zero_rest_angle:rest[(on_edge>=start)&(on_edge<end)]=0.
    model.edge_rest_angle.assign(rest)


def cloth_topology(model, cloths, spans):
    """Publish static topology separately from dynamic state and checkpoint claims."""
    from dataclasses import asdict
    from ars.world.assets.shapes.shell import cloth_surface
    triangles = model.tri_indices.numpy()
    tets = model.tet_indices.numpy() if model.tet_count else []
    result = []
    for cloth, (_, start, end) in zip(cloths, spans, strict=True):
        vertices, faces = cloth_surface(cloth)
        count = len(vertices)
        result.append({"name": cloth.name, "kind": "cloth", "backend": "newton-vbd",
            "representation": "slab" if cloth.slab else "membrane", "start": start, "end": end,
            "surface_count": count, "mid_triangles": faces.tolist(),
            "triangles": (triangles[(triangles[:, 0]>=start)&(triangles[:, 0]<end)]-start).tolist(),
            "tets": (tets[(tets[:, 0]>=start)&(tets[:, 0]<end)]-start).tolist() if len(tets) else [],
            "material": {k: v for k, v in asdict(cloth).items() if k not in {"name", "position", "quaternion", "size", "cells", "surface", "sets", "fixed_sets"}},
            "source": asdict(cloth.surface) if cloth.surface else None})
    return result
