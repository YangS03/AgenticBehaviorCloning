# SPDX-License-Identifier: Apache-2.0
"""Tetrahedral lattice with the reference bottom-face-center placement."""


def grid_corner(spec):
    import numpy as np
    x,y,z,w=spec.quaternion
    s=2./(x*x+y*y+z*z+w*w)
    rotation=np.array([[1.-s*(y*y+z*z),s*(x*y-z*w),s*(x*z+y*w)],
                       [s*(x*y+z*w),1.-s*(x*x+z*z),s*(y*z-x*w)],
                       [s*(x*z-y*w),s*(y*z+x*w),1.-s*(x*x+y*y)]])
    return np.asarray(spec.position,dtype=np.float64)+rotation@np.array([-spec.size[0]/2.,-spec.size[1]/2.,0.])


def build_softs(builder,softs):
    import warp as wp
    spans=[]
    for spec in softs:
        start=builder.particle_count
        mu,lam=spec.lame
        if spec.shape is not None:
            from ars.world.assets.shapes.cushion import cushion_volume
            vertices,tets=cushion_volume(spec.size,spec.cells,spec.shape)
            builder.add_soft_mesh(pos=wp.vec3(*spec.position),rot=wp.quat(*spec.quaternion),scale=1.,vel=wp.vec3(0.),
                vertices=[wp.vec3(*v) for v in vertices],indices=tets.ravel().tolist(),density=spec.density,
                k_mu=mu,k_lambda=lam,k_damp=spec.stiffness_damping*mu,particle_radius=spec.particle_radius,label=spec.name)
        elif spec.volume is None:
            sx,sy,sz=spec.size;nx,ny,nz=spec.cells
            builder.add_soft_grid(pos=wp.vec3(*grid_corner(spec)),rot=wp.quat(*spec.quaternion),vel=wp.vec3(0.),
                dim_x=nx,dim_y=ny,dim_z=nz,cell_x=sx/nx,cell_y=sy/ny,cell_z=sz/nz,
                density=spec.density,k_mu=mu,k_lambda=lam,k_damp=spec.stiffness_damping*mu,
                particle_radius=spec.particle_radius,label=spec.name)
        else:
            from ars.world.assets.geometry.mesh import read_volume
            vertices,tets=read_volume(spec.volume)
            builder.add_soft_mesh(pos=wp.vec3(*spec.position),rot=wp.quat(*spec.quaternion),scale=1.,vel=wp.vec3(0.),
                vertices=[wp.vec3(*v) for v in vertices],indices=tets.ravel().tolist(),density=spec.density,
                k_mu=mu,k_lambda=lam,k_damp=spec.stiffness_damping*mu,particle_radius=spec.particle_radius,label=spec.name)
        spans.append((spec.name,start,builder.particle_count))
    return tuple(spans)


def soft_topology(model,softs,spans):
    from dataclasses import asdict
    triangles=model.tri_indices.numpy();tets=model.tet_indices.numpy();result=[]
    for soft,(_,start,end) in zip(softs,spans,strict=True):
        result.append(dict(name=soft.name,kind="soft",backend="newton-vbd",representation="volume",start=start,end=end,
            surface_count=end-start,mid_triangles=[],
            triangles=(triangles[(triangles[:,0]>=start)&(triangles[:,0]<end)]-start).tolist(),
            tets=(tets[(tets[:,0]>=start)&(tets[:,0]<end)]-start).tolist(),
            material={k:getattr(soft,k) for k in ("density","young","poisson","stiffness_damping","particle_radius")},
            source=asdict(soft.volume) if soft.volume else None))
    return result
