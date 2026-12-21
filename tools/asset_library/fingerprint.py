"""A normalized surface occupancy signature for comparing similar measured meshes."""
import numpy as np


def signature(mesh):
    rng=np.random.default_rng(20261121)
    triangles=mesh.triangles
    area=mesh.area_faces
    faces=triangles[rng.choice(len(triangles),8192,p=area/area.sum())]
    weights=rng.dirichlet([1,1,1],len(faces))
    points=np.einsum('ij,ijk->ik',weights,faces)
    coords=(points-mesh.bounds[0])/np.maximum(mesh.extents,1e-12)
    bins=np.clip((coords*12).astype(int),0,11)
    grid=np.zeros((12,12,12),dtype=bool)
    grid[tuple(bins.T)]=True
    return np.packbits(grid).tobytes().hex()


def measure_glb(path):
    import trimesh
    mesh=trimesh.load_scene(path).to_geometry()
    return dict(glb=str(path),dimensions_m=mesh.extents[[0,2,1]].tolist(),
                mesh_hash=mesh.identifier_hash,surface_signature=signature(mesh))
