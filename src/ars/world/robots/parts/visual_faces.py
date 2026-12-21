"""Outward winding of the shown visual meshes of a robot MJCF (``ars.world.assets.geometry.winding``), assembled at qpos0.

Shown = what the renderers draw (``world.physics.core.render_export``): mesh geoms in groups 0-2 with alpha > 0. Rays come from
outside the whole robot, so faces that other parts hide do not count. ``BACK_SHARE_MAX`` bounds the share of those
rays that land on faces seen only from behind. A vertex-clustered chassis that rendered black in patches (AgileX
Ranger) had 0.16; after re-winding every pack measures at most 0.014.
"""
from pathlib import Path

import mujoco
import numpy as np

from ars.world.assets.geometry.winding import back_share, face_votes

SHOWN_GEOM_GROUPS = (0, 1, 2)  # world/physics/core/render_export.py
BACK_SHARE_MAX = .02


def shown_meshes(model, data):
    """``(vertices [n, 3] world, faces [m, 3], mesh id per face [m])`` of the shown mesh geoms."""
    vertices, faces, owner, offset = [], [], [], 0
    for g in range(model.ngeom):
        if (model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or model.geom_group[g] not in SHOWN_GEOM_GROUPS
                or model.geom_rgba[g, 3] <= 0):
            continue
        mesh = model.geom_dataid[g]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        local = model.mesh_vert[start:start + count].astype(np.float64)
        vertices.append(local @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])
        face = model.mesh_face[model.mesh_faceadr[mesh]:model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
        faces.append(face.astype(np.int64) + offset)
        owner.append(np.full(len(face), mesh))
        offset += count
    if not vertices:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(vertices), np.concatenate(faces), np.concatenate(owner)


def boundary_edges(model, mesh):
    """Count triangle edges used once after welding identical vertex positions across OBJ seams."""
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    _, welded = np.unique(model.mesh_vert[start:start + count], axis=0, return_inverse=True)
    start, count = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
    faces = welded[model.mesh_face[start:start + count]]
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, uses = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    return int(np.count_nonzero(uses == 1))


def extra_obj_surfaces(xml, spec, model, shown):
    """OBJ files with faces in later objects that MuJoCo omits but whole-file mesh loaders draw."""
    extra = {}
    meshdir = Path(xml).parent / spec.meshdir
    for mesh in spec.meshes:
        if mesh.name not in shown or Path(mesh.file).suffix.lower() != '.obj':
            continue
        data = (meshdir / mesh.file).read_bytes()
        if data.count(b'\no ') + data.startswith(b'o ') < 2:
            continue
        triangles = sum(len(line.split(b'#', 1)[0].split()) - 3 for line in data.splitlines() if line.startswith(b'f '))
        omitted = triangles - int(model.mesh(mesh.name).facenum[0])
        if omitted > 0:
            extra[mesh.name] = omitted
    return extra


def visual_faces(xml, *, device=None):
    """Measure winding, open boundaries and extra OBJ faces in the shown meshes."""
    spec = mujoco.MjSpec.from_file(str(xml))
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    vertices, faces, owner = shown_meshes(model, data)
    front, back = face_votes(vertices, faces, device=device)
    meshes = {}
    for mesh in np.unique(owner):
        k = owner == mesh
        meshes[model.mesh(mesh).name] = dict(back_share=round(back_share(front[k], back[k]), 4),
                                             boundary_edges=boundary_edges(model, mesh),
                                             rays=int(front[k].sum() + back[k].sum()))
    share = back_share(front, back)
    extra = extra_obj_surfaces(xml, spec, model, meshes)
    return dict(back_share=round(share, 4), passed=share <= BACK_SHARE_MAX and not extra,
                meshes=meshes, extra_obj_faces=extra)


def pack_visual_faces(manifest, cache, *, device=None):
    """``visual_faces`` of a pack's prepared model (Menagerie sources from the checkout's third_party)."""
    from ars.world.robots.parts.compose import prepare_pack

    prepared = prepare_pack(manifest, cache_root=cache, reference_assets=True)
    return visual_faces(prepared.xml, device=device)
