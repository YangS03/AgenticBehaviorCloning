"""Body-frame voxel cavity and minimum solid run along a contact normal."""
from dataclasses import dataclass
from itertools import product
import math

import numpy as np
from scipy.ndimage import binary_dilation, binary_fill_holes, label
from scipy.spatial.transform import Rotation
import warp as wp

from ars.base.contracts.scene.rules import resolve
from .geometry import Shapes, distance


@wp.kernel
def voxelize(shapes: Shapes, indices: wp.array(dtype=int), origin: wp.vec3, pitch: float,
             cells: wp.array3d(dtype=wp.uint8)):
    i, j, k = wp.tid()
    p = origin + pitch * wp.vec3(float(i)+.5, float(j)+.5, float(k)+.5)
    for a in range(indices.shape[0]):
        s = indices[a]
        local = wp.transform_point(wp.transform_inverse(shapes.local[s]), p)
        d, grad = distance(shapes.kind[s], shapes.scale[s], shapes.mesh[s], local)
        if d < 0.:
            cells[i,j,k] = wp.uint8(2)
            break


@dataclass
class Cavity:
    name: str
    body: int
    origin: np.ndarray
    r: float
    up: int
    sign: int
    rim: float
    floor: float
    grid: np.ndarray
    device_grid: wp.array
    min_wall_m: float
    cavity_ml: float
    pose: np.ndarray
    world_rim: float
    world_floor: float


def build_cavity(model, shapes, indices, name, spacing, initial_poses=None, object_roots=()):
    labels = model.body_label
    if name in object_roots and name not in labels:
        links = {i for i,label in enumerate(labels) if label.startswith(name+'/')}
        children = {child for parent,child in zip(model.joint_parent.numpy(),model.joint_child.numpy())
                    if parent in links}
        roots = links - children
        if len(roots) != 1:
            raise ValueError(f'container {name} has no unique root link; specify <instance>/<link>')
        body = roots.pop()
    else:
        body = resolve(labels, name)
    pose = (model.body_q if initial_poses is None else initial_poses).numpy()[body]
    vertical = Rotation.from_quat(pose[3:]).as_matrix()[2]
    up = int(np.argmax(abs(vertical)))
    sign = 1 if vertical[up] > 0 else -1
    if abs(vertical[up]) < math.cos(math.radians(10)):
        raise ValueError(f'container {name} must stand upright at the initial pose')
    ids = indices[model.shape_body.numpy()[indices] == body]
    if not len(ids):
        raise ValueError(f'container {name} requires collision shapes')
    lower, upper, local = shapes.lower.numpy(), shapes.upper.numpy(), shapes.local.numpy()
    corners = np.concatenate([Rotation.from_quat(local[i,3:]).apply(list(product(*zip(lower[i], upper[i]))))
                              + local[i,:3] for i in ids])
    r = min(spacing/2, .001)
    origin = corners.min(0) - 2*r
    dims = tuple(np.ceil((corners.max(0)-origin)/r).astype(int)+2)
    cells = wp.zeros(dims, dtype=wp.uint8, device=model.device)
    wp.launch(voxelize, dims, [shapes, wp.array(ids, dtype=int, device=model.device), wp.vec3(*origin), r, cells],
              device=model.device)
    grid = cells.numpy()
    layers = np.moveaxis(grid, up, 0)[::sign]
    for k in range(1,len(layers)):
        solid = layers[k] == 2
        inside = binary_fill_holes(solid) & ~solid & (layers[k-1] != 0)
        layers[k][inside] = 1
    # Discard tiny exterior handle/crevice pockets trapped by 2D slice fill (<1% of largest cavity component).
    cav_lbl, n_cav = label(grid == 1)
    if n_cav > 1:
        counts = np.bincount(cav_lbl.ravel())
        counts[0] = 0
        min_keep = max(8, int(0.01 * counts.max()))
        keep_ids = np.flatnonzero(counts >= min_keep)
        if len(keep_ids):
            grid[(grid == 1) & (~np.isin(cav_lbl, keep_ids))] = 0
    interior = np.nonzero(grid == 1)
    if not len(interior[0]):
        raise ValueError(f'container {name} has no enclosed cavity')
    heights = sign*(origin[up]+(interior[up]+.5)*r)
    # Exclude the topmost 2-voxel open-rim lip fringe from horizontal wall-run scans so rounded lips on
    # thick-walled meshes do not masquerade as 1 mm walls (deep thin walls below the lip are still caught).
    rim_fringe = np.zeros(grid.shape, dtype=bool)
    rf_layers = np.moveaxis(rim_fringe, up, 0)[::sign]
    for k in range(len(layers)):
        open_above = (layers[k] == 1) & ((k == len(layers) - 1) or (layers[min(k + 1, len(layers) - 1)] == 0))
        if open_above.any():
            for dk in range(3):
                if k - dk >= 0:
                    rf_layers[k - dk] |= open_above & (layers[k - dk] == 1)
    shortest = max(dims)
    for axis in range(3):
        for direction in ((-sign,) if axis == up else (-1,1)):
            # Scan back from the wall exterior, accumulating the solid run following each cavity voxel.
            lines = np.moveaxis(grid,axis,0)[::-direction]
            fringe_lines = np.moveaxis(rim_fringe,axis,0)[::-direction]
            run = np.zeros(lines.shape[1:], dtype=int)
            from_ext = np.ones(lines.shape[1:], dtype=bool)
            for plane, fringe in zip(lines, fringe_lines):
                adjacent = (plane == 1) & (run > 0) & from_ext
                if axis != up:
                    body_adj = adjacent & (~fringe)
                    if body_adj.any():
                        adjacent = body_adj
                if adjacent.any():
                    shortest = min(shortest, int(run[adjacent].min()))
                from_ext = np.where(plane == 0, True, np.where(plane == 1, False, from_ext))
                run = np.where((plane == 2) & from_ext, run + 1, 0)
    world_z = pose[2] + sum(vertical[i]*(origin[i]+(coords+.5)*r) for i,coords in enumerate(interior))
    half_height = .5*r*np.abs(vertical).sum()
    cells.assign(grid)
    return Cavity(name, body, origin, r, up, sign, heights.max()+r/2, heights.min()-r/2,
                  grid, cells, shortest*r, len(heights)*r**3*1e6, pose, world_z.max()+half_height, world_z.min()-half_height)
