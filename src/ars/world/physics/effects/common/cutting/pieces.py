"""Closed mass meshes, convex contact geometry and object-local kerfs."""

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import trimesh
import newton
import warp as wp

from ars.world.assets.collision.convex import decompose_parts, DEFAULTS
from ars.world.assets.geometry.mesh import read_surface
from ars.world.physics.core.builders.rigid import free_contact
from ars.world.physics.effects.common.cutting.components import (island_owners, connected_groups, cut_components,
                                                  join_groups, partition_hulls, shared_section)
from ars.world.physics.effects.common.cutting.geometry import piece_shape, solid, surface


@dataclass
class Piece:
    name: str
    spec: object
    shape: object
    hulls: list
    caps: tuple = ()
    kerfs: list = field(default_factory=list)
    # Already capped component solids and hulls on each side of the last partial cut.
    partition: tuple = ()
    # Free-body origin in the uncut material frame.
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @cached_property
    def mesh(self):
        return surface(self.shape)

    @cached_property
    def visuals(self):
        mesh, spec, result = self.mesh, self.spec, []
        is_cap = np.zeros(len(mesh.faces), bool)
        if spec.fracture and spec.fracture.thickness_m:
            wall = self.shape.to_mesh64()
            is_cap |= np.all(wall.vert_properties[wall.tri_verts, 3] > .999, axis=1)
        for normal, offset in self.caps:
            is_cap |= np.max(np.abs(mesh.triangles @ normal - offset), axis=1) < 1e-9
        for mask, color, label in (
            (~is_cap, spec.color, spec.name),
            (is_cap, spec.cut_color, spec.name + "/cut"),
        ):
            if mask.any():
                shell = mesh.submesh([mask], append=True, repair=False)
                result.append((newton.Mesh(shell.vertices, shell.faces.ravel(), compute_inertia=False), color, label))
        return result

    @cached_property
    def contacts(self):
        return [_contact_mesh(h) for h in self.hulls]


def _contact_mesh(block):
    mesh = surface(block)
    return newton.Mesh(mesh.vertices, mesh.faces.ravel())


class Pieces:
    """The cut state of a scene: the pieces (rebuilt from history), their kerfs, the open kerfs a blade is in
    (openings, which shape the collision hulls), and the blade edges of the last control step (edges) and of the
    approach to each piece (approach), all in object-local frames."""

    def __init__(self, config, originals=None):
        self.originals = {} if originals is None else originals
        self.parts = {}
        self.next_id = {}
        self.history = []
        self.dropped = {}  # {cuttable: volume (m3) of the fragments below min_piece_volume_m3 a cut discarded}
        self.entries = []  # the last kerf entries: {step, piece, force_n, required_n} (the cutting wrapper appends)
        self.openings = {}
        self.edges = {}
        self.approach = {}
        self._shapes = {}
        self.render_shapes = {}
        for spec in config.cuttables:
            if spec.name not in self.originals:
                mesh = trimesh.Trimesh(*read_surface(spec.surface), process=False)
                if spec.fracture and spec.fracture.thickness_m:
                    from ars.world.physics.effects.common.cutting.shards import shell_geometry
                    self.originals[spec.name] = shell_geometry(mesh, spec.fracture.thickness_m)
                else:
                    hulls = [solid(h) for _, hs, _ in decompose_parts(mesh, **DEFAULTS) for h in hs]
                    self.originals[spec.name] = solid(mesh), hulls
            self.parts[spec.name] = Piece(spec.name, spec, *self.originals[spec.name])
            self.next_id[spec.name] = 1

    def divide(self, name, normal=None, offset=None, groups=None, *, stroke=None, sites=None):
        if sites is not None:
            from ars.world.physics.effects.common.cutting.shards import cells
            part = self.parts[name]
            fragments = {}
            for shape, hulls, caps in cells(part, sites):
                child = f"{name}/{self.next_id[name]+len(fragments)}"
                shard = Piece(child, part.spec, shape, hulls, caps)
                shard.origin = shard.mesh.center_mass
                fragments[child] = shard
            del self.parts[name]
            self.parts.update(fragments)
            self.next_id[name] += len(fragments)
            children = dict.fromkeys(fragments, name)
            self.history.append(dict(parent=name, sites=sites, children=list(children)))
            return children
        part = self.parts[name]
        cap = (normal, offset)
        partition = ()
        if part.partition:
            axis, distance = part.caps[-1]
            if np.array_equal(axis, normal) and distance == offset:
                partition = part.partition
            elif np.array_equal(np.negative(axis), normal) and distance == -offset:
                partition = part.partition[::-1]
        if partition:
            sides = [[s for s, _ in side] for side in partition]
            blocks = [entry for side in partition for entry in side]
        else:
            sides = cut_components(part.shape, normal, offset)
        if stroke is not None:
            owners = island_owners(sides, stroke)
            groups = connected_groups(sum(map(len, sides)), owners, stroke)
            if len(groups) == 1:
                return {}
        if not partition:
            blocks = partition_hulls(part.hulls, sides, normal, offset)
        assigned = blocks if groups is None else join_groups(blocks, groups)
        root = part.spec.name
        active = {blade: kerf for (obj, blade), kerf in self.openings.items() if obj == name}
        for blade in active:
            del self.openings[name, blade]
        children = []
        cutoff = min(part.spec.min_piece_volume_m3, max(shape.volume() for shape, _ in assigned))
        for index, (shape, hulls) in enumerate(assigned):
            if shape.volume() < cutoff:
                self.dropped[root] = self.dropped.get(root, 0.) + float(shape.volume())
                continue
            if not hulls:
                # An approximate parent collider may miss a thin material tip.
                hulls = [solid(h) for _, blocks, _ in decompose_parts(surface(shape), **DEFAULTS) for h in blocks]
            child = f"{root}/{self.next_id[root]+len(children)}"
            kerfs = []
            for old in part.kerfs:
                if old.complete:
                    continue
                section = shared_section(groups[index], owners, stroke) if old is stroke else None
                kerf = old.on_fragment(shape, section)
                continuing = old is stroke and old in active.values() and not kerf.section.is_empty()
                if continuing or kerf.remaining.area() < kerf.section.area():
                    kerfs.append(kerf)
                    for blade, opening in active.items():
                        if opening is old:
                            self.openings[child, blade] = kerf
                            key = (blade.body, name)
                            if key in self.edges:
                                self.edges[blade.body, child] = self.edges[key]
            child_partition = ()
            if groups and len(groups[index]) > 1:
                boundary = len(sides[0])
                child_partition = ([blocks[i] for i in groups[index] if i < boundary],
                                   [blocks[i] for i in groups[index] if i >= boundary])
            children.append(
                Piece(
                    child,
                    part.spec,
                    shape,
                    hulls,
                    (*part.caps[:-1], cap) if partition else (*part.caps, cap),
                    kerfs,
                    child_partition,
                )
            )
        for traces in (self.edges, self.approach):
            for key in [k for k in traces if k[1] == name]:
                del traces[key]
        del self.parts[name]
        self.parts.update((p.name, p) for p in children)
        self.next_id[root] += len(children)
        self.history.append(
            dict(parent=name, normal=[float(x) for x in normal], offset=float(offset), children=[p.name for p in children])
        )
        if groups is not None:
            self.history[-1]["groups"] = groups
        return {p.name: name for p in children}

    def build(self, builder, gap):
        self.first_shape = builder.shape_count
        visuals = newton.ModelBuilder.ShapeConfig(
            density=0.0, has_shape_collision=False, has_particle_collision=False
        )
        entities, filtered = {}, []
        for name, p in self.parts.items():
            mesh = p.mesh
            spec = p.spec
            body_pose = wp.transform(spec.position, spec.quaternion)
            body = builder.add_body(
                label=name,
                xform=body_pose * wp.transform(p.origin, wp.quat_identity()),
                mass=spec.density * mesh.volume,
                com=wp.vec3(*(mesh.center_mass - p.origin)),
                inertia=wp.mat33(*(spec.density * mesh.moment_inertia).ravel()),
            )
            cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=spec.friction, gap=gap, is_visible=False)
            contact = free_contact(builder, cfg)
            if "mujoco:geom_group" in builder.custom_attributes:
                contact["mujoco:geom_group"] = 3
            shape_pose = wp.transform(-p.origin, wp.quat_identity())
            start = builder.shape_count
            openings = [(blade, k) for (obj, blade), k in self.openings.items() if obj == name]
            for i, hull in enumerate(p.hulls):
                blocks = [(hull, ())]
                for blade, kerf in openings:
                    n = kerf.axes[2]
                    d = n @ kerf.origin
                    half = blade.half_thickness + 2 * gap
                    clipped = []
                    for block, excluded in blocks:
                        plus, rest = block.split_by_plane(n, d + half)
                        middle, minus = rest.split_by_plane(n, d - half)
                        clipped.extend(
                            (shape, masks)
                            for shape, masks in (
                                (plus, excluded),
                                (minus, excluded),
                                (middle, (*excluded, blade.body)),
                            )
                            if not shape.is_empty()
                        )
                    blocks = clipped
                for block, excluded in blocks:
                    if block.is_empty():
                        continue
                    index = builder.add_shape_mesh(
                        body,
                        mesh=_contact_mesh(block) if openings else p.contacts[i], xform=shape_pose,
                        cfg=cfg, custom_attributes=contact,
                        label=name + "/collision",
                    )
                    filtered.extend((index, blade) for blade in excluded)
            for shell, color, label in p.visuals:
                builder.add_shape_mesh(body, mesh=shell, xform=shape_pose, cfg=visuals, color=wp.vec3(*color), label=label)
            entities[name] = tuple(range(start, builder.shape_count))
        for index, blade in filtered:
            body = builder.body_label.index(blade)
            for s, b in enumerate(builder.shape_body):
                if b == body:
                    builder.add_shape_collision_filter_pair(index, s)
        return entities

    def sibling_hull_pairs(self):
        # A pair of hulls on the same intact body never entered the broadphase pool.
        previous = {}
        pairs = 0
        for piece in self.parts.values():
            parent = piece.spec.name
            if piece.spec.fracture and piece.name != parent:
                count = len(piece.hulls)
                prior = previous.get(parent, 0)
                pairs += prior * count
                previous[parent] = prior + count
        return pairs

    def initial_volume(self, name):
        """Volume (m3) of cuttable `name` before any cut."""
        return float(self.originals[name][0].volume())

    def volumes(self):
        result = {name: {} for name in self.next_id}
        for p in self.parts.values():
            result[p.spec.name][p.name] = float(p.shape.volume())
        return result

    def shapes(self):
        """{cuttable: {piece: geometry.piece_shape}} for the piece shape Goal leaves; a piece never changes after its
        cut, so each is measured once."""
        result = {name: {} for name in self.next_id}
        for p in self.parts.values():
            if p.name not in self._shapes:
                shape = piece_shape(p.shape, p.caps)
                if p.origin.any():
                    shape['material_centre'] = shape['centre']
                    shape['centre'] = [0., 0., 0.]
                self._shapes[p.name] = shape
            result[p.spec.name][p.name] = self._shapes[p.name]
        return result
