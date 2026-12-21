"""Dynamic surfaces of a scene's particles and deformables, shared by the renderers (newton_warp takes the ones the Newton model lacks).

``Surfaces`` lays out, from the ``RenderScene`` (base.contracts.render.scene), one vertex block per drawn surface
and writes every block each frame into a renderer-owned Warp buffer on the physics device; blocks follow in this order
and a scene may mix the following kinds:

* particle sets (``particle_splats``: PBF water, MPM granular and plastic materials) draw one octahedron of radius
  ``radius`` per particle (``splat_triangles`` / ``splat_vertices``); inactive particles collapse to a point. A
  splat with semi-axes uses the material-sized ellipsoid mesh. A
  renderer that draws spheres itself (OVRTX ``UsdGeom.Points``) leaves them out (``splats=False``) and writes the
  centres with ``write_points`` instead (inactive particles get the non-finite centre ``PARKED``: not drawn);
* cable tubes (``particle_tubes``: MuJoCo flex cables) draw a closed ``TUBE_SIDES``-sided tube of the cable radius
  around each piece's vertex polyline (``tube_triangles`` / ``tube_vertices``);
* particle surfaces (``particle_surfaces``: soft bodies, cloth) draw their own triangles over the live particle
  positions, cloths as a shell of their physical thickness (``deformables.cloth_shell``), soft volumes with their
  rest texture coordinates (``particle_covers``), refined into a smooth cover when it asks for subdivisions
  (``deformables.cover``);
* effect surfaces (``effect_surfaces``: libuipc cloth, bags and adhered films) copy their span of the effect's own
  vertex block; a cloth shell or a film side (``effect_shells``) is offset along the smooth normals;
* articulated skins blend rigid poses at shared vertices;
* strands use capsule joints, particle positions or IPC centreline nodes for the same smooth tube.

An empty particle span has no block (renderers never see an empty surface).

Pure render code: it reads the Newton State/Model arrays it is handed (or recorded positions in a render-only state),
never physics.
"""
import numpy as np
import warp as wp

from .ellipsoids import Ellipsoids, has_axes

DEFAULT_COLOR = (.8, .75, .55)  # linear RGB of a surface that names no colour
# The centre a sphere-drawing renderer gives inactive particles, whose sizes stay fixed (see write_points): RTX builds
# no sphere at a NaN centre (not drawn from anywhere, no shadow, no non-finite pixels, about the cost of no particle;
# measured with OVRTX 0.6), where a far-away finite spot is still drawn and still costs ray traversal.
PARKED = (float('nan'),) * 3
TUBE_SIDES = wp.constant(8)


@wp.kernel
def gather(source: wp.array(dtype=wp.vec3), index: wp.array(dtype=wp.int32), destination: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    destination[i] = source[index[i]]


def copy_particle_positions(state, destination, index=None):
    """Copy live or replayed positions to a renderer-owned Warp vertex buffer (the first ``len(destination)``);
    `index` gathers surfaces that share particles (one vertex block per surface)."""
    if index is None:
        wp.copy(destination, state.particle_q, 0, 0, len(destination))
        return
    wp.launch(gather, dim=len(index), inputs=[state.particle_q, index], outputs=[destination], device=destination.device)


def splat_triangles(count):
    equator = (0, 2, 1, 3)
    faces = [(equator[i], equator[(i+1)%4], 4) for i in range(4)]
    faces += [(b, a, 5) for a, b, _ in faces]
    return (np.array(faces, dtype=np.int32) + 6*np.arange(count, dtype=np.int32)[:,None,None]).reshape(-1,3)


@wp.kernel
def splat_vertices(q: wp.array(dtype=wp.vec3), flags: wp.array(dtype=int), start: int, offset: int,
                   radius: float, active: int, vertices: wp.array(dtype=wp.vec3)):
    k = wp.tid()
    i = start+k//6
    p = q[i]
    if flags[i] & active != 0:
        axis = (k%6)//2
        p[axis] += wp.where(k%2 == 0, radius, -radius)
    vertices[offset+k] = p


def write_splats(model, state, splats, vertices, ellipsoids=()):
    from newton import ParticleFlags
    offset = 0
    positions, flags = state.particle_q, model.particle_flags
    for _, start, end, radius, *_ in splats:
        size = 6*(end-start)
        wp.launch(splat_vertices,size,[positions, flags, start, offset, radius,
                  int(ParticleFlags.ACTIVE),vertices],device=vertices.device)
        offset += size
    for mesh in ellipsoids:
        size = mesh.row[1]
        mesh.write(positions, flags, int(ParticleFlags.ACTIVE), vertices[offset:offset+size])
        offset += size


def tube_triangles(count):
    """Triangles of a tube over ``count`` polyline vertices: TUBE_SIDES ring vertices per polyline vertex, then the
    two end-cap centres."""
    s, faces = TUBE_SIDES, []
    for j in range(count - 1):
        for a in range(s):
            v00, v01, v10, v11 = j*s + a, j*s + (a+1) % s, (j+1)*s + a, (j+1)*s + (a+1) % s
            faces += [(v00, v11, v10), (v00, v01, v11)]  # outward: a renderer may cull back faces
    first, last = count*s, count*s + 1
    faces += [(first, (a+1) % s, a) for a in range(s)]
    faces += [(last, (count-1)*s + a, (count-1)*s + (a+1) % s) for a in range(s)]
    return np.array(faces, dtype=np.int32)


@wp.kernel
def tube_vertices(q: wp.array(dtype=wp.vec3), start: int, count: int, offset: int, radius: float,
                  vertices: wp.array(dtype=wp.vec3)):
    k = wp.tid()
    s = TUBE_SIDES
    if k >= count*s:  # end-cap centres
        vertices[offset+k] = q[start + wp.where(k == count*s, 0, count-1)]
        return
    j = k // s
    p = q[start+j]
    t = q[start+wp.min(j+1, count-1)] - q[start+wp.max(j-1, 0)]
    if wp.length(t) < 1.e-12:
        t = wp.vec3(1., 0., 0.)
    t = wp.normalize(t)
    reference = wp.where(wp.abs(t[2]) < .9, wp.vec3(0., 0., 1.), wp.vec3(1., 0., 0.))
    n = wp.normalize(wp.cross(t, reference))
    b = wp.cross(t, n)
    angle = 2. * wp.pi * float(k % s) / float(s)
    vertices[offset+k] = p + radius * (wp.cos(angle) * n + wp.sin(angle) * b)


def write_tubes(q, tubes, vertices):
    """q: the particle positions (State.particle_q)."""
    offset = 0
    for _, start, end, radius, _ in tubes:
        size = TUBE_SIDES*(end-start) + 2
        wp.launch(tube_vertices, size, [q, start, end-start, offset, radius, vertices],
                  device=vertices.device)
        offset += size


@wp.kernel
def point_splats(q: wp.array(dtype=wp.vec3), flags: wp.array(dtype=int), start: int, active: int, parked: wp.vec3,
                 points: wp.array(dtype=wp.vec3)):
    k = wp.tid()
    points[k] = wp.where(flags[start+k] & active != 0, q[start+k], parked)


def write_points(model, state, splat, points):
    """Sphere centres of one ``particle_splats`` row for renderers that draw each particle as a sphere of fixed size:
    inactive particles go to ``PARKED`` (not a width of 0: OVRTX 0.6 draws stale spheres once their widths are
    rewritten per frame)."""
    from newton import ParticleFlags
    _, start, end = splat[:3]
    wp.launch(point_splats, end - start, [state.particle_q, model.particle_flags, start, int(ParticleFlags.ACTIVE),
              wp.vec3(*PARKED), points], device=points.device)


def cloth_uv(rest, texture, transform=True):
    """Texture coordinates of a cloth from its flattened rest surface [m]: a planar texture tiles every ``size``
    metres from ``offset``; a mesh-projected one takes metres as UVs through its optional glTF transform
    (``transform=False`` leaves that to a renderer that applies it in its material)."""
    if texture is None:
        return np.zeros_like(rest)
    if texture['projection'] != 'mesh':
        return rest / np.asarray(texture['size']) + np.asarray(texture['offset'])
    if not transform:
        return np.asarray(rest, dtype=np.float64)
    from ars.base.contracts.render.appearance import uv_transform
    (a, b, e), (d, f, g) = uv_transform(texture.get('transform', {}))
    return np.stack([a * rest[:, 0] + b * rest[:, 1] + e, d * rest[:, 0] + f * rest[:, 1] + g], axis=1)


def rigid_visuals(description):
    """Keep the collision capsules for framing and picking, replace them in surface renderers."""
    bodies = {i for _, source, start, end, *_ in getattr(description, 'strands', ())
              if source == 'body' for i in range(start, end)}
    return [s for s in description.visual_shapes() if not bodies or s.body not in bodies]


class Surfaces:
    """The dynamic surfaces of ``description`` on ``device``: ``rows`` are ``(name, vertex count, triangles int32[m, 3]
    local to the surface's vertex block, uv float[count, 2], linear RGB or None)`` in block order; ``write`` fills a
    vertex buffer of ``vertex_count`` rows. ``texture_of(name, color)`` gives a surface's texture mapping (or None)
    for cloth UVs; ``uv_transform`` as in ``cloth_uv``; ``splats=False`` leaves the particle sets out."""

    def __init__(self, description, device, texture_of=lambda name, color: None, uv_transform=True, splats=True,
                 cloth_subdivisions=None, appearance=None):
        from ars.world.render.deformables.cloth_shell import (DEFAULT_CLOTH_SUBDIVISIONS, ShellWriter,
                                                              subdivided_shell)
        subdivisions = DEFAULT_CLOTH_SUBDIVISIONS if cloth_subdivisions is None else int(cloth_subdivisions)
        self.materials = dict(getattr(description, 'surface_materials', ()))
        live = [s for s in description.particle_splats if s[2] > s[1]]
        self.splats = tuple(s for s in live if not has_axes(s)) if splats else ()
        ellipsoids = [Ellipsoids(s, device) for s in live if has_axes(s)]
        surfaces = tuple(s for s in description.particle_surfaces if s[2] > s[1])
        layout = getattr(description, 'effect_layout', ()) or ((len(description.effect_surfaces), 0),)
        effect_groups, start = [], 0
        for count, _ in layout:
            effect_groups.append(tuple(s for s in description.effect_surfaces[start:start+count] if s[2] > s[1]))
            start += count
        shells = {name: (uv, half) for name, uv, half in description.particle_shells}
        # Loop cuts convex folds inside the swept contact surface of a declared liquid_shell, exposing splats.
        self.contact_shells = set(shells) & set(getattr(description, 'contact_shells', ()))
        covers, refined = {name: row for name, *row in description.particle_covers}, {}
        # effect_shells: (uv, signed normal offset) of adhered-film sides (libuipc films)
        eshells = {name: (uv, off) for name, uv, off in description.effect_shells}
        from ars.base.contracts.render.appearance import material_for
        from ars.world.render.deformables.sheet import has_boundary, sheet_transmission
        self.thin_sheets = {}
        def register_sheet(name, faces, shell=False):
            declared = {**self.materials.get(name, {}), **(material_for(appearance, name) or {})}
            transmission = sheet_transmission(declared)
            if transmission > 0. and (shell or has_boundary(faces)):
                self.thin_sheets[name] = dict(transmission=transmission, thickness=0.)

        candidates = surfaces + tuple(row for group in effect_groups for row in group)
        for name, _, _, faces, _ in candidates if appearance is not None else ():
            register_sheet(name, faces, name in shells or name in eshells)
        backs = {name + ':back' for name in self.thin_sheets}
        for back in backs:
            self.thin_sheets.pop(back, None)
        for name in self.thin_sheets:
            if name in shells or name in eshells:
                uv, _ = shells.pop(name) if name in shells else eshells[name]
                eshells[name] = (uv, 0.)
        effect_groups = [tuple(row for row in group if row[0] not in backs) for group in effect_groups]
        effects = tuple(row for group in effect_groups for row in group)
        self.rows = [(name, 6*(end-start), splat_triangles(end-start), np.zeros((6*(end-start), 2)), color)
                     for name, start, end, _, color, *_ in self.splats]
        self.rows.extend(mesh.row for mesh in ellipsoids)
        self.tubes = tuple(t for t in description.particle_tubes if t[2] - t[1] >= 2)
        self.rows += [(name, TUBE_SIDES*(end-start) + 2, tube_triangles(end-start),
                       np.zeros((TUBE_SIDES*(end-start) + 2, 2)), color) for name, start, end, _, color in self.tubes]
        for name, start, end, faces, color in surfaces + effects:
            count, triangles, uv = end - start, faces, np.zeros((end - start, 2))
            if name in shells:  # cloth: Loop-subdivided shell of its contact half-thickness
                shell_sub = 0 if name in self.contact_shells else subdivisions
                _, _, mid_count, triangles, uv_sub = subdivided_shell(faces, count, shells[name][0], shell_sub)
                uv = cloth_uv(uv_sub, texture_of(name, color), uv_transform)
                count, uv = 2 * mid_count, np.concatenate([uv, uv])
            elif name in covers:  # a soft volume: rest UVs, a smooth cover when subdivided
                from ars.world.render.deformables.cover import cover_topology, cover_uv
                rest, cover_subdivisions, smoothing = covers[name]
                if cover_subdivisions:
                    refined[name] = topology = cover_topology(faces, count, cover_subdivisions, smoothing)
                    triangles, count, rest = topology[3], len(topology[0]) - 1, cover_uv(topology, rest)
                uv = cloth_uv(np.asarray(rest, dtype=np.float64), texture_of(name, color), uv_transform)
            elif name in eshells:  # an adhered-film side: its own UVs (texture space when the surface has a texture)
                tex = texture_of(name, color)
                uv = (cloth_uv(eshells[name][0], tex, uv_transform) if tex is not None
                      else np.asarray(eshells[name][0], dtype=np.float64))
            self.rows.append((name, count, np.asarray(triangles, dtype=np.int32).reshape(-1, 3), uv, color))
        from ars.world.render.deformables.strand import Strand
        strands = [Strand(spec, device) for spec in getattr(description, 'strands', ())]
        self.rows.extend(s.row for s in strands)
        self.ribbon_writers = []
        ribbon_jobs = []
        for owner, spec, shape in getattr(description, 'ribbons', ()):
            from ars.world.render.deformables.peeling import Peel
            writer = Peel(spec, shape)
            self.ribbon_writers.append(writer)
            ribbon_jobs.append((owner, len(self.rows), writer))
            self.rows.extend(writer.rows)
            for name, _, faces, _, _ in writer.rows[2:]:
                self.materials[name] = writer.optics(name)
                if appearance is not None:
                    register_sheet(name, faces)
        self.vertex_count = sum(row[1] for row in self.rows)
        # (kind, first vertex, end vertex, writer data): one job per kind, each writing its own span of the buffer
        offsets, self.jobs = self.offsets(), []
        shell_specs = {name: (half, uv) for name, (uv, half) in shells.items()}
        a, b = 0, len(self.splats) + len(ellipsoids)
        if b:
            self.jobs.append(('splats', 0, int(offsets[b]), ellipsoids))
        a, b = b, b + len(self.tubes)
        if self.tubes:
            self.jobs.append(('tubes', int(offsets[a]), int(offsets[b]), None))
        a, b = b, b + len(surfaces)
        if surfaces:
            if any(name in shells or name in refined for name, *_ in surfaces):  # writes every block itself
                writer = ShellWriter(surfaces, shell_specs, device, refined, subdivisions=subdivisions)
            else:
                source = np.concatenate([np.arange(start, end) for _, start, end, _, _ in surfaces])
                writer = (None if np.array_equal(source, np.arange(len(source)))
                          else wp.array(source, dtype=wp.int32, device=device))
            self.jobs.append(('surfaces', int(offsets[a]), int(offsets[b]), writer))
        self.job_owners = {}
        for owner, group in enumerate(effect_groups):
            if not group:continue
            self.job_owners[len(self.jobs)] = owner
            sides = {name: off for name, (_, off) in eshells.items() if off != 0.}
            if any(name in shells or name in sides for name, *_ in group):
                writer = ShellWriter(group, shell_specs, device, subdivisions=subdivisions, sides=sides,
                                     contact_shells=self.contact_shells)
            else:
                writer = [(int(o), start, end) for o, (_, start, end, _, _) in zip(offsets[b:], group)]
            self.jobs.append(('effects', int(offsets[b]), int(offsets[b+len(group)]), writer))
            b += len(group)
        strand_owners = [owner for owner, (_, n) in enumerate(layout) for _ in range(n)]
        for i, strand in enumerate(strands, b):
            if i-b < len(strand_owners):self.job_owners[len(self.jobs)] = strand_owners[i-b]
            self.jobs.append(('strand', int(offsets[i]), int(offsets[i+1]), strand))
        for owner, row, writer in ribbon_jobs:
            self.job_owners[len(self.jobs)] = owner
            self.jobs.append(('peel', int(offsets[row]), int(offsets[row + len(writer.rows)]), writer))

        for name, faces, color, offsets, bodies, points, weights in description.skins:
            from ars.world.render.deformables.strip import SkinWriter
            start = self.vertex_count
            self.vertex_count += len(offsets) - 1
            self.rows.append((name, len(offsets) - 1, faces, np.zeros((len(offsets) - 1, 2)), color))
            if appearance is not None:
                register_sheet(name, faces)
            self.jobs.append(('skin', start, self.vertex_count, SkinWriter(offsets, bodies, points, weights, device)))

    def offsets(self):
        """First vertex of every surface's block, then the total."""
        return np.cumsum([0] + [row[1] for row in self.rows])

    def write(self, model, state, vertices, effect_vertices=None):
        """Every block of ``vertices`` from ``state`` (effect surfaces from the effect's own vertex block
        ``effect_vertices``; left as they are without one)."""
        q = state.particle_q if state is not None else None
        for i, (kind, a, b, writer) in enumerate(self.jobs):
            source = effect_vertices
            if isinstance(source, dict):
                provider = source.get(self.job_owners.get(i), {})
                source = provider.get('cut' if kind == 'peel' else 'vertices')
            if kind == 'splats':
                write_splats(model, state, self.splats, vertices[a:b], writer)
            elif kind == 'tubes':
                write_tubes(q, self.tubes, vertices[a:b])
            elif kind == 'surfaces' and hasattr(writer, 'write'):
                writer.write(q, vertices[a:b])
            elif kind == 'surfaces':
                copy_particle_positions(state, vertices[a:b], writer)
            elif kind == 'skin':
                from ars.world.physics.core.render_export import body_poses
                writer.write(body_poses(state), vertices[a:b])
            elif kind == 'strand':
                from ars.world.physics.core.render_export import body_poses
                writer.write(body_poses(state) if writer.source == 'body' else None, q, source, vertices[a:b])
            elif kind == 'peel':
                vertices[a:b].assign(writer.geometry(source))
            elif source is not None:
                if hasattr(writer, 'write'):
                    writer.write(source, vertices[a:b])
                else:
                    for offset, start, end in writer:
                        wp.copy(vertices, source, offset, start, end - start)
