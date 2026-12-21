"""Needle and thread of the libuipc cloth (world.physics.backends.uipc.cloth): the embroidery extension
(backends/uipc/extension.py; TopologyChange: a puncture rebuilds the libuipc world from state).

It applies to a scene with needles, threads, hoops or punctureable cloths (cloth_uipc.embroidery) and implements:
  contact_gap_cap   d_hat at most a fifth of the thinnest thread
  build_bodies      needles and knots as libuipc rigid bodies (Rigid), threads as rods tied to a needle eye, their
  / bind_slots      contact elements, meshes and eye/knot stitches in each (re)built libuipc world
  read_state        copy their positions, velocities and transforms out of libuipc after each control step
  topology_change   a needle tip at a punctureable cloth, pushed along its axis by its holders with at least
                    pierce_force, parts the fibres (slits.pierce); True asks ClothUipc to rebuild the world
                    (0.14-0.43 s per new hole in the embroidery-hoop example: the sim cost of a puncture)
  save_state / load_state / checkpoint_identity   their part of the rebuild state (checkpoints and reset)
  render_layout / render_blocks                   needle and knot hulls, thread tubes and the drawn pattern
  snapshot          the stitch evidence (state(), base.contracts.scene.stitches)
The fabric topology itself (slits, holes) is slits.pierce on backends.uipc.fabric.Fabric.
"""
import math

import numpy as np

from ars.base.contracts.scene.stitches import STATE_KEY
from ars.base.contracts.world_frame import rotation_matrix
from ars.world.physics.effects.uipc import embroidery as emb, slits
from ars.world.physics.backends.uipc.extension import UipcExtension
from ars.world.physics.backends.uipc.proxies import ABD_STIFFNESS, read_body

NEEDLE_STIFFNESS = 1e9
KNOT_DENSITY = 150.  # kg/m³: a loose cotton knot
STITCH_KAPPA = 5e6   # thread end to needle eye / knot pole (zero rest length)
TUBE_SIDES = 6
HOLD_DISTANCE = 1.5e-3   # a proxy within this of a needle shaft holds it (its load counts as the push)


def _quaternion(matrix):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(matrix).as_quat()


class Rigid:
    """A libuipc-owned rigid body of the embroidery (needle or knot): mesh, its transform and affine velocity."""

    def __init__(self, name, vertices, tets, transform, density, kappa):
        self.name, self.vertices, self.tets = name, vertices, tets
        self.T, self.vel = np.asarray(transform, dtype=np.float64), np.zeros((4, 4))
        self.density, self.kappa = density, kappa
        self.slot = None

    def world(self, points):
        return np.asarray(points) @ self.T[:3, :3].T + self.T[:3, 3]


class UipcEmbroidery(UipcExtension):
    name = 'embroidery'
    changes_topology = True
    # Embroidery default (cloth_uipc.tolerance): mm-scale needle contact does not reach 1e-4 m/s in time (prototype
    # settings).
    tolerances = {'stitch': {'newton.velocity_tol': 1e-3, 'newton.max_iter': 64, 'linear_system.tol_rate': 1e-4,
                             'linear_system.fem_preconditioner': 'mas'}}

    @classmethod
    def applies(cls, effect):
        return bool(effect.config.embroidery)

    def outside_contacts(self):
        return True

    def __init__(self, effect):
        self.effect = effect
        config = effect.config
        self.needles = []
        for needle in config.needles:
            vertices, tets = emb.needle_mesh(needle.length, needle.diameter)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = rotation_matrix(needle.quaternion), needle.position
            rigid = Rigid(needle.name, vertices, tets, T, needle.density, NEEDLE_STIFFNESS)
            rigid.config = needle
            self.needles.append(rigid)
        self.threads, self.knots = [], []
        for thread in config.threads:
            needle = next(n for n in self.needles if n.name == thread.needle)
            axis = needle.T[:3, 2]
            direction = -axis if thread.direction is None else np.asarray(thread.direction) / np.linalg.norm(thread.direction)
            eye = needle.T[:3, 3]
            s = np.linspace(0., thread.length, thread.segments + 1)
            rest = eye + s[:, None] * direction
            self.threads.append(dict(config=thread, needle=needle, rest=rest, x=rest.copy(), v=np.zeros_like(rest),
                                     edges=np.stack([np.arange(thread.segments), np.arange(1, thread.segments + 1)], 1).astype(np.int32)))
            knot = None
            if thread.knot:
                vertices, tets = emb.knot_mesh(thread.knot)
                T = np.eye(4)
                # Knot +Z points back along the thread; its top pole (vertex 0) sits on the thread end.
                z = -direction
                x = np.cross(z, [0., 0., 1.] if abs(z[2]) < .9 else [1., 0., 0.])
                x /= np.linalg.norm(x)
                T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
                T[:3, 3] = rest[-1] - T[:3, :3] @ vertices[0]
                knot = Rigid(thread.name + '_knot', vertices, tets, T, KNOT_DENSITY, ABD_STIFFNESS)
            self.knots.append(knot)
        self.punctures = []
        self.passing = {}      # (needle, cloth) -> hole id the needle is going through now
        self.sides = {}        # (needle, cloth) -> last signed distance of the tip near the cloth
        self.thread_of = {t['config'].needle: t['config'].name for t in self.threads}

    def bodies(self):
        return self.needles + [k for k in self.knots if k is not None]

    def checkpoint_identity(self):
        return dict(needles=[n.name for n in self.needles], threads=[t['config'].name for t in self.threads])

    def contact_gap_cap(self, d_hat):
        threads = self.effect.config.threads
        return min(d_hat, .2 * min(t.diameter for t in threads)) if threads else d_hat

    # ---- libuipc world
    def build_bodies(self, scene, tabular, cloth_element, colliders, ground):
        import uipc.builtin as builtin
        from uipc import view
        from uipc.constitution import AffineBodyConstitution, HookeanSpring, KirchhoffRodBending, SoftVertexStitch
        from uipc.geometry import flip_inward_triangles, label_surface, label_triangle_orient, linemesh, tetmesh
        config = self.effect.config
        R = config.contact_resistance
        frictions = [c.friction for c in self.effect.colliders]
        others = ([ground] if ground is not None else [])
        needle_elements = []
        for rigid in self.needles:
            element = tabular.create(f'needle:{rigid.name}')
            tabular.insert(element, cloth_element, rigid.config.friction, R)
            for collider, mu in zip(colliders, frictions):
                tabular.insert(element, collider, mu, R)
            for other in others + needle_elements:
                tabular.insert(element, other, .3, R)
            tabular.insert(element, element, .3, R, False)
            needle_elements.append(element)
            rigid.element = element
        thread_elements = []
        for thread in self.threads:
            c = thread['config']
            element = tabular.create(f'thread:{c.name}')
            tabular.insert(element, cloth_element, c.friction, R)
            tabular.insert(element, element, c.self_friction, R)
            for collider, mu in zip(colliders, frictions):
                tabular.insert(element, collider, mu, R)
            for other in others + thread_elements:
                tabular.insert(element, other, c.self_friction, R)
            for needle in self.needles:
                # The thread is tied to its own needle's eye; other needles touch it.
                tabular.insert(element, needle.element, .1, R, needle is not thread['needle'])
            thread_elements.append(element)
            thread['element'] = element
        knot_elements = []
        for thread, knot in zip(self.threads, self.knots):
            if knot is None:
                continue
            element = tabular.create(f'knot:{knot.name}')
            tabular.insert(element, cloth_element, .6, R)
            for collider, mu in zip(colliders, frictions):
                tabular.insert(element, collider, mu, R)
            for other in others + needle_elements + knot_elements:
                tabular.insert(element, other, .3, R)
            for other in self.threads:
                tabular.insert(element, other['element'], .3, R, other is not thread)
            tabular.insert(element, element, .3, R, False)
            knot_elements.append(element)
            knot.element = element
        abd = AffineBodyConstitution()
        for body in self.bodies():
            mesh = tetmesh(body.vertices, body.tets)
            label_surface(mesh)
            label_triangle_orient(mesh)
            mesh = flip_inward_triangles(mesh)
            abd.apply_to(mesh, body.kappa, body.density)
            body.element.apply_to(mesh)
            view(mesh.transforms())[0] = body.T
            view(mesh.instances().find(builtin.velocity))[0] = body.vel
            body.slot = scene.objects().create(body.name).geometries().create(mesh)[0]
        stitch = SoftVertexStitch()
        for thread, knot in zip(self.threads, self.knots):
            c = thread['config']
            mesh = linemesh(thread['rest'], thread['edges'])
            label_surface(mesh)
            HookeanSpring().apply_to(mesh, moduli=c.young, mass_density=c.density, thickness=c.diameter / 2)
            if c.bending > 0:
                KirchhoffRodBending().apply_to(mesh, E=c.bending)
            thread['element'].apply_to(mesh)
            slot = scene.objects().create(c.name).geometries().create(mesh)[0]
            view(slot.geometry().positions())[:] = thread['x'][..., None]
            view(slot.geometry().vertices().find(builtin.velocity))[:] = thread['v'][..., None]
            eye = stitch.create_geometry((thread['needle'].slot, slot), np.array([[0, 0]], dtype=np.int32),
                                         kappa=STITCH_KAPPA, rest_length=0.)
            scene.objects().create(c.name + ':eye').geometries().create(eye)
            if knot is not None:
                tail = stitch.create_geometry((knot.slot, slot), np.array([[0, len(thread['rest']) - 1]], dtype=np.int32),
                                              kappa=STITCH_KAPPA, rest_length=0.)
                scene.objects().create(c.name + ':knot').geometries().create(tail)
            thread['slot'] = slot.id()
        for body in self.bodies():
            body.slot = body.slot.id()

    def bind_slots(self, scene):
        """Resolve the slots after world.init."""
        for body in self.bodies():
            body.slot = scene.geometries().find(body.slot)[0]
        for thread in self.threads:
            thread['slot'] = scene.geometries().find(thread['slot'])[0]

    def read_state(self):
        import uipc.builtin as builtin
        for thread in self.threads:
            geometry = thread['slot'].geometry()
            thread['x'] = np.asarray(geometry.positions().view()).reshape(-1, 3).copy()
            thread['v'] = np.asarray(geometry.vertices().find(builtin.velocity).view()).reshape(-1, 3).copy()
        for body in self.bodies():
            read_body(body)

    # ---- punctures
    def _holders(self, needle):
        """Indices (into the effect's driven proxies) of the proxies within HOLD_DISTANCE of the needle shaft."""
        eye = needle.T[:3, 3]
        axis = needle.T[:3, 2]
        length = needle.config.length
        out = []
        for i, p in enumerate(self.effect.driven):
            points = p.vertices @ p.T[:3, :3].T + p.T[:3, 3]
            t = np.clip((points - eye) @ axis, 0., length)
            distance = np.linalg.norm(points - (eye + t[:, None] * axis), axis=1)
            # Hull vertices may sit beyond a flat pad's contact: also test the hull's centre plane distance.
            if distance.min() <= HOLD_DISTANCE + needle.config.diameter / 2 + self._pad(p):
                out.append(i)
        return out

    @staticmethod
    def _pad(proxy):
        """Half the smallest extent of a proxy hull: a vertex of a flat pad touching the needle is this far away."""
        extent = proxy.vertices.max(axis=0) - proxy.vertices.min(axis=0)
        return float(np.linalg.norm(extent)) / 2

    def topology_change(self, load):
        return [self.punctures_after_step(load)]

    def punctures_after_step(self, load):
        """Detect punctures and crossings of every needle (`load`: the driven proxies' mean cloth wrench of the step);
        True when a slit opened and the libuipc world must be rebuilt."""
        e = self.effect
        changed = False
        for needle in self.needles:
            axis = needle.T[:3, 2]
            tip = needle.T[:3, 3] + needle.config.length * axis
            push = None
            for c, (cloth, fabric) in enumerate(zip(e.config.cloths, e.fabrics)):
                if not cloth.pierceable:
                    continue
                key = (needle.name, cloth.name)
                face, bary, distance = emb.closest_on_mesh(tip, fabric.x, fabric.faces)
                a, b, cc = fabric.x[fabric.faces[face]]
                normal = np.cross(b - a, cc - a)
                normal /= max(np.linalg.norm(normal), 1e-15)
                normal *= fabric.front[0] if len(fabric.front) else 1.
                closest = bary @ fabric.x[fabric.faces[face]]
                signed = float(np.dot(tip - closest, normal))
                design = bary @ fabric.design[fabric.faces[face]]
                reach = e.cloth_radius[c] + 3 * e.d_hat + 3e-4
                previous = self.sides.get(key)
                near = distance <= max(2e-3, cloth.reuse_radius) and min(bary) > -1e-9
                self.sides[key] = signed if near else None
                if distance > max(2e-3, cloth.reuse_radius):
                    self.passing[key] = None   # the tip has left the cloth: its last hole is behind it
                side = 'down' if np.dot(axis, normal) < 0 else 'up'
                if previous is not None and near and np.sign(previous) != np.sign(signed) and signed != 0.:
                    if self.passing.get(key) is not None:
                        self.passing[key] = None
                    else:
                        hole = slits.nearest_hole(fabric, design, 2 * cloth.reuse_radius)
                        moved = 'down' if signed < 0. else 'up'   # the tip went front to back / back to front
                        if hole is not None and moved == side:
                            self._record(needle, cloth, hole, side, new=False, force=None)
                        elif hole is not None:
                            self._withdraw(needle, cloth, hole)
                    continue
                if distance > reach or self.passing.get(key) is not None:
                    continue
                if push is None:
                    push = float(sum(-load[i, :3] @ axis for i in self._holders(needle)))
                if push < cloth.pierce_force:
                    continue
                if slits.nearest_hole(fabric, design, cloth.reuse_radius) is not None:
                    continue   # an earlier hole: the needle slides through it (crossing recorded above)
                widest = max([t['config'].diameter for t in self.threads] + [needle.config.diameter])
                length, gap = slits.slit_size(widest, e.cloth_radius[c] + e.d_hat, cloth.slit_gap)
                try:
                    hole = slits.pierce(fabric, face, bary, gap, gap * 1.04, length)
                except ValueError:
                    continue
                self._record(needle, cloth, hole, side, new=True, force=push)
                self.passing[key] = hole['id']
                self.sides[key] = None
                changed = True
        return changed

    def _withdraw(self, needle, cloth, hole):
        """The tip went back through `hole` against the needle's direction: that pass of the thread is undone."""
        for i in range(len(self.punctures) - 1, -1, -1):
            p = self.punctures[i]
            if p['needle'] == needle.name and p['cloth'] == cloth.name:
                if p['hole'] == int(hole['id']):
                    del self.punctures[i]
                return

    def _record(self, needle, cloth, hole, side, *, new, force):
        execution = self.effect.execution
        self.punctures.append(dict(needle=needle.name, thread=self.thread_of.get(needle.name), cloth=cloth.name,
                                   hole=int(hole['id']), side=side, design=list(hole['design']), new=bool(new),
                                   force=None if force is None else float(force),
                                   step=int(execution.step_count), time_s=float(execution.sim_time)))

    # ---- save / load: its part of the effect's rebuild state
    def save_state(self):
        """[(arrays, JSON metadata)] of the threads, needle and knot bodies, puncture events and crossing state."""
        bodies = self.bodies()
        arrays = {'rigids': np.array([np.stack([b.T, b.vel]) for b in bodies]).reshape(len(bodies), 2, 4, 4)}
        for i, thread in enumerate(self.threads):
            arrays[f'thread{i}.x'], arrays[f'thread{i}.v'] = thread['x'].copy(), thread['v'].copy()
        meta = dict(punctures=[dict(p) for p in self.punctures],
                    passing=[[k[0], k[1], v] for k, v in self.passing.items()],
                    sides=[[k[0], k[1], v] for k, v in self.sides.items()])
        return [(arrays, meta)]

    def load_state(self, arrays, meta):
        for body, (T, vel) in zip(self.bodies(), arrays['rigids']):
            body.T, body.vel = np.array(T), np.array(vel)
        for i, thread in enumerate(self.threads):
            thread['x'], thread['v'] = np.array(arrays[f'thread{i}.x']), np.array(arrays[f'thread{i}.v'])
        self.punctures = [dict(p) for p in meta['punctures']]
        self.passing = {(a, b): v for a, b, v in meta['passing']}
        self.sides = {(a, b): v for a, b, v in meta['sides']}

    # ---- render
    def render_layout(self, layout):
        layout.offset = self._layout(layout.surfaces, layout.offset)

    def _layout(self, surfaces, offset):
        """Append the needle and knot hulls, thread tubes and drawn patterns to `surfaces`; returns the new offset."""
        self.render_parts = []
        for rigid in self.bodies():
            points = rigid.vertices[:-1]
            color = rigid.config.color if hasattr(rigid, 'config') else None
            if color is None:
                color = next(t['config'].color for t, k in zip(self.threads, self.knots) if k is rigid)
            surfaces.append((rigid.name, offset, offset + len(points), emb.hull_faces(points), tuple(color)))
            self.render_parts.append(('rigid', rigid, points))
            offset += len(points)
        for thread in self.threads:
            count = len(thread['rest']) * TUBE_SIDES
            c = thread['config']
            surfaces.append((c.name, offset, offset + count, emb.tube_faces(len(thread['rest']), TUBE_SIDES),
                             tuple(c.color)))
            self.render_parts.append(('thread', thread, None))
            offset += count
        for cloth, fabric in zip(self.effect.config.cloths, self.effect.fabrics):
            if cloth.pattern is None:
                continue
            embed = self._pattern_embedding(cloth, fabric)
            count = 2 * len(embed)
            faces = np.array([(2 * i, 2 * i + 1, 2 * i + 2) for i in range(len(embed) - 1)]
                             + [(2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(embed) - 1)], dtype=np.int32)
            surfaces.append((cloth.name + ':pattern', offset, offset + count, faces, tuple(cloth.pattern_color)))
            self.render_parts.append(('pattern', fabric, embed))
            offset += count
        return offset

    def _pattern_embedding(self, cloth, fabric):
        """Rows (base face, barycentric) of the two edges of the drawn line, sampled along the pattern."""
        points = np.asarray(cloth.pattern)
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        total = lengths.sum()
        spacing = min(1e-3, total / 4)
        s = np.linspace(0., total, max(2, int(math.ceil(total / spacing)) + 1))
        cumulative = np.concatenate([[0.], np.cumsum(lengths)])
        width = max(4e-4, .6 * max([t['config'].diameter for t in self.threads] or [5e-4]))
        base = np.hstack([fabric.design[:fabric.base_count], np.zeros((fabric.base_count, 1))])
        rows = []
        for value in s:
            i = min(len(lengths) - 1, int(np.searchsorted(cumulative, value, side='right') - 1))
            t = (value - cumulative[i]) / lengths[i]
            p = points[i] + t * (points[i + 1] - points[i])
            d = (points[i + 1] - points[i]) / lengths[i]
            side = np.array([-d[1], d[0]])
            pair = []
            for q in (p + .5 * width * side, p - .5 * width * side):
                face, bary, _ = emb.closest_on_mesh([q[0], q[1], 0.], base, fabric.base_faces)
                pair.append((face, bary))
            rows.append(pair)
        return rows

    def render_blocks(self):
        blocks = []
        for kind, part, extra in self.render_parts:
            if kind == 'rigid':
                blocks.append(part.world(extra))
            elif kind == 'thread':
                blocks.append(emb.tube_vertices(part['x'], part['config'].diameter / 2, TUBE_SIDES))
            else:
                fabric = part
                lift = self.effect.cloth_radius[self.effect.fabrics.index(fabric)] + 5e-5
                out = []
                for pair in extra:
                    for face, bary in pair:
                        corners = fabric.base_faces[face]
                        a, b, c = fabric.x[corners]
                        normal = np.cross(b - a, c - a)
                        normal *= fabric.front[face] / max(np.linalg.norm(normal), 1e-15)
                        out.append(bary @ fabric.x[corners] + lift * normal)
                blocks.append(np.asarray(out))
        return blocks

    # ---- evidence
    def snapshot(self, result):
        result[STATE_KEY] = self.state()
        return result

    def state(self):
        """Needle poses and tips, holes per cloth, and per thread its stitch metrics, stitches and punctures
        (base.contracts.scene.stitches)."""
        e = self.effect
        needles = {}
        for needle in self.needles:
            pose = np.concatenate([needle.T[:3, 3], _quaternion(needle.T[:3, :3])])
            tip = needle.T[:3, 3] + needle.config.length * needle.T[:3, 2]
            needles[needle.name] = dict(pose=[float(v) for v in pose], tip=[float(v) for v in tip])
        threads = {}
        cloths = dict(zip(e.cloth_names, e.config.cloths))
        openings = []
        for cloth, fabric in zip(e.config.cloths, e.fabrics):
            if fabric.holes:
                loops, front = slits.slit_loops(fabric), fabric.front[0] if len(fabric.front) else 1.
                openings += [dict(cloth=cloth.name, hole=h['id'], design=h['design'],
                                  loop=fabric.x[loops[h['id']]][::1 if front > 0 else -1]) for h in fabric.holes]
        for thread, knot in zip(self.threads, self.knots):
            name = thread['config'].name
            punctures = [p for p in self.punctures if p['thread'] == name]
            cloth = cloths[punctures[0]['cloth']] if punctures else None
            metrics, stitches = emb.stitch_record(punctures, emb.thread_passes(thread['x'], openings),
                                                  cloth.pattern if cloth is not None else None,
                                                  cloth.pattern_tolerance if cloth is not None else 1e-3)
            threads[name] = dict(metrics, stitches=stitches, events=[dict(p) for p in punctures],
                                 end=[float(v) for v in thread['x'][-1]],
                                 knot=None if knot is None else [float(v) for v in knot.T[:3, 3]])
        holes = {name: len(f.holes) for name, f in zip(e.cloth_names, e.fabrics)}
        return dict(needles=needles, threads=threads, holes=holes)
