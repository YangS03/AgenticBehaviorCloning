"""Film bags (base.contracts.scene.bags.Bag cloths) in the libuipc cloth: a bag is a cut continuous shell; cloth_uipc.cargo
adds free affine items and a drawstring bag a hem rod stitched into its folded rim. Their surfaces follow the cloth
vertices in `positions` and the render block; the bag readout (inside, retained, opening width) is in
snapshot()['cloth_uipc']['bags']. The extension `Bags` (backends/uipc/extension.py) wires them in."""
import numpy as np

from ars.world.assets.shapes.primitives import shape
from ars.world.physics.backends.uipc.extension import UipcExtension


class Bags(UipcExtension):
    """The cut, seams, hem rods, cargo and retention of every bag cloth (`bags` {name: (rim, wall)}, `cargo`,
    `cords`, `retained`)."""
    name = 'bags'

    def __init__(self, effect):
        from ars.base.contracts.scene.bags import Bag
        from ars.world.assets.shapes.bags import cut
        self.effect = effect
        config = effect.config
        # Their cut (mesh, rim and wall for the readout, hem seam and rod of a drawstring), cargo and cords.
        self.cuts = {c.name: cut(c) for c in config.cloths if isinstance(c, Bag)}
        self.bags = {name: data[2:4] for name, data in self.cuts.items()}
        self.bag_seams = {name: data[-2:] for name, data in self.cuts.items()}
        self.retained = {name: np.ones(len(config.cargo), dtype=bool) for name in self.cuts}
        self.cargo, self.cords, self.cord_elements = [], [], []

    def contact_radii(self):
        return [rod.radius for rod, _ in self.cords]

    def cloth_mesh(self, cloth):
        data = self.cuts.get(cloth.name)
        return None if data is None else (data[0] - cloth.position, data[1])

    def rest_layout(self, cloth):
        return False if cloth.name in self.cuts else None

    def fabric_rest(self, cloth, fabric):
        if cloth.name not in self.bags:
            return None
        from ars.world.assets.shapes.bags import cut
        return cut(cloth, flat=True)[0]

    def build_begin(self, scene_config):
        self.cords, self.cord_elements = [], []

    def shell_material(self, i, cloth, mesh, fabric):
        if cloth.name in self.bags and self.bag_seams[cloth.name][1]:
            gather_band(mesh, fabric.rest, fabric.faces, fabric.rest[:, 2].max())

    def shell_object(self, i, cloth, scene, slot, cloth_element):
        if cloth.name not in self.bags:
            return
        import uipc.builtin as builtin
        from uipc import view
        seam, rod = self.bag_seams[cloth.name]
        sew(scene, slot, cloth, self.bags[cloth.name][0], seam)
        if rod:
            self.cords.append((rod, hem(scene, rod, cloth_element, self.effect.config.contact_resistance,
                                        self.cord_elements)))
        fabric = self.effect.fabrics[i]
        view(slot.geometry().positions())[:] = fabric.x[..., None]
        view(slot.geometry().vertices().find(builtin.velocity))[:] = fabric.v[..., None]

    def build_scene(self, scene, tabular, cloth_element, rigid, colliders, ground):
        R = self.effect.config.contact_resistance
        for element in self.cord_elements:
            for collider, other in zip(self.effect.colliders, colliders):
                tabular.insert(element, other, collider.friction, R)
        self.cargo = [(spec, cargo(scene, spec, cloth_element)) for spec in self.effect.config.cargo]

    def extra_surfaces(self):
        return list(surfaces(self))

    def checkpoint_arrays(self):
        return [('cloth_uipc.kept.' + name, row) for name, row in self.retained.items() if len(row)]

    def after_reset(self, states):
        for kept in self.retained.values():
            kept[:] = True

    def control_done(self):
        if self.bags:
            readout(self, advance=True)

    def render_layout(self, layout):
        radii = {rod.name: rod.radius for rod, _ in self.cords}
        for name, points, faces, color in surfaces(self):
            count = len(points)
            if faces is None:
                layout.strands.append((name, 'effect', layout.offset, layout.offset + count, radii[name], color, ()))
            else:
                layout.surfaces.append((name, layout.offset, layout.offset + count, faces, color))
            layout.offset += count
        layout.materials += [(c.name, dict(roughness=.22, transmission=.34, ior=1.51, thickness=0.))
                             for c in self.effect.config.cloths if c.name in self.bags and c.film != 'nylon']

    def snapshot(self, result):
        result['cloth_uipc'] = {'bags': readout(self), **result['cloth_uipc']}
        return result


def gather_band(mesh, vertices, faces, height):
    """Effective compliance of the shirred band includes folds below the mesh spacing."""
    from uipc import view
    edge = np.asarray(mesh.edges().topo().view()).reshape(-1, 2)
    start = height-.073
    view(mesh.edges().find("bending_stiffness"))[vertices[edge, 2].min(axis=1) > start] *= .04
    band = vertices[faces, 2].min(axis=1) > start
    for name, scale in (('lambda', .000065), ('mu', .000065), ('strain_rate', .002)):
        view(mesh.triangles().find(name))[band] *= scale


def sew(scene, slot, bag, rim, seam):
    from uipc.constitution import SoftVertexStitch
    stitch = SoftVertexStitch().create_geometry((slot, slot), np.int32(seam), kappa=1e5, rest_length=.00085)
    obj = scene.objects().create(bag.name+'_seam')
    obj.geometries().create(stitch)
    if bag.handles == 'drawstring':
        # Spread bending recovery through the gathered shoulder. The slit stays free to cinch.
        rim = np.asarray(rim)
        count = len(rim)
        span = count//3
        pitch = (bag.height-.003)/18
        rows = int(np.clip(round(.052/pitch), 1, 17))
        shoulder = rim-(1+rows)*count
        chord = 2*bag.radius*np.sin(np.pi*span/count)
        diagonal = np.hypot(chord, .003+rows*pitch)
        for row, offset, stiffness, length in ((rim, span, .025, chord), (shoulder, span, .25, diagonal),
                                               (shoulder, -span, .25, diagonal)):
            pairs = np.int32(np.column_stack((rim, np.roll(row, offset))))
            spring = SoftVertexStitch().create_geometry((slot, slot), pairs, kappa=stiffness, rest_length=length)
            obj.geometries().create(spring)


def hem(scene, rod, cloth, resistance, elements):
    from uipc.constitution import HookeanSpring, KirchhoffRodBending
    from uipc.geometry import label_surface, linemesh
    i = np.arange(rod.segments, dtype=np.int32)
    mesh = linemesh(np.array(rod.nodes[:-1]), np.column_stack((i, np.roll(i, -1))))
    label_surface(mesh)
    HookeanSpring().apply_to(mesh, moduli=rod.stretch_ke, mass_density=rod.density, thickness=rod.radius)
    KirchhoffRodBending().apply_to(mesh, E=rod.bend_ke)
    table = scene.contact_tabular()
    element = table.create(rod.name)
    table.insert(element, cloth, rod.friction, resistance)
    element.apply_to(mesh)
    elements.append(element)
    return scene.objects().create(rod.name).geometries().create(mesh)[0].id()


def cargo(scene, spec, element):
    from uipc import view
    from uipc.constitution import AffineBodyConstitution
    from uipc.geometry import flip_inward_triangles, label_surface, label_triangle_orient, tetmesh
    from ars.world.physics.backends.uipc.proxies import ABD_STIFFNESS, convex_tets
    solid = shape('rounded_box', dict(half_extents=spec.half_extents, radius=spec.radius)).visual
    vertices, tets, volume, centre, _ = convex_tets(solid.vertices)
    mesh = tetmesh(vertices, tets)
    label_surface(mesh)
    label_triangle_orient(mesh)
    mesh = flip_inward_triangles(mesh)
    AffineBodyConstitution().apply_to(mesh, ABD_STIFFNESS, spec.mass/volume)
    element.apply_to(mesh)
    view(mesh.transforms())[0, :3, 3] = spec.position
    slot = scene.objects().create(spec.name).geometries().create(mesh)[0]
    return slot.id(), solid.vertices-centre, np.int32(solid.faces)


def surfaces(bags):
    scene = bags.effect.scene
    for spec, (slot, vertices, faces) in bags.cargo:
        transform = np.asarray(scene.geometries().find(slot)[0].geometry().transforms().view())[0]
        yield spec.name, vertices @ transform[:3, :3].T + transform[:3, 3], faces, spec.color
    for rod, slot in bags.cords:
        nodes = np.asarray(scene.geometries().find(slot)[0].geometry().positions().view()).reshape(-1, 3)
        yield rod.name, nodes, None, (.96, .51, .08)


def clear_width(rim):
    """Largest circular probe through the rim's best-fit projection, within 0.2 mm diameter.

    Signed edge distance is 1-Lipschitz. A square can improve on its centre by at most its
    half diagonal. Keep all competitive squares so disconnected gaps in a fold count.
    """
    p = rim-rim.mean(0)
    a = p @ np.linalg.svd(p, full_matrices=False)[2][:2].T
    b = np.roll(a, -1, axis=0)
    dx, dy = (b-a).T
    length2 = dx*dx+dy*dy
    offsets = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    low, high = a.min(0), a.max(0)
    centres = ((high+low)/2)[None, :]
    half = (high-low).max()/2
    best = 0.
    while half > .00007:
        half *= .5
        centres = (centres[:, None]+half*offsets).reshape(-1, 2)
        x = centres[:, :1]-a[:, 0]
        y = centres[:, 1:]-a[:, 1]
        t = np.clip((x*dx+y*dy)/np.maximum(length2, 1e-24), 0., 1.)
        distance = np.sqrt(((x-t*dx)**2+(y-t*dy)**2).min(1))
        crossing = ((y >= 0) != (y >= dy)) & ((y*dx-x*dy)*dy > 0)
        distance[crossing.sum(1) % 2 == 0] *= -1
        best = max(best, distance.max())
        centres = centres[distance+half*np.sqrt(2) >= best]
    return float(2*best)


def readout(bags, advance=False):
    effect = bags.effect
    result = {}
    for name, (rim, wall) in bags.bags.items():
        points = effect.cloth_positions(name)
        mouth = points[rim]

        faces = effect.fabrics[effect.cloth_names.index(name)].base_faces[:wall]
        cap = np.stack((np.full(len(rim), len(points)), rim, np.roll(rim, -1)), axis=1)
        triangles = np.vstack((points, mouth.mean(0)))[np.vstack((faces, cap))]
        inside = []
        for spec, (slot, _, _) in bags.cargo:
            center = np.asarray(effect.scene.geometries().find(slot)[0].geometry().transforms().view())[0, :3, 3]
            a, b, c = (triangles-center).transpose(1, 0, 2)
            a, b, c = (x/np.linalg.norm(x, axis=1)[:, None] for x in (a, b, c))
            angles = np.arctan2((a*np.cross(b, c)).sum(1), 1+(a*b+b*c+c*a).sum(1))
            if abs(angles.sum()) > np.pi:
                inside.append(spec.name)
        retained = bags.retained[name]
        if advance:
            if points[:, 2].min() < effect.execution.config.ground_height + .005:
                retained[:] = True
            else:
                retained &= np.array([spec.name in inside for spec, _ in bags.cargo], dtype=bool)
            continue
        width = clear_width(mouth)
        span = float(np.linalg.norm(mouth[:, None]-mouth, axis=2).max())
        kept = [spec.name for keep, (spec, _) in zip(retained, bags.cargo) if keep and spec.name in inside]
        result[name] = dict(inside=inside, retained=kept, width=width, span=span, x=float(points[0, 0]), z=float(points[:, 2].min()))
    return result
