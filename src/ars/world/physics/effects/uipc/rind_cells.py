"""Fixed affine core and independently contacting shell cells; Rind is the rind's libuipc extension."""
import numpy as np

from ars.world.physics.backends.uipc.extension import UipcExtension
from ars.world.physics.effects.uipc.rind import DENSITY, HALF


def install(scene, config, bonds, rigid, ground, h, convex_tets, ground_friction):
    from uipc import builtin, view
    from uipc.constitution import (AffineBodyConstitution, ElasticModuli2D, NeoHookeanShell, SoftPositionConstraint,
                                   StrainPlasticDiscreteShellBending)
    from uipc.geometry import flip_inward_triangles, label_surface, label_triangle_orient, tetmesh, trimesh
    table = scene.contact_tabular()
    resistance = config.contact_resistance
    spec = bonds.spec
    core = table.create(spec.name)
    for element in rigid:
        table.insert(core, element, 0., resistance, False)
    rigid.append(core)
    vertices, tets, _, centre, _ = convex_tets(bonds.core.reshape(-1, 3))
    mesh = tetmesh(vertices, tets)
    label_surface(mesh)
    label_triangle_orient(mesh)
    mesh = flip_inward_triangles(mesh)
    AffineBodyConstitution().apply_to(mesh, 1e8, 950.)
    core.apply_to(mesh)
    transform = np.eye(4)
    transform[:3, 3] = centre
    view(mesh.transforms())[0] = transform
    flag = mesh.instances().find(builtin.is_fixed) or mesh.instances().create(builtin.is_fixed, 0)
    view(flag)[0] = 1
    scene.objects().create(spec.name).geometries().create(mesh)
    name = spec.name+'_skin'
    element = table.create(name)
    table.insert(element, element, config.cloth_friction, resistance)
    table.insert(element, core, .2, resistance)
    if ground is not None:
        table.insert(element, ground, ground_friction, resistance)
    shell = trimesh(bonds.rest, bonds.faces)
    label_surface(shell)
    NeoHookeanShell().apply_to(shell, ElasticModuli2D.youngs_poisson(3e6, .35), DENSITY/(2*HALF), HALF)
    StrainPlasticDiscreteShellBending().apply_to(shell, .0004, .06, 0.)
    SoftPositionConstraint().apply_to(shell, 100.)
    element.apply_to(shell)
    item = scene.objects().create(name)
    item.geometries().create(shell)

    def animate(info):
        attrs = info.geo_slots()[0].geometry().vertices()
        rate = bonds.rate.ravel()
        view(attrs.find(builtin.is_constrained))[:] = (rate > 0).astype('i')
        view(attrs.find(builtin.aim_position))[:] = bonds.aim.reshape(-1, 3, 1)
        view(attrs.find('strength_ratio'))[:] = rate * h*h
    scene.animator().insert(item, animate)
    return [element], [item.geometries().ids()[0]]


class Rind(UipcExtension):
    """A bonded fruit rind (cloth_uipc.rind, base.contracts.scene.peeling) as a libuipc extension
    (backends/uipc/extension.py): its own fixed core and skin cells (rind.Bonds, `bonds`); seams, nail and stem springs
    update before every libuipc step and their host reactions join the wrench. It takes no cloths."""
    name = 'rind'

    @classmethod
    def applies(cls, effect):
        return bool(effect.config.rind)

    def outside_contacts(self):
        return True

    def __init__(self, effect):
        from ars.world.physics.effects.uipc.rind import Bonds
        self.effect = effect
        self.bonds = Bonds(effect.config.rind, list(effect.model.body_label))

    def contact_gap_fixed(self):
        return .00023

    def extra_cloths(self):
        return [(self.effect.config.rind.name, len(self.bonds.rest))]

    def build_scene(self, scene, tabular, cloth_element, rigid, colliders, ground):
        # The rind's fixed core and skin cells; the skin touches each collider with its friction.
        from ars.world.physics.backends.uipc.proxies import convex_tets
        e = self.effect
        skin, slots = install(scene, e.config, self.bonds, rigid, ground, e.h, convex_tets, e.scene_config.ground_friction)
        for collider, other in zip(e.colliders, colliders):
            for element in skin:
                tabular.insert(element, other, collider.friction, e.config.contact_resistance)
        e.cloth_slots += slots

    def before_step(self, body_q, body_qd, t, wrench):   # seams, nail and stem springs; host reactions add up in wrench
        self.bonds.update(self.effect._read_cloth(), body_q, wrench)

    def collider_meshes(self, meshes):
        core_faces = self.bonds.surfaces()[0][3]
        return [(self.bonds.core, core_faces), (self.effect._read_cloth(), self.bonds.faces)]

    def checkpoint_arrays(self):   # seam damage, nail and stem springs
        return self.bonds.checkpoint_arrays()

    def before_reset(self):
        self.bonds.reset()

    def display_vertices(self, positions):
        return self.bonds.display(positions)

    def render(self, result):
        return dict(surfaces=self.bonds.surfaces(), vertices=self.effect.vertices)

    def snapshot_replace(self):
        return {'object_states': self.effect.execution.object_states(), 'piece_fractions': self.bonds.sizes().tolist()}

    def states(self):
        """object_states scalars: the rind's removed area, pieces and gouges (rind.Bonds.states)."""
        return self.bonds.states()
