"""Closed Hookean rods sharing the libuipc cloth contact table, as a libuipc extension (backends/uipc/extension.py)."""
import numpy as np

from ars.world.physics.backends.uipc.extension import UipcExtension

ROD_COLOR = (.96, .51, .08)


def lengths(nodes):
    return np.linalg.norm(np.roll(nodes, -1, axis=0) - nodes, axis=1)


def fitting_driver(mesh, spec, rest, target, dt):
    """Stretch beside the object, slide onto it, then release all placement constraints."""
    from uipc import builtin, view
    from uipc.constitution import SoftPositionConstraint

    # Placement spring is 100 times the axial stiffness scale of the shortest segment.
    rate_squared = 100 * spec.young / (spec.density * lengths(rest).min()**2)
    SoftPositionConstraint().apply_to(mesh, rate_squared * dt**2)
    offset = np.asarray(spec.fit_offset)

    def animate(info):
        geometry = info.geo_slots()[0].geometry()
        phase = 2 * info.frame() * dt / spec.fit_seconds
        view(geometry.vertices().find(builtin.is_constrained))[:] = int(phase <= 2)
        aim = rest + min(phase, 1.) * (target - rest) + np.clip(2 - phase, 0., 1.) * offset
        view(geometry.vertices().find(builtin.aim_position))[:] = aim[..., None]

    return animate


class ElasticLoops(UipcExtension):
    """cloth_uipc.elastic_loops: each loop is a closed Hookean rod with Kirchhoff bending in the cloth contact element,
    optionally fitted onto an object by a placement driver. Its strand (first node repeated to close it) follows the
    cloth points in `positions`; states() reports the axial tension of each loop under its tension_key."""
    name = 'elastic_loops'

    @classmethod
    def applies(cls, effect):
        return bool(effect.config.elastic_loops)

    def __init__(self, effect):
        self.effect = effect
        self.rest_lengths = {}
        self.rods = []   # (ElasticLoop spec, libuipc slot id)

    def build_begin(self, scene_config):
        self.rods = []

    def build_scene(self, scene, tabular, cloth_element, rigid, colliders, ground):
        from uipc import view
        from uipc.constitution import HookeanSpring, KirchhoffRodBending
        from uipc.geometry import label_surface, linemesh

        self.rest_lengths = {}
        for spec in self.effect.config.elastic_loops:
            nodes = np.asarray(spec.nodes)
            rest = nodes.mean(0) + (nodes - nodes.mean(0)) / spec.stretch
            self.rest_lengths[spec.name] = lengths(rest)
            ids = np.arange(len(rest), dtype=np.int32)
            mesh = linemesh(rest, np.column_stack((ids, np.roll(ids, -1))))
            label_surface(mesh)
            HookeanSpring().apply_to(mesh, moduli=spec.young, mass_density=spec.density, thickness=spec.radius)
            KirchhoffRodBending().apply_to(mesh, E=spec.young)
            cloth_element.apply_to(mesh)
            item = scene.objects().create(spec.name)
            initial = nodes
            if spec.fit_offset is not None:
                scene.animator().insert(item, fitting_driver(mesh, spec, rest, nodes, self.effect.h))
                initial = rest + spec.fit_offset
            slot, _ = item.geometries().create(mesh)
            view(slot.geometry().positions())[:] = initial[..., None]
            self.rods.append((spec, slot.id()))

    def contact_radii(self):
        return [spec.radius for spec, _ in self.rods]

    def extra_surfaces(self):
        # The strand renderer connects consecutive samples: the first node is repeated to close the loop.
        scene = self.effect.scene
        out = []
        for spec, slot in self.rods:
            nodes = np.asarray(scene.geometries().find(slot)[0].geometry().positions().view()).reshape(-1, 3)
            out.append((spec.name, np.vstack((nodes, nodes[0])), None, ROD_COLOR))
        return out

    def render_layout(self, layout):
        for spec, _ in self.rods:
            count = len(spec.nodes) + 1
            layout.strands.append((spec.name, 'effect', layout.offset, layout.offset + count, spec.radius, ROD_COLOR, ()))
            layout.offset += count

    def states(self):
        values = {}
        for spec in self.effect.config.elastic_loops:
            length = lengths(self.effect.cloth_positions(spec.name)[:-1]).sum()
            strain = length / self.rest_lengths[spec.name].sum() - 1
            values[spec.tension_key] = float(spec.young * np.pi * spec.radius ** 2 * strain)
        return values

    def snapshot(self, result):
        return {**result, 'object_states': self.effect.execution.object_states()}
