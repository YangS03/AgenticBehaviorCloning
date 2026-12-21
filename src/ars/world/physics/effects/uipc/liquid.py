"""Fixed-precision moving-wall samples for the water coupling."""
import numpy as np

from ars.world.physics.backends.uipc.extension import UipcExtension


def configure(config):
    # Sub-grid solver noise is amplified by PBF's position differences over short substeps.
    config['linear_system']['tol_rate'] = 1.e-11
    config['newton'].update(velocity_tol=1.e-9, transrate_tol=1.e-9, max_iter=48)


class MembraneState:
    """Read shell samples. Writing even one FEM range discards cached friction pairs in libuipc."""

    def __init__(self, world, offset, count):
        from uipc.core import FiniteElementStateAccessorFeature
        self.access = world.features().find(FiniteElementStateAccessorFeature)
        self.geometry = self.access.create_geometry(offset, count)
        self.geometry.vertices().create('velocity', np.zeros((3, 1)))

    def velocity(self):
        self.access.copy_to(self.geometry)
        return self.geometry.vertices().find('velocity').view().reshape(-1, 3).round(4)


class Interface:
    """Linearize the lagged pressure with the impedance of a layer one water sample deep.

    Apply -rho*dx*(a_next - a_filtered) per wet area implicitly. The correction vanishes
    at constant acceleration after the four-step exponential average settles. Dry vertices keep the unmodified FEM equations.
    """
    def __init__(self, density, water, liquid_density=1000.):
        self.water = water
        self.ratio = liquid_density*water.spacing/density

    def update(self, geometry, h, membrane):
        from uipc import builtin, view
        attrs = geometry.vertices()
        view(attrs.find("external_force"))[:] = self.water.force[..., None]
        active = np.any(self.water.force != 0, axis=1)
        velocity = membrane.velocity()
        previous = self.water.previous_velocity.numpy()
        target = geometry.positions().view().reshape(-1, 3).round(6) + h*(velocity + .25*(velocity-previous))
        view(attrs.find(builtin.is_constrained))[:] = active.astype(np.int32)
        view(attrs.find('strength_ratio'))[:] = self.ratio
        view(attrs.find(builtin.aim_position))[:] = target[..., None]
        self.water.previous_velocity.assign(previous + .25*(velocity-previous))


class Liquid(UipcExtension):
    """Water inside a libuipc shell (cloth_uipc.liquid_shell, a water bag) as a libuipc extension
    (backends/uipc/extension.py): the shell cloth gets an external force and soft position targets from the PBF liquid
    (coupling.liquid_shell.LiquidShell, `shell`), with fixed-precision position and velocity samples.
    The shell is left out of the meshes the particles collide with (ShellCollider)."""
    name = 'liquid'

    @classmethod
    def applies(cls, effect):
        return bool(effect.scene_config.particles) and not effect.boundary and effect.config.liquid_shell is not None

    def __init__(self, effect):
        self.effect = effect
        self.shell = self.index = self.interface = self.membrane = None

    def fabrics_ready(self):
        from ars.world.physics.coupling.liquid_shell import LiquidShell
        e = self.effect
        self.index = e.cloth_names.index(e.config.liquid_shell)
        self.shell = LiquidShell.bind(e.execution, e.fabrics[self.index], e.steps, shell_name=e.config.liquid_shell)

    def build_begin(self, scene_config):
        configure(scene_config)

    def shell_constraints(self, i, cloth, mesh, fabric):
        if i != self.index:
            return
        from uipc.constitution import FiniteElementExternalForce, SoftPositionConstraint
        FiniteElementExternalForce().apply_to(mesh, np.zeros(3))
        SoftPositionConstraint().apply_to(mesh, 1.)
        self.interface = Interface(cloth.areal_density, self.shell, liquid_density=self.shell.density)

    def shell_force(self, i):
        return True if i == self.index else None

    def shell_animator(self, i, cloth, scene, item):
        if i != self.index:
            return
        from uipc import view
        h, loads = self.effect.h, self.effect.shell_loads[i]

        def load_water(info):
            geometry = info.geo_slots()[0].geometry()
            self.interface.update(geometry, h, self.membrane)
            if loads:   # the other extensions' loads on the shell (shell_load) add to the water force
                force = view(geometry.vertices().find("external_force")).reshape(-1, 3)
                for load in loads:
                    force += load
        scene.animator().insert(item, load_water)

    def bind_slots(self, scene):
        from uipc import builtin
        shell = self.effect.cloth_slots[self.index].geometry()
        offset = int(shell.meta().find(builtin.backend_fem_vertex_offset).view().item())
        self.membrane = MembraneState(self.effect.world, offset, shell.vertices().size())

    def render(self, result):
        return dict(result, shell_fills=self.shell.fill_names)

    def positions(self):
        return np.asarray(self.effect.cloth_slots[self.index].geometry().positions().view()).reshape(-1, 3).round(6)

    def begin_control(self):
        self.shell.begin(self.positions(), self.effect.scene_config.control_hz)

    def after_retrieve(self, j):
        self.shell.path[j].assign(self.positions().astype(np.float32))

    def collider_meshes(self, meshes):
        return meshes[:self.index] + meshes[self.index + 1:]

    def after_recover(self, states):
        self.shell.reset(self.positions(), states[0].particle_q)
