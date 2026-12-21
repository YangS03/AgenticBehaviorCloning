"""Sum external shell loads into libuipc's per-vertex force attribute of a cloth (ClothUipc): the boundary load of a
filled shell plus the per-vertex loads the extensions add (extension point shell_load)."""
import numpy as np


def install(scene, item, mesh, boundary, loads):
    """Apply the external force constitution to `mesh` and an animator on `item` that writes boundary.force +
    boundary.drag (zero without a boundary) plus every array of `loads` before each libuipc step."""
    from uipc import view
    from uipc.constitution import FiniteElementExternalForce
    FiniteElementExternalForce().apply_to(mesh, np.zeros(3))

    def apply(info):
        force = view(info.geo_slots()[0].geometry().vertices().find('external_force')).reshape(-1, 3)
        if boundary is None:
            force[:] = 0.
        else:
            force[:] = boundary.force + boundary.drag
        for load in loads:
            force += load

    scene.animator().insert(item, apply)
