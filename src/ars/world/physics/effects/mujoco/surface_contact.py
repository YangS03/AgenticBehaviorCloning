"""MuJoCo contact of declared surface materials, after builders.surface_materials has written their sliding friction.

MuJoCo friction is a triple (sliding, torsional, rolling) mixed per contact by geom priority: at equal priority each
coefficient is the larger of the two geoms', otherwise the higher-priority geom decides. Each declared collision shape
gets a torsional coefficient of TORSION_LENGTH times its sliding one and a rolling one by softness, and a priority above
the shapes of its own authored priority, so its material decides its contacts with undeclared shapes (a default 0.5
floor would otherwise make an icy box grip). A shape a pack authored with a higher priority (a soft foam pad) keeps
deciding its contacts (friction, solref, solimp); two declared shapes meet at equal priority (larger friction).
Values are assumed handbook-scale figures.
"""
from ars.world.physics.core.builders.surface_materials import set_shape_attribute, shape_attribute

TORSION_LENGTH = .01  # m: torsional coefficient per unit sliding friction (about a 1 cm contact patch)
ROLLING = {False: 1.e-4, True: 1.e-3}  # m: rolling coefficient of hard and soft (deforming) surfaces
SOFT = frozenset({'rubber', 'fabric', 'felt'})  # material classes that deform under load


def mujoco_surface_contact(builder, declared):
    """Torsional and rolling friction and geom priority of the declared collision shapes ({shape index: material})."""
    if not declared:
        return
    for index, material in declared.items():
        builder.shape_material_mu_torsional[index] = TORSION_LENGTH * float(builder.shape_material_mu[index])
        builder.shape_material_mu_rolling[index] = ROLLING[material['class'] in SOFT]
    # Doubling keeps the order of authored priorities; a declared shape (2p + 1) then outranks the shapes of its own
    # authored priority p and below, and still yields to a shape authored above it (a pack's soft foam pad).
    priority = builder.custom_attributes['mujoco:geom_priority']
    for index in range(builder.shape_count):
        value = int(shape_attribute(priority, index) or priority.default or 0)
        if value or index in declared:
            set_shape_attribute(priority, index, 2 * value + (index in declared))
