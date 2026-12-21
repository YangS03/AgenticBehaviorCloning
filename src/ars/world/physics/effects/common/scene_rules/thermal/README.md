# Lumped heat transfer

Each object has one temperature. After every control step, `ThermalField.after_control` finds which objects touch, using oriented boxes and the particle radius, and moves heat G(T1-T2) between them. Heat sources and loss to the surroundings are included.

Other effects read `effect(execution, 'thermal').particle_temperature`, a Warp array in K ordered by global particle index. Fields and units are in the [pan example](../../../../../../../../examples/fluids-granular/thermal-pan/README.md).
