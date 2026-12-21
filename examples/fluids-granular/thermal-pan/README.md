# Thermal pan

![A block and a water drop on a hot plate](images/rgb.jpg)

A plate at 350 K warms a block that touches it and a nearby group of particles, in zero gravity.

Pass the `thermal` block to `ars_scene_set_liquids`, or write it in the scene JSON.

- `thermal.nodes` lists boxes and particle groups. Each has a capacity (J/K), a conductance to the air (W/K) and a heater power (W). A `setpoint` (K) holds the node at that temperature.
- `thermal.links` gives the conductance of a nearby pair (W/K) and the largest gap (m) at which it still conducts.

Use the `temperature` goal with a node name. The snapshot gives the temperature in K and the added energy in J. Other effects can read `effect(execution, 'thermal').particle_temperature`.

Each node has one temperature. Contacts are checked once per control step. The example values are chosen for a time constant of one second.
