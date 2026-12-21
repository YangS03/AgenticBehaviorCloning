# PBF water phase change

![Boiling water in a square tray](images/rgb.jpg)

Give a water entity a `phase_change` block: the start temperature (°C), the heat (W) and the surface evaporation speed (m/s). A script can write the per-particle array `temperature_c` on `execution.solver.lifecycle.extensions[name]`.

- At 100 °C and above, the mass loss is the heat divided by 2,257,000 J/kg ([steam table](https://pages.hmc.edu/spjut/E82/lec/ThermodynamicTables.pdf)).
- Below boiling, water evaporates from the topmost particles at the given speed. This assumes a horizontal free surface.

The `liquid_volume` goal on `@evaporated` measures the vapour as liquid volume. For a gas effect, read the cumulative `vapor_mass_kg` of the extension. Empty particles leave the simulation; a partly evaporated particle keeps its size until then.
