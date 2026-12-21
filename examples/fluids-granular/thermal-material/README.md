# Melting cube

![A softened butter slab](images/rgb.jpg)

A cube of butter or chocolate gets warm and flows apart.

Set the particle material to `meltable_butter` or `meltable_chocolate`. Write temperatures in kelvin to the float64 array `execution.state_0.particle_temperature` before you step; the default is 293.15 K. If the scene has a `thermal` block, that effect writes the array. A `particles_in_region` goal on `cube` measures how much stays in place.

## Material law

Stiffness, yield stress and viscosity are interpolated in log scale over the fitted range and stay constant outside it.

- **Butter, 4–35 °C:** the storage modulus falls from about 6 MPa to 30 Pa. Data: [NETZSCH temperature sweep](https://analyzing-testing.netzsch.com/en/application-literature/using-rheology-to-study-the-hardness-and-spreadability-of-butter) and [Brookfield vane test](https://www.brookfieldengineering.com/-/media/ametekbrookfield/application-pdfs/viscosity-applications/viscosity-app_butter-and-margarine-hi-res.pdf).
- **Dark chocolate, 34–40 °C:** the storage modulus falls from about 100 kPa to 120 Pa. Molten yield is 5.03 Pa and viscosity 0.94 Pa·s. Data: [NETZSCH, figure 1 and table 2](https://analyzing-testing.netzsch.com/en/blog/2021/perfecting-delicious-optimizing-the-rheology-of-chocolate). The solid side is extrapolated.

The law ignores thermal history, tempering and shear thinning. Hot butter spreads further than theory predicts, so read its final footprint only qualitatively.
