# Films that stick again

![A strip of film that can stick to the surface again](images/rgb.jpg)

Packing tape and hook fasteners that you can peel off and press on again.

`scene.json` is the whole example. To set up your own film, give it `rebond` and a `host_body` with `ars_scene_set_films`. A node sticks again when its distance to the surface is at most `engage_m` and the pressure on it reaches `engage_pressure_pa`. The surface can be another film, a cloth or a rigid body. Each new bond is weaker by the factor `tack_retention`. `initially_bonded=false` starts with loose tape.

- `peel_n` and `shear_n` are the peak forces of the whole bonded area. `break_m` is the distance at which the bond is gone, and `onset_ratio` the fraction at which it starts to soften.
- `film_state` gives `rebond_cycles`, `peeled_fraction`, `peel_force_n`, `shear_force_n` and `bond_force_n`.

| Sample, 25 × 60 mm | Data sheet | Bond energy |
|---|---|---|
| [Scotch 371](https://multimedia.3m.com/mws/media/2365497O/3M-Scotch-Industrial-Box-Sealing-Tape-371.pdf) packing tape | 180° peel, 10.95 N per 25 mm | 876 J/m² |
| [SJ3572](https://multimedia.3m.com/mws/media/2366392O/3m-hook-fastener-sj3572.pdf) hook fastener | 90° peel, 9.63 N per 25 mm; shear 15.2 N/cm², pull 7.6 N/cm² | 385 J/m² |

Not from the data sheets: the pressure of 2 kPa, the 3 mm break distance of the tape and the 75% strength kept each time. The model does not depend on speed or on how long the film was pressed.
