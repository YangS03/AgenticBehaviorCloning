# Squeeze outflow

![Two plates squeeze a bottle and water runs out](images/rgb.jpg)

Two jaws pinch a soft tube, and the lost volume comes out of its opening as shampoo.

In the emitter of a particle `fill`, set `squeeze_shell` to a libuipc shell with one open rim and `radius_m` to the size of that rim. The outlet follows the rim and points outwards. `capped: true` closes it. Score the dose with `liquid_volume` at `@emitted`.

The effect measures the volume enclosed by the tube and releases the difference. It does not model the pressure inside, so a capped tube simply releases nothing.
