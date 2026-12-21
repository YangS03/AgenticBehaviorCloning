# Contained liquid release

![Water spreading on a plate after the box above it opened](images/rgb.jpg)

A container holds a reserved dose of water and releases it when it opens.

In the PBF `fill`, set `release_body`, the two corners of `region` in the body frame (m) and `volume_ml`. The whole region must lie inside the cavity, clear of its walls. Call `open()` on the named reservoir once the gate is clear; `drive.py` shows how.

The water appears in the next substep with the velocity of its body. The readout gives the released and remaining volume in nanolitres, and the goal `liquid_volume` at `@emitted` scores the dose. How it flows out afterwards depends on the collision geometry.
