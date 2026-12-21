# KG-PHY-010 Thin flexes drift on CUDA

MuJoCo-Warp computes the bending force of a 2D flex from absolute world coordinates in single precision. The rounding error does not cancel, so a light strip is pushed sideways: a 0.5 g cable tie, 0.4 m from the origin, slides 250 mm in 0.5 s. MuJoCo C does not have this error.

**Workaround.** Call `ars.world.physics.backends.mujoco.mjwarp_flex_bending.install()` before the first step. It replaces the kernel by one with relative coordinates, and the motion then matches the CPU. Scenes do not call it by themselves.
