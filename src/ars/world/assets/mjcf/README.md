# ars.world.assets.mjcf

Tools for MJCF models: surface samples and support between geoms, a continuous skin for articulated objects, and flexible strips. Importing the package itself loads nothing.

| Module | Content | Used for |
|---|---|---|
| [surface](surface.py) | Surfaces of MuJoCo geoms, sampled surface deviation (COL-02), penetration and support between geoms (PHY-01, PHY-11) | Reconstruction checks, collision coverage and fidelity |
| [skin](skin.py) | Continuous inline skin on passive articulated objects | See [INTERFACES](../INTERFACES.md#continuous-skin-over-articulated-parts) |
| [strip](strip.py) | Flexible strip as passive MJCF with a two-bone skin | See [INTERFACES](../INTERFACES.md#segmented-flexible-strip) |

Overview is in [world/assets](../README.md).
