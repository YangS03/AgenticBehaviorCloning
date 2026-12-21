# Jet on dough

![A water jet hitting the side of a dough block](images/rgb.jpg)

A horizontal water jet hits a free dough block in zero gravity and is deflected. This is the example for PBF and MPM particles in one scene.

Put both kinds of particle entities in a MuJoCo scene, and they exchange momentum at the boundary: a frictionless, inelastic impulse along the contact normal, with its reaction on the solid. Score the deflected water with a `liquid_volume` goal on `water` and `@target`.

Choose a spacing small enough for the block and the outlet. The solid does not absorb water.
