# KG-CLOTH-011 A free plate on a SuperDex sponge is thrown off

With contact feedback, a rigid plate set on the sponge of `examples/soft-goods/deformables/host/tet.json` sinks in 43 mm, bounces to 103 mm and is thrown aside. For this reason ARS refuses `contact_points` and `contact_impulse` feedback for imported robots, and `contact_impulse` for shells.

**Workaround.** Use feedback only when the rigid side is position-controlled or strongly damped. Couple imported robots with `feedback: "auto"` or `"off"`.
