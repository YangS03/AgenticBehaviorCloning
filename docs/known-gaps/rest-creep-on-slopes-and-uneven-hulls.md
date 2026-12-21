# KG-PHY-005 Resting objects creep on slopes, and balls roll on uneven hulls

A box on a slope 1° below its friction angle moves 0.2 mm in 2 s. A ball without rolling friction rolls 0.45 mm in 2 s on a tray whose convex pieces differ in height by 30 µm.

**Workaround.** Declare rolling friction for balls: `condim` 6, `priority` 1, friction `0.3 0.0001 0.001`, and a hard `solimp`. See [physics acceptance](../testing/physics-acceptance.md).
