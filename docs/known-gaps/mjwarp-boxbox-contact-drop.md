# KG-PHY-001 MuJoCo-Warp can lose the contact between two parallel boxes

The convex box-box collider of MuJoCo-Warp (native CCD) can return no contact when two faces are almost exactly parallel. The upper box then falls for one substep and bounces. MuJoCo C returns four contacts for the same pose. The minimal case is `tests/fixtures/mjwarp_boxbox_drop.xml`.

**Workaround.** ARS switches native CCD off by default, so box pairs use the primitive box collider. `solver_options.boxbox_ccd: true` switches it on again. Mesh-box and mesh-mesh pairs always use the convex collider.
