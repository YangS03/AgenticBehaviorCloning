# KG-CLOTH-007 FBA cloth pushes too hard on moving fingers

With two-way FBA coupling, the force of pinched cloth on a finger can exceed the 120 N limit of the gripper while the hand closes, lifts or swings: up to 430 N in a lift and 800 N in a swing at 60 Hz with 4 substeps. Cloth vertices can enter the finger. When the hand holds still, the force equals the limit and no vertex enters.

**Workaround.** Judge a grasp while the hand holds still. Move slowly, pinch few layers, and keep 60 Hz with 4 substeps or finer. See the [cloth grasp example](../../examples/soft-goods/cloth-grasp/README.md).
