# KG-ROB-033 Collision geometry of ufactory-xarm6-gripper

1 link of `ufactory-xarm6-gripper` has collision geometry that differs from the visible surface by more than 5 mm, or no collision geometry. The largest difference is 5 mm. The values for each link are in [robot-collision-coverage.json](robot-collision-coverage.json).

**Workaround.** Contacts near these links can look wrong. Keep them away from objects, or check the distance of the visible meshes.
