# KG-ROB-030 Collision geometry of kuka-iiwa-14-robotiq-2f85

10 links of `kuka-iiwa-14-robotiq-2f85` have collision geometry that differs from the visible surface by more than 5 mm, or no collision geometry. The largest difference is 121 mm. Without collision geometry: `gripper__right_silicone_pad`, `gripper__left_silicone_pad`. The values for each link are in [robot-collision-coverage.json](robot-collision-coverage.json).

**Workaround.** Contacts near these links can look wrong. Keep them away from objects, or check the distance of the visible meshes.
