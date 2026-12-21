# KG-ROB-028 Collision geometry of kinova-gen3-6dof-robotiq-2f85

2 links of `kinova-gen3-6dof-robotiq-2f85` have collision geometry that differs from the visible surface by more than 5 mm, or no collision geometry. Without collision geometry: `gripper__right_silicone_pad`, `gripper__left_silicone_pad`. The values for each link are in [robot-collision-coverage.json](robot-collision-coverage.json).

**Workaround.** Contacts near these links can look wrong. Keep them away from objects, or check the distance of the visible meshes.
