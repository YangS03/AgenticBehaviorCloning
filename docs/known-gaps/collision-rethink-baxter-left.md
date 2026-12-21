# KG-ROB-018 Collision geometry of rethink-baxter-left

15 links of `rethink-baxter-left` have collision geometry that differs from the visible surface by more than 5 mm, or no collision geometry. The largest difference is 326 mm. Without collision geometry: `left_hand_camera`, `left_hand_range`, `left_hand_accelerometer`, `left_upper_forearm_visual`, `left_upper_elbow_visual`. The values for each link are in [robot-collision-coverage.json](robot-collision-coverage.json).

**Workaround.** Contacts near these links can look wrong. Keep them away from objects, or check the distance of the visible meshes.
