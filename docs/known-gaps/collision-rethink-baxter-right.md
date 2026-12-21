# KG-ROB-019 Collision geometry of rethink-baxter-right

17 links of `rethink-baxter-right` have collision geometry that differs from the visible surface by more than 5 mm, or no collision geometry. The largest difference is 326 mm. Without collision geometry: `right_hand_camera`, `right_hand_range`, `right_hand_accelerometer`, `right_upper_forearm_visual`, `right_upper_elbow_visual`. The values for each link are in [robot-collision-coverage.json](robot-collision-coverage.json).

**Workaround.** Contacts near these links can look wrong. Keep them away from objects, or check the distance of the visible meshes.
