# KG-ROB-022 Collision geometry of unitree-g1-dex3

11 links of `unitree-g1-dex3` have collision geometry that differs from the visible surface by more than 5 mm, or no collision geometry. The largest difference is 98 mm. Without collision geometry: `pelvis`, `waist_yaw_link`, `waist_roll_link`. The values for each link are in [robot-collision-coverage.json](robot-collision-coverage.json).

**Workaround.** Contacts near these links can look wrong. Keep them away from objects, or check the distance of the visible meshes.
