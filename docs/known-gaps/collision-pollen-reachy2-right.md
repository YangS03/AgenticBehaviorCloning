# KG-ROB-017 Collision geometry of pollen-reachy2-right

9 links of `pollen-reachy2-right` have collision geometry that differs from the visible surface by more than 5 mm, or no collision geometry. The largest difference is 39 mm. Without collision geometry: `r_shoulder_first_link`, `r_elbow_first_link`. The values for each link are in [robot-collision-coverage.json](robot-collision-coverage.json).

**Workaround.** Contacts near these links can look wrong. Keep them away from objects, or check the distance of the visible meshes.
