# KG-ROB-024 Collision geometry of unitree-h1-inspire

21 links of `unitree-h1-inspire` have collision geometry that differs from the visible surface by more than 5 mm, or no collision geometry. The largest difference is 562 mm. Without collision geometry: `logo_link`. The values for each link are in [robot-collision-coverage.json](robot-collision-coverage.json).

**Workaround.** Contacts near these links can look wrong. Keep them away from objects, or check the distance of the visible meshes.
