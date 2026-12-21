# KG-ROB-032 Collision geometry of sawyer-rethink-electric

13 links of `sawyer-rethink-electric` have collision geometry that differs from the visible surface by more than 5 mm, or no collision geometry. The largest difference is 206 mm. Without collision geometry: `base`. The values for each link are in [robot-collision-coverage.json](robot-collision-coverage.json).

**Workaround.** Contacts near these links can look wrong. Keep them away from objects, or check the distance of the visible meshes.
