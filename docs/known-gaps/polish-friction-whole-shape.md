# KG-PHY-011 Polishing changes the friction of the whole shape

MuJoCo has one friction value for each geom. ARS uses the average polish of the marked region, so the unpolished part of a panel becomes slippery as well (0.55 to 0.30 when fully polished).

**Workaround.** Divide the surface with `surface_materials.regions`, one geom for each piece, and declare `polish` only where it is needed.
