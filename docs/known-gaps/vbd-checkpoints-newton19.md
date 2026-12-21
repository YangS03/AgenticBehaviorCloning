# KG-PHY-009 No checkpoints for VBD scenes

Scenes with VBD particles, VBD rigid bodies or one-way coupling cannot save checkpoints with Newton 1.9. `compile_scene(checkpoints=True)` raises `ValueError: VBD particle and rigid checkpoints unsupported on Newton 1.9...`. The scene itself runs normally.

**Workaround.** Run these scenes without checkpoints and replay the actions from the start to go back. MuJoCo, XPBD, libuipc cloth and particles do support checkpoints.
