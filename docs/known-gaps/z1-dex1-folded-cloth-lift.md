# KG-CLOTH-006 Folded cloth can stay on a fingertip after release

The Unitree Z1 with the Dex1 gripper lifts a folded cloth and carries it to a box. After opening, some cloth faces still pass through one fingertip (up to 1.6 mm) and the cloth does not fall. Contact is computed for particles, not for the faces between them.

**Workaround.** Measure whether the cloth really arrived in the box. Do not infer it from the finger opening.
