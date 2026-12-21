# unitree-g1-dex1-1

Unitree G1 with a fixed pelvis ([unitree-g1-29dof](../../humanoids/unitree-g1-29dof/README.md)) and two Unitree Dex1-1 parallel grippers ([unitree-dex1-1](../../grippers/unitree-dex1-1)). It is built by `ars robots compose-tree composition.json`. The wrist mate uses the standard `unitree:g1-wrist`, a direct mate with no adapter.

- **Robots line:** `Robots: 1 Unitree G1 with Dex1-1 grippers (fixed pelvis)` resolves to this entry; `Dex1` also matches.
- **Composed model.**
  - nq 33, nu 31, mass 35.914 kg.
  - TCP frames `left` (`assembly_tcp`) and `right` (`right__gripper__assembly_tcp`); channels `left/gripper` and `right/gripper`; home `assembly_home`.
- **Yaw (inferred).** The Dex1-1 mount quaternion places the jaws opening along the wrist Y axis with the wrist camera up. The Dex1 axes equal the wrist axes, and the Dex1 origin is 46.4 mm along wrist X.
- **Payload.** Each gripper weighs 0.571 kg; the wrist carries 2.0 kg.
- **Performance** (contact grasp, CPU and CUDA). Stroke 0.090 m on both sides. A free 20 g cylinder of 12 mm diameter is lifted by
  98 mm with 0.1 mm slip in a 3 s hold. Each jaw saturates at 120 N. Hold drift of the arm 0.3 mm.
- **Pads.** The pad of the Dex1-1 is six boxes, see [unitree-dex1-1](../../grippers/unitree-dex1-1/README.md).
