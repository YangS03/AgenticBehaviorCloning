# KG-PHY-007 The Robotiq 3-finger grasp slips on CUDA

A can (77 mm, 350 g) held by the Robotiq 3F gripper slips 0.26 mm on the CPU and 7.3 mm on CUDA, with 1 ms steps.

**Workaround.** Use the CPU with 1 ms steps for this gripper.
