# Panda and rubber ring

![Panda with a flexible ring](images/rgb.jpg)

A soft ring (45 mm radius) on a table, to stretch and press by hand in the editor.

On Windows, run [Start.cmd](Start.cmd) and open the printed address. For the CPU, run [Start-Playground.ps1](../../playground/Start-Playground.ps1) with `-Scene examples/soft-goods/panda-ring/scene.json -Device cpu`; it is slower.

## Try it

1. Take control. Select the region `ring / left` or `ring / right` and hold it with a constraint.
2. Set its target Z to 0.3441 m over 40 steps, apply it and play. The ring stretches.
3. Release the constraint. The ring falls back on the table.
4. To press the ring, move the TCP to X 0.5545, Y 0 and in steps down to Z 0.2931. Wait after each step until the arm stops. Set the gripper to 60 to press and 255 to open.

[source-28.json](source-28.json) uses a coarser mesh with 28 instead of 112 segments. The mesh comes from Newton's `write_o_ring` (Apache-2.0).

## Limits

- **Picking up the ring with the gripper does not work.** It slips when lifted, and a fully closed gripper (0) turns mesh cells inside out. The constraint above holds the nodes directly.
- The ring does not push back on the arm, and it does not collide with itself.
- The material is a soft foam (Young's modulus 20 kPa, 60 kg/m³), not measured rubber.
- Runs on CUDA are not identical.
