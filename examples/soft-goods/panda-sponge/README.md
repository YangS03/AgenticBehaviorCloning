# Panda and sponge

![Panda gripping a soft sponge](images/rgb.jpg)

Grasp a sponge by contact in the editor, lift it, move it and let it fall. The sponge is a SuperDex soft body that pushes back on the gripper.

On Windows, run **Start.cmd** and open the printed address. It uses the CPU. For the GPU, run [Start-Playground.ps1](../../playground/Start-Playground.ps1) with `-Scene examples/soft-goods/panda-sponge/scene.json -Device cuda:0`. The first start takes longer, because it compiles.

## Try it

1. Take control, reset and play.
2. Select the TCP of the robot. Keep X 0.5545 and Y 0, set Z to **0.2931** and apply.
3. Set the gripper to **0** and apply. Wait until it closes.
4. Set Z to **0.4111** and apply. The sponge rises. Then set X to **0.5145** to move it sideways.
5. Set the gripper to **255**. The sponge falls on the table.

The gripper values 0 and 255 are the units of the Panda actuator.

## Limits

- One world. The sponge has 300 nodes and measures 9 × 5 × 3.5 cm.
- The arm moves at 80% of its joint speed limits (`speed_fraction` in the scene), without collision planning. Wait after each step until it stops; a fast drag can lose the sponge.
- The editor accepts a limited number of commands per session (10,000 by default). Restart it when it stops accepting them.
