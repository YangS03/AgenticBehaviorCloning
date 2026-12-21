# Joint handle debug scene

![Panda next to two cabinets with open doors and drawer](images/rgb.jpg)

A correct cabinet, a copy with wrong joints and a Franka Panda. Use it to check the joint handle tool of the editor.

On Windows, run `Start.cmd`. It writes the scene outside the checkout and opens the editor on the CPU at port 18330. Options: `-Device cuda:0`, `-Port`, `-NoRobot`, `-OutputRoot`, `-EnvironmentRoot` and `-Python`.

| Joint | Correct | Wrong copy |
|---|---|---|
| `drawer_slide` | Slides out along x, 0 to 0.3 m | Axis z: the drawer only moves up and down |
| `left_door_hinge` | Hinge at the outer edge, −1.6 to 0 rad | Hinge in the middle: the door sweeps into the cabinet |
| `right_door_hinge` | 0 to 1.6 rad | Range with the wrong sign: the door cannot open outwards |

## What to do

1. Take control and press J for the joint handle tool.
2. Click a drawer or a door. A door shows a ring around its hinge, and a drawer shows an arrow along its rail.
3. Drag the handle. A spring pulls the part and physics decides how it moves. When the simulation is paused, press the apply button.
4. Compare the two cabinets. The card in the inspector says whether a part is at its limit, in collision or blocked by its joint.

Robots have no joint handles; move them with their TCP. Objects with tendons, equality constraints or actuators are refused.
