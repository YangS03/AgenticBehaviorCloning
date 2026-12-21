# Gear, rod and nut with a YAM arm

<img src="images/rgb.jpg" width="32%" alt="YAM arm at the parts board"> <img src="images/rgb-wrist_cam.jpg" width="32%" alt="Colour view of the wrist camera"> <img src="images/depth-wrist_cam.png" width="32%" alt="Depth image of the same camera">

The tasks [sgs-gear](../sgs-gear/README.md), [sgs-rod](../sgs-rod/README.md) and [sgs-nut](../sgs-nut/README.md) with a YAM arm, a linear gripper and a D405 wrist camera. All parts are on one board that you can print. The robot uses contact only.

```
../venv-ars/bin/python examples/playground/sgs-yam/gear.py   --out <new directory outside the checkout> [--first 0 --trials 4] [--board DX DY YAW | --board-random]
../venv-ars/bin/python examples/playground/sgs-yam/rod.py    --out <new directory outside the checkout>
../venv-ars/bin/python examples/playground/sgs-yam/nut.py    --out <new directory outside the checkout>
../venv-ars/bin/python examples/playground/sgs-yam/render.py --root <same directory> --trial 0 --device cuda:0
```

Each script builds the scene, runs a scripted expert and writes a trajectory for each success.

| File | Content |
|---|---|
| [yam.py](yam.py) | Robot, gripper constants and the common parts of the experts |
| [gear.py](gear.py) | Turns the gear over, puts it on the shaft, presses and twists |
| [rod.py](rod.py) | Stands the rod up with one finger and inserts it; `--steel-rod` uses steel instead of PLA |
| [rod_tilted.py](rod_tilted.py) | Another way: grips the rod at an angle and turns it upright in the air |
| [nut.py](nut.py) | Starts the thread, then turns and regrips until the nut is down |
| [board/sgs_board.py](board/sgs_board.py) | The board and all printed parts, for the simulation, CAD and STL |

## Robot and goal

- The robot pack is `content/robots/arms/yam-v1-linear-4310`. The variable `YAM_PACK` selects another one.
- A gripper command is the travel of each finger in metres: 0 is closed and 0.0475 open. The gripper servo is stiff, so any target inside a part gives the full 50 N per pad.
- The scene runs at 100 Hz with 6 substeps.
- On top of the goals of the UR5e tasks, the robot must open the gripper and move 10 to 25 cm above the board for 0.5 s.
- `--board` and `--board-random` move the board by up to 5 cm and 15°. The goals move with it.

## Print the parts

The files are in `board/print/`: the board, three pins, three gears, a rod, a stud and a nut.

| Item | Setting |
|---|---|
| Material | PLA, 100% infill, 0.4 mm nozzle, 0.2 mm layers; 0.12 to 0.16 mm for the threads |
| Board | Top face up, no supports |
| Stud | Head down, axis vertical; push it into the board from below |
| Nut, gears | Flat, no supports |
| Pins | Lying down, then pressed into the 8 mm holes |
| First layer | Elephant-foot compensation of about 0.2 mm |

| Fit | Clearance |
|---|---|
| Rod in the hole | 0.30 mm radial |
| Gear on the pin | 0.40 mm radial |
| Thread, each part | 0.20 mm radial, 0.15 mm per flank |
| Gear teeth | 0.15 mm per side |

The simulation uses a density of 1,200 kg/m³ ([measured on solid PLA plates](https://doi.org/10.3390/biomimetics10030135)) and a friction of 0.25 between PLA parts ([measured range 0.12 to 0.38](https://doi.org/10.1177/1464420720978997)). The pad friction of 1 is an assumption.

## Train

Training works as in [sgs-rl](../sgs-rl/README.md). The data is in `rl/<gear|rod|nut>/`, and [make_specs.py](rl/make_specs.py) writes the RL specs.

| Spec | Randomization |
|---|---|
| `rl-spec-nominal.json` | None |
| `rl-spec-small.json` | Close to the real robot |
| `rl-spec-wide.json` | Values from the literature |
| `rl-spec-heldout.json` | Wider still, for evaluation only |
| `rl-spec-*-board.json` | Also moves the board |

- Friction stands in for the tightness of a fit, because the collision meshes are the same in all worlds. The range is 0.12 to 0.5.
- The start states use trajectories in your data directory. Copy the start-state spec there before you run `ars resets build`.
- To train with a moving board, build the start states from `resets-spec-small-board.json`. Its `fixed_body_pose` draws a board pose for each state. A state in which the robot already holds a part keeps its own board pose.

## Limits

- The wrist is soft and lags by about 0.15 s. The experts move slowly and correct the TCP before each contact.
- Joint 6 turns only ±120°, so the nut needs two to three grips per turn.
- With the tool pointing down, the arm reaches about 0.48 m.
- Standing the rod up needs a friction of about 0.25 between rod and board. At 0.12 the foot slides away and most trials fail.
- The experts are tested on the CPU.
