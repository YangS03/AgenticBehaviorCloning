# Robot-operated mechanisms

![UR5e gripper at the open drawer of a card cabinet](images/rgb.jpg)

A UR5e with a Robotiq 2F-85 pulls out a two-stage drawer, extends and locks a tape measure, and types 1234 on a remote. A script moves the robot. Everything works through contact; nothing is welded to the gripper.

```sh
../venv-ars/bin/python examples/articulated/robot-mechanisms/build.py --out <new directory outside the checkout> [--menagerie <mujoco_menagerie checkout>]
../venv-ars/bin/python examples/articulated/robot-mechanisms/run.py --out <same directory> [--tasks drawer tape keypad] [--device cpu] [--render cuda:0]
```

`build.py` writes the scene, the object packs and one task per mechanism. `run.py` runs the three experts and writes a report; `--render` adds videos from the four cameras `overview`, `drawer`, `tape` and `remote`.

The mechanisms use only standard scene parts: slide joints, `lock` mechanisms in the behaviour sidecar, and state variables of [behavior.py](behavior.py). The MJCF of all three is in [mechanisms.py](mechanisms.py).

## Two-stage drawer

- Two slide joints in series, 0.17 m each. A `lock` holds the drawer stage until the rail reaches its stop, and holds the rail while the drawer stage is out. This gives the order of a real ball-bearing slide.
- Goal: the upper drawer is pulled out by 0.30 m and held for 0.3 s. It reads both joints with `object_joint`.

## Self-retracting tape measure

- The blade is a chain of 12 nested slides (0.6 m in total) with return springs. It pulls back with 1.5 N at the start and about 4.5 N when fully out.
- One press on the button locks the blade, the next press releases it. The locked blade resists with 15 N, so the gripper can still pull it further.
- `tape_out_mm` is the extended length.
- Goal: hold 250 ± 5 mm for 1 s while locked, then unlock and let the blade return to 2 mm or less.

## Remote keypad

- 13 spring keys with 3 mm travel. A press counts at 2.2 mm and re-arms at 0.8 mm, so a held key counts once.
- Digits append to `entry` (at most 6), `*` clears it, `#` copies it to `submitted`, and the power key switches `power_on`.
- Goal: `submitted` equals 1234.

## Assets

The cabinet mesh is USDCraft `ds_R325_10` (NVIDIA, Apache-2.0). The tape measure, the remote and the middle rails are Blender models from [models/models.py](models/models.py).
