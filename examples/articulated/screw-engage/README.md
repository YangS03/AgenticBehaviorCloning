# Free parts that screw together

![Panda gripper screwing a bulb into a lamp socket](images/rgb.jpg)

A Franka Panda grips a free part, turns it, re-grips and repeats until the part is seated. The `threads` entry of the `ars.object-behavior.v1` sidecar makes the thread: engagement, helical motion, self-locking, a stop and unscrewing.

```sh
../venv-ars/bin/python examples/articulated/screw-engage/run.py all --out <out_dir> --video-dir <video_dir> --device cuda:0
```

Name one case instead of `all`; `--no-video` runs only the physics.

| Case | Thread |
|---|---|
| `bulb-socket` | E26 bulb into a lamp socket, lead 3.6 mm, 1.5 turns. The bulb lights up when it is seated |
| `bottle-cap` | Cap on a PET bottle, lead 3.0 mm, 1.5 turns |
| `nut-bolt` | Hex nut on a bolt, lead 4.0 mm, 2 turns |
| `nut-push-no-turn` | Pushes an engaged nut without turning it: it moves less than 0.2 mm |

Each screwing case ends with `<id>.engaged = 1` and `<id>.seated = 1`, and the part stays in place after the gripper leaves.

## Limits

- The thread engages only inside the capture tolerances `capture_angle`, `capture_radial` and `capture_axial`. Until it engages, the first thread stops a part that is pushed straight in; `radius` is the thread radius. Cross-threading is not simulated.
- Both parts must be in the MuJoCo rigid backend.
