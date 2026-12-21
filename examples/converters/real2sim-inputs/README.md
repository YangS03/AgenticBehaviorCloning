# Convert recordings for real2sim

These scripts turn one recorded episode into an input directory for real2sim: videos, frames, timestamps, cameras and robot motion.

```sh
../venv-ars/bin/python examples/converters/real2sim-inputs/droid.py <episode-dir> --out <new-dir>
../venv-ars/bin/python examples/converters/real2sim-inputs/lerobot.py <rollout-dir> <out-dir> [--profile video-replay|video-replay-compose|video-task]
ars inputs withhold-robot <converted-input> --out <new-dir>   # a copy that does not name the robot
```

## DROID

The output directory must not exist yet. It must be on the same file system as the videos, because the videos are hard-linked.

| Output | Content |
|---|---|
| `task.md` | The instruction and the robot |
| `videos/`, `timestamps/` | The original videos, and the capture time of each frame |
| `frames/`, `cameras.json` | Up to 9 frames per camera, evenly spaced, with calibration |
| `recording.json` | Robot states and actions on the original control clock |
| `manifest.json` | A list of all files with checksums |

- Each video frame is paired with the capture row of the same index. The dataset has no frame identifiers, so the file says `pairing_verified: false`.
- Camera poses are camera-to-base: metres, and extrinsic xyz angles in radians. The world is the robot base with Z up, and pixels follow the OpenCV convention. The pose of the wrist camera is not verified (`extrinsics_verified: false`).

## LeRobot

The input is a rollout directory with `meta.json`, the actions and states as Parquet files (or `control.json`), and the videos. The output is a recording in the format `ars.recording.v2`.

- [lerobot_streams.json](lerobot_streams.json) describes the columns, units and robots of each dataset. `--spec` selects another file.
- `--recording-only` writes only the robot motion. Further options are `--robots` and `--extract-control`.
- LeRobot data has no camera calibration, so the cameras are marked as unknown.
