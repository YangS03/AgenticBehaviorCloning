# RGB-D cameras

ARS renders any number of pinhole cameras from one physics state. A camera is fixed in the world or mounted on a robot. There are two ways to use them:

| Command | Cameras come from | Returns |
|---|---|---|
| `observe_cameras` | a camera rig that you send with the request | RGB, depth, intrinsics and extrinsics |
| `observe_designated_cameras` | the `camera_rig` of the scene | RGB only; this is what a policy or student sees |

Both read the state of a single world. They do not advance the simulation and need no browser. Segmentation, sensor noise and continuous video are not part of this interface.

## Camera rig

```json
{
  "schema": "ars.camera-rig.v1",
  "cameras": [
    {
      "id": "fixed", "model": "pinhole", "width": 640, "height": 480,
      "intrinsics": {"fx": 525, "fy": 525, "cx": 320, "cy": 240},
      "mount": {"kind": "world", "position": [0, 0, 2], "quaternion": [1, 0, 0, 0]}
    },
    {
      "id": "wrist", "model": "pinhole", "width": 320, "height": 240,
      "intrinsics": {"fx": 280, "fy": 280, "cx": 160, "cy": 120},
      "mount": {
        "kind": "robot_site", "instance": "robot", "site": "camera_mount",
        "position": [0, 0, 0], "quaternion": [0, 0, 0, 1]
      }
    }
  ]
}
```

Replace `robot` and `camera_mount` by a robot instance and a site of your scene. All fields are required, and unknown fields are refused.

- Positions are in metres, quaternions are xyzw, intrinsics are in pixels.
- The optical frame has x to the right, y down and z forward. A `world` mount gives the pose of the optical frame in the world; a `robot_site` mount gives it relative to the site.
- Width and height are 1–2048 each. All cameras of a request together have at most 4,194,304 pixels.
- Cameras inside an MJCF file are not used automatically.

## Read RGB and depth

```python
from ars.base.contracts.render.camera import load_camera_rig
from ars.base.records.camera_observation import read_camera_observation

rig = load_camera_rig("camera-rig.json")
receipt = worker.command(
    "observe_cameras", generation=current_generation,
    payload={"rig": rig.to_dict()}, request_id="capture-0001")
# receipt_path is the command receipt in the run directory of the worker.
observed = read_camera_observation(receipt_path)
rgb = observed["cameras"]["wrist"]["rgb"]
depth = observed["cameras"]["wrist"]["depth"]
```

`worker` is a running `WorkerProcess`. `current_generation` comes from its state and changes after every reset. The command also works in a command file:

```bash
ars commands tests/fixtures/drop.json tests/fixtures/camera-commands.json --device cpu --eager
```

For each camera the run directory receives an RGB PNG (8 bit) and an NPZ with `depth`, a `float32[H, W]` array. Depth is measured along the optical axis in metres; 0 means that nothing was hit. The manifest `observation-NNNNNNNN.json` (`ars.camera-observation.v1`) is written last. It holds the intrinsics, the 4x4 matrix `world_from_optical`, the step and the time. If it is missing, the capture failed, even if some images exist. The reader checks sizes, types and hashes.

<a id="designated-cameras"></a>
## Cameras of a scene

Put a rig under `camera_rig` in `scene.json`. `camera_renderer` selects the renderer: `newton_warp` (default), `nyx_fast`, `nyx_reference` or an OVRTX mode. See [render contracts](../../src/ars/base/contracts/render/README.md). Nyx needs CUDA and its SDK, and accepts only centred pinhole cameras with equal focal lengths. A camera that a renderer cannot draw is refused; ARS never changes the calibration.

```python
receipt = worker.command("observe_designated_cameras", generation=current_generation,
                         payload={"cameras": ["fixed", "wrist"]})
images = receipt["data"]["cameras"]
# images[i]: camera, step, generation, worker_session_id, width, height,
#            image={file, mime_type="image/png", sha256}
```

The image paths are relative to the run directory. All images show the same state. The answer contains no extrinsics, so that it can be passed on to a policy.

## Real camera models

A camera from `content/robots/sensors/` that is part of a robot is used by name:

```json
{"id": "wrist", "mount": {"kind": "sensor", "instance": "robot", "sensor": "wrist", "stream": "color"}, "mode": [640, 480]}
```

`sensor` is a name in the `sensors` list of the robot instance, or an entry of `embedded_sensors` in the semantics of the robot pack. Pose and intrinsics come from the sensor. The optional `mode` selects one of its listed resolutions. For a sensor that states only its field of view, the focal length in pixels is half the image size divided by the tangent of half the angle; fisheye cameras use the lens model instead. See [robots](../../src/ars/world/robots/README.md).
