# Many robot arms

![Four robot arms side by side](images/rgb.jpg)

31 fixed-base arms from the MuJoCo Menagerie, with and without grippers, including the two-arm robots ALOHA and WXAI. [catalog.json](catalog.json) lists models, actuators and TCP points.

| Scene | Content |
|---|---|
| `scene.json` | All 31 models |
| `scenes/<id>.json` | One model, named by its catalog `id` |
| `scenes/group-01.json` to `group-08.json` | Four models each |
| `scene-four-robots.json` | Panda, YAM, UR5e and KUKA |

## Start

On Windows, double-click `Start.cmd`, or pass options.

```powershell
.\Start.cmd -Scene scenes/group-01.json
.\Start.cmd -Device cpu -Port 8120
```

It opens `scene.json` on `cuda:0`, on the first free port from 8110. Open the printed `url` in a browser when the ready message appears. Ctrl+C stops the editor. Other options are `-EnvironmentRoot`, `-ArtifactRoot`, `-CacheRoot` and `-Eager`; see the [launch tools](../../../tools/launch/README.md).

In the editor, take control and choose a TCP in the scene tree. Two-arm robots show `left` and `right`.

## Common problems

- **`invalid editor hello`:** page and server have different versions. Reload the page or restart the editor.
- **`No free port in the requested range`:** Windows reserves some port ranges. Pass another `-Port`.
- **`Missing file`:** the environment has moved. Set `-EnvironmentRoot`.

## Limits

- Not every model has been tested. The full scene needs a lot of GPU memory; use a group or one model if it fails.
- For models without an end-effector site, the TCP is the origin of the last arm body, not a calibrated grasp point.
- IK does not avoid collisions between robots.
