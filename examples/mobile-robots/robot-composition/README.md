# Combine robots

![A UR arm carrying another arm at its flange](images/rgb.jpg)

Compositions (`ars.robot-composition.v1`) that test the limits of the [part assembly](../../../src/ars/world/robots/README.md).

```sh
ars robots compose-tree examples/mobile-robots/robot-composition/ur10e-piper-stacked.json --out <directory outside the checkout> --repo . --source-root third_party/mujoco_menagerie --cache-root <cache>
```

| File | Content |
|---|---|
| `ur10e-piper-stacked.json` | A Piper arm on the flange of a UR10e, through a generated adapter plate. The TCP frame `chain` moves all 12 joints |
| `ur10e-piper-stacked.playtest.json` | Playtest settings for this robot |
| `ur10e-ur5e-negative.json` | A UR5e on a UR10e. It is refused, because no pose can carry the load |

The stacked robot stays within the payload of the UR10e, and IK works for both `piper` and `chain`. Limit: stretched out, the arm sags by more than 1 mm within 5 s.
