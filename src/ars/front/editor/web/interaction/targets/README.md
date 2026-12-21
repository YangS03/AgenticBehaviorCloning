# Target adapters

`adapters.mjs` converts the pose of a target (metres, normalised `xyzw`) into a command. It contains no physics and no special cases for objects.

| Adapter | Tools | Command |
|---|---|---|
| `tcpAdapter` | translate, rotate, gripper if the robot has one | `tcp_target`: instance, position, quaternion, and `tcp` if it is not the default |
| `rigidAdapter` | translate, rotate | `rigid_drag`: body, position, quaternion |
| `regionAdapter` | translate | `move_particles`: entity, set, position, quaternion, steps |
| `staticAdapter` | translate | `static_position`: entity, position |
| `inspectAdapter` | none | Read only |
| `linkAdapter` (`articulation.mjs`) | The one that fits the joint | `body_drag`: body, position, quaternion |

- Pinning and releasing a region are separate commands. Selecting a region never does this.
- `articulation.mjs` computes joint frames, handles and a diagnosis (moving, at the limit, blocked by a constraint or a collision) from `ars.articulation.v1` and the published state.
- `gripper.mjs` places the handles of the fingers. `blockage.mjs` detects a TCP that cannot reach its target.

See [INTERFACES](../../INTERFACES.md).
