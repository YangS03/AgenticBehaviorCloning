# Tipping check for arms on mobile bases

When ARS composes an arm with a mobile base, it checks whether the arm could tip the base over. A failed check gives a warning; it does not stop the composition. This table shows the result for six arms on 54 mobile bases of the library, with the arm on the default mount `top_plate`.

The check runs for each edge of the support polygon. It takes the restoring moment of the base (unloaded or with its rated load, whichever is smaller) and subtracts four times the tipping moment of the arm stretched towards that edge. The pair passes if the result is positive for every edge.

| Arm | Pass | Fail | Not measured | Composed pairs in the library |
|---|---:|---:|---:|---:|
| UR10e | 3 | 47 | 4 | 2 |
| UR5e | 18 | 31 | 5 | 9 |
| Franka Panda | 21 | 26 | 7 | 0 |
| Kinova Gen3 | 34 | 17 | 3 | 14 |
| xArm7 | 22 | 26 | 6 | 0 |
| IIWA 14 | 3 | 45 | 6 | 1 |

"Not measured" means that the base has no usable mounting surface, or that no stretched pose towards one of its edges was found.
