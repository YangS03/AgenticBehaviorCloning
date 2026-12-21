# Pick up a crumpled towel

![A gripper lifting a towel](images/rgb.jpg)

A towel of 25 cm falls on a table. A Z1 arm with a Dex1 gripper finds the highest fold, pinches it, lifts the towel off the table and holds it by contact and friction (FBA).

`scene.py` builds the scene: `crumpled_towel()` makes the mesh, and `scene(pack, out, fabric=TERRY)` the robot, table and towel. Use `fabric=COTTON` for a thin cotton cloth. The whole run is in `tests/integration/test_cloth_fold_grasp.py` and needs CUDA.

## Material parameters

| Quantity | Towel (`TERRY`) | Cotton (`COTTON`) | Source |
|---|---|---|---|
| `areal_density` (kg/m²) | 0.45 | 0.175 | Sekerden 2012, table 3; Kan & Lam 2013, table 4 |
| Bending `edge_ke` (N·m) | 3e-6 | 1.0e-5 | Sekerden 2012, figure 2; Kan & Lam 2013 |
| Shear `tri_ke` (N/m) | 158 | 158 | Kan & Lam 2013; the towel uses the cotton value |
| `tri_ka` (N/m) | 135 | 135 | Poisson ratio 0.3 assumed; the default stretch model ignores it |
| `fba.rayleigh_alpha` (1/s) | 1 | 1 | Estimated air drag |
| Friction | 0.5 | 0.5 | Assumed |

To convert textile data: 1 gf·cm²/cm (KES bending) is 9.81e-5 N·m, 1 mg·cm (Shirley) is 9.81e-8 N·m, and 1 gf/(cm·deg) (KES shear) is 56.2 N/m per radian.

## Mesh size

- Everywhere, the vertex spacing must not exceed half the width of the narrowest finger pad.
- Where the cloth is pinched, halve it again, so that at least four vertices lie across the pad.
- Memory grows with the square of the number of contacts.

## Limits

- While the fingers close and lift, cloth vertices can enter a finger, and the contact force can exceed the limit of the gripper. Only the final hold is reliable.
- The cloth has the same stiffness in all directions. Real cotton is much stiffer along its threads.
- The mesh is coarser than the cloth is thick, so hanging cloth forms smooth cones instead of narrow folds.
