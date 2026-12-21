# Mount adapters

A mount adapter joins two robot packs whose mounting standards do not fit directly. The composer selects one of these:

- a reviewed and accepted adapter for the pair, if there is one;
- a generated adapter plate (`ports.adapter_plate`), a 10 mm aluminium disc, if its diameter is at most 1.5 times the mounting face of the parent;
- otherwise it refuses the edge and gives the reason.

## Parameters

An adapter is a parametric part. Each parameter has a default value, a range, a unit (SI) and a reason. An adapter for a mobile base has at least the column height, the x and y position on the deck and the yaw of the child about the mounting axis. A rail for two arms also has the arm spacing or the rail width.

An edge of a composition spec can pass values in `adapter.params`:

```json
"adapter": {"params": {"height_m": {"value": 0.35, "source": "...", "level": "designed"}}}
```

The composer (`mounts.realise`) rebuilds the geometry, mounting pose, mass and centre of mass for these values. It refuses values outside the checked range, and parameters for a pair without a reviewed adapter.

## Files

Each adapter has a directory `content/robots/adapters/<id>/`:

- `build.py`: Python code with two parts. `PARAMS` holds entries `param(default, min, max, unit, reason)`; a value that the parent or the child fixes has `min == max`. `design(**values)` builds the support with functions of [`ars.world.robots.parts.mounts`](../../../src/ars/world/robots/parts/mounts.py):
  - `member`: 4040 aluminium profile, MiSUMi HFS8-4040 (1.73 kg/m, I = 10.4e4 mm⁴);
  - `plate`: aluminium or steel plate with the bolt holes of both sides;
  - `bracket`: 4040 corner bracket;
  - `tower`: base plate, four columns, top plate and eight brackets.

  As a script, `build.py` writes `adapter.json` with the default values.
- `adapter.json` (`ars.robot-mount-adapter.v1`, generated): the pairs it serves, `params` and default `values`, `mount`, geometry, bolt holes, parts list, task envelope, references, licence and `review`. `mount` gives the child mounting face in the frame of the parent port (`offset_m`, `yaw_deg`, optional `foot_overhang_m`, `overhang_reason` and `payload_kg`). The geometry consists of boxes and is the same for collision and display. The mass comes from the geometry and the catalogue density.
- `checks.json` (generated): the result of the range check for each variant and the check rows for the default values.

The frame of the parent port has its origin on the mounting face of the parent, with +Z outward. An adapter never welds or fixes a robot or an object to the world.

## Standard adapters for hands

Most arm flanges follow ISO 9409-1. UR, Franka, KUKA iiwa and Flexiv use 50-4-M6, and the xArm flange mates with it. A dexterous hand therefore has one adapter for each ISO size, not one for each arm:

- `parent` is `{"standard": "iso9409-1-50-4-M6"}`. `check_parents` lists the arms of the range check; a variant is named `<arm>/<variant>`.
- The composer (`mounts.serving`) first looks for an adapter for the exact pair, then for one for the flange standard of the parent port, or a standard that mates with it.
- The rated payload of the arm must carry the hand and the adapter. If it does not, the composer refuses the edge and gives the numbers; it does not use a generated plate.
- `mounts.flange_adapter` makes the geometry: a flange plate with the ISO holes, a solid hub and a hand plate. If the vendor does not publish the bolt pattern of the hand, the pattern is a design value and `bolts.child` is `unverified`. The parameters are the hub height, the x and y offset of the hand and the yaw.

## Workflow

```
PYTHONPATH=src python tools/robots/mount_adapters.py build <id>
PYTHONPATH=src python tools/robots/mount_adapters.py check <id> --out <tmp>/mount-checks --jobs 4
PYTHONPATH=src python tools/robots/mount_adapters.py check <id> --out <tmp>/probe --set height_m=0.4
PYTHONPATH=src python tools/robots/mount_adapters.py review <id> accept|reject --reviewer <name> --reason "<reason>"
PYTHONPATH=src python tools/robots/mount_adapters.py table
```

`check` is the range check. It tests the default values, and the minimum and maximum of each parameter with the others at their default. It writes `<out>/<id>/<variant>/{checks.json,stills.png}` and sets `passed` only if all variants pass. If the end of a range fails, make the range smaller and give the reason in `PARAMS`. With `--set`, `check` tests only the given values and does not write the `checks.json` of the adapter.

`review accept` needs a passed range check for the current `params`. `build` sets the review back to `pending` when `params`, geometry or `mount` change. `table` writes the table at the end of this page.

## Checks

The checks are in [`mount_checks`](../../../src/ars/world/robots/parts/mount_checks.py). Do not relax the limits.

| Row | Requirement | Blocks |
|---|---|---|
| `compose` | The pair composes with this adapter: seat, home contacts, tree load, carry pose and, for a mobile base, the measured validation | yes |
| `footprint.feet` | Parts that touch the parent face are inside it. Allowed overhang: `foot_overhang_m` (at most 0.05 m) | yes |
| `footprint.overhang` | A part that extends more than 0.02 m outside the parent face needs an `overhang_reason` | yes |
| `bolts.child`, `bolts.parent` | For a published pattern: same number of holes, pitch circle within 0.5 mm; otherwise `unverified`. Distance from hole centre to plate edge: at least one hole diameter | yes |
| `deflection.*` | Beam estimate for the 4040 profiles: TCP displacement at most 2 mm, tilt at most 0.1° | yes |
| `task.reach`, `task.shared_centre`, `task.collision` | A working TCP comes within 1 mm of the 8 corners and the centre of the task envelope; two arms both reach the centre; in these poses the child does not touch the support or the base. Default envelope: a table 0.75 m high, 0.05–0.35 m in front of the deck, \|y\| ≤ 0.2 m, 0.2 m upward | yes |
| `tipping.*` | Tipping of the base with extended arm | warning only |
| `sweep.collision` | Fraction of 200 random poses in which the child touches the support or the base | no |
| `mass`, `com` | Mass and centre of mass of the support | no |

`stills.png` shows an isometric, a front and a side view, and an overlay of the collision geometry (transparent red) on the display geometry.

## Adapters

The `table` command generates this table. Do not edit it.

<!-- mount-adapters table: start -->
| adapter | parent / port | child / port | reference | mass kg | parameters (default [min, max]) | footprint (feet out / overhang m) | checks | review |
|---|---|---|---|---|---|---|---|---|
| adept-powerbot-ur5e | adept-powerbot / top_plate | ur5e / base | https://vention.com/designs/ur5-base-for-mir-75500 | 7.48 | height_m 0.3 [0.2, 0.45] m; x_m 0 [-0.1, 0.1] m; y_m 0 [-0.1, 0.1] m; yaw_deg 0 [-180, 180] deg | 0.000/0.000 | pass (warnings: tipping.edge_3) | accept |
| agilex-ranger-kinova-gen3 | agilex-ranger / top_plate | kinova-gen3 / base | https://docs.clearpathrobotics.com/docs/robots/accessories/manipulators/kinova_gen3_lite | 5.51 | height_m 0.2 [0.12, 0.35] m; x_m 0.35 [0.2, 0.45] m; y_m 0 [-0.05, 0.05] m; yaw_deg 0 [-180, 180] deg | 0.000/0.000 | pass | accept |
| leap-hand-right-iso9409-50 | standard iso9409-1-50-4-M6 (checked on ur5e, franka-panda-nohand, kuka-iiwa-14) | leap-hand-right / mount | https://www.universal-robots.com/manuals/latest/en/datasheets/ur5e/ | 0.30 | hub_height_m 0.02 [0.005, 0.04] m; x_m 0 [-0.005, 0.005] m; y_m 0 [-0.005, 0.005] m; yaw_deg 0 [-180, 180] deg | 0.000/0.020 | pass | accept |
| mir-250-aloha | mir-250 / top_plate | aloha / base | https://docs.trossenrobotics.com/aloha_docs/1.0/getting_started/mobile/hardware_setup.html | 11.57 | height_m 0.45 [0.35, 0.55] m; arm_x_m 0.26 [0.18, 0.28] m; rail_y_m 0.2 [0.15, 0.24] m; arm_spacing_m 0.938 [0.938, 0.938] m; yaw_deg 90 [90, 90] deg | 0.000/0.249 | pass | accept |
| shadow-dexee-iso9409-50 | standard iso9409-1-50-4-M6 (checked on ur5e, ur10e, kuka-iiwa-14) | shadow-dexee / mount | https://www.universal-robots.com/manuals/latest/en/datasheets/ur5e/ | 0.62 | hub_height_m 0.01 [0.005, 0.04] m; x_m 0 [-0.005, 0.005] m; y_m 0 [-0.005, 0.005] m; yaw_deg 0 [-180, 180] deg | 0.000/0.076 | pass | accept |
| shadow-hand-e-right-iso9409-50 | standard iso9409-1-50-4-M6 (checked on ur5e, ur10e, kuka-iiwa-14) | shadow-hand-e-right / mount | https://www.universal-robots.com/manuals/latest/en/datasheets/ur5e/ | 0.74 | hub_height_m 0.01 [0.005, 0.04] m; x_m 0 [-0.005, 0.005] m; y_m 0 [-0.005, 0.005] m; yaw_deg 0 [-180, 180] deg | 0.000/0.038 | pass | accept |
| sharpa-d01-hand-left-iso9409-50 | standard iso9409-1-50-4-M6 (checked on ur5e, franka-panda-nohand, kuka-iiwa-14) | sharpa-d01-hand-left / mount | https://www.universal-robots.com/manuals/latest/en/datasheets/ur5e/ | 0.23 | hub_height_m 0.01 [0.005, 0.04] m; x_m 0 [-0.005, 0.005] m; y_m 0 [-0.005, 0.005] m; yaw_deg 0 [-180, 180] deg | 0.000/0.003 | pass | accept |
| sharpa-d01-hand-right-iso9409-50 | standard iso9409-1-50-4-M6 (checked on ur5e, franka-panda-nohand, kuka-iiwa-14) | sharpa-d01-hand-right / mount | https://www.universal-robots.com/manuals/latest/en/datasheets/ur5e/ | 0.23 | hub_height_m 0.01 [0.005, 0.04] m; x_m 0 [-0.005, 0.005] m; y_m 0 [-0.005, 0.005] m; yaw_deg 0 [-180, 180] deg | 0.000/0.003 | pass | accept |
| sharpa-wave-left-iso9409-50 | standard iso9409-1-50-4-M6 (checked on ur5e, franka-panda-nohand, kuka-iiwa-14) | sharpa-wave-left / mount | https://www.universal-robots.com/manuals/latest/en/datasheets/ur5e/ | 0.23 | hub_height_m 0.01 [0.005, 0.04] m; x_m 0 [-0.005, 0.005] m; y_m 0 [-0.005, 0.005] m; yaw_deg 0 [-180, 180] deg | 0.000/0.003 | pass | accept |
| sharpa-wave-right-iso9409-50 | standard iso9409-1-50-4-M6 (checked on ur5e, franka-panda-nohand, kuka-iiwa-14) | sharpa-wave-right / mount | https://www.universal-robots.com/manuals/latest/en/datasheets/ur5e/ | 0.23 | hub_height_m 0.01 [0.005, 0.04] m; x_m 0 [-0.005, 0.005] m; y_m 0 [-0.005, 0.005] m; yaw_deg 0 [-180, 180] deg | 0.000/0.003 | pass | accept |
| tetheria-aero-hand-open-right-iso9409-50 | standard iso9409-1-50-4-M6 (checked on ur5e, franka-panda-nohand, kuka-iiwa-14) | tetheria-aero-hand-open-right / mount | https://www.universal-robots.com/manuals/latest/en/datasheets/ur5e/ | 0.21 | hub_height_m 0.01 [0.005, 0.04] m; x_m 0 [-0.005, 0.005] m; y_m 0 [-0.005, 0.005] m; yaw_deg 0 [-180, 180] deg | 0.000/0.003 | pass | accept |
| wonik-allegro-right-iso9409-50 | standard iso9409-1-50-4-M6 (checked on ur5e, franka-panda-nohand, kuka-iiwa-14) | wonik-allegro-right / mount | https://www.universal-robots.com/manuals/latest/en/datasheets/ur5e/ | 0.22 | hub_height_m 0.01 [0.005, 0.04] m; x_m 0 [-0.005, 0.005] m; y_m 0 [-0.005, 0.005] m; yaw_deg 0 [-180, 180] deg | 0.000/0.000 | pass | accept |
| wuji-hand-2-glove-left-iso9409-50 | standard iso9409-1-50-4-M6 (checked on ur5e, franka-panda-nohand, kuka-iiwa-14) | wuji-hand-2-glove-left / mount | https://www.universal-robots.com/manuals/latest/en/datasheets/ur5e/ | 0.20 | hub_height_m 0.01 [0.005, 0.04] m; x_m 0 [-0.005, 0.005] m; y_m 0 [-0.005, 0.005] m; yaw_deg 0 [-180, 180] deg | 0.000/0.000 | pass | accept (Vendor default contact on the covers, 27 of 27 range variants pass; geometry unchanged from the reviewed version.) |
| wuji-hand-2-glove-right-iso9409-50 | standard iso9409-1-50-4-M6 (checked on ur5e, franka-panda-nohand, kuka-iiwa-14) | wuji-hand-2-glove-right / mount | https://www.universal-robots.com/manuals/latest/en/datasheets/ur5e/ | 0.20 | hub_height_m 0.01 [0.005, 0.04] m; x_m 0 [-0.005, 0.005] m; y_m 0 [-0.005, 0.005] m; yaw_deg 0 [-180, 180] deg | 0.000/0.000 | pass | accept (Vendor default contact on the covers, 27 of 27 range variants pass; geometry unchanged from the reviewed version.) |
| wuji-hand-2-left-iso9409-50 | standard iso9409-1-50-4-M6 (checked on ur5e, franka-panda-nohand, kuka-iiwa-14) | wuji-hand-2-left / mount | https://www.universal-robots.com/manuals/latest/en/datasheets/ur5e/ | 0.20 | hub_height_m 0.01 [0.005, 0.04] m; x_m 0 [-0.005, 0.005] m; y_m 0 [-0.005, 0.005] m; yaw_deg 0 [-180, 180] deg | 0.000/0.000 | pass | accept (build+check passed on ur5e, franka-panda-nohand, kuka-iiwa-14 (all 27 variants); ISO 50 4xM6 both sides per vendor flange drawing) |
| wuji-hand-2-right-iso9409-50 | standard iso9409-1-50-4-M6 (checked on ur5e, franka-panda-nohand, kuka-iiwa-14) | wuji-hand-2-right / mount | https://www.universal-robots.com/manuals/latest/en/datasheets/ur5e/ | 0.20 | hub_height_m 0.01 [0.005, 0.04] m; x_m 0 [-0.005, 0.005] m; y_m 0 [-0.005, 0.005] m; yaw_deg 0 [-180, 180] deg | 0.000/0.000 | pass | accept (build+check passed on ur5e, franka-panda-nohand, kuka-iiwa-14 (all 27 variants); ISO 50 4xM6 both sides per vendor flange drawing) |
| wuji-hand-left-iso9409-50 | standard iso9409-1-50-4-M6 (checked on ur5e, franka-panda-nohand, kuka-iiwa-14) | wuji-hand-left / mount | https://www.universal-robots.com/manuals/latest/en/datasheets/ur5e/ | 0.18 | hub_height_m 0.01 [0.005, 0.04] m; x_m 0 [-0.005, 0.005] m; y_m 0 [-0.005, 0.005] m; yaw_deg 0 [-180, 180] deg | 0.000/0.000 | pass | accept |
| wuji-hand-right-iso9409-50 | standard iso9409-1-50-4-M6 (checked on ur5e, franka-panda-nohand, kuka-iiwa-14) | wuji-hand-right / mount | https://www.universal-robots.com/manuals/latest/en/datasheets/ur5e/ | 0.18 | hub_height_m 0.01 [0.005, 0.04] m; x_m 0 [-0.005, 0.005] m; y_m 0 [-0.005, 0.005] m; yaw_deg 0 [-180, 180] deg | 0.000/0.000 | pass | accept |
<!-- mount-adapters table: end -->
