# Known gaps

Limits of the current physics, robots and rendering. Read the entries of an area before you rely on it. Each page says what goes wrong, by how much, and what you can do. The same list for programs is [known-gaps/index.json](known-gaps/index.json).

## Rigid bodies and contact

| Gap | What happens |
|---|---|
| **KG-PHY-001** | [MuJoCo-Warp can lose the contact between two parallel boxes](known-gaps/mjwarp-boxbox-contact-drop.md) |
| **KG-PHY-002** | [CUDA runs are not bit-identical](known-gaps/cuda-lane-nondeterministic-spread.md) |
| **KG-PHY-003** | [Sliding acceleration is 1.3 % too low](known-gaps/coulomb-slide-accel-low.md) |
| **KG-PHY-004** | [Fast sliding boxes hop slightly](known-gaps/sliding-box-hops.md) |
| **KG-PHY-005** | [Resting objects creep on slopes, and balls roll on uneven hulls](known-gaps/rest-creep-on-slopes-and-uneven-hulls.md) |
| **KG-PHY-006** | [Thin boxes can get a false deep contact on CUDA](known-gaps/mjwarp-thin-box-fake-penetration.md) |
| **KG-PHY-007** | [The Robotiq 3-finger grasp slips on CUDA](known-gaps/robotiq-3f-warp-contact.md) |
| **KG-PHY-008** | [multiCCD can report a false depth](known-gaps/xarm-multiccd-false-depth.md) |
| **KG-PHY-009** | [No checkpoints for VBD scenes](known-gaps/vbd-checkpoints-newton19.md) |
| **KG-PHY-010** | [Thin flexes drift on CUDA](known-gaps/mjwarp-flex-bending-float32.md) |
| **KG-PHY-011** | [Polishing changes the friction of the whole shape](known-gaps/polish-friction-whole-shape.md) |

## Cloth and soft bodies

| Gap | What happens |
|---|---|
| **KG-CLOTH-001** | [Cloth held by VBD friction creeps](known-gaps/vbd-friction-creep.md) |
| **KG-CLOTH-002** | [A pinch in VBD needs stiff contacts](known-gaps/soft-two-pad-pinch-needs-stiffness.md) |
| **KG-CLOTH-004** | [Picking flat cloth from a table is untested](known-gaps/flat-cloth-table-pick-unverified.md) |
| **KG-CLOTH-005** | [Cloth contacts are thicker than real cloth](known-gaps/cloth-contact-thickness.md) |
| **KG-CLOTH-006** | [Folded cloth can stay on a fingertip after release](known-gaps/z1-dex1-folded-cloth-lift.md) |
| **KG-CLOTH-007** | [FBA cloth pushes too hard on moving fingers](known-gaps/fba-cloth-pinch-dynamic-overload.md) |
| **KG-CLOTH-008** | [libuipc cloth sticks even without friction](known-gaps/cloth-uipc-cogging.md) |
| **KG-CLOTH-009** | [NeDO cloth rests deeper than VBD cloth](known-gaps/nedo-contact-residuals.md) |
| **KG-CLOTH-010** | [Limits of the net-force cloth coupling](known-gaps/cloth-net-force-limits.md) |
| **KG-CLOTH-011** | [A free plate on a SuperDex sponge is thrown off](known-gaps/host-feedback-plate-unstable.md) |
| **KG-CLOTH-012** | [Self-contact squeezes stacked soft bodies](known-gaps/tet-self-contact-squeeze.md) |
| **KG-CLOTH-013** | [A VBD rope cuts through soft bodies](known-gaps/rod-cuts-tet-volume.md) |

## Robot packs and control

| Gap | What happens |
|---|---|
| **KG-ROB-001** | [Arms with proportional servos sag too much](known-gaps/p-servo-static-sag.md) |
| **KG-ROB-002** | [Replay of end-effector actions is all or nothing](known-gaps/ee-ik-replay-refusals.md) |
| **KG-ROB-003** | [TCP control needs a fixed base or a mobile support](known-gaps/tcp-fixed-base-only.md) |
| **KG-ROB-004** | [Suction cups are approximated by spheres](known-gaps/adhesion-suction-blocked.md) |
| **KG-ROB-007** | [The AgileX Piper wrist settles slowly](known-gaps/piper-wrist-servo-stretched-hold.md) |
| **KG-ROB-008** | [The A1 with fixed gripper drifts 3 mm](known-gaps/a1-uncalibrated-controller-hold.md) |
| **KG-ROB-010** | [Some packs do not declare motor limits](known-gaps/actuator-limit-declarations.md) |
| **KG-ROB-011** | [Six packs move in their home pose](known-gaps/home-rest-drift-packs.md) |
| **KG-ROB-013** | [The I2RT YAM sags under load](known-gaps/yam-acceptance.md) |
| **KG-ROB-037** | [The VX300s cannot grasp a thin plate on a table](known-gaps/vx300s-tabletop-thin-plate.md) |
| **KG-ROB-038** | [The mink solver does not move arms on mobile bases](known-gaps/mink-ik-composed-mobile-noop.md) |
| **KG-ROB-039** | [The playtest refuses some composed robots](known-gaps/playtest-composed-substeps.md) |
| **KG-ROB-041** | [The Tetheria Aero Hand has no working grasp](known-gaps/tetheria-grasp-mujoco41.md) |
| **KG-ROB-042** | [The Tianji M6S wrist can overlap itself](known-gaps/tianji-m6s-wrist-shell-overlap.md) |
| **KG-ROB-043** | [The playtest ignores the verified time step of a pack](known-gaps/playtest-ignores-verified-step.md) |

## Reconstruction

| Gap | What happens |
|---|---|
| **KG-RECON-001** | [A replay ends at the first success](known-gaps/rubric-unknowns-and-replay-truncation.md) |

## Rendering and cameras

| Gap | What happens |
|---|---|
| **KG-RND-001** | [`newton_warp` draws textured OBJ meshes too dark](known-gaps/newton-warp-textured-mesh-dark.md) |

## Platforms

| Gap | What happens |
|---|---|
| **KG-TEST-001** | [Some unit tests fail on Windows](known-gaps/windows-vs-linux-unit-deltas.md) |

## Collision geometry of robot packs

In these packs the collision geometry of some links differs from the visible surface by more than 5 mm, or is missing.

| Gap | Robot pack | Links | Largest difference |
|---|---|---:|---:|
| **KG-ROB-014** | [dlr-edan-surrogate](known-gaps/collision-dlr-edan-surrogate.md) | 8 | 89 mm |
| **KG-ROB-015** | [fanuc-crx5ia](known-gaps/collision-fanuc-crx5ia.md) | 7 | 86 mm |
| **KG-ROB-016** | [pollen-reachy2-left](known-gaps/collision-pollen-reachy2-left.md) | 9 | 39 mm |
| **KG-ROB-017** | [pollen-reachy2-right](known-gaps/collision-pollen-reachy2-right.md) | 9 | 39 mm |
| **KG-ROB-018** | [rethink-baxter-left](known-gaps/collision-rethink-baxter-left.md) | 15 | 326 mm |
| **KG-ROB-019** | [rethink-baxter-right](known-gaps/collision-rethink-baxter-right.md) | 17 | 326 mm |
| **KG-ROB-020** | [trlc-dk1-follower](known-gaps/collision-trlc-dk1-follower.md) | 9 | 52 mm |
| **KG-ROB-021** | [unitree-g1-brainco](known-gaps/collision-unitree-g1-brainco.md) | 9 | 97 mm |
| **KG-ROB-022** | [unitree-g1-dex3](known-gaps/collision-unitree-g1-dex3.md) | 11 | 98 mm |
| **KG-ROB-023** | [unitree-g1-inspire-ftp](known-gaps/collision-unitree-g1-inspire-ftp.md) | 9 | 98 mm |
| **KG-ROB-024** | [unitree-h1-inspire](known-gaps/collision-unitree-h1-inspire.md) | 21 | 562 mm |
| **KG-ROB-025** | [dobot-cr5a-dh-ag95](known-gaps/collision-dobot-cr5a-dh-ag95.md) | 5 | 33 mm |
| **KG-ROB-026** | [flexiv-rizon4-robotiq-2f85](known-gaps/collision-flexiv-rizon4-robotiq-2f85.md) | 2 | no geometry |
| **KG-ROB-027** | [franka-panda-robotiq-2f85](known-gaps/collision-franka-panda-robotiq-2f85.md) | 10 | 44 mm |
| **KG-ROB-028** | [kinova-gen3-6dof-robotiq-2f85](known-gaps/collision-kinova-gen3-6dof-robotiq-2f85.md) | 2 | no geometry |
| **KG-ROB-029** | [kinova-gen3-robotiq-2f85](known-gaps/collision-kinova-gen3-robotiq-2f85.md) | 2 | no geometry |
| **KG-ROB-030** | [kuka-iiwa-14-robotiq-2f85](known-gaps/collision-kuka-iiwa-14-robotiq-2f85.md) | 10 | 121 mm |
| **KG-ROB-031** | [robotiq-2f85](known-gaps/collision-robotiq-2f85.md) | 2 | no geometry |
| **KG-ROB-032** | [sawyer-rethink-electric](known-gaps/collision-sawyer-rethink-electric.md) | 13 | 206 mm |
| **KG-ROB-033** | [ufactory-xarm6-gripper](known-gaps/collision-ufactory-xarm6-gripper.md) | 1 | 5 mm |
| **KG-ROB-034** | [unitree-dex1-1](known-gaps/collision-unitree-dex1-1.md) | 2 | 6 mm |
| **KG-ROB-035** | [universal-robots-ur10e-robotiq-2f140](known-gaps/collision-universal-robots-ur10e-robotiq-2f140.md) | 16 | 155 mm |
| **KG-ROB-036** | [universal-robots-ur5-robotiq-2f85](known-gaps/collision-universal-robots-ur5-robotiq-2f85.md) | 3 | 11 mm |
