# Docs map

Where each feature of ARS lives, how you select it, how mature it is, and which document explains it. In all documents, read `ars <subcommand>` as `./tools/scripts_linux/ars.sh <subcommand>` (Linux) or `.\tools\scripts_win\Invoke-Ars.ps1 <subcommand>` (Windows).

## Start here

| You want to | Read |
|---|---|
| install ARS and check the installation | [SETUP.md](../SETUP.md) |
| know what machine ARS needs, and how long it takes to start | [requirements](requirements.md) |
| see examples | [examples](../examples/README.md) |
| run a command | [command line](../src/ars/front/cli/README.md) |
| use one task from Python | [`ars.env`](../src/ars/env/README.md) |
| evaluate a policy or an agent | [evaluation](../src/ars/app/evaluation/README.md), [evaluation suites](../src/ars/front/cli/README.md#sequential-evaluation-suites) |
| train with reinforcement learning | [learning](../src/ars/app/learning/README.md), [add a task](architecture/new-rl-task.md) |
| turn a video or scan into a task | [agent workflows](architecture/agent-workflows/README.md) |
| build a scene, add an object | [scenes, objects and tasks](specs/extension.md) |
| find a robot, or put one together | [robot catalog](robots/CATALOG.md), [robots](../src/ars/world/robots/README.md) |
| understand the code | [architecture](architecture/README.md), [package layers](architecture/layers.md) |

To browse the capability tree or the knowledge tree, run one of these and open http://127.0.0.1:18741/ :

```sh
ars knowledge view --tree capabilities
ars knowledge view --tree knowledge
```

## Capability map

- **stable**: the default path, covered by tests.
- **limited**: works in the combinations given here; others are refused or untested.
- **experimental**: must be switched on; results may change.
- **playground**: only in `examples/playground/`, not in `src/ars`.

Fields in `code` are fields of the scene file (`SceneConfig`, [config.py](../src/ars/base/contracts/scene/config.py)). ARS refuses combinations that do not work together ([registry.py](../src/ars/world/physics/core/registry.py)). `physics/` stands for `src/ars/world/physics/`.

### Physics

The [physics README](../src/ars/world/physics/README.md) gives the fields and limits of each backend.

| Feature | Code | Select with | Status |
|---|---|---|---|
| Rigid bodies, joints, robots: MuJoCo-Warp on CUDA, MuJoCo C on the CPU | `physics/core/assembly.py`, `physics/backends/mujoco/` | `solver: "mujoco"`; the device chooses the engine | stable ([acceptance](testing/physics-acceptance.md)) |
| MuJoCo options: speculative contacts, sleep, noslip, deterministic, CG solver, multiCCD | `physics/core/assembly.py` | `solver_options`; speculative and noslip on the CPU only, sleep on CUDA only | limited |
| MuJoCo model features: plastic springs, DC motors, PID, tendon spools, suction | `physics/effects/mujoco/` | in the MJCF; tendon spools on the CPU only | limited |
| Cables (elastic rods that can be cut) | `physics/effects/mujoco/cables.py` | `cables` with `mujoco_integrator: "discrete"` | limited (one world, with rigid bodies and robots) |
| Several worlds on the CPU | `physics/backends/mujoco/cpu_worlds.py` | CPU device and more than one world | limited ([example](../examples/mechanics/mujoco4-cpu-worlds/README.md)) |
| XPBD | `physics/core/assembly.py` | `solver: "xpbd"` | limited (as provided by Newton) |
| VBD: cloth, tetrahedral soft bodies, ropes | `physics/backends/vbd/` | `solver: "vbd"` with `cloths`, `softs`, `rods` | limited (no robots, no checkpoints; [example](../examples/soft-goods/deformables/README.md)) |
| VBD cloth self-contact | `physics/backends/vbd/self_contact.py` | `self_contact` | limited (one world) |
| Learned cloth iterations (NeDO) | `physics/backends/nedo/solver.py` | `vbd_backend: "nedo"` and `ARS_NEDO_CHECKPOINT` | experimental (Linux; weights for research only) |
| One-way coupling: robots move VBD cloth and soft bodies | `physics/coupling/one_way/` | `solver: "mujoco"` with `one_way` | limited |
| Cloth pushes back on rigid bodies | `physics/coupling/one_way/net_force.py` | the above with `cloth_coupling: "net_force"` | experimental |
| FBA: cloth and soft bodies, coupled both ways with MuJoCo | [`physics/backends/fba/`](../src/ars/world/physics/backends/fba/README.md) | `solver: "fba"`, or `solver: "mujoco"` with `fba` and `fba_coupling`; run with `--eager` | experimental (one world) |
| SuperDex: shells, tetrahedra, Cosserat rods | `physics/backends/superdex/` | `solver: "mujoco"` with `host` | limited (one world, one actor) |
| libuipc cloth, with films, creases, bagging, elastic bands, embroidery | `physics/backends/uipc/`, `physics/effects/uipc/` | `solver: "mujoco"` with `cloth_uipc` | experimental (CUDA, one world; coupled both ways; checkpoints) |
| Liquids: `water`, `milk` | [`physics/core/particles/`](../src/ars/world/physics/core/particles/README.md), `physics/backends/pbf/` | `particles`; `particle_options.coupling`: `one_way` (default) or `two_way` | limited (one world; [example](../examples/fluids-granular/liquid-pour/README.md)) |
| Granular media: `sand`, `rice`, `beans`, `sugar`, `cereal`, bean bags | the same, `physics/backends/mpm/` | the same; bean bags need `two_way` | limited (one world; [rice](../examples/fluids-granular/granular-pour/README.md), [bean bag](../examples/fluids-granular/beanbag/README.md)) |
| Dough | the same, `physics/backends/mpm/` | material `dough` | experimental ([example](../examples/fluids-granular/dough-press/README.md)) |
| Liquid surfaces, emitters, drains | `physics/core/particles/` | `particle_options.surface_fluids`, `fill.emitter`, `particle_options.sinks` | limited (one world) |
| Thin flexible strips such as cable ties | `physics/backends/mujoco/mjwarp_flex_bending.py` | a flex in the MJCF; on CUDA call `install()` first | experimental |
| Cutting rigid bodies | `physics/effects/common/cutting/` | `cuttables` and `blades` | limited (one world) |
| Stains and wiping | `physics/effects/common/wiping/` | `contaminated_surfaces` | limited ([example](../examples/cleaning/panda-wipe/README.md)) |
| Writing, drawing, text on key presses | `physics/effects/common/writing/` | `writing` | limited (one world) |
| Surface materials and polishing, peeling, buoyancy and drag, springs and detents, absorption, temperature, gas | `physics/effects/` | their own scene fields | limited |
| Object behaviours, scene rules, releasable joints | `physics/effects/common/scene_rules/` | `behavior`, `rules`, `constraints` | limited (one world; [example](../examples/articulated/special-objects/README.md)) |
| Mobile bases: differential, Ackermann, mecanum, swerve, sliding, legged policies | `src/ars/world/robots/drives/` | declared in the robot pack | limited |
| Robot control stack: action mapping, inverse kinematics, interpolation and speed limits, joint control | `physics/control/` | automatic for imported robots | stable |
| Inverse kinematics backends `local_lm` (default) and `mink` | `src/ars/world/robots/ik/` | `"ik": {"backend": ...}` of the robot | stable |

### Rendering and sensors

The [rendering README](../src/ars/world/render/README.md) explains the choice. The editor has a menu, `ars video` has `--renderer <id>`, and camera observations use the scene field `camera_renderer`.

| Renderer or sensor | Code | Select with | Status |
|---|---|---|---|
| `newton_warp`: ray casting with one light | `src/ars/world/render/newton_warp/` | default of the viewport and of cameras; also batched for RL | stable |
| `nyx_fast`, `nyx_reference`: path tracing | `src/ars/world/render/nyx/` | by id; needs CUDA | stable |
| `ovrtx_fast`, `ovrtx_reference`: RTX path tracing | `src/ars/world/render/ovrtx/` | by id, if [OVRTX is installed](../SETUP.md#44-optional-parts) | default of `renderer: auto` when present, else Nyx |
| Depth cameras with sensor noise and holes | `src/ars/world/render/sensor/depth.py` | depth stream of a camera pack | limited |
| Fisheye lenses | `src/ars/world/render/fisheye/` | a fisheye model in the camera intrinsics | limited |
| LiDAR | `src/ars/world/render/newton_warp/lidar.py`, packs in `content/robots/sensors/` | a `kind: lidar` pack; read with the agent tool `ars_lidar_scan` or `NewtonLidar.from_pack` | experimental ([example](../examples/sensing-render/lidar-demo/README.md)) |

### Learning and evaluation

| Feature | Code | Select with | Status |
|---|---|---|---|
| Task evaluation, episodes, fleets | [`src/ars/app/evaluation/`](../src/ars/app/evaluation/README.md) | `ars eval` | stable |
| Python environment for one task: reset, step, render, checkpoint | [`src/ars/env/`](../src/ars/env/README.md) | `from ars.env import open_env` | stable |
| Evaluation suites for LLM agents | `src/ars/front/cli/eval_*.py` | `ars eval run <suite.json> --output <dir>` | limited (the agent sandbox needs Linux) |
| Video from an action file | `src/ars/app/evaluation/action_video.py` | `ars video --scene S --actions A --out x.mp4` | stable |
| Sets of start states for RL | `src/ars/app/learning/init_state/` | `ars resets build`, `ars resets assemble` | stable |
| PPO, with optional behaviour cloning first | `src/ars/app/learning/ppo/` | `ars train` (`--init-bc`) | stable |
| Teacher to student distillation | `src/ars/app/learning/distill/` | `examples/playground/sgs-rl/distill.py` | experimental |
| Model-based RL | `src/ars/app/learning/mbrl/` | `examples/playground/g1-tracking/train_mbrl.py` | experimental |
| Whole-body motion tracking | `src/ars/app/learning/tasks/motion_tracking/` | [example](../examples/playground/g1-tracking/README.md) | experimental |
| Render randomisation for image policies | `src/ars/app/learning/render_randomization/` | `task.randomization.render` | limited ([example](../examples/playground/sgs-yam/vision/README.md)) |
| Task backends for screws and cable ties | `examples/playground/yam-screw/`, `examples/playground/cable-tie/` | the example's training script | playground |

### Agent workflows

| Feature | Code | Select with | Status |
|---|---|---|---|
| Reconstruction pipeline: reconstruct and seal; on request (`--stages`) collect episodes and package | [`src/ars/agent_workflows_verified/`](architecture/agent-workflows/README.md) | `ars pipeline run` | stable |
| Human demonstration video to scene | `flows/human2sim/` | first line of `task.md`: `profile: video-human-single` (default) or `video-human-multi` | stable |
| Robot recording, video or scan to scene | [`flows/real2sim/`](architecture/agent-workflows/recon.md) | profiles `video-replay`, `video-task`, `video-scene`, `scan-scene` | stable |
| Check, derive and compare input directories | `driver/input_edit.py` | `ars inputs check`, `derive`, `diff` | stable |
| Teacher and student collection | [`flows/teacher_student/`](../src/ars/agent_workflows_verified/flows/teacher_student/README.md) | `ars agent rollout`, or the episodes stage of the pipeline (`--stages`, off by default) | limited |
| Replay of recordings and episodes | `flows/real2sim/`, `app/evaluation/episode_replay.py` | `ars replay`, `ars exec replay` | stable |
| Knowledge tree | [`knowledge/`](../src/ars/agent_workflows_verified/knowledge/README.md), `content/knowledge/` | `ars knowledge` | stable |
| Capability tree: tells the scene-building agent what ARS can do | `content/capabilities/tree` | `ars tree` | stable |
| Agent panel of the editor, with access tiers | [`src/ars/front/agent_terminal/`](../src/ars/front/agent_terminal/README.md) | `ARS_AGENT_TERMINAL=1` | stable |

## Documents

| Directory | Content |
|---|---|
| [architecture/](architecture/README.md) | architecture rules, [package layers](architecture/layers.md), [simulation bus](architecture/bus-contract.md), [agent workflows](architecture/agent-workflows/README.md), [new RL task](architecture/new-rl-task.md), [documentation rules](architecture/docs-standard.md) |
| [specs/](specs/) | [agent tiers](specs/agent-tiers.md), [agent tools](specs/agent-tools.md), [editor](specs/frontend.md), [deformables](specs/deformable.md), [history and checkpoints](specs/history.md), [scenes, objects and tasks](specs/extension.md), [multi-camera RGB-D](specs/multicamera-rgbd.md), [offline rendering](specs/offline-render.md) |
| [testing/](testing/physics-acceptance.md) | how physics is accepted for tabletop scenes |
| [known-gaps/](known-gaps.md) | known limits of physics, robots and rendering, with workarounds |
| [robots/](robots/CATALOG.md) | generated catalog of robot packs; [tipping of mobile arms](robots/mobile-arm-tipping.md) |
| `images/`, `media/` | pictures of the root README |

## Module READMEs

| Package | README |
|---|---|
| `ars.base` | [contracts](../src/ars/base/contracts/README.md) ([agent](../src/ars/base/contracts/agent/README.md), [learning](../src/ars/base/contracts/learning/README.md), [physics](../src/ars/base/contracts/physics/README.md), [protocol](../src/ars/base/contracts/protocol/README.md), [recording](../src/ars/base/contracts/recording/README.md), [render](../src/ars/base/contracts/render/README.md), [robots](../src/ars/base/contracts/robots/README.md), [scene](../src/ars/base/contracts/scene/README.md)), [process](../src/ars/base/process/README.md), [records](../src/ars/base/records/README.md), [sim](../src/ars/base/sim/README.md), [project](../src/ars/base/project/README.md), [tasks](../src/ars/base/tasks/README.md) |
| `ars.world` | [assets](../src/ars/world/assets/README.md), [robots](../src/ars/world/robots/README.md), [physics](../src/ars/world/physics/README.md) ([builders](../src/ars/world/physics/core/builders/README.md), [particles](../src/ars/world/physics/core/particles/README.md), [FBA](../src/ars/world/physics/backends/fba/README.md)), [scene](../src/ars/world/scene/README.md), [render](../src/ars/world/render/README.md) |
| `ars.app`, `ars.env` | [runtime](../src/ars/app/runtime/README.md), [evaluation](../src/ars/app/evaluation/README.md), [learning](../src/ars/app/learning/README.md), [env](../src/ars/env/README.md) |
| `ars.front` | [cli](../src/ars/front/cli/README.md), [editor](../src/ars/front/editor/README.md) ([web client](../src/ars/front/editor/web/README.md)), [agent_terminal](../src/ars/front/agent_terminal/README.md) |
| `ars.agent_workflows_verified` | [overview](architecture/agent-workflows/README.md), [teacher and student](../src/ars/agent_workflows_verified/flows/teacher_student/README.md), [knowledge](../src/ars/agent_workflows_verified/knowledge/README.md), [video knowledge pipeline](../src/ars/agent_workflows_verified/flows/knowledge_growth/video/README.md), [rendering tools](../src/ars/agent_workflows_verified/scene_tools/rendering/README.md) |
| `tools` | [scripts](../tools/README.md), [launchers](../tools/launch/README.md), [asset tools](../tools/assets/README.md), [asset library](../tools/asset_library/README.md) |
| `content` | [robot packs](../content/robots/README.md), [mounting adapters](../content/robots/adapters/README.md), [HDR environments](../content/environments/README.md) |
| `tests` | [validation](../tests/validation/README.md), [editor tests](../tests/editor/README.md), [cloth fixtures](../tests/fixtures/physics_cloth/README.md) |

## Other Markdown files

A code directory normally has only a `README.md`, and an `INTERFACES.md` if the interface is long. The exceptions:

| File | Content |
|---|---|
| `LICENSE.md`, `NOTICE.md`, `ATTRIBUTION.md`, `SOURCE.md` | licences, credits, and the upstream source of a robot pack |
| `src/ars/agent_workflows_verified/flows/`, `src/ars/agent_workflows_verified/refs/`, `src/ars/agent_workflows_verified/events/` | text that the workflow agents read, one file for each unit; `src/ars/agent_workflows_verified/INDEX.md` is its generated index |
| `src/ars/agent_workflows_verified/flows/knowledge_growth/expand/prompts/`, `src/ars/agent_workflows_verified/flows/knowledge_growth/text/prompts/`, `src/ars/agent_workflows_verified/flows/knowledge_growth/trace/prompts/`, `src/ars/agent_workflows_verified/flows/knowledge_growth/video/prompts/` | prompt templates of the knowledge tree tools |
