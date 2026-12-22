# AgenticBehaviorCloning

AgenticBehaviorCloning turns a human demonstration video, a scene scan or a real robot recording into a reproducible robot simulation task whose success is judged automatically. It is built on ARS (AgenticReal2Sim), the simulation framework in this repository.

<p align="center">
  <a href="#gallery">Gallery</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#benchmark-tasks">Benchmark tasks</a> ·
  <a href="#sensors">Sensors</a> ·
  <a href="#start-up-and-footprint">Footprint</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#documentation">Documentation</a>
</p>

<img src="docs/images/robots.jpg" width="100%" alt="Large group of robot arms with grippers and dexterous hands, many on mobile bases, standing on coloured steps">

<p align="center"><sub>Robots from the library in one scene, rendered with Nyx: arms, hands, grippers and mobile bases, most of them put together with the composition tool (<a href="src/ars/world/robots/README.md">docs</a>).</sub></p>

Building such a task by hand means modelling the scene, choosing physics backends, tuning materials and contacts, and writing a success check. ARS gives this job to a coding agent: it studies the input, rebuilds the scene and the task from the solvers, robots and assets the framework already has, tries the task in physics, and seals the result into a scene package. Policies and agents then run in the sealed scene, and their runs are recorded for evaluation and reinforcement learning.

| | |
|---|---|
| **Physics** | Rigid bodies and robots, cloth and soft bodies, liquids and granular media run together in one simulation loop |
| **Rendering** | Renderers from real-time ray casting to path tracing |
| **Robots** | The repository ships 262 robot packs |

## Gallery

| | | |
|:---:|:---:|:---:|
| <img src="docs/media/dough-kitchen.jpg" width="100%" alt="Robot arm in a sunlit kitchen with a dough board"> | <img src="docs/media/workshop-bench.jpg" width="100%" alt="Workshop bench with articulated mechanisms"> | <img src="docs/media/dexhand-factory.jpg" width="100%" alt="Dexterous-hand factory overview"> |
| **Kneading dough**<br>a robot arm handles plastic dough in a full kitchen | **Workshop bench**<br>operating articulated mechanisms and tools | **Dexterous-hand factory**<br>dexterous manipulation at factory stations |
| <img src="docs/media/dexhand-needle.jpg" width="100%" alt="One dexterous hand pushes a needle with pink thread through cloth in a hoop, a second hand waits below"> | <img src="docs/media/pen-letter-study.jpg" width="100%" alt="Two Franka arms at a study desk, one starting to write with a pen"> | <img src="docs/media/art-studio-quadruped.jpg" width="100%" alt="Quadruped with a mounted arm walking through a sunlit art studio"> |
| **Needle through cloth**<br>one dexterous hand pushes the needle through, the other takes it over | **Writing a letter**<br>two Franka arms write with a pen in a study | **Art studio**<br>quadruped mobile manipulation under path-traced lighting |

More examples are listed in [examples/README.md](examples/README.md).

## How it works

### From video to task

Put the video into `videos/` of an input directory ([details](SETUP.md#raw-data)). `ars pipeline run` reconstructs the scene and seals it. On request (`--stages`) it also collects and packages episodes in the sealed scene. A failed trial or a failed seal check sends the work back to reconstruction. Every step and file is in the [detailed flow](docs/architecture/diagrams/02-human2sim-flow.svg) and in the [agent workflows](docs/architecture/agent-workflows/README.md).

<img src="docs/images/video-to-task.svg" width="100%" alt="A demonstration video goes through reconstruction by a coding agent (understand the video, build the scene, blind review of the task, trials in physics, checks and seal gate, with failed trials and failed seal checks going back to the build), then sealing and, on request, episode collection and packaging">

### Capability tree

The agent that builds a scene finds what the framework can do in the capability tree. The agents that solve tasks cannot see it.

<img src="docs/images/capability-tree.svg" width="100%" alt="Sunburst of the ARS capability tree: physics effects on the right, seven other areas on the left, each with its number of entries">

## Benchmark tasks

Nine dexterous tasks are ready to run. Each one starts from a randomised object pose, shows the agent colour pictures from a fixed camera and from a camera at each wrist, and decides success from the physics state. An expert motion that solves the task is included. The pictures below come from those expert runs.

<img src="docs/images/benchmark-tasks.jpg" width="100%" alt="Nine benchmark tasks: coin, card, laptop, light bulb, lipstick, bottle cap, pour water, dough and saucepan">

| Scene | Robot | Tasks |
|---|---|---|
| [Study](examples/benchmark/study/README.md) | Franka with a Sharpa Wave hand | [Coin](examples/benchmark/study/coin), [Card](examples/benchmark/study/card), [Laptop](examples/benchmark/study/laptop) |
| [Study](examples/benchmark/study/README.md) | Franka with a gloved Wuji Hand 2 | [Light bulb](examples/benchmark/study/bulb), [Lipstick](examples/benchmark/study/lipstick) |
| [Factory](examples/benchmark/factory/README.md) | Two UR10e arms with Sharpa Wave hands | [Bottle cap](examples/benchmark/factory/bottle-cap) |
| [Kitchen](examples/benchmark/kitchen/README.md) | KUKA iiwa 14 with an Allegro hand | [Pour water](examples/benchmark/kitchen/pour), [Dough](examples/benchmark/kitchen/dough), [Saucepan](examples/benchmark/kitchen/pot) |

**Run an expert.** After the [quick start](#quick-start), run one expert and record a video:

```bash
cd examples/benchmark/kitchen/pour
../../../../../venv-ars/bin/python expert.py --out "$HOME/pour-output" --video
```

**Let an agent try.** Put the name of your model into [suite.json](examples/benchmark/suite.json), which lists all nine. The agent runs through the Codex CLI ([setup](SETUP.md)). To run one task, delete the other entries of `environments`. The first run on a machine compiles the physics (about a minute) and, with OVRTX, the renderer (several minutes); the command says so, prints where the log is, and does not count this time against the agent's limit. Run in the repository root:

```bash
./tools/scripts_linux/ars.sh eval run examples/benchmark/suite.json --output "$HOME/eval-results"
```

| Option | What it does |
|---|---|
| `--camera-renderer <id>` | Chooses the renderer of the pictures the agent sees; the default `auto` takes the best one for the machine and the scene |
| `--thinking-time wall` | Lets the simulation go on while the agent thinks |

The file format and all options are described in [evaluation suites](src/ars/front/cli/README.md#sequential-evaluation-suites).

## Sensors

Cameras, depth cameras and LiDARs are packs like robots are: each names the real device, its optical frame and the numbers the simulation uses, with their source ([content/robots/sensors](content/robots/sensors)). They can be mounted on a robot or placed in the scene. The pictures show the [art studio](examples/sensing-render/art-studio/README.md), where a quadruped with an arm carries cameras and LiDARs.

**RGB.** Colour cameras use the resolution and intrinsics of the real device, and render with the real-time ray caster or with path tracing. Fisheye lenses are supported as well: the last picture uses the published calibration of a GoPro HERO9 with a wide-angle lens.

<img src="docs/images/sensors/rgb.jpg" width="100%" alt="The same scene seen by three colour cameras and by a fisheye camera">

**RGB-D.** Depth can be ideal, or it can follow the measuring principle of the device (active stereo, passive stereo or time of flight): noise that grows with distance, a limited range, holes where no depth is measured, and stray points at edges. The interface is described in [multi-camera RGB-D](docs/specs/multicamera-rgbd.md).

<img src="docs/images/sensors/rgbd.png" width="100%" alt="Colour image, simulated depth and ideal depth of an Intel RealSense D435">

**LiDAR.** Beams are ray-traced on the GPU, with range noise that grows as the return gets weaker, mixed points at edges, and missing returns on dark or distant surfaces. The packs cover a 16-channel spinning LiDAR, a non-repetitive scanner and a 2D scanner; see the [LiDAR demo](examples/sensing-render/lidar-demo/README.md).

<img src="docs/images/sensors/lidar.png" width="100%" alt="The scene and the point clouds of a spinning, a non-repetitive and a 2D LiDAR">

## Start-up and footprint

| | First start | Later starts | RAM | GPU memory |
|---|---|---|---|---|
| ARS, physics on the CPU | 7.1 s | 2.3 s | 0.5 GB | no GPU needed |
| ARS, GPU + fast camera | 18.3 s | 3.6 s | 1.1 GB | 0.3 GB |
| ARS, GPU + Nyx | 23.1 s | 4.5 s | 1.9 GB | 0.7 GB |
| ARS, GPU + OVRTX | 250 s | 6.0 s | 5.4 GB | 2.0 GB |
| Isaac Sim 6.3 | 263 s | 4.43 s | 32 GB minimum requirement | 16 GB minimum requirement |

<details>
<summary>Notes</summary>

- The first start compiles once; with OVRTX it needs about 10 GB of RAM. In the table, RAM is that of later starts and GPU memory that of the first start.
- The Isaac Sim values are NVIDIA's published ones ([start-up times](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/reference_material/benchmarks.html), [requirements](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/installation/requirements.html)); we did not install or test it. Its RAM and GPU memory are the official minimum requirements, not measured use.
- Start is counted from the start of Python: with a camera until the first picture, on the CPU until the simulation can step, for Isaac Sim until "app ready".

</details>

More scenes, the machine and the method are in [What ARS needs](docs/requirements.md).

## Quick start

Requires Linux or Windows on x86-64, `git`, [uv](https://docs.astral.sh/uv/) on the `PATH`, and any Python 3.10 or newer to start the build, which downloads its own Python 3.12. Physics runs on the CPU or on an NVIDIA GPU; rendering with Nyx or OVRTX needs an NVIDIA GPU.

```bash
git clone --recurse-submodules https://github.com/YangS03/AgenticBehaviorCloning.git ars && cd ars   # Windows: git clone -c core.longpaths=true ...
export ARS_ARTIFACT_ROOT="$HOME/ars-artifacts"                # Linux: directory for environments and caches
python3 tools/env/provision_env.py build                      # build the main environment
./tools/scripts_linux/setup-devvenv.sh                        # create the checkout dev-venv
./tools/scripts_linux/ars.sh dev doctor                       # check the environment
./tools/scripts_linux/editor.sh tests/fixtures/drop.json --device cuda:0 --port 8090   # open the editor
```

The clone downloads about 1 GB. [SETUP.md](SETUP.md) is the full installation guide for Linux and Windows.

### Environment and launch

The main environment holds the dependencies, and the scripts in [tools](tools/README.md) run the code of your checkout in it. In the docs, read `ars <subcommand>` as `./tools/scripts_linux/ars.sh <subcommand>`, or `.\tools\scripts_win\Invoke-Ars.ps1 <subcommand>` on Windows. Set `ARS_AGENT_TERMINAL=1` to open the agent panel in the editor.

### CLI overview

`ars --help` lists all subcommands. The [command line README](src/ars/front/cli/README.md#subcommands) says what each one is for and where it is documented.

### Dependency versions

| Python | newton | warp-lang | mujoco | mujoco-warp | superdex-physics | pyuipc | rsl-rl-lib |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 3.12 | 1.9.0rc1 | 1.19.0+cu12 | 4.1.0 | 4.1.0 | 1.0.0 | 0.0.30 | 2.3.3 |

The full lists are in [tools/env](tools/env).

## Documentation

| Topic | Where |
|---|---|
| Installation and checks | [SETUP.md](SETUP.md) |
| Start times, RAM and GPU memory | [What ARS needs](docs/requirements.md) |
| All documents, and which feature is where | [Docs map](docs/README.md) |
| Example scenes by category | [Examples](examples/README.md) |
| Architecture and package layers | [Architecture](docs/architecture/README.md), [layers](docs/architecture/layers.md) |
| Reconstruction, sealing, teacher/student | [Agent workflows](docs/architecture/agent-workflows/README.md) |
| Physics backends, coupling and effects | [Physics](src/ars/world/physics/README.md) |
| Renderers, cameras and LiDAR | [Rendering](src/ars/world/render/README.md) |
| Robot packs, composition, inverse kinematics | [Robots](src/ars/world/robots/README.md), [robot catalog](docs/robots/CATALOG.md) |
| Importing objects | [Assets](src/ars/world/assets/README.md) |
| Library of 8,488 objects for simulation (separate download) | [Assets_3d on Hugging Face](https://huggingface.co/datasets/ShuaiYang03/Assets_3d), [setup](SETUP.md#object-asset-library) |
| Tasks and success conditions | [Tasks](src/ars/base/tasks/README.md) |
| Evaluation, reinforcement learning | [Evaluation](src/ars/app/evaluation/README.md), [learning](src/ars/app/learning/README.md) |
| Editor and agent panel | [Editor](src/ars/front/editor/README.md), [agent panel](src/ars/front/agent_terminal/README.md) |
| Capability tree and knowledge tree | [Knowledge](src/ars/agent_workflows_verified/knowledge/README.md) |
| Project files `.arsrecon`, `.arsscene`, `.arsexec` | [Project files](src/ars/base/project/README.md) |
| Physics tests and their limits | [Physics acceptance](docs/testing/physics-acceptance.md), [known gaps](docs/known-gaps.md) |

## License

This project is for academic research and is not used commercially.

Our own code is under the MIT license ([LICENSE](LICENSE)). Third-party models and assets keep their own licences, and some of them do not allow commercial use: anyone who uses this repository must follow the licence of each asset, listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). The objects of the separate library [Assets_3d](https://huggingface.co/datasets/ShuaiYang03/Assets_3d) also keep the licence of their source; 23 of them do not allow commercial use.
