# What ARS needs

Start time, RAM, GPU memory and the smallest machines ARS was tested on. Everything here was measured with [footprint.py](../tools/dev/footprint.py), which you can [run yourself](#measure-your-own-machine). [SETUP.md](../SETUP.md#1-requirements) lists the operating systems, the drivers and the disk space.

## How it was measured

**Machine**: a laptop with a Core i9-14900HX, 16 GB of RAM and an RTX 5070 Laptop GPU with 8 GB; Ubuntu 24.04, NVIDIA driver 595.112. ARS could use 24 of the 32 CPU threads. The machine was otherwise idle.

**Scenes**

| Name | Content |
|---|---|
| smallest | the ground and one box |
| Panda | a Franka Panda at a table with four boxes |
| pour | the benchmark task [pour](../examples/benchmark/kitchen/pour/task.json): liquid, two cameras |

The first two run 60 control steps per second with 8 physics substeps each, and have one 1280x720 camera when a camera is named.

**Values**

- **Start** counts from just before `import ars` in a Python that is already running. Without a camera it ends when `reset()` has returned and the environment is ready to step. With a camera it ends when the first picture is there.
- **First** start: all caches are empty, so ARS compiles its physics kernels and the driver its shaders. The files of the installation may already be in memory.
- **Later** start: the same script again, in a new process. This needs no setting; ARS keeps the compiled kernels in its cache directory.
- **RAM** is the highest total of all processes of the run; memory they share counts once. **GPU memory** is the highest value that `nvidia-smi` reports for them. 1 GB is 1024 MB.
- Later starts are the median of three. First starts are the median of three for the smallest scene (two runs with OVRTX) and one run for the others.

## From Python

| Scene | Physics | Camera | Later start | First start | RAM, later | RAM, first | GPU memory |
|---|---|---|---|---|---|---|---|
| smallest | CPU | none | 2.3 s | 7.1 s | 0.5 GB | 0.5 GB | none |
| smallest | GPU | fast camera (`newton_warp`) | 3.6 s | 18.3 s | 1.1 GB | 2.6 GB | 0.3 GB |
| smallest | GPU | `nyx_fast` | 4.5 s | 23.1 s | 1.9 GB | 2.6 GB | 0.7 GB |
| smallest | GPU | `ovrtx_fast` | 6.0 s | [250 s](#ovrtx-on-a-machine-with-16-gb-of-ram) | 5.4 GB | 9.9 GB | 2.0 GB |
| Panda | CPU | none | 3.9 s | 9.2 s | 0.8 GB | 0.9 GB | none |
| Panda | CPU | fast camera, on the CPU | 4.3 s | 11.8 s | 0.8 GB | 1.0 GB | none |
| Panda | GPU | none | 5.5 s | 46 s | 1.4 GB | 4.1 GB | 0.5 GB |
| Panda | GPU | fast camera | 5.7 s | 48 s | 1.4 GB | 4.1 GB | 0.5 GB |
| Panda | GPU | `nyx_fast` | 6.9 s | 54 s | 2.2 GB | 4.0 GB | 0.9 GB |
| pour | GPU | `nyx_reference`, two cameras | 12 s | 126 s | 2.6 GB | 4.6 GB | 1.2 GB |

The GPU memory is that of the first start, which is up to 0.3 GB higher than later when kernels are compiled.

While running:

| Scene | Camera | Speed of the physics alone | Time for one picture of every camera |
|---|---|---|---|
| Panda, CPU | fast camera, on the CPU | 4.7 times real time | 266 ms |
| Panda, GPU | fast camera | 4.0 times real time | 14 ms |
| Panda, GPU | `nyx_fast` | 4.0 times real time | 43 ms |
| smallest, GPU | `ovrtx_fast` | 6.2 times real time | 154 ms |
| pour, GPU | `nyx_reference`, two cameras | 0.36 times real time | 980 ms |

The time for a picture includes its PNG encoding and the way through the Python API. One world runs no faster on the GPU than on the CPU; the GPU pays off with many worlds. 1,024 copies of the Panda scene in one process make 136,000 world steps per second and need 0.8 GB of RAM (1.5 GB on the first start) and 1.5 GB of GPU memory.

## Editor

From the command until the browser page has the first 1280x720 picture. RAM and GPU memory are those of the ARS processes, without the browser.

| Scene | Physics | Pictures | Later start | First start | RAM, later | RAM, first | GPU memory |
|---|---|---|---|---|---|---|---|
| smallest | CPU | fast camera | 2.9 s | 10 s | 0.8 GB | 0.8 GB | none |
| smallest | GPU | `nyx_fast` | 4.6 s | 23 s | 2.0 GB | 2.7 GB | 0.6 GB |
| Panda | CPU | fast camera | 4.6 s | 12 s | 1.1 GB | 1.2 GB | none |
| Panda | GPU | `nyx_fast` | 6.7 s | 53 s | 2.4 GB | 4.1 GB | 0.7 GB |

## Why the first start takes longer

ARS compiles on the first start. For the Panda scene with `nyx_fast` it takes 54 s instead of 6.9 s: the physics kernels for the GPU take about 40 s of the difference and the shaders of Nyx about 6 s. One collision kernel alone takes 22 s, and the others finish beside it.

On Linux, ARS compiles GPU kernels in up to eight processes at the same time. It uses fewer when little RAM is free, and none below about 5.5 GB of free RAM or 6 GB of free GPU memory. Then, and on Windows, it compiles one after the other, which takes longer and needs less RAM.

A later start compiles nothing. For the smallest scene with `nyx_fast` it spends its 4.5 s on imports and starting the worker process (1.4 s), building and preparing the scene (2.1 s) and the first picture (1.0 s).

### Compile ahead of time

```bash
./tools/scripts_linux/prewarm.sh
export ARS_SHARED_KERNEL_CACHE=1
```

This compiles the kernels of common scenes into one cache that all runs share when the variable is set. It took 2 minutes, 4.2 GB of RAM and 0.2 GB of disk. The first start of a scene after it:

| Scene | Physics, camera | Without | After prewarm | Later |
|---|---|---|---|---|
| Panda | CPU, none | 9.2 s | 7.0 s | 3.9 s |
| Panda | GPU, fast camera | 48 s | 9.2 s | 5.7 s |
| Panda | GPU, `nyx_fast` | 54 s | 16 s | 6.9 s |
| pour | GPU, `nyx_reference` | 126 s | 86 s | 12 s |

Some kernels depend on the size and the shapes of the scene, so a scene with other parts, such as pour, still compiles those. `prewarm.sh --ovrtx` also compiles the shaders of OVRTX.

## Smallest machines tested

| Setup | What ran |
|---|---|
| no GPU used, RAM limited to 4 GB | Panda scene: physics, fast camera and editor, all on the CPU. Peak 1.2 GB. |
| GPU, RAM limited to 8 GB | Panda scene with the fast camera and with `nyx_fast`, the editor with `nyx_fast`, and pour. Peak 4.0 GB; about as fast as without the limit. |
| the laptop above: 16 GB of RAM, RTX 5070 Laptop with 8 GB | everything on this page, [OVRTX](#ovrtx-on-a-machine-with-16-gb-of-ram) included |
| Windows 10 laptop: Core i7-11800H, 32 GB of RAM, RTX 3060 Laptop with 6 GB | physics on the CPU and the GPU, fast camera, `nyx_fast`, editor, pour; OVRTX was not tried. A later start of the Panda scene took 10 s on the CPU, 14 s with the fast camera and 26 s with `nyx_fast` (measured with a slightly older version of ARS). |

The first two rows are the laptop above with a memory limit for ARS, not machines with that much memory: the operating system and your other programs need RAM too. For work with cameras we suggest 16 GB, and 32 GB if you use OVRTX beside other large programs.

ARS may run on less; we state only what was tried.

### OVRTX on a machine with 16 GB of RAM

OVRTX compiles its shaders when it draws for the first time. That needs far more RAM than anything after it. If less than 24 GB of memory is free, ARS lets OVRTX compile on 4 threads instead of many: this takes longer and needs less memory.

- On the laptop with 16 GB, the first picture came after about 4 minutes, with a peak of 10 GB. We did this twice, each time from an empty cache, with 13 GB free before the start.
- Without the limit of 4 threads the same start did not fit: it used 12 GB after two minutes and was still growing when we stopped it.
- Later starts take 6 s and 5.4 GB.

If memory runs out on your machine, close other programs and start again: OVRTX keeps the shaders it has finished. Or use `nyx_fast`: `ARS_RENDERER_PREFERENCE=nyx` makes it the automatic choice.

## Next to Isaac Sim

We did not install or run Isaac Sim. These are NVIDIA's own values for version 6.3.0, from its pages on [start-up time](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/reference_material/benchmarks.html) and [system requirements](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/installation/requirements.html).

| Isaac Sim 6.3.0 | Later start | First start ("uncached") |
|---|---|---|
| from standalone Python: from initialising `SimulationApp` to "app ready" | 4.43 s | 263 s |
| from the application launcher to "app ready" | 6.31 s | 31.5 s |

| Isaac Sim 6.3.0 | Minimum | Recommended ("good") |
|---|---|---|
| CPU | Core i7 (7th generation) or Ryzen 5, 4 cores | Core i7 (9th generation) or Ryzen 7, 8 cores |
| RAM | 32 GB | 64 GB |
| GPU | RTX 4080, 16 GB | RTX 5080, 16 GB |
| Storage | 50 GB SSD | 500 GB SSD |

The start-up times are from a Core i9-14900K with 32 GB of RAM.

These values and ours do not measure the same thing:

- NVIDIA's time ends at "app ready", and the page names no scene. Ours includes a scene and, where a camera is named, the first picture.
- The machines differ.
- NVIDIA's memory values are a requirement; ours are measured use, and a machine needs more than that.
- Isaac Sim brings the full RTX renderer and the Omniverse applications. ARS starts much less. The row with `ovrtx_fast` is the closest one, because OVRTX is an RTX renderer by NVIDIA too.

## Measure your own machine

Linux only, on a machine that does nothing else. Choose a directory outside the repository:

```bash
../venv-ars/bin/python tools/dev/footprint.py run --work "$HOME/ars-footprint" --cold 3 --warm 3 --case box-cpu --case box-newton_warp --case box-nyx_fast
../venv-ars/bin/python tools/dev/footprint.py run --work "$HOME/ars-footprint" --cold 1 --warm 3 --prewarmed 1 --case physics-cpu --case camera-newton_warp --case camera-nyx_fast --case pour
../venv-ars/bin/python tools/dev/footprint.py run --work "$HOME/ars-footprint" --cold 1 --warm 3 --case physics-cuda --case camera-newton_warp-cpu --case worlds-1024 --case editor-box-cpu --case editor-box-nyx_fast --case editor-cpu --case editor-nyx_fast
../venv-ars/bin/python tools/dev/footprint.py table "$HOME/ars-footprint/results.jsonl"
```

`box-ovrtx_fast` and `camera-ovrtx_fast` are the cases for OVRTX. `--help` explains every value. To see whether a case fits into less RAM, run it in a limited scope:

```bash
systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 ../venv-ars/bin/python tools/dev/footprint.py run --work "$HOME/ars-8gb" --cold 1 --warm 1 --case pour
```
