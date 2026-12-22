# Install and check ARS

This page starts from nothing: get the code and the data, build the environment, check the installation. Run the commands in the repository root and replace every `<...>` with your own value. The [dependency table in README.md](README.md#dependency-versions) and the lock files in `tools/env/` hold the version numbers.

## 1. Requirements

### System and Python

- **Operating system**: x86-64 Linux with glibc 2.35 or newer (for example Ubuntu 22.04), or Windows 10/11. macOS and ARM are not supported.
- **Python**: ARS runs on its own CPython 3.12, which `provision_env.py build` downloads with [uv](https://docs.astral.sh/uv/). It does not use the system Python and does not change `PATH` or the registry. Any Python 3.10 or newer can start the build script.
- **Tools**: `git`, and `uv` on the `PATH` (or pass `--uv <path>`). The repository does not use Git LFS.
- **Network**: the build downloads from PyPI, `download.pytorch.org` and `github.com`; the optional OVRTX environment also from `pypi.nvidia.com`.

### What each feature needs

| Feature | Needs |
|---|---|
| CPU physics | No GPU. The environment is installed in full anyway; Warp prints `Warp CUDA error 100: no CUDA-capable device is detected`, which you can ignore. |
| CUDA physics | An NVIDIA GPU with a driver that supports CUDA 12 (R525 or newer). Small rigid scenes use little memory. |
| Nyx rendering | The same GPU with Vulkan ray tracing and CUDA interop. On Linux the driver must be 570 or newer. Nyx renders CUDA scenes only (a CPU scene returns `CUDA_REQUIRED`). |
| OVRTX rendering (optional) | Driver 581.42 or newer and at least 6 GB of GPU memory; NVIDIA lists an RTX 3070 as the minimum. With an older driver there is no OptiX denoiser, so only `ovrtx_fast` is useful. Below 12 GB, final videos use a smaller preset. |
| Building assets with Blender (optional) | Blender 4.5 LTS. Other versions are refused with `BLENDER_VERSION`. |
| Embedded agent (optional) | The Codex CLI with a Codex account or an OpenAI-compatible API, or the Antigravity CLI. |

### Disk space

| Item | Size |
|---|---|
| Repository | about 1.8 GB with its history, of which robot packs about 1 GB |
| Menagerie submodule (`--depth 1`) | about 2.1 GB |
| Main environment | about 10 GB |
| uv download cache | 10–12 GB in `<artifact root>/cache/uv`; you can delete it after the build. The build needs 16 GB of free space to start. |
| OVRTX environment | about 2.6 GB, plus about 0.5 GB for each shader cache slot |

Start times, RAM and GPU memory are in [What ARS needs](docs/requirements.md).

Reserve at least 30 GB. Kernel caches and run outputs grow with use and lie outside the repository.

## 2. Get the code

```bash
git clone https://github.com/YangS03/AgenticBehaviorCloning.git ars
cd ars
git submodule update --init --depth 1 third_party/mujoco_menagerie
```

On Windows the clone needs long paths: use the commands of [4.3](#43-windows).

The only submodule is `third_party/mujoco_menagerie`, pinned to one revision. The robot loader needs it as a clean Git checkout: copied files or local changes are refused.

Several checkouts can share one submodule. On Linux set `ARS_MENAGERIE_CO=<dir>`, where `<dir>/<pinned revision>` is a checkout of that revision; `setup-devvenv.sh` then links to it. On Windows use `New-DevVenv.ps1 -MenagerieFrom <dir>`.

## 3. Get the data

| Data | Used for | Where |
|---|---|---|
| Robot packs | every scene with a robot | in the repository: `content/robots/` ([catalog](docs/robots/CATALOG.md)) |
| Menagerie models | packs that point to upstream models | the submodule above |
| Example scenes, test fixtures | the checks on this page, the examples | in the repository: `examples/`, `tests/fixtures/`, `content/examples/` |
| HDR environments, materials | backgrounds and appearance | in the repository: `content/environments/`, `content/materials/` |
| Capability tree, knowledge tree | agent workflows | in the repository: `content/capabilities/`, `content/knowledge/` |
| Object asset library | objects the reconstruction agent can search | optional; install it from Hugging Face with `ars assets library install`, or build your own with [tools/asset_library](tools/asset_library/README.md), see below |
| Your videos, scans and recordings | input of `ars pipeline run` | your own directory, see below |
| NeDO weights | optional learned cloth solver (`vbd_backend: "nedo"`) | in the `newton-neural` package, research use only; set `ARS_NEDO_CHECKPOINT=<file>` |

All checks in section 5 work with the repository and the submodule alone. Some example build scripts (for example `examples/soft-goods/bedroom/build.py`) download CC0 assets from Poly Haven when you run them.

### Pinned files

A robot pack's `manifest.json` holds the SHA-256 of its model files. A scene pins the pack with `pack_sha256`, and a task pins its scene with `scene_sha256`. When you change one of these files on purpose, update the pin that refers to it.

### Object asset library

The library is optional. Without it the agent models the objects itself.

[Assets_3d](https://huggingface.co/datasets/ShuaiYang03/Assets_3d) on Hugging Face has 8,488 objects ready for MuJoCo, with colliders and materials, in one archive per source (23 GB in total, no login). Every object keeps the licence of its source. 23 objects do not allow commercial use: 21 in `geniesim.zip` and 2 in `robowild.zip`.

```bash
../venv-ars/bin/python -m ars assets library install --source artvip             # 0.07 GB, 13 objects with joints
../venv-ars/bin/python -m ars assets library install --source simready,usdcraft  # 23 GB
```

The command checks the SHA-256 of each archive, unpacks it, writes the index and sets `asset_library`. The objects go to `~/.ars/assets`; `--to <dir>` selects another place. `geniesim` and `robowild` are installed only if you name them. Options: [asset library](src/ars/world/assets/library/README.md).

A library is an index file plus a root directory. ARS looks for it in this order:

1. the JSON file named by `ARS_ASSET_LIBRARY`;
2. the key `asset_library` in `<main environment>/ars-env.json`;
3. `~/.ars/assets/catalogue/index.json` with the root `~/.ars/assets`.

```json
{"index": "<absolute path>/catalogue/index.json", "root": "<absolute path>/assets"}
```

If the library is on another machine, add `"host": "<host>"`: ARS copies files over ssh, read-only, and checks their SHA-256. `"ssh"` replaces the ssh command.

### Raw data

Keep raw recordings outside the repository. We suggest one directory per dataset:

```
<data store>/<dataset id>/
  raw/                 # original files, read-only
  SHA256SUMS           # SHA-256 of every file in raw/
  README.md            # source, licence, purpose
  derived/<what>/      # converted data or pipeline input
```

ARS commands take plain paths, for example `ars pipeline run --input <dir>`. To start from a human demonstration video, put it into the subdirectory `videos/` of an empty directory:

```bash
mkdir -p <dir>/videos && cp demo.mp4 <dir>/videos/
./tools/scripts_linux/ars.sh inputs template <dir>       # writes task.md and manifest.json
./tools/scripts_linux/ars.sh inputs check --h2s <dir>
```

Converters for DROID and LeRobot recordings are in [examples/converters/real2sim-inputs](examples/converters/real2sim-inputs/README.md).

### Paths and environment variables

| Setting | Purpose | Default |
|---|---|---|
| `ARS_ARTIFACT_ROOT` | root of environments, outputs and caches | `artifact_root` in `tools/launch/artifact-root.local.json`; on Windows else `%USERPROFILE%\.ars`. On Linux you must set one of the two. |
| `ARS_DATA_ROOT` | outputs of runs | `<artifact root>/data` |
| `ARS_CACHE_ROOT` | models, expanded scenes, library copies | `<artifact root>/cache` |
| `ARS_KERNEL_CACHE_ROOT` | shared Warp kernel cache | `<artifact root>/kernel-cache` |
| `ARS_OVRTX_CACHE_ROOT` | OVRTX shader cache | `ovrtx-cache` beside the kernel cache |
| `ARS_CATALOGUE_ROOT` | checkout that holds robot packs and content | the current checkout |
| `ARS_ASSET_LIBRARY` | asset library settings | see above |
| `ARS_OVRTX_SIDECAR` | OVRTX environment | `<artifact root>/envs/ovrtx-exp` |
| `ARS_BLENDER` | absolute path of Blender 4.5 LTS | key `blender` in `ars-env.json` |
| `ARS_FFMPEG` | ffmpeg, used by the LeRobot converter only | `ffmpeg` on the `PATH` |

Outputs and caches must lie outside the repository. Set the variables for your shell session, not for the whole machine.

## 4. Install

### 4.1 Main environment (Linux)

```bash
export ARS_ARTIFACT_ROOT=<directory outside the repository, for example $HOME/ars-artifacts>
python3 tools/env/provision_env.py build
```

To avoid setting the variable every time, write the path into a local file that Git ignores:

```bash
echo '{"artifact_root": "<artifact root>"}' > tools/launch/artifact-root.local.json
```

`build` installs Python 3.12, installs every package of `tools/env/main.linux.lock.txt` with hash checks, tests the imports and the CUDA devices, and creates `<artifact root>/envs/main`. It ends with a JSON report that contains `"status": "PASS"`. It takes about ten minutes on a fast connection and prints nothing until it is done. ARS itself is not installed into this environment.

Options: `--cache-dir <dir>` (uv cache), `--temp-dir <dir>`, `--find-links <dir>` (wheels you have already).

### 4.2 Dev-venv

Each checkout gets a small virtual environment that puts its own `src` in front of the main environment:

```bash
./tools/scripts_linux/setup-devvenv.sh
```

It creates `venv-<checkout name>` beside the checkout, so `../venv-ars` for the clone above. Then run the command line with

```bash
./tools/scripts_linux/ars.sh <subcommand> ...
```

or with `../venv-ars/bin/python -m ars`. There is no installed `ars` command: read `ars <subcommand>` in the documents as one of these. Where a document writes only `python`, use `../venv-ars/bin/python` as well. [tools/README.md](tools/README.md) lists the common options of the script, such as `--gpu N|auto|none`.

### 4.3 Windows

```powershell
git clone -c core.longpaths=true https://github.com/YangS03/AgenticBehaviorCloning.git ars
cd ars
git -c core.longpaths=true submodule update --init --depth 1 third_party/mujoco_menagerie
py -3 tools\env\provision_env.py build          # default artifact root %USERPROFILE%\.ars; or --artifact-root <dir>
.\tools\scripts_win\New-DevVenv.ps1
.\tools\scripts_win\Invoke-Ars.ps1 dev doctor
```

`Invoke-Ars.ps1` copies the checkout into the artifact root and runs it there; only unit tests need the dev-venv (`<venv>\Scripts\python.exe`). All other commands are the same as on Linux with `.\tools\scripts_win\Invoke-Ars.ps1` in place of `./tools/scripts_linux/ars.sh`.

### 4.4 Optional parts

**Nyx** is part of the main environment.

**OVRTX.** OVRTX, ovstage and usd-core live in a sidecar environment beside the main one, because the first two are proprietary NVIDIA packages. ARS finds it by itself.

```bash
PY=$(sed -n 's/^home = //p' "$ARS_ARTIFACT_ROOT/envs/main/pyvenv.cfg")/python3
"$PY" -m venv --without-pip "$ARS_ARTIFACT_ROOT/envs/ovrtx-exp"
uv pip install --python "$ARS_ARTIFACT_ROOT/envs/ovrtx-exp/bin/python" --no-deps \
  --index-url https://pypi.nvidia.com ovrtx==0.6.0.1791947691 ovstage==0.3.0.1791986420
uv pip install --python "$ARS_ARTIFACT_ROOT/envs/ovrtx-exp/bin/python" --no-deps usd-core==26.11
```

On Windows create `<artifact root>\envs\ovrtx-exp` with the same Python and install the same three packages. To switch OVRTX off, set `ARS_RENDER_OVRTX=0` or `ARS_RENDERER_PREFERENCE=nyx`.

**Blender.** Install Blender 4.5 LTS and set `ARS_BLENDER=<absolute path>`, or add `"blender": "<absolute path>"` to `<artifact root>/envs/main/ars-env.json`.

**ffmpeg.** ARS encodes videos with PyAV, so you do not need ffmpeg. Only the LeRobot converter uses it.

### 4.5 Compile kernels ahead of time

The first run on a device compiles Warp kernels, which takes about a minute. On Linux, a CUDA scene compiles them on several cores when at least 5.5 GiB of RAM and 6 GiB of GPU memory are free, and on one core otherwise. On Windows this is off by default. `ARS_KERNEL_HELPER=<n>` sets the largest number of compile processes; `0` turns it off.

You can compile in advance:

```bash
./tools/scripts_linux/prewarm.sh --gpu auto
./tools/scripts_linux/ars.sh --gpu auto dev prewarm --repo . --ovrtx   # shaders, if OVRTX is installed
```

Set `ARS_SHARED_KERNEL_CACHE=1` (or pass `--shared-kernel-cache`) so that later runs use this cache. Add your own scene with `--scene <scene.json> --device <device>`; after an upgrade add `--force`. The OVRTX shaders are compiled once per OVRTX and driver version, on the CPU. This takes several minutes, and on a busy machine it can take more than an hour.

### 4.6 Embedded agent

You need this for the agent workflows (`ars pipeline run`, `ars agent rollout`, `ars eval run`) and the agent panel of the editor. Physics, rendering, `ars eval <task>` and `ars eval run` with `--plumbing-only` or `--dry-run` work without it.

1. Install the Codex CLI as described in its documentation. If it is not on the `PATH`, set `ARS_AGENT_TERMINAL_CODEX=<absolute path>`.
2. Choose a backend:
   - **Account** (default): log in with your own Codex account.
   - **API**: write a connection file and name it in `ARS_CODEX_API`:

     ```json
     {"base_url": "<OpenAI-compatible address>", "wire_api": "responses", "key_file": "<absolute path of the key file>",
      "codex_home": "<optional: a separate CODEX_HOME>", "proxy": null, "account_fallback": false}
     ```

     Then select the backend: `ARS_AGENT_TERMINAL_CODEX_BACKEND=api` for the agent panel, `"codex_backend": "api"` in the pipeline configuration. Keep the key in `key_file` only, readable by you alone (`chmod 600`).
3. Start the editor with `ARS_AGENT_TERMINAL=1` to see the agent panel.

## 5. Check the installation

Run the checks from top to bottom. The times are for a first run on eight CPU cores with an empty kernel cache; later runs take seconds. `ars` stands for `./tools/scripts_linux/ars.sh`.

| # | Check | Command | Passes when | First run |
|---|---|---|---|---|
| 1 | Environment | `ars dev doctor` | `"status": "PASS"` | 1 s |
| 2 | Checkout | `ars dev check --repo .` | `"status": "PASS"`, `"issues": []` | 2 min |
| 3 | CPU physics | `ars --gpu none run tests/fixtures/drop.json --steps 100 --device cpu` | the JSON at the end has `"status": "COMPLETE"`; `artifact_path` holds `state.json` | 1 min |
| 4 | CUDA physics | `ars --gpu auto run tests/fixtures/drop.json --steps 100 --device cuda:0` | the same, with `diagnostics.device` `cuda:0` | 2 min |
| 5 | Nyx | `ars --gpu auto video --scene tests/fixtures/drop.json --renderer nyx_fast --out <dir>/still.mp4` | `"status": "PASS"` and a picture `still-overview-0.00s.png` with a chequered floor and a few boxes | 1 min |
| 6 | OVRTX | the same with `--renderer ovrtx_fast` | the same, with `"renderer": "ovrtx_fast"` | shader compilation, see 4.5 |
| 7 | Robot pack | `ars --gpu none robots check content/robots/arms/franka-panda/manifest.json` | `"passed": true` at the end | 9 s |
| 8 | Robot video | see below | `"passed": true` on the outermost level | 7 min with compiled kernels |
| 9 | Unit tests | see below | `OK` for each module | 10 s |

Check 8 lets a Panda arm hold its pose and records a video (`<dir>/hold/front-side.mp4`). Compile the kernels first (4.5), or it takes a few minutes longer:

```bash
./tools/scripts_linux/ars.sh --gpu auto robots playtest content/robots/arms/franka-panda/manifest.json --out <dir> --device cuda:0 --scenarios hold
```

Check 9:

```bash
export ARS_TEST_TMP=<directory outside the repository>
for m in test_docs_layout test_launch_scripts test_contracts; do
  ../venv-ars/bin/python -I -B -m unittest discover -s tests/unit -p "$m.py"
done
```

All unit tests, one process per file (about 2.5 hours in total; start several at once to save time):

```bash
for f in tests/unit/test_*.py; do
  ../venv-ars/bin/python -I -B -m unittest discover -s tests/unit -p "$(basename "$f")"
done
```

Always use the Python of `venv-ars` (4.2). The main environment does not contain this checkout, so tests that start `ars` fail there with `No module named ars`. Tests that need data or hardware you do not have are skipped, and `test_screw_common.py` only holds shared code (`NO TESTS RAN`).

Integration tests run full simulations, and some take many minutes. They need two more variables:

```bash
export ARS_CACHE_ROOT="$ARS_TEST_TMP/cache" ARS_TEST_DEVICE=cuda:0   # or cpu
../venv-ars/bin/python -I -B -m unittest discover -s tests/integration -p "test_clutch_unlock.py"
```

**Try the editor.** Run `./tools/scripts_linux/editor.sh tests/fixtures/drop.json --gpu auto` and open the printed address (port 18090 by default). For a remote machine, forward the port with `ssh -N -L 18090:127.0.0.1:18090 <user>@<host>`. The script prints the process id you need to stop it.

**Run a task.** `ars eval tests/fixtures/reach-task.json --actions tests/fixtures/reach-actions.json` replays recorded actions and prints `success`. `ars video --scene <scene or task> --actions <actions> --out <file.mp4>` does the same and writes a video; see the [command line README](src/ars/front/cli/README.md).

## 6. Troubleshooting

| Message | Cause and remedy |
|---|---|
| `Warp CUDA error 100: no CUDA-capable device is detected` | No visible NVIDIA GPU. Ignore it for CPU runs; otherwise check the driver with `nvidia-smi` and pass `--gpu N` or `--gpu auto`. |
| `--gpu N but nvidia-smi is not available`, `GPU N does not exist here; cards: ...` | No driver, or a wrong card number. |
| `CUDA_REQUIRED` | Nyx or OVRTX was asked to render a CPU scene. Use `--device cuda:0`; it is the default of `ars video` if the computer has a GPU. Without a GPU, the default is `cpu` and the renderer `auto` is `newton_warp`. |
| The first run waits at `Module ... load on device ...` | Warp compiles kernels. Wait, or compile ahead of time (4.5). |
| `ovrtx_reference` is grainy, or `driver ... < 581.42: no OptiX denoiser` | Upgrade the driver, or use `ovrtx_fast` or Nyx. |
| `OVRTX not installed on this host`, `OVRTX_UNAVAILABLE` | Install OVRTX (4.4) or set `ARS_OVRTX_SIDECAR`. |
| `OVRTX_VRAM_INSUFFICIENT`, `OVRTX needs 6 GB` | Too little GPU memory. Use Nyx. `ARS_OVRTX_MIN_VRAM_GB` changes the limit. |
| `NYX_UNAVAILABLE` | You run a Python without `gs_nyx` or `torch`. Use the dev-venv or `ars.sh`. |
| `source must be an explicit Git checkout/submodule`, or robot tests are skipped | The Menagerie submodule is missing: `git submodule update --init --depth 1 third_party/mujoco_menagerie`. |
| `source checkout has local changes; refusing an unpinned model` | Run `git status` in the submodule and restore it. |
| `source revision changed; construct a new project manager` | The submodule changed while ARS was running. Restart the process. |
| `robot manifest hash mismatch`, `task scene hash mismatch`, `robot definition hash mismatch` | A pinned file changed. Use the checkout that the scene was made with, or update `pack_sha256` or `scene_sha256` if you changed the file yourself. |
| `no ARS artifact root` | Set `ARS_ARTIFACT_ROOT` or write `tools/launch/artifact-root.local.json` (4.1). |
| `main environment missing` | Build it (4.1), or point `ARS_ARTIFACT_ROOT` to an existing one. |
| `ars dev check` warns `... was built from lock ...; rebuild` | The lock file of the checkout is newer than the environment. Run `provision_env.py build` again; the old environment is kept as `main.prev`. |
| `uv not found on PATH` | Install uv or pass `--uv <path>`. |
| `ffmpeg was not found` | Only for the LeRobot converter: set `ARS_FFMPEG`. |
| `BLENDER_MISSING`, `BLENDER_VERSION` | Install Blender 4.5 LTS and set `ARS_BLENDER` (4.4). |
| `no codex api connection` | The API backend is selected but `ARS_CODEX_API` is not set (4.6). |
| `codex is not on PATH; set ARS_AGENT_TERMINAL_CODEX` | See 4.6. |
| `RECORDING_AMBIGUOUS` | The directory given to `ars video` holds several recordings. Pass one `*-samples.npz` file. |

`ars dev doctor` prints `"agenticreal2sim": null` and `"worker_ready": false` in a dev-venv. This is normal: the ARS code comes from the checkout, not from an installed package.
