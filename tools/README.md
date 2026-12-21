# Tools

Short scripts that start common tasks, and tools for assets and environments. The start scripts only call the `ars` command line; use `--help` of the command for its parameters. You can always call `ars` directly instead.

## Linux scripts

They are in [scripts_linux](scripts_linux), share the options of [common.sh](scripts_linux/common.sh), and use the environment `../venv-<checkout name>` next to your checkout. If it does not exist, the first script creates it.

| Option of every script | Meaning |
|---|---|
| `--gpu N\|auto\|none` | GPU to use. `auto` takes the one with the most free memory; `none` runs on the CPU |
| `--cpus LIST\|all` | CPU cores; default `ARS_CPUS` |
| `--venv DIR` | Another environment |
| `--shared-kernel-cache` | Share compiled kernels between runs |
| `--detach LOG` | Run in the background; prints the process id and the command to stop it |
| `--dry-run` | Print the command only |

| Script | Task | Example |
|---|---|---|
| [setup-devvenv.sh](scripts_linux/setup-devvenv.sh) | Create the environment of a checkout | `setup-devvenv.sh ../worktree` |
| [ars.sh](scripts_linux/ars.sh) | Any `ars` command | `ars.sh dev doctor` |
| [editor.sh](scripts_linux/editor.sh) | Open a scene in the editor (port 18090) | `editor.sh tests/fixtures/drop.json --gpu auto` |
| [run-h2s.sh](scripts_linux/run-h2s.sh) | Turn a video of a person into a scene; checks the input first | `run-h2s.sh in/desk runs/desk-1 --effort medium --gpu auto` |
| [run-recon.sh](scripts_linux/run-recon.sh) | Run the reconstruction pipeline. The same `RUN_DIR` continues a run | `run-recon.sh in/jar runs/jar-1 --gpu 2` |
| [run-teacher-student.sh](scripts_linux/run-teacher-student.sh) | Record episodes with a teacher and a student agent | `run-teacher-student.sh runs/jar-1/seal/<id>/scene.arsscene runs/jar-1/seal/<id>/task.json runs/jar-ts-1 --roles teacher+student --episodes 4` |
| [run-replay.sh](scripts_linux/run-replay.sh) | Replay a run or a reference recording | `run-replay.sh exec runs/jar-1 --strict` |
| [run-seal.sh](scripts_linux/run-seal.sh) | Seal a scene again, or render the final video | `run-seal.sh reseal in/jar runs/jar-1 --stages recon,seal` |
| [run-train.sh](scripts_linux/run-train.sh) | Train a policy | `run-train.sh out/task.json --spec examples/playground/sgs-gear/rl/rl-spec.json --reset-set merged/reset_set.json --seed 0 --gpu auto` |
| [prewarm.sh](scripts_linux/prewarm.sh) | Compile the GPU kernels in advance | `prewarm.sh --force --gpu auto` |

To use the editor on a remote machine, forward the port: `ssh -L 18090:127.0.0.1:18090 <host>`.

## Windows scripts

They are in [scripts_win](scripts_win) and work with Windows PowerShell 5.1. Their shared helpers are [ArsScript.ps1](scripts_win/ArsScript.ps1), [ArtifactRoot.ps1](scripts_win/ArtifactRoot.ps1) and [BuildMode.ps1](scripts_win/BuildMode.ps1). `-DryRun` prints the command only. Start tasks with an agent from a desktop session; from an ssh session the sandbox of the agent fails.

| Script | Task | Example |
|---|---|---|
| [New-DevVenv.ps1](scripts_win/New-DevVenv.ps1) | Create the environment of a checkout | `.\tools\scripts_win\New-DevVenv.ps1 -Checkout ..\work\wt` |
| [Invoke-Ars.ps1](scripts_win/Invoke-Ars.ps1) | Any `ars` command | `.\tools\scripts_win\Invoke-Ars.ps1 dev doctor` |
| [Start-Editor.ps1](scripts_win/Start-Editor.ps1) | Open a scene in the editor (port 8090) | `.\tools\scripts_win\Start-Editor.ps1 -Scene tests/fixtures/drop.json -Device cpu` |
| [Start-H2sRun.ps1](scripts_win/Start-H2sRun.ps1) | Turn a video of a person into a scene | `.\tools\scripts_win\Start-H2sRun.ps1 -InputDir .\runs\in\desk -RunDir .\runs\desk-1 -Effort medium` |
| [Start-ReconRun.ps1](scripts_win/Start-ReconRun.ps1) | Run the reconstruction pipeline | `.\tools\scripts_win\Start-ReconRun.ps1 -InputDir .\runs\in\jar -RunDir .\runs\jar-1` |
| [Start-TeacherStudent.ps1](scripts_win/Start-TeacherStudent.ps1) | Record episodes with a teacher and a student agent | `.\tools\scripts_win\Start-TeacherStudent.ps1 -Scene .\runs\jar-1\scene.arsscene -Task .\runs\jar-1\task.json -Out .\runs\jar-ts-1 -Roles teacher` |
| [Invoke-Replay.ps1](scripts_win/Invoke-Replay.ps1) | Replay a run or a reference recording | `.\tools\scripts_win\Invoke-Replay.ps1 -RunDir .\runs\jar-1 -Strict` |
| [Invoke-Seal.ps1](scripts_win/Invoke-Seal.ps1) | Seal a scene, or render the final video | `.\tools\scripts_win\Invoke-Seal.ps1 -Recon .\runs\jar-1\recon -Commit HEAD` |
| [Start-Training.ps1](scripts_win/Start-Training.ps1) | Train a policy | `.\tools\scripts_win\Start-Training.ps1 -Task .\runs\gear\task.json -Spec spec.json -ResetSet reset_set.json` |
| [Invoke-Prewarm.ps1](scripts_win/Invoke-Prewarm.ps1) | Compile the GPU kernels in advance | `.\tools\scripts_win\Invoke-Prewarm.ps1 --force` |

## OVRTX

OVRTX is a ray tracer by NVIDIA with its own licence. It lives in a sidecar environment, `<artifact root>/envs/ovrtx-exp`, so that it cannot change the main one. ARS finds it there by itself.

1. Create the environment with the same Python version as the main environment and run `pip install ovrtx ovstage usd-core` in it. See [SETUP.md](../SETUP.md#44-optional-parts) for the versions.
2. Use NVIDIA driver 581.42 or newer. Older drivers can run only `ovrtx_fast`.
3. Run `ars dev prewarm --ovrtx` once. The first compilation takes from a few minutes to an hour.

`ARS_OVRTX_SIDECAR` names another location. `ARS_RENDER_OVRTX=0` or `ARS_RENDERER_PREFERENCE=nyx` switches OVRTX off.

## Other directories

| Directory | Content |
|---|---|
| [launch](launch/README.md) | Snapshot start used by the Windows scripts |
| [env](env) | Lock files and `provision_env.py`, which builds the main environment |
| [assets](assets/README.md) | Convex decomposition of meshes, light data of environment maps |
| [asset_library](asset_library/README.md) | Collect, process and search assets |
| [robots](robots) | Conversion and checks of robot packs |
| [learning](learning) | Conversion of older RL files |

If you add a start script, add a row here and extend `tests/unit/test_launch_scripts.py`. Never write keys into a script.
