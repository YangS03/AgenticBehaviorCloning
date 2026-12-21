# Snapshot launcher

`ars_runtime.py` starts ARS from a copy of your current source. The Windows scripts in [scripts_win](../scripts_win) use it. Because a running process keeps its own copy, you can edit the source, or let agents edit it, while ARS runs. The next start uses the new source, including uncommitted files.

```powershell
<python> -I -B tools\launch\ars_runtime.py prepare --repo <checkout> --cache-root <cache> `
    --role server=<python> --role worker=<python> `
    [--extra-path worker=<dir>] [--require worker=warp,newton] [--optional worker=<module>] `
    [--record <file.json>] [--keep 5] [--max-age-days 7]
```

- `<python>` is the interpreter of an environment with the dependencies of ARS, version 3.12 or newer. An ARS installed there is ignored.
- `--cache-root` and `--record` must be outside the checkout.
- `--require` lists modules that must be importable. `--optional` lists modules that are only reported if they are missing.
- The output is one line of JSON (`ars.launch-runtime.v1`). `roles.<role>.python` is the interpreter to start.

## What it does

1. Copies `src/ars` and `LICENSE` into `<cache>/sources/<hash>/`. The hash comes from the content, so an unchanged source is not copied again.
2. Creates a small venv for each role in `<cache>/runtimes/`. It contains only paths: the copy of ARS and the packages of the given interpreter.
3. Checks that the right ARS is imported before the venv is used.
4. After a new copy, deletes copies that are not among the last `--keep` and were not used for `--max-age-days`. On Windows, copies that are still running are kept.

| Exit code | Meaning |
|---|---|
| 0 | Success |
| 1 | Wrong arguments |
| 2 | The copy or the new venv failed its check |
| 3 | Problem with the interpreter or its packages |

An error never falls back to an older ARS.

## Where outputs go

The artifact root is the directory for runs, caches and environments. ARS takes the first of these: `-ArtifactRoot` or `--artifact-root`, the variable `ARS_ARTIFACT_ROOT`, the untracked file `artifact-root.local.json` in this directory, `artifact-root.json`. If none of them is valid, the start fails and says how to set it.

Compiled kernels are stored in the cache of each run. With `ARS_SHARED_KERNEL_CACHE=1`, or `-SharedKernelCache` in the scripts, all runs share `<artifact root>/kernel-cache` (or `ARS_KERNEL_CACHE_ROOT`), with one directory for each version of Warp and Newton.
