# ars.world.assets.library

The asset library: installs the public library, reads records, copies files into a scene and searches the index. The package imports only `ars.base`.

| Module | Content | How to use it |
|---|---|---|
| [install](install.py) | Installs the public library from Hugging Face | `ars assets library install` |
| [records](records.py) | Reads a library record and copies its files | `library` spec of the agent |
| [retrieve](retrieve.py) | Searches the index | `python -m ars.world.assets.library.retrieve` |

Overview and search guide are in [world/assets](../README.md#asset-library-retrieval).

## Asset library

The `library` spec works in the agent tools only; `ars assets pack` does not accept it. Fields: `id` (the `asset_id` of a search hit) and the optional `scale` and `format`.

- **Install:** `ars assets library install --source <name,name> [--to <dir>]` downloads archives of [Assets_3d](https://huggingface.co/datasets/ShuaiYang03/Assets_3d) (no login), checks them against `SHA256SUMS`, unpacks them, writes `catalogue/index.json` with absolute paths and sets `asset_library`.
  - Without `--source` it takes `simready`, `usdcraft` and `artvip`, shows the sizes and asks first; `--yes` skips the question. `geniesim` and `robowild` contain assets without commercial use and must be named.
  - Run it again to continue after an interruption or to add a source. If `asset_library` already points to another place, it stops unless you give `--replace-setting`.
- **Copy:** records with joints, and records with a known deviation of their collision shape, use their MJCF pack; the others use the GLB. scale applies to GLB only. Files are copied to `.agent/library/<name>/` and then follow the normal `import` or `mjcf` path. Mass, density and friction of the record go into the spec.
- **Record in the scene:** `asset_source` holds `library_id`, `library_path` (a label only; nothing reads it), `sha256` of the files, `format`, `license`, `attribution`, `source` and the `scale` of a GLB.
- **Location:** the JSON file named by `ARS_ASSET_LIBRARY`, else `asset_library` = `{index, root, host?, ssh?}` in `ars-env.json` of the environment, else `~/.ars/assets`.
- **Remote library:** with `host`, files are read over ssh into `<cache root>/asset-library/<host>/` and compared with the SHA-256 on the host. If the host cannot be reached, the result is `LIBRARY_UNREACHABLE` and the agent searches online instead.
