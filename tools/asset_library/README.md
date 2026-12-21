# Object asset library tools

These tools build the optional library of objects that the reconstruction agent searches: download models from public datasets, convert each one to an ARS object pack with collision geometry, check it, and write a searchable catalogue. [SETUP.md](../../SETUP.md#object-asset-library) explains how ARS finds the finished library. [SOURCES.md](SOURCES.md) lists the datasets, their sizes and their licences.

Start every tool through `run.py` with `python -I -B`; `run.py <tool> --help` shows the options. Blender 4.5 LTS is required for conversion. Put the USD packages in a separate environment and name it with `ARS_ASSET_VENV`.

## Build a library

```bash
# 1. Download. --dry-run only prints what would be fetched; --budget is a limit in bytes.
python -I -B tools/asset_library/run.py harvest usdcraft --limit 20 --root <raw> --budget 2000000000

# 2. Convert, check and add to the catalogue. Run it again with the same --state to resume.
python -I -B tools/asset_library/run.py batch usdcraft --source-root <raw> \
  --state <work>/state.json --blender <blender> --catalogue <library>/catalogue --workers 8 --gpus 0

# 3. Search.
python -I -B tools/asset_library/run.py retrieve search <library>/catalogue/index.json "mug 10 cm tall"
```

- `--sample 200` converts a sample that covers all sources and categories. `--later-rounds` retries assets that ran out of time or memory, with larger limits.
- To share the work between two machines, run `batch` with `--defer-registration` on the second one, copy its state file and its `derived` directories, and pass the state with `--completed-state` on the first.
- `ARS_ASSET_ROOT` is the default of `--source-root`. `ARS_ASSET_OVERFLOW_CACHE` names a second volume for extracted packages.

## What the checks require

| Check | Limit |
|---|---|
| Distance between collision geometry and visible surface | at most the larger of 5 mm and 2 % of the diagonal of the object's bounding box |
| Overlap of parts at rest | up to 1 mm is recorded, more rejects the asset |
| Appearance | the object is visible in Newton/Warp and in both Nyx modes |

`run.py refit --catalogue <dir> --out <new dir>` fits the collision geometry again with tighter limits. It writes a new version of the library and leaves the old one unchanged.

## Textures

- PNG (8 and 16 bit), JPEG and WebP textures are imported. PNG with 16 bits becomes 8 bits, and images are reduced to at most 2048 pixels per side.
- EXR images and KTX2/Basis textures are refused. If an optional texture cannot be read, the material keeps its plain colour factors and the record says so.
- A pack stores each texture once; parts share it. `run.py dedup_pngs` does this for older records.
- `run.py probe_formats <dir>` writes a test scene with all formats, and `run.py render_check <scene> --out <dir>` renders it with each renderer.
