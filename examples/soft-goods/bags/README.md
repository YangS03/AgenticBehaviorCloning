# Carry a film bag

![A drawstring bag lifted by its cord](images/rgb.jpg)

A fork lifts a plastic bag with three parcels by its handles or by its drawstring, carries it and puts it down. It needs CUDA, `pyuipc` and Nyx.

```sh
../venv-ars/bin/python examples/soft-goods/bags/run.py "$ARS_ARTIFACT_ROOT/handles" loops "$ARS_CACHE_ROOT" --video --closeup
../venv-ars/bin/python examples/soft-goods/bags/run.py "$ARS_ARTIFACT_ROOT/cord" drawstring "$ARS_CACHE_ROOT" --video --closeup
```

Use a new directory for each run. The output is `scene.json`, `trace.json`, `poses.npz` and the videos.

## Scene

Put this block in `scene.json` as `cloth_uipc` (solver `mujoco`), or use the agent tool `ars_scene_set_deformables` with `backend=uipc`.

```json
{
  "cloths": [{"kind":"bag","name":"bag","position":[0,0,0.003],"film":"nylon","handles":"drawstring","radius":0.115,"height":0.22,"feed_friction":0.0005}],
  "cargo": [{"name":"parcel","position":[0,0,0.156],"half_extents":[0.028,0.028,0.032],"radius":0.008,"mass":0.21,"color":[1,0.35,0.05]}],
  "colliders": [{"body":"picker/fork","friction":0.25}],
  "d_hat":0.00022, "cloth_friction":0.02, "tolerance":"tight"
}
```

- Units are m and kg. `position` is the middle of the bottom seal. Each flat panel is π × `radius` wide.
- `film` is `ldpe` (16 µm), `produce` (12 µm) or `nylon` (65 µm).
- `handles` is `loops` or `drawstring`. The cord runs in a hem channel with one slit at +X; `feed_friction` is its friction there.
- Cargo consists of rounded boxes. Place it below the fork and clear of the walls, and let it settle before you lift.

## Measurements

Use `inside(name, items)`, `closed(name, width)` and `carry(name, items, lift, destination)` from `ars.world.assets.shapes.bags` as goals. `cloth_uipc.bags[name]` reports the cargo inside, the clear width of the mouth, the seal position and the lowest point of the film.

## Limits

- The bag does not tear and has no load limit. Creases are not permanent.
- An empty bag can slip off the fork.
- A tightly gathered bag may not open again after the cord goes slack.
- To carry by the neck, use two friction pads instead of the fork.
- A small mouth width does not mean that the bag is sealed.
- Fast moves swing the bag. In your goal, limit the bag position as well as the cargo.
