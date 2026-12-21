# Asset tools

Tools that prepare assets before you use them in a scene.

## Convex decomposition

MuJoCo treats every collision mesh as its convex hull. A tray, a cup or a pot with one hull is closed on top, and a ball would rest on its rim. `convex_decompose.py` splits the mesh into convex pieces with CoACD. The visual mesh does not change.

```bash
python tools/assets/convex_decompose.py --mesh cup.obj --out ../out/cup \
    [--name cup] [--threshold 0.03] [--max-hulls -1] [--seed 0] [--density 700] [--no-split]
```

It needs `coacd` and `trimesh`; the report also needs `rtree`.

| Output | Content |
|---|---|
| `<name>_<k>.obj` | Convex pieces in metres, in the frame of the input |
| `<name>.geoms.xml` | MJCF snippet with the meshes and collision geoms (group 3) |
| `<name>.report.json` | Number of pieces, volumes, overlap with the input, largest gap and largest overhang |

- Each closed part of the mesh is handled on its own, and a part that is already convex stays one piece. Open parts are split together. `--no-split` treats the mesh as one part.
- Neighbouring pieces are merged if this adds less than 2 % volume.
- The same input, options and seed give the same result.
- A smaller `--threshold` follows the shape more closely but gives more pieces and more contacts. With 0.03, a cup needs about 33 pieces and stays within 4 mm of the mesh.

From Python, use `ars.world.assets.collision.convex`.

## Light data of environment maps

`hdri_facts.py` computes the direction of the brightest spot and the brightness of each map in `content/environments/index.json`, and writes them back.

```bash
python tools/assets/hdri_facts.py [--check]    # --check compares only and returns 1 on a difference
```
