# Café table

![Flexiv arm with a sponge at a café table](images/rgb.jpg)

A Flexiv Rizon 4 with a Robotiq 2F-85 wipes coffee stains off a café table with a sponge, puts the sponge back and sets a fallen syrup bottle upright. The room follows the Poly Haven photo environment [`comfy_cafe`](https://polyhaven.com/a/comfy_cafe) (CC0).

```sh
../venv-ars/bin/python examples/cleaning/cafe-bar/run.py --device cpu --cache /tmp/ars-cache --samples /tmp/cafe.ars --metrics /tmp/cafe_metrics.json
../venv-ars/bin/python -m ars video /tmp/cafe.ars --scene examples/cleaning/cafe-bar/scene.json --appearance examples/cleaning/cafe-bar/appearance.json --renderer nyx_reference --camera hero_view --fps 30 --speed 3.0 --device cuda:0 --cache-root /tmp/ars-cache --out /tmp/cafe_bar_clean.mp4
```

The run covers 46 s of simulated time. It removes about 90% of the stain and leaves the bottle standing. The robot holds the sponge and the bottle by contact only.

The scene, meshes and textures are ready to use; `build.py` regenerates them. Render with Nyx, because OVRTX does not support stains.

## Assets

| Objects | Source | Licence |
|---|---|---|
| Syrup bottle, sponge, sponge dish, spoon, shakers, napkin, sugar packet | NVIDIA SimReady | CC BY 4.0 |
| Menu, espresso cup and saucer, coat rack | NVIDIA USDCraft | Apache-2.0 |
| Pillows ([`throw_pillows_01`](https://polyhaven.com/a/throw_pillows_01)), chair ([`dining_chair_02`](https://polyhaven.com/a/dining_chair_02)), plants ([`potted_plant_04`](https://polyhaven.com/a/potted_plant_04)) | Poly Haven | CC0 1.0 |
| Walls, booth, tables, lamps, shelves, frames, basket | Blender models in `model_blender.py` | this repository |

The textures derive from CC0 works:

| Texture | Source |
|---|---|
| `brick_alcove*` | [`whitewashed_brick`](https://polyhaven.com/a/whitewashed_brick), Charlotte Baglioni |
| `plaster_wall*` | [`painted_plaster_wall`](https://polyhaven.com/a/painted_plaster_wall), Amal Kumar |
| `booth_fabric*`, `velvet_*` | [`terlenka`](https://polyhaven.com/a/terlenka) and [`velour_velvet`](https://polyhaven.com/a/velour_velvet), colormass and Rico Cilliers |
| `green_runner*` | [`poly_wool_herringbone`](https://polyhaven.com/a/poly_wool_herringbone), colormass and Rico Cilliers |
| `walnut_*` | [`wood_table_worn`](https://polyhaven.com/a/wood_table_worn), Dimitrios Savva and Rico Cilliers |
| `oak_planks*` | [`oak_wood_planks`](https://polyhaven.com/a/oak_wood_planks), Dimitrios Savva |
| `painting_vintage.jpg` | Agnolo Bronzino, [*Portrait of a Woman*](https://clevelandart.org/art/1972.121), Cleveland Museum of Art |
| `print_floral_1.jpg` | Odilon Redon, [*Vase of Flowers*](https://clevelandart.org/art/1935.233), Cleveland Museum of Art |
| `print_floral_2.jpg` | Simon Verelst, [*Flowers in a Vase*](https://clevelandart.org/art/1982.246), Cleveland Museum of Art |
