# Kitchen: pour and press

<img src="images/rgb.jpg" width="32%" alt="KUKA arm with Allegro hand pouring water in a kitchen"> <img src="images/rgb-wrist_d405.jpg" width="32%" alt="Colour view of the wrist D405 camera"> <img src="images/depth-wrist_d405.png" width="32%" alt="Depth image of the same camera">

A sunny kitchen with a KUKA iiwa 14 and a Wonik Allegro Right hand. One scene pours 120 mL of water, the other pours rice and presses dough.

```bash
../venv-ars/bin/python examples/fluids-granular/kitchen-pour/run.py --out /tmp/kitchen-pour-out --mode both --device cuda:0 --render --spp 32
```

`--mode` is `water`, `mpm` or `both`. `--render` adds Nyx stills and videos.

## Robot and scenes

- [composition.json](composition.json) joins arm and hand through the ISO 9409-1-50 adapter in `content/robots/adapters`.
- `scene.json`: PBF water flows from a jug into a bowl. All of it arrives.
- `scene_mpm.json`: 100 mL of rice falls into a bowl, and a stamp leaves an 11 mm print in 48 mL of dough (implicit MPM).

The two scenes are separate only for speed: MPM needs about five times as long per step as the water. Both can also share a scene, see [jet-on-dough](../jet-on-dough/README.md).

## Assets

`build_scene.py` generates the scenes; its textures are in `tex/`. The room follows Poly Haven [`blinds`](https://polyhaven.com/a/blinds) (CC0 1.0). All textures are CC0 1.0:

| Surface | Source |
|---|---|
| Counter, cabinets, trim | ambientCG [`WoodFloor051`](https://ambientcg.com/view?id=WoodFloor051), [`Wood092`](https://ambientcg.com/view?id=Wood092), [`Wood066`](https://ambientcg.com/view?id=Wood066) |
| Wall and floor tiles | ambientCG [`Tiles107`](https://ambientcg.com/view?id=Tiles107), [`Tiles142`](https://ambientcg.com/view?id=Tiles142) |
| Placemat, steel | ambientCG [`Fabric036`](https://ambientcg.com/view?id=Fabric036), [`Metal009`](https://ambientcg.com/view?id=Metal009) |
| Cutting board | Poly Haven [`oak_veneer_01`](https://polyhaven.com/a/oak_veneer_01) |
