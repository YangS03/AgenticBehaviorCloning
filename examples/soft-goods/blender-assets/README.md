# Blender cushion

![A cushion modelled in Blender](images/rgb.jpg)

A cushion modelled in Blender and imported as a rigid object with a convex collision shape and a fabric texture. The [scene](scene.json) shows the result.

```sh
../../../../venv-ars/bin/python -m ars.world.assets.build.blender evidence/blender/cushion.py export
```

Run it in this directory. It writes a GLB to `export`. To add it to your own scene, export into `.agent/` of the scene workspace and add an object with `{"kind":"import","dir":"export","density":45}`.
