# Stains on curved surfaces

![Panda wiping a stained cylinder with a sponge](images/rgb.jpg)

A Panda holds a sponge by friction and wipes a dot and a stripe on the side of a bottle, pressing with about 3 N.

```sh
../venv-ars/bin/python examples/cleaning/curved-stains/curved_stains.py --out <empty directory outside the checkout>
```

The run prints how much stain is left (from 1.0 to about 0.48 after one stroke) and writes `bottle.mp4` with the first and last frames. Pass `--third-party <directory>` if the MuJoCo Menagerie submodule is missing.

The images `bowl-flat` and `bowl-surface` compare the two ways to place a stain in a cup: sprayed from one side, or laid along the inner wall.

## Limits

- The cup collides as convex pieces. To wipe the inside of a concave object, route the contacts to its display mesh.
- With less than 3 GiB of free GPU memory the script does not render; it writes the commands to `run/render-todo.txt`.
