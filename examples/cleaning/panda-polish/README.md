# Panda polishes a metal panel

![Panda polishing a metal panel with a pad](images/rgb.jpg)

A Panda presses a polishing pad on a dull metal panel with 2 N and moves it back and forth. The panel becomes shiny and more slippery.

```sh
../venv-ars/bin/python examples/cleaning/panda-polish/polish.py --cache <cache> [--device cuda:0] [--samples polish-samples.npz]
ars video polish-samples.npz --scene examples/cleaning/panda-polish/scene.json --camera work_surface
```

The run takes about a minute on the CPU and prints the polished fraction, the mean gloss, the area above two gloss levels and the friction. At the end 99.7% of the area has a gloss of at least 0.8, and the friction has dropped from 0.55 to 0.30. The Goal in [task.json](task.json) (`surface_polished`) asks for 90% of the area.

- `polisher` is the pad: `rate` 40, `min_load` 0.2 N, `reference_load` 2 N.
- `polish` gives the look before and after: roughness 0.75 to 0.08, metallic 0.85 to 1.
- `surface_materials` gives the panel its metal friction.

Render with Nyx; OVRTX does not draw the changing surface.
