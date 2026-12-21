# Radish slicing

![A knife cutting a radish](images/rgb.jpg)

A knife slices a radish on a board. A seed sets the position and angle of the cuts. In the first cut the knife stops half way, lifts and cuts again.

Run in this directory.

```sh
../../../../../venv-ars/bin/python run.py --out <output> --cache <cache> --device cuda:0
ars video <output>/samples.npz --scene scene.json --appearance appearance.json --camera board --out <output>/radish.mp4
```

The radish is a rigid solid made from a closed surface, with a flat side on the board. Its material values are estimates.
