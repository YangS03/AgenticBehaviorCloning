# Thin part pinch

![A dexterous hand pinching a thin card](images/rgb.jpg)

A robot hand picks up a thin part (card, coin or washer) from a table.

```sh
../venv-ars/bin/python examples/mechanics/thin-pinch/scene.py leap-hand-right card 6 edge
../venv-ars/bin/python examples/mechanics/thin-pinch/scene.py wonik-allegro-right coin 6 open
```

The arguments are the hand pack, the part, its thickness in mm and the support: `edge` (table edge), `wall`, `open` or `baseline` (plain thumb and index grasp). `--clip pinch.mp4` films a successful case of 3 or 6 mm.

## Authoring

1. Call `extract_object_geometry` on a free part and `introspect_hand` on a standalone hand.
2. Describe the table with `ThinSupport.from_scene(model, data, obj, 'desk', wall='rail')`, or directly with `ThinSupport(direction=(1,0), edge_m=.024, friction=.3)`. Distances run from the origin of the part.
3. `synthesize_thin_pinch(model, hand, obj, support)` yields `(plan, world, measurements)`. A plan holds the palm rotation, the fingers and the timed targets.
4. `PinchRun(model, world, plan)` replays a plan with `step()`, `checkpoint()`, `restore(snapshot)` and `execute()`.

A plan succeeds when the part rises more than 55 mm and both fingers stay loaded for at least 90% of a hold of 280 ms.

## Limits

- The search moves a free hand without an arm, over a simple table without clutter. Check the result in the full scene.
- Parts must lie level and centred. The hand needs collision pads on its fingertips.
- On an open table, a round fingertip slides over a low rim. A 12 mm pad needs friction above 1.13 for a 3 mm part, but only 0.58 for 6 mm. Use a table edge for thinner parts.
- A wall is only an obstacle; the hand cannot pivot the part against it.
