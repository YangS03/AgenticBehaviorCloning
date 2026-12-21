# Task card from a human video

![Panda wiping a stain off a table, next to two blocks](images/rgb.jpg)

A human2sim agent turns a video into a task. In the video a person moves two bottles out of the way and then wipes the table. Moving the bottles only makes room, so the card does not score it. It becomes a condition instead: wipe the stain and keep both bottles upright.

```sh
../venv-ars/bin/python examples/cleaning/h2s-task-design/run.py --cache <cache> --samples <output>.npz
ars video <output>.npz --scene examples/cleaning/h2s-task-design/scene.json --camera table_view --height 360 --speed 5.5
```

- `card.json` is the task card: the text, two scored steps (pick up the sponge; at most a tenth of the stain left), the condition (both bottles tilted less than 15°), the difficulties and the reason for the change.
- `run.py` checks the card, builds the Goals from it, plays a scripted wipe and prints when each step was first met and whether it still holds at the end. A bottle that falls and is set up again counts as a failure.

The run takes about 40 s on the CPU and ends with `TSK-01 order: True`.
