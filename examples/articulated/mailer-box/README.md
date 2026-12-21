# Mailer box with plastic creases

![A closed brown mailer box and an open blue one](images/rgb.jpg)

Scripted pads fold two identical cardboard blanks (roll-end tuck-front, FEFCO 0427) into boxes and then let go. The brown box has plastic creases (`springyield`) and stays closed. The blue box has the same stiffness without yield and springs open.

```sh
../venv-ars/bin/python examples/articulated/mailer-box/run.py --out <directory outside the checkout> [--device cuda:0] [--render cuda:0]
```

The run lasts 19.6 s of simulated time and writes `report.json`; `--render` adds `mailer-box.mp4`. The plastic folds spring back by about 8° at most, and the lid gap stays below 3 mm.

## Model and parameters

| Quantity | Value |
|---|---|
| Inside size | 300 × 200 × 80 mm |
| Board | B flute, 2.83 mm, 393 g/m² (Garbowski et al. 2022, *Sensors* 22(13):4800) |
| Board-to-board friction | 0.38 (Kim et al. 2019) |
| Crease yield angle | 8° (`springyield="8"`) |
| Crease stiffness | 10.7 N·m/rad per metre of crease; yield moment 1.5 N·m/m |

The crease stiffness and yield angle are chosen, not measured. The scene uses MuJoCo's own solver defaults (pyramidal cone, `impratio` 1, 100 iterations) and 1 ms steps, because thin edge-to-edge contacts need them.

[mailer.py](mailer.py) holds the sizes, the pads and the fold timing. Run it to regenerate `rig/model.xml` after a change.

A tuck lock keeps the lid flat: two ears on the tuck slide into J-shaped slots and catch under a small ledge.

## Limits

- The panels are rigid. They fold only at the given creases and cannot bend, wrinkle or crush elsewhere.
- Without the lock the lid would rise by about 25 mm, because the lid crease springs back.
- Each pad touches only the panel it pushes. It can pass through the rest of the box.
- The base panel is fixed to the table.
