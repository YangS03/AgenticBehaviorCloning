# Embroidery in a hoop

![A needle with pink thread over an embroidery hoop](images/rgb.jpg)

Two simple hands sew a short running stitch in hooped linen: up to six passes of the needle, which changes hands after each pass. One hand works above the cloth, the other below. They hold the needle by contact and friction only. The separate holes and the friction of the thread hold the stitches. The script does not finish every time, see [Limits](#limits).

```bash
../venv-ars/bin/python examples/soft-goods/embroidery-hoop/run.py --cache-root <cache> --device cuda:0 [--strokes 6] [--video out.mp4]
```

The script prints one JSON line after each stroke and the measures of the stitches at the end. A full run simulates about 60 s and takes about 15 to 20 minutes. Run `hands.py` after a change to the robot or the scene.

The needle is a rigid body and breaks through the cloth when it pushes harder than `pierce_force` (0.3 N). It leaves an open slit 1.14 mm wide and 2.8 mm long; neighbouring slits do not join. The thread slides through the slits with friction. See the [scene contract](../../../src/ars/base/contracts/scene/README.md#embroidery).

## Motion of the hands

1. The lower hand pushes the needle up through the cloth. It follows the needle sideways, so that the grip stays below the hole and the needle does not tilt. The upper hand closes around the needle above the loose thread, slides down to the cloth and grips. It then pulls the thread through and turns the needle around.
2. The upper hand moves on by 4 mm and pushes the needle down. The lower hand holds the tip while the upper hand slides up the needle and pushes again. The lower hand then takes the needle, pulls it through, lifts it so that the thread is slack, and turns it around.
3. This repeats for six strokes.

The hands use only the scene geometry and the measured needle pose. Each motion waits until the fingers and the needle stop.

## Limits

- **Not every run finishes.** One of three runs made all six passes and ended with three front and two back stitches in the cloth. The other two stopped after four passes, with two front stitches and one back stitch: the thread went tight while the lower hand turned the needle and pulled it out of line. If a run stops early, start it again.
- Stitches are counted from the slits through which the thread runs at the end. A stitch whose thread slipped out does not count.
- Needs CUDA. Runs are not identical. If the needle falls, the run does not recover; start it again.
- Each new hole rebuilds the cloth world, which takes less than half a second.
