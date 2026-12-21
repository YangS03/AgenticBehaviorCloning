# Snap-lid tube at real size

![A centrifuge tube with a snap lid](images/rgb.jpg)

A 1.5 mL centrifuge tube, 11 mm wide, with a 0.35 g lid. The hinge spring opens the lid to about 57°, and a weld constraint named `snap` holds it shut.

- **Open:** the finger pushes the tongue from below. Above `pop_above_rad` the constraint lets go.
- **Close:** the finger presses the lid below `snap_below_rad`, and the constraint holds it again.

Parts this small need stiffer constraints and shorter steps. The scene uses `solref [0.002, 1]` and 20 substeps per control step (0.5 ms); with softer settings the spring alone opens the lid. The run ends with `opens = 1` and `closed = 1`.
