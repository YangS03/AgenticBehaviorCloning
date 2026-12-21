# Magnetic fridge door

![An open fridge door](images/rgb.jpg)

A hinge spring brings the door back but stops about 7 mm from the frame. A magnet closes the rest: the behaviour script measures the distance and calls `ctx.apply_force` with a force that falls as 1/(1+d/d0)².

`gap_mm` and `magnet_n` give the gap and the magnet force, `opens` counts openings, and `closed` is 1 when the door is shut. The finger pushes the door open from inside and withdraws; the run ends with `opens = 1` and `closed = 1`. Without the magnet the door stops at a 17 mm gap.
