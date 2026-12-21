# Detent tray

![A tray with three detent positions](images/rgb.jpg)

A tray slides on a rail with a `type: detent` mechanism: three positions (0, 120 and 250 mm), each holding up to 4 N (`hold_force`). Between positions a drive pulls the tray to the nearest one.

The finger pushes the tray to 80 mm and lets go; the tray slides on to 120 mm. It then pushes to about 150 mm, which is before the next midpoint, and the tray returns to 120 mm (`settled_mm`).

Use the same mechanism for a door that stops half open or, with `pitch` instead of `positions`, for a knob with clicks.
