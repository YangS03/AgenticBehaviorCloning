# Self-locking screw drive

![A screw-driven slide with a handwheel](images/rgb.jpg)

The handwheel sits on the carriage it moves. The `feed` constraint (`type: screw`) moves the carriage 50 mm per turn. With `self_locking: true` it resists an axial push of up to 60 N (`hold_force`).

The finger first pushes the wheel along the rail: the carriage moves less than 0.5 mm. It then turns the wheel by about 70° at its crank, and the carriage moves 5–15 mm. Turning against the full push needs about 0.48 N·m.

A plain joint coupling would let the finger push the carriage away.
