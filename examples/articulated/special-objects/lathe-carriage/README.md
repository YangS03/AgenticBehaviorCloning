# Lathe handwheel and carriage

![A lathe carriage with its handwheel](images/rgb.jpg)

Turning the handwheel moves the carriage by 20 mm per radian through a `rack` coupling. The finger turns the wheel by about 50° at its crank, and `reading_mm` gives the travel like a caliper, in steps of 0.01 mm. The run ends with a reading of 8–30 mm.

The rack can be driven backwards (`self_locking: false`). For a wheel that sits on the moving part and cannot be pushed, see [screw-drive](../screw-drive/README.md).
