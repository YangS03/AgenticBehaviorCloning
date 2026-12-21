"""2x2 box reconstruction on the render device."""
import warp as wp


@wp.kernel
def box_color(source: wp.array3d(dtype=wp.uint32), target: wp.array3d(dtype=wp.uint32)):
    y, x = wp.tid()
    pixel = wp.uint32(0)
    for channel in range(4):
        shift = wp.uint32(channel * 8)
        total = wp.uint32(0)
        for dy in range(2):
            for dx in range(2):
                total += (source[0, y * 2 + dy, x * 2 + dx] >> shift) & wp.uint32(255)
        pixel |= ((total + wp.uint32(2)) / wp.uint32(4)) << shift
    target[0, y, x] = pixel


@wp.kernel
def box_depth(source: wp.array3d(dtype=wp.float32), target: wp.array3d(dtype=wp.float32)):
    y, x = wp.tid()
    total = float(0)
    for dy in range(2):
        for dx in range(2):
            value = source[0, y * 2 + dy, x * 2 + dx]
            if wp.isfinite(value) and value >= 0.0:
                total += value
    target[0, y, x] = total * 0.25
