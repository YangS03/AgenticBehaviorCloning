"""Render radii for the current particle allocation: each splat's radius on its span, zero on inactive particles.

Renderers that draw particles directly (the Newton tiled camera) read the model's particle arrays only through here."""
import numpy as np
import warp as wp


@wp.kernel
def live_radii(radius: wp.array(dtype=float), flags: wp.array(dtype=wp.int32), active: int,
               result: wp.array(dtype=float)):
    i = wp.tid()
    result[i] = radius[i] if flags[i] & active else 0.


def splat_radii(model, splats):
    """``(radius, refresh)``: the per-particle splat radius (0 outside every ``(name, start, end, radius, ...)`` splat)
    on ``model.device``, and ``refresh(out)`` writing it to ``out`` with inactive particles at 0."""
    from newton import ParticleFlags
    radii = np.zeros(model.particle_count, dtype=np.float32)
    for _, start, end, radius, *_ in splats:
        radii[start:end] = radius
    radius = wp.array(radii, device=model.device)

    def refresh(out):
        wp.launch(live_radii, model.particle_count, inputs=[radius, model.particle_flags, int(ParticleFlags.ACTIVE), out],
                  device=model.device)
    return radius, refresh
