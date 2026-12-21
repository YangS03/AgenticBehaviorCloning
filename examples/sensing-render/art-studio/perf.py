"""WP5 showcase perf_guard entry for examples/sensing-render/art-studio."""
from __future__ import annotations

PERF_SPEC = {
    "renderer": "ovrtx_reference",
    "fallback_renderer": "nyx_reference",
    "sim_seconds": 3.0,
    "warmup_steps": 10,
    "render_frames": 6,
    "width": 640,
    "height": 400,
    "use_cuda_graph": False,
    "camera_id": "hero",
    "options": {"spp": 64, "denoise": True},
}
