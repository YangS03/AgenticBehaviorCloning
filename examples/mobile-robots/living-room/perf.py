"""WP5 showcase perf_guard entry for examples/mobile-robots/living-room."""
from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent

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


def prepare(work_dir: Path, repo_root: Path) -> Path:
    spec = importlib.util.spec_from_file_location("living_room_run", HERE / "run.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    pack = work_dir / "pack"
    if not (pack / "manifest.json").exists():
        mod.compose_mobile(pack, work_dir / "cache")
    return mod.build_scene(pack, work_dir)
