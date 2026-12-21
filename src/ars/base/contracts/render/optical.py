"""Optical conventions and renderer capabilities; no array or engine dependencies.

OpenCV optical axes are +X right, +Y down, +Z forward. Pixel centres are integer
coordinates: a centred principal point is ((width - 1) / 2, (height - 1) / 2).
Distances are metres; quaternions use world_frame's xyzw order. depth_z is +Z
distance and range is Euclidean distance, both with misses 0. Color is sRGB
uint8 RGB with alpha dropped. Segment is the shape index, with misses -1.
"""
from dataclasses import dataclass


def ray_traced(renderer_id):
    """Ray-traced renderer IDs accepted in recorded evidence; 'auto' and 'check' (render.registry.PURPOSES) always
    resolve to one."""
    return renderer_id in ('nyx_fast', 'nyx_reference', 'ovrtx_fast', 'ovrtx_reference', 'auto', 'check')


@dataclass(frozen=True)
class Capabilities:
    outputs: frozenset[str] = frozenset({'color'})  # color, depth_z, range, segment, normal, hdr, ir
    intrinsics: str = 'general'       # general or centered_square
    rays: bool = False               # underlying engine accepts per-pixel optical-frame origins/directions
    max_views_per_call: int = 1       # 0 means no fixed view-count limit
    worlds: str = 'single'            # single or multi
    device_output: str = 'host'       # native storage: warp, torch or host; migration captures remain host arrays
    thread: str = 'owner'             # owner or encoder: thread that launches rendering
    deterministic: bool = True        # identical inputs and seed give identical bytes
    geometry: str = 'visual'          # display geometry, not collision proxies
    # Surface textures that change during a run and are drawn as they change (render.registry.live_textures):
    # stains, fluid_meshes, surface_textures (ink, screens).
    live_textures: frozenset[str] = frozenset()
