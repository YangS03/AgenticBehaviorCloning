"""Backend-neutral contact and dynamic surface-texture protocols shared by engines and effects.

Engines (e.g. libuipc cloth, MuJoCo rigid) implement these read-only query and mutation interfaces without
importing or naming any effect. Effects under ``world/physics/effects/common/`` depend only on these protocols.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class ShellContact:
    """One simulated normal contact between a deformable shell and a rigid collider (or ground)."""

    cloth_name: str
    shape: int
    body: int
    point_world: tuple[float, float, float]
    cloth_uv: tuple[float, float]
    normal_world: tuple[float, float, float]
    normal_force: float
    rel_velocity: tuple[float, float, float]


@runtime_checkable
class ShellContactProvider(Protocol):
    """Generic contact, geometry, and per-edge stiffness hook exposed by a deformable shell engine."""

    def shell_contacts(self, cloth_names: set[str] | None = None) -> list[ShellContact]:
        """Active simulated shell-rigid normal contacts from the last control step."""
        ...

    def cloth_rest_bounds(self, name: str) -> tuple[tuple[float, float], tuple[float, float]]:
        """((u_min, v_min), (u_max, v_max)) rest-plane UV bounds [m] of shell ``name``."""
        ...

    def cloth_live_mesh(self, name: str) -> tuple[Any, Any, Any]:
        """(positions [N,3], rest_uv [N,2], faces [F,3]) of shell ``name``."""
        ...

    def cloth_edge_uvs(self, name: str) -> Any:
        """Midpoint rest-plane UV coordinates [E, 2] of all edges in shell ``name``."""
        ...

    def set_edge_bending_scale(self, name: str, scales: Any) -> bool:
        """Scale per-edge bending stiffness of shell ``name`` by ``scales`` [E] in (0, 1]; returns True if rebuilt."""
        ...


@runtime_checkable
class SurfaceTextureProvider(Protocol):
    """Generic dynamic RGB texture provider read by renderers (Nyx/OVRTX) without naming effects."""

    @property
    def revision(self) -> int:
        ...

    @property
    def uv_bounds(self) -> tuple[tuple[float, float], tuple[float, float]]:
        ...

    def render_rgb(self, base_albedo: Any | None = None) -> Any:
        """Return uint8 [H, W, 3] sRGB image (row 0 = top / v_max)."""
        ...
