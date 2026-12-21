"""Camera render jobs; optical units and axes are defined in base.contracts.render.optical."""
from typing import NotRequired, Protocol, TypedDict


class RendererStartError(RuntimeError):
    """A renderer the registry offered could not start here (a failed import, a missing native library, a failed
    construction); the message starts with its reason code. ``renderer: auto`` then draws with Nyx and records why
    (app.runtime.media.recording); an explicitly named renderer reports it."""


class PinholeView(TypedDict):
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    world_from_optical: object
    near_m: float
    far_m: float
    world_id: int
    options: dict
    lens: NotRequired[dict]  # a fisheye view: {k, fov_deg} (base.contracts.render.lens); absent for a pinhole


class Frame(TypedDict):
    color: object
    depth_z: NotRequired[object]
    hdr: NotRequired[object]


class Renderer(Protocol):
    def render(self, state, views: list[PinholeView], outputs: frozenset[str]): ...
    def set_object_states(self, states):
        ...

    def finish(self, job) -> list[Frame]: ...
    def close(self): ...


def pinhole_view(view) -> PinholeView:
    """Adapt the existing viewport wire view. A view's own ``near_m`` (a sensor camera clearing its housing,
    world.render.cameras.own_housing_near) replaces the default 0.01 m clip."""
    return dict(view, **view['intrinsics'], near_m=view.get('near_m', .01), far_m=1000., world_id=0)
