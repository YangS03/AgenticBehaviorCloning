"""Identity pinhole capture, with backend ownership supplied by the caller."""
from ars.world.render.contract import Renderer, pinhole_view


def capture(backend: Renderer, state, view):
    return backend.render(state, [pinhole_view(view)], frozenset({'color'}))


def finish(backend: Renderer, job):
    return backend.finish(job)[0]['color']


def capture_many(backend: Renderer, state, views, outputs, *, together=False):
    """One frame per view. `together` draws them in one call, for a renderer without a view limit: Nyx builds its scene
    for a set of cameras, so one call per camera would rebuild the scene for every picture."""
    if together:
        return backend.finish(backend.render(state, [pinhole_view(view) for view in views], outputs))
    return [backend.finish(backend.render(state, [pinhole_view(view)], outputs))[0] for view in views]
