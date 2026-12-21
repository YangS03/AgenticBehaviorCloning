"""The physics view: what collides, drawn for clarity rather than looks (the final view is the delivery look).

Every collider (whatever its MJCF group) is drawn in a stable colour per body, shaded by a head light from its
depth, with dark shape outlines; the final view's non-colliding shapes are drawn over it as a faint ghost. Where the
two disagree (``geometry_check.roles``) loud colours mark it: ``INVISIBLE`` for a collider the final view does not show
(invisible but it collides), ``PASSES`` for a shown shape with no collider (visible but things pass through). A legend
sits in the top left corner. Two ``newton_warp`` renders (colliders; shown non-colliding shapes) give segment + depth
per pixel; the picture is composed from them, so it needs no ray tracing and no appearance profile.
"""
import numpy as np

INVISIBLE = (255, 0, 200)    # collides, but the final view shows nothing there
PASSES = (255, 210, 0)       # shown, but nothing collides there
GHOST = (255, 255, 255)      # shown, not colliding, inside the body's colliders
FLOOR = (205, 205, 200)
BACKGROUND = (238, 240, 244)
GHOST_ALPHA, PASSES_ALPHA = .35, .8
LEGEND = (('collider (one colour per body)', None), ('collider not shown in the final view', INVISIBLE),
          ('shown, no collider (passes through)', PASSES), ('shown, inside colliders (ghost)', GHOST))


def body_colour(label):
    """A stable, mid-saturated colour for a body label (the same body keeps its colour across frames and runs)."""
    import colorsys
    import hashlib
    hue = int(hashlib.sha256(label.encode('utf-8')).hexdigest()[:8], 16) / 0xFFFFFFFF * .72
    # keep clear of the yellow (hue .09-.2) and magenta (.78-.95) marks
    hue = hue if hue < .09 else hue + .11 if hue < .67 else hue + .28
    return tuple(round(255 * c) for c in colorsys.hsv_to_rgb(hue % 1., .55, .85))


class PhysicsView:
    """Physics-view images of one compiled execution; ``render(state, view)`` -> HxWx3 uint8 for one pinhole view."""

    def __init__(self, execution, scene):
        from dataclasses import replace
        from ars.world.render.geometry_check import collision_display, roles
        from ars.world.render.registry import segment_renderer
        from ars.world.render.scene import shapes_only
        role = roles(scene)
        count = max((s.index for s in scene.shapes), default=-1) + 2
        self.colour = np.tile(np.asarray(BACKGROUND, np.float32), (count, 1))
        self.ghost = np.zeros(count, np.int8)  # 1 ghost, 2 passes
        for s in scene.shapes:
            label = 'world' if s.body < 0 else scene.body_labels[s.body]
            kind = role.get(s.index)
            self.colour[s.index] = (FLOOR if s.type == 'PLANE' else INVISIBLE if kind == 'invisible'
                                    else PASSES if kind == 'passes' else GHOST if kind == 'ghost' else body_colour(label))
            self.ghost[s.index] = {'ghost': 1, 'passes': 2}.get(kind, 0)
        self.renderers = [segment_renderer(execution, collision_display(scene)),
                          segment_renderer(execution, replace(shapes_only(scene), shapes=tuple(
                              replace(s, visual=s.visual and not s.collision) for s in scene.shapes)))]

    def _pass(self, renderer, state, view):
        frame = renderer.render(state, [view], frozenset({'depth_z', 'segment'}))[0]
        segment = np.asarray(frame['segment'])
        hit = (segment >= 0) & (segment < len(self.colour)) & (np.asarray(frame['depth_z']) > 0)
        return np.where(hit, segment, -1), np.where(hit, frame['depth_z'], np.inf).astype(np.float32)

    def render(self, state, view):
        colliders, depth = self._pass(self.renderers[0], state, view)
        shown, shown_depth = self._pass(self.renderers[1], state, view)
        image = np.where((colliders >= 0)[..., None], self.colour[np.maximum(colliders, 0)], BACKGROUND)
        image *= _shading(depth, view)[..., None]
        image[_edges(colliders)] *= .45
        front = (shown >= 0) & (shown_depth < depth - 1e-4)
        kind = self.ghost[np.maximum(shown, 0)]
        for code, alpha in ((1, GHOST_ALPHA), (2, PASSES_ALPHA)):
            where = front & (kind == code)
            image[where] = (1 - alpha) * image[where] + alpha * self.colour[shown[where]]
        image[front & _edges(shown)] *= .7
        return _legend(np.clip(image, 0, 255).astype(np.uint8))

    def close(self):
        for renderer in self.renderers:
            renderer.close()
        self.renderers.clear()


def _shading(depth, view):
    """Head-light Lambert term from the depth image (1 where nothing was hit)."""
    k = view['intrinsics'] if 'intrinsics' in view else view
    h, w = depth.shape
    z = np.where(np.isfinite(depth), depth, 0.)
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    points = np.stack([(u - k['cx']) / k['fx'] * z, (v - k['cy']) / k['fy'] * z, z], axis=-1)
    normal = np.cross(np.gradient(points, axis=1), np.gradient(points, axis=0))
    ray = points / np.maximum(np.linalg.norm(points, axis=-1, keepdims=True), 1e-9)
    cosine = np.abs(np.sum(normal * ray, axis=-1)) / np.maximum(np.linalg.norm(normal, axis=-1), 1e-12)
    return np.where(np.isfinite(depth), .45 + .55 * cosine, 1.).astype(np.float32)


def _edges(segment):
    edge = np.zeros(segment.shape, bool)
    edge[:, 1:] |= segment[:, 1:] != segment[:, :-1]
    edge[1:, :] |= segment[1:, :] != segment[:-1, :]
    return edge


def _legend(image):
    from PIL import Image, ImageDraw, ImageFont
    picture = Image.fromarray(image)
    draw = ImageDraw.Draw(picture)
    font = ImageFont.load_default(size=11)
    rows = (('physics view', None),) + LEGEND
    width = max(draw.textlength(text, font=font) for text, _ in rows) + 26
    draw.rectangle((4, 4, 8 + width, 8 + 15 * len(rows)), fill=(255, 255, 255), outline=(90, 90, 90))
    for i, (text, colour) in enumerate(rows):
        y = 7 + 15 * i
        if i:
            draw.rectangle((9, y + 2, 19, y + 11), fill=colour or body_colour('robot/link'), outline=(60, 60, 60))
        draw.text((24 if i else 9, y), text, fill=(20, 20, 20), font=font)
    return np.asarray(picture)
