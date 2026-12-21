"""Key displays (SceneConfig.writing.displays): object-joint key presses become text drawn on a rigid box face.

Each control step the effect reads the key joints' coordinates, turns threshold crossings into debounced press events
(hysteresis: a key must come back past ``released`` before it presses again) and, when the text changes, redraws it
with the stroke font into a ``SurfaceCanvas``. Renderers get the canvas through the generic ``surface_textures``
channel as a shape texture (``projection``: the box face's planar mapping); goals read the same events and text from
``surface_canvas[name]``.
"""
from __future__ import annotations

import numpy as np

from ars.base.contracts.scene.rules import resolve
from ars.base.contracts.scene.writing import STROKE_FONT
from ars.world.physics.effects.common.writing.canvas import SurfaceCanvas

EVENTS_KEPT = 1024  # the readout keeps the latest press events
MARGIN = .06  # of the face, around the character grid
_PROJECTION = {(0, 1): 'planar_xy', (0, 2): 'planar_xz', (1, 2): 'planar_yz'}


def face_frame(face, half):
    """(u axis, u sign, v axis, projection) of a box face seen from outside, text upright: the shape-frame axis and
    direction of the text's left-to-right and the axis of its bottom-to-top (+z on a side face, +y on a top face)."""
    if face:
        axis, sign = 'xyz'.index(face[1]), (1 if face[0] == '+' else -1)
    else:
        axis, sign = int(np.argmin(half)), 1
    if axis == 2:  # looking down -z at the +z face: right is +x
        u, su, v = 0, sign, 1
    elif axis == 1:  # looking along -y at the +y face: right is -x
        u, su, v = 0, -sign, 2
    else:  # looking along -x at the +x face: right is +y
        u, su, v = 1, sign, 2
    return u, su, v, _PROJECTION[(u, v)]


def layout(text, columns, width, height):
    """Stroke polylines (metres, face frame centred on the face, y up) and stroke radius of ``text`` written left to
    right, top line first, in ``columns`` character cells; lines past the bottom of the face are not drawn."""
    cell = width * (1 - 2 * MARGIN) / columns
    glyph_w = .62 * cell
    glyph_h = min(1.5 * glyph_w, height * (1 - 2 * MARGIN))
    line = 1.45 * glyph_h
    left, top = -width / 2 + width * MARGIN, height / 2 - height * MARGIN
    strokes = []
    for i, char in enumerate(text):
        row, col = divmod(i, columns)
        x = left + col * cell + (cell - glyph_w) / 2
        y = top - row * line - glyph_h
        if y < -height / 2 + height * MARGIN - 1e-9:
            break
        strokes += [[(x + px * glyph_w, y + py * glyph_h) for px, py in stroke] for stroke in STROKE_FONT[char]]
    return strokes, .07 * glyph_h


class DisplayTexture:
    """``SurfaceTextureProvider`` of one display for a rigid shape: ``projection`` names the face's planar mapping in
    the shape frame; the image is mirrored when the text's left-to-right runs along the negative axis."""

    def __init__(self, display):
        self.display = display
        self.projection = display.projection
        self.emission = display.spec.emission

    @property
    def revision(self):
        return self.display.canvas.revision

    @property
    def uv_bounds(self):
        return self.display.canvas.uv_bounds

    def render_rgb(self, base_albedo=None):
        image = self.display.canvas.render_rgb()  # the screen's own background, never the shape's albedo
        return np.ascontiguousarray(image[:, ::-1]) if self.display.mirror else image


class KeyDisplay:
    """Live state of one ``writing.displays`` entry: key states, press events, text and its canvas."""

    def __init__(self, spec, execution):
        import newton
        model = execution.model
        self.spec = spec
        shapes = [str(v) for v in model.shape_label]
        self.shape = resolve(shapes, spec.target)
        self.label = shapes[self.shape]
        if int(model.shape_type.numpy()[self.shape]) != int(newton.GeoType.BOX):
            raise ValueError(f'writing display {spec.name!r}: target {self.label!r} must be a box shape')
        half = np.asarray(model.shape_scale.numpy()[self.shape], dtype=np.float64)
        u, sign, v, self.projection = face_frame(spec.face, half)
        self.mirror = sign < 0
        self.width, self.height = 2 * float(half[u]), 2 * float(half[v])
        self.canvas = SurfaceCanvas(((-half[u], -half[v]), (half[u], half[v])), spec.resolution,
                                    base_color=spec.background, darken=0.0, back_bleed=0.0)
        joints = [str(v) for v in model.joint_label]
        kinds, starts = model.joint_type.numpy(), model.joint_q_start.numpy()
        index = []
        for joint, _ in spec.keys:
            j = resolve(joints, joint)
            if int(kinds[j]) not in (int(newton.JointType.PRISMATIC), int(newton.JointType.REVOLUTE)):
                raise ValueError(f'writing display {spec.name!r}: key {joint!r} must be a slide or hinge joint')
            index.append(int(starts[j]))
        self.q_index = np.asarray(index, dtype=np.int64)
        self.direction = 1.0 if spec.pressed > spec.released else -1.0
        self.texture = DisplayTexture(self)
        self.reset()

    def reset(self):
        self.text, self.events, self.step_count = '', [], 0
        self.down = np.zeros(len(self.spec.keys), dtype=bool)
        self.hold_s = np.zeros(len(self.spec.keys), dtype=np.float64)
        self.draw()

    def draw(self):
        self.canvas.reset()
        strokes, radius = layout(self.text, self.spec.columns, self.width, self.height)
        for stroke in strokes:
            for (u0, v0), (u1, v1) in zip(stroke, stroke[1:]):
                self.canvas.deposit_stroke(u0, v0, u1, v1, radius, 1.0, self.spec.text_color)

    def step(self, joint_q, dt):
        """Advance the key states by one control step of ``dt`` seconds from the joint coordinates."""
        self.step_count += 1
        q = np.asarray(joint_q, dtype=np.float64)[self.q_index]
        past_pressed = self.direction * (q - self.spec.pressed) >= 0
        back = self.direction * (q - self.spec.released) <= 0
        changed = False
        for k in range(len(q)):
            if self.down[k]:
                if back[k]:
                    self.down[k], self.hold_s[k] = False, 0.0
            elif past_pressed[k]:
                self.hold_s[k] += dt
                if self.hold_s[k] >= self.spec.debounce_s - 1e-9:
                    self.down[k] = True
                    self.press(k)
                    changed = True
            else:
                self.hold_s[k] = 0.0
        if changed:
            self.draw()

    def press(self, k):
        joint, char = self.spec.keys[k]
        if char == '\b':
            self.text = self.text[:-1]
        elif len(self.text) < self.spec.max_chars:
            self.text += char
        self.events.append(dict(step=self.step_count, key=joint, char='BACKSPACE' if char == '\b' else char,
                                text=self.text))
        del self.events[:-EVENTS_KEPT]

    def readout(self):
        return dict(text=self.text, presses=len(self.events), events=[dict(e) for e in self.events],
                    held=[self.spec.keys[k][0] for k in np.flatnonzero(self.down)])

    def state(self):
        """JSON state for a checkpoint; the canvas is redrawn from the text on load."""
        return dict(text=self.text, events=[dict(e) for e in self.events], step_count=self.step_count,
                    down=[bool(v) for v in self.down], hold_s=[float(v) for v in self.hold_s])

    def load(self, state):
        if len(state['down']) != len(self.spec.keys):
            raise ValueError(f'writing display {self.spec.name!r}: checkpoint key count differs')
        self.text, self.events, self.step_count = state['text'], [dict(e) for e in state['events']], int(state['step_count'])
        self.down = np.asarray(state['down'], dtype=bool)
        self.hold_s = np.asarray(state['hold_s'], dtype=np.float64)
        self.draw()
