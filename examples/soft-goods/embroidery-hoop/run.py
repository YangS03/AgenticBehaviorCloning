"""Scripted running stitch with two hands (hands.py): three front stitches along the drawn line of a hooped linen disk.

The bottom hand pushes the needle up through the fabric, the top hand takes it, pulls the thread through, turns the
needle over and pushes it down 4 mm further on; the bottom hand takes it, pulls, lets it hang from its thread to grip
it again near the eye, turns it over and pushes up again. The hands hold the needle only by contact and friction; the
holes are opened by the cloth_uipc puncture model. Prints the stitch metrics as JSON; --video writes an H.264 clip."""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

from hands import GRIP, HOLES, ORIGINS, PAD, Z

SQUEEZE, OPEN = .002, -.004       # finger inputs [m]: grip (~0.6 N per finger) and open
FREE, PUSH = 5e-4, 1e-4           # hand travel per control step [m]: free motion, pushing through the fabric
REGRIP = .010                     # top hand regrip height on a down push [m] (0: no regrip)
ABOVE = .0045                     # the top hand closes around the needle with its pads this high above the fabric [m], over
                                  # the loose last stitch, then slides down to it. A thread pinched with the needle
                                  # is thicker, carries the grip, and the needle slips out.
AHEAD = .004                      # the bottom hand grips with its pads this far ahead along X [m], so that they do not reach
                                  # the thread that hangs from the previous hole
CLEAR = .008                      # the open top hand slides this far past the hole along X before it rises [m]
STILL, STILL_STEPS, LONGEST = 2e-5, 5, 100   # settled: less than this motion per step [m] for so many steps; longest wait
PULL_SQUEEZE = .003               # bottom finger input while it pulls the needle through [m]
EYE_BELOW = GRIP + .025           # the pull ends with the eye this far below the fabric [m]: the hand then lifts the
                                  # hanging needle before it turns it over, so the thread stays slack while the eye
                                  # swings down; a taut thread tilts the needle in the grip


class Script:
    def __init__(self, execution, effect, frame=None, trace=0):
        self.e, self.u, self.frame, self.trace = execution, effect, frame, trace
        self.target = {h: dict(x=0., y=0., z=0., w=0., a=0., b=0.) for h in ('top', 'bottom')}
        self.target['bottom'].update(a=SQUEEZE, b=-SQUEEZE)
        self.target['top'].update(a=OPEN, b=-OPEN)
        self.seconds = []
        labels = [label.rsplit('/', 1)[-1] for label in execution.model.body_label]
        self.fingers = {h: [labels.index(f'{h}_finger_{n}') for n in 'ab'] for h in self.target}

    def world(self, hand):
        o, t = ORIGINS[hand], self.target[hand]
        return np.array([o[0] + t['x'], o[1] + t['y'], o[2] + t['z']])

    def step(self, n=1):
        for _ in range(n):
            for hand, t in self.target.items():
                self.e.robots.set_actuator_controls('hands', {f'{hand}_{k}': float(v) for k, v in t.items()})
            start = time.perf_counter()
            self.e.step()
            self.seconds.append(time.perf_counter() - start)
            if self.frame is not None:
                self.frame()
            if self.trace and self.e.step_count % self.trace == 0:
                eye, tip = self.needle()
                loads = {h: round(sum(float(f[2]) for k, (f, _) in self.u.body_wrenches().items() if f'/{h}_' in k), 3)
                         for h in self.target}
                print(json.dumps(dict(step=self.e.step_count, tip=np.round(tip, 4).tolist(), eye=np.round(eye, 4).tolist(),
                                      top=np.round(self.world('top'), 4).tolist(),
                                      bottom=np.round(self.world('bottom'), 4).tolist(), load_z=loads,
                                      holes=len(self.u.fabrics[0].holes))), flush=True)

    def settle(self, position):
        """Step until `position()` stands still, at most LONGEST steps: a needle held by its tip keeps creeping."""
        last, still = position(), 0
        for _ in range(LONGEST):
            self.step()
            now = position()
            still = still + 1 if np.abs(now - last).max() < STILL else 0
            if still == STILL_STEPS:
                return
            last = now

    def pads(self, hand):
        """Measured positions of a hand's two fingers."""
        with self.e.read_state() as state:
            return state.body_q.numpy()[self.fingers[hand], :3]

    def over(self, hand, x):
        """Where to move a hand (x, y) so that the tip of the needle it holds stands over the hole at `x`."""
        _, tip = self.needle()
        at = self.world(hand)
        return dict(x=x + at[0] - tip[0], y=at[1] - tip[1])

    def move(self, hand, *, speed=FREE, x=None, y=None, z=None, w=None):
        """Move a hand's origin to world x / y / z and its wrist to w (rad), at `speed` m per step (wrist: 60 steps)."""
        start = dict(self.target[hand])
        goal = dict(start)
        if x is not None:
            goal['x'] = x - ORIGINS[hand][0]
        if y is not None:
            goal['y'] = y - ORIGINS[hand][1]
        if z is not None:
            goal['z'] = z - ORIGINS[hand][2]
        if w is not None:
            goal['w'] = w
        distance = math.dist([goal[k] for k in 'xyz'], [start[k] for k in 'xyz'])
        steps = max(1, math.ceil(distance / speed), 60 if goal['w'] != start['w'] else 1)
        for k in range(1, steps + 1):
            s = k / steps
            s = s * s * (3 - 2 * s) if speed == FREE else s
            for key in 'xyzw':
                self.target[hand][key] = start[key] + (goal[key] - start[key]) * s
            self.step()
        self.settle(lambda: self.pads(hand))

    def push(self, hand, z, x):
        """Move a hand's origin to world z at PUSH while its needle goes through the fabric at `x`. The pads hold the
        needle but do not stop it turning about Y, so a needle that leans leans more the further it is pushed: the hand
        keeps the point it holds over the hole, which turns the needle upright again."""
        t, goal = self.target[hand], z - ORIGINS[hand][2]
        up = np.sign(goal - t['z'])
        while t['z'] != goal:
            t['z'] = goal if abs(goal - t['z']) <= PUSH else t['z'] + up * PUSH
            eye, tip = self.needle()
            if (tip[2] - Z) * up > 0:
                held = eye + (tip - eye) * (self.world(hand)[2] - eye[2]) / (tip[2] - eye[2])
                t['x'] += np.clip(self.pads(hand)[:, 0].mean() + x - held[0] - self.world(hand)[0], -PUSH, PUSH)
            self.step()
        self.settle(lambda: self.pads(hand))

    def grip(self, hand, closed, squeeze=SQUEEZE):
        v = squeeze if closed else OPEN
        self.target[hand].update(a=v, b=-v)
        self.settle(lambda: self.pads(hand))

    def needle(self):
        state = self.u.extension('embroidery').state()
        pose = state['needles']['needle']
        return np.array(pose['pose'][:3]), np.array(pose['tip'])

    def up(self, x):
        """Bottom hand (needle tip up, held near the eye) pushes up at x; the top hand takes it and pulls it through."""
        self.move('top', x=x, y=0., z=Z + .03)
        self.move('bottom', **self.over('bottom', x), z=Z - .003 - GRIP)
        self.push('bottom', Z - .002 - PAD[2], x)
        self.move('top', z=Z + ABOVE + PAD[2])
        self.grip('top', True, squeeze=0.)
        self.move('top', z=Z + .0015 + PAD[2], speed=PUSH)
        self.grip('top', True)
        self.grip('bottom', False)
        self.move('bottom', z=self.world('bottom')[2] - .01)
        self.move('top', z=Z + .025, speed=FREE / 2)
        self.move('top', w=math.pi if self.target['top']['w'] == 0. else 0.)

    def down(self, x):
        """Top hand (tip down) pushes down at x; the bottom hand takes the tip and pulls it through, lets the needle hang
        from its thread, grips it again near the eye and turns it tip up."""
        eye, tip = self.needle()
        offset = self.world('top')[2] - tip[2]
        self.move('top', **self.over('top', x), z=Z + .002 + offset)
        self.move('bottom', x=x + AHEAD, y=0., z=Z - .035)
        self.push('top', Z + .002 + PAD[2], x)
        # Only the tapered tip is through: squeezed there it slips back up. The bottom hand holds it upright while the
        # top hand takes the needle higher up and pushes again, so the bottom hand then holds the straight shaft. The top
        # pads slide up along the needle without letting go: a needle held only by its tip tips over.
        self.move('bottom', z=Z - .0015 - PAD[2])
        if REGRIP:
            self.grip('bottom', True)
            self.grip('top', True, squeeze=0.)
            self.move('top', z=self.world('top')[2] + REGRIP, speed=FREE / 2)
            self.grip('top', True)
            self.grip('bottom', False)
            self.push('top', Z + .002 + PAD[2], x)
        self.grip('bottom', True, squeeze=PULL_SQUEEZE)
        self.grip('top', False)
        # The open top hand slides off along its pads before rising: rising past the needle, its fingers catch the
        # thread at the eye and drag the needle back. Then the bottom hand pulls until the eye is below the fabric.
        self.move('top', x=x + CLEAR)
        self.move('top', z=Z + .03)
        eye, tip = self.needle()
        self.move('bottom', z=self.world('bottom')[2] - (eye[2] - Z) - EYE_BELOW, speed=FREE / 2)
        self.grip('bottom', False)
        self.settle(lambda: np.concatenate(self.needle()))   # the needle hangs from its thread
        eye, tip = self.needle()
        self.move('bottom', x=eye[0] + AHEAD, y=eye[1], z=eye[2] - .005, speed=FREE / 2)
        self.grip('bottom', True)
        self.move('bottom', z=Z - GRIP - .005, speed=FREE / 2)
        self.move('bottom', w=math.pi if self.target['bottom']['w'] == 0. else 0.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--cache-root', type=Path, required=True)
    parser.add_argument('--strokes', type=int, default=len(HOLES), help='punctures to make (6 = three front stitches)')
    parser.add_argument('--video', type=Path, help='write an H.264 clip (Nyx) of the run here')
    parser.add_argument('--renderer', default='nyx_reference')
    parser.add_argument('--trace', type=int, default=0, help='print hand, needle and finger loads every N steps')
    args = parser.parse_args()
    from ars.base.contracts.physics.effects import effect
    config = load_project(Path(__file__).resolve().parent / 'scene.json')[0]
    execution = compile_scene(config, device=args.device, use_cuda_graph=False, cache=args.cache_root)
    u = effect(execution, 'cloth_uipc')
    frame, close = None, lambda: None
    if args.video:
        os.environ.setdefault('ARS_RENDER_APPEARANCE', str(Path(__file__).resolve().parent / 'appearance.json'))
        frame, close = recorder(execution, args)
    script = Script(execution, u, frame, args.trace)
    try:
        for i, x in enumerate(HOLES[:args.strokes]):
            (script.up if i % 2 == 0 else script.down)(x)
            state = u.extension('embroidery').state()
            print(json.dumps(dict(stroke=i, x=x, holes=state['holes']['linen'], step=execution.step_count,
                                  punctures=[(p['hole'], p['side']) for p in state['threads']['floss']['events']])),
                  flush=True)
    finally:
        close()
    floss = u.extension('embroidery').state()['threads']['floss']
    seconds = np.array(script.seconds)
    print(json.dumps(dict({k: v for k, v in floss.items() if k not in ('stitches', 'events', 'end', 'knot')},
                          control_steps=len(seconds), sim_seconds=float(execution.sim_time),
                          step_ms_median=float(np.median(seconds) * 1e3), step_ms_p90=float(np.quantile(seconds, .9) * 1e3),
                          rebuild_ms=float(u.rebuild_seconds * 1e3)), default=float))
    execution.close()


def recorder(execution, args, every=4):
    from ars.base.project.media import Video
    from ars.world.render.cameras import look_at_matrix
    from ars.world.render.registry import renderers
    renderer = renderers()[args.renderer].create(execution, args.video.parent / 'render-work')
    W, H = 960, 540
    view = dict(width=W, height=H, intrinsics=dict(fx=1.1 * H, fy=1.1 * H, cx=(W - 1) / 2, cy=(H - 1) / 2),
                world_from_optical=look_at_matrix((.03, -.085, Z + .03), (.002, 0., Z - .004)).tolist(),
                options=dict(spp=32, denoise=True))
    args.video.parent.mkdir(parents=True, exist_ok=True)
    video = Video(args.video, (W, H), fps=25)

    def frame():
        if execution.step_count % every:
            return
        with execution.read_state() as state:
            image = renderer.capture(state, view)[0]['color']
        image = np.asarray(image.cpu() if hasattr(image, 'cpu') else image)[..., :3]
        image = image * 255 if image.dtype != np.uint8 and image.max() <= 1.5 else image
        video.write(np.clip(image, 0, 255).astype(np.uint8))

    def close():
        video.close()
        renderer.close()
    return frame, close


if __name__ == '__main__':
    main()
