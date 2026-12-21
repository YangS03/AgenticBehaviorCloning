"""Render one recorded expert trial and, with --clip, put it next to the real clip.

    PYTHONPATH=src python examples/playground/sgs-nut/render.py --root <scene root> --trial 0 --device cuda:0 \
        [--renderer nyx_reference] [--clip ur5e-real-nut-1.mp4]

Writes <root>/video/sgs-nut-<camera>.mp4 (real time, no overlay) and, with --clip, sgs-nut-side-by-side.mp4: the real
clip on the left, the simulation from the clip camera on the right. The clip starts with the nut already in the
gripper, so the simulation's approach is left out, and the right side is retimed piecewise: each phase boundary of the
trial is shown at the clip time of the same event (CLIP_EVENTS). The clip is not in the repository. See README.md.
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# Render-only look: black table and dark floor as in the clip, soft key from above the camera.
APPEARANCE = dict(
    schema='ars.render-appearance.v2', key_light=False,
    lights=[dict(type='directional', direction=[.25, .55, -1.], color=[1., .98, .95], intensity_lux=5.),
            dict(type='directional', direction=[-.7, .5, -.5], color=[.9, .95, 1.], intensity_lux=1.5)],
    view=dict(tone_mapper='ACES_1_3'),
    materials=[dict(shapes='*table*', base_color=[.045, .045, .06], roughness=.55),
               dict(shapes='ground', base_color=[.08, .08, .09], roughness=.9)])
# (clip seconds, expert phase that ends at this event). Read off the clip frame by frame.
CLIP_EVENTS = ((0., 'close'), (1.9, 'hold_turn'), (2.5, 'carry'), (2.65, 'touch'), (2.9, 'release'), (3.7, 'hover'), (4.45, 'started'),
               (4.7, 'release_again'), (19.3, 'swipe14'), (20.4, 'tightened'), (20.6, 'release_last'), (22., 'end'))


def trial_record(root, index):
    for path in sorted(root.glob('report-*.json')):
        for result in json.loads(path.read_bytes())['results']:
            if result['trial'] == index:
                return result
    raise SystemExit(f'trial {index} is not in {root}/report-*.json')


def frames(path):
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        return [f.to_ndarray(format='rgb24') for f in container.decode(stream)], float(stream.average_rate)


def side_by_side(clip, sim, trace, hz, out):
    """Real clip left, simulation right; the simulation frame at clip time t is the one at the matching event time."""
    import av
    from PIL import Image
    real, fps = frames(clip)
    shown, sim_fps = frames(sim)
    step = {row['phase']: row['step'] for row in trace}
    clip_t, sim_t = zip(*((t, step[phase] / hz) for t, phase in CLIP_EVENTS if phase in step))
    height, width = real[0].shape[:2]
    with av.open(str(out), 'w') as container:
        stream = container.add_stream('libx264', rate=round(fps))
        stream.width, stream.height, stream.pix_fmt, stream.options = 2 * width, height, 'yuv420p', dict(crf='20')
        for k, left in enumerate(real):
            t = float(np.interp(k / fps, clip_t, sim_t))        # before the first event: the start state
            right = shown[min(len(shown) - 1, round(t * sim_fps))]
            if right.shape[:2] != (height, width):
                right = np.asarray(Image.fromarray(right).resize((width, height), Image.LANCZOS))
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.hstack((left, right)), format='rgb24')):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return dict(path=str(out), frames=len(real), fps=fps, clip_s=list(clip_t), sim_s=list(sim_t))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--root', required=True, type=Path, help='scene root written by build.py / run.py')
    parser.add_argument('--trial', type=int, default=0)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--renderer', default='nyx_reference', help='nyx_reference (path traced) or nyx_fast (preview)')
    parser.add_argument('--cameras', nargs='+', default=['clip', 'view'])
    parser.add_argument('--clip', type=Path, default=None, help='the real clip (960x540, 30 fps)')
    args = parser.parse_args()
    from ars.app.runtime.media.recording import render_recording
    root = args.root.resolve()
    record = trial_record(root, args.trial)
    out = root / 'video'
    out.mkdir(exist_ok=True)
    appearance = out / 'appearance.json'
    appearance.write_text(json.dumps(APPEARANCE, indent=1) + '\n', encoding='utf-8')
    report = dict(trial=args.trial, renderer=args.renderer, videos={})
    for camera in args.cameras:
        video = out / f'sgs-nut-{camera}.mp4'
        rendered = render_recording(Path(record['run']), video, scene=root / 'scene.json', renderer=args.renderer, cameras=[camera],
                                    fps=30, speed=1., size=(960, 540), device=args.device, cache=root / 'cache',
                                    appearance=appearance, overlay=False)
        report['videos'][camera] = dict(path=str(video), status=rendered['status'], frames=rendered.get('frames'),
                                        problems=rendered['problems'][:3])
    if args.clip is not None and 'clip' in args.cameras:
        hz = round(1. / json.loads((root / 'trajectories' / f'trial-{args.trial}' / 'trajectory.json').read_bytes())['control_dt_s'])
        report['side_by_side'] = side_by_side(args.clip, out / 'sgs-nut-clip.mp4', record['trace'], hz, out / 'sgs-nut-side-by-side.mp4')
    (out / 'render-report.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
