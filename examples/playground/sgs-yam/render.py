"""Quick render of one recorded YAM expert trial (nyx_fast rasteriser, no path tracing): mp4 + stills at phase ends.

    PYTHONPATH=src python examples/playground/sgs-yam/render.py --root <scene root> --trial 0 --device cuda:0 \
        [--camera side] [--stills turn hold] [--size 1280 720] [--out <dir>]

Writes <out>/<task>-<camera>.mp4 and <task>-<camera>-final-<seconds>s.png for each named phase (the time the phase
ended in the trial's trace). The look (dark table, two directional lights) is the one sgs-gear/render.py uses.
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'sgs-gear'))
from render import APPEARANCE  # noqa: E402  (sgs-gear/render.py)


def trial_record(root, index):
    for path in sorted(root.glob('report-*.json')):
        for result in json.loads(path.read_bytes())['results']:
            if result['trial'] == index:
                return result
    raise SystemExit(f'trial {index} is not in {root}/report-*.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--trial', type=int, default=0)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--camera', default='side')
    parser.add_argument('--stills', nargs='*', default=[])
    parser.add_argument('--size', nargs=2, type=int, default=[1280, 720])
    parser.add_argument('--crf', type=int, default=26)
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()
    from ars.app.runtime.media.recording import render_recording
    root = args.root.resolve()
    record = trial_record(root, args.trial)
    task = json.loads((root / 'task.json').read_bytes())['name']
    hz = json.loads((root / 'scene.json').read_bytes())['control_hz']
    out = (args.out or root / 'video').resolve()
    out.mkdir(parents=True, exist_ok=True)
    appearance = out / 'appearance.json'
    appearance.write_text(json.dumps(APPEARANCE, indent=1) + '\n', encoding='utf-8')
    ends = {row['phase']: row['step'] / hz for row in record['trace']}
    stills = [round(ends[p], 2) for p in args.stills if p in ends]
    video = out / f'{task}-{args.camera}.mp4'
    rendered = render_recording(Path(record['run']), video, scene=root / 'scene.json', renderer='nyx_fast', cameras=[args.camera],
                                fps=30, speed=1., size=tuple(args.size), device=args.device, cache=root / 'cache',
                                appearance=appearance, overlay=False, stills=stills, encoder=dict(crf=args.crf, preset='medium'))
    print(json.dumps(dict(video=str(video), status=rendered['status'], frames=rendered.get('frames'), stills=stills,
                          success=record['success'], success_step=record['success_step'], problems=rendered['problems'][:3])))


if __name__ == '__main__':
    main()
