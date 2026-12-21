"""Whole-frame contact sheets from a video, run on the frame host (PyAV + Pillow).

Only the tile width (resolution) and the sampling interval change; frames are never cropped, recoloured or
recompressed with a custom quality (Pillow's default JPEG settings). Each tile carries its time in seconds from the
clip start in its top-left corner. Output on stdout: one JSON object {"sheets": [{"name", "b64", "w", "h"}],
"frames": [t, ...], "interval": s, "width": px}.

usage: python -m ars.agent_workflows_verified.flows.knowledge_growth.video.frames --video V --origin T0 --t0 A --t1 B
       --interval S --width W [--rotate 0|180] [--max-frames N] [--prefix P] [--save DIR]
Times --t0/--t1 are clip times (seconds after --origin, the clip start inside the video)."""
import argparse
import base64
import io
import json
import math
import os
import sys
import time
from pathlib import Path

MAX_SIDE = 2048  # largest sheet side in px
LABEL_PX = 15


def plan(t0, t1, interval, max_frames):
    """Sample times in [t0, t1]: one every `interval` s; thinned evenly to `max_frames` when there are more."""
    if t1 < t0:
        t0, t1 = t1, t0
    n = int(math.floor((t1 - t0) / interval + 1e-9)) + 1 if interval > 0 else 1
    times = [t0 + k * interval for k in range(n)]
    if len(times) > max_frames:
        step = (t1 - t0) / max(1, max_frames - 1)
        times = [t0 + k * step for k in range(max_frames)]
    return [round(t, 3) for t in times]


def layout(n, tile_w, tile_h):
    """(cols, rows per sheet) so that a sheet stays within MAX_SIDE."""
    cols = max(1, min(n, MAX_SIDE // tile_w, 8))
    rows = max(1, MAX_SIDE // tile_h)
    return cols, rows


def _font():
    from PIL import ImageFont
    for p in ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 'C:/Windows/Fonts/arialbd.ttf'):
        try:
            return ImageFont.truetype(p, LABEL_PX)
        except OSError:
            pass
    return ImageFont.load_default()


def grab(video, times_abs, rotate=0):
    """(t_abs, PIL image) per requested time: the first decoded frame at or after it. Decodes forward from one seek
    when the samples are dense, and seeks per sample when they are sparse."""
    import av
    out = []
    with av.open(str(video)) as c:
        st = c.streams.video[0]
        rate = float(st.average_rate or 30)
        dense = len(times_abs) > 1 and (times_abs[-1] - times_abs[0]) / max(1, len(times_abs) - 1) < 2.0
        pending = list(times_abs)

        def frames_from(t):
            c.seek(int(max(0.0, t - 1.0) / st.time_base), stream=st)
            for f in c.decode(video=0):
                if f.pts is not None:
                    yield float(f.pts * st.time_base), f

        if dense:
            it = frames_from(pending[0])
            for ft, f in it:
                while pending and ft >= pending[0] - 0.5 / rate:
                    out.append((pending.pop(0), f.to_image()))
                if not pending:
                    break
        else:
            for t in pending:
                for ft, f in frames_from(t):
                    if ft >= t - 0.5 / rate:
                        out.append((t, f.to_image()))
                        break
    if rotate == 180:
        out = [(t, im.rotate(180)) for t, im in out]
    return out


def sheets(tiles, tile_w, prefix='sheet'):
    """Lay (image, label) tiles out on as few sheets as fit within MAX_SIDE; returns [(name, PIL sheet)]."""
    from PIL import Image, ImageDraw
    font = _font()
    tile_h = round(tile_w * tiles[0][0].height / tiles[0][0].width)
    cols, rows = layout(len(tiles), tile_w, tile_h)
    per = cols * rows
    out = []
    for j in range(0, len(tiles), per):
        part = tiles[j:j + per]
        S = Image.new('RGB', (cols * tile_w, math.ceil(len(part) / cols) * tile_h), 'white')
        for i, (im, txt) in enumerate(part):
            t = im.resize((tile_w, tile_h))
            d = ImageDraw.Draw(t)
            w = d.textlength(txt, font=font)
            d.rectangle([0, 0, w + 6, LABEL_PX + 3], fill='black')
            d.text((3, 1), txt, fill='white', font=font)
            S.paste(t, ((i % cols) * tile_w, (i // cols) * tile_h))
        out.append((f'{prefix}_{j // per:02d}.jpg', S))
    return out


class CachedClip:
    def __init__(self, clip):
        import av
        self.times, self.frames = [], []
        self.rotate = clip.get('rotate', 0)
        origin = clip['origin']
        with av.open(clip['video']) as container:
            stream = container.streams.video[0]
            self.tolerance = 0.5 / float(stream.average_rate or 30)
            container.seek(int(max(0, origin - 1) / stream.time_base), stream=stream)
            for frame in container.decode(video=0):
                if frame.pts is None:
                    continue
                t = float(frame.pts * stream.time_base)
                if t >= origin - self.tolerance:
                    self.times.append(t)
                    self.frames.append(frame)
                if t >= origin + clip['duration_s']:
                    break

    def grab(self, times):
        from bisect import bisect_left
        out = []
        for t in times:
            i = bisect_left(self.times, t - self.tolerance)
            if i < len(self.frames):
                im = self.frames[i].to_image()
                out.append((t, im.rotate(180) if self.rotate == 180 else im))
        return out


def run(video, origin, t0, t1, interval, width, rotate=0, max_frames=48, prefix='sheet', save=None, cache=None, binary=False):
    started = time.monotonic()
    times = plan(t0, t1, interval, max_frames)
    absolute = [origin + t for t in times]
    got = cache.grab(absolute) if cache is not None else grab(video, absolute, rotate)
    digits = 1 if interval >= 1 else (2 if interval >= 0.1 else 3)
    tiles = [(im, f'{t - origin:.{digits}f}s') for t, im in got]
    res = {'frames': [round(t - origin, 3) for t, _ in got], 'interval': interval, 'width': width, 'sheets': []}
    for name, S in (sheets(tiles, width, prefix) if tiles else []):
        buf = io.BytesIO()
        S.save(buf, format='JPEG', progressive=binary)
        if save:
            Path(save).mkdir(parents=True, exist_ok=True)
            path = Path(save) / name
            tmp = path.with_suffix(f'.{os.getpid()}.tmp')
            tmp.write_bytes(buf.getvalue())
            tmp.replace(path)
        data = buf.getvalue()
        sheet = dict(name=name, w=S.width, h=S.height, nbytes=len(data))
        if binary:
            sheet['data'] = data
        else:
            sheet['b64'] = base64.b64encode(data).decode()
        res['sheets'].append(sheet)
    res['render_s'] = time.monotonic() - started
    return res


def serve():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock
    clips = {}
    output = Lock()

    def handle(seq, request):
        key = request['clip']
        try:
            if request['op'] == 'prepare':
                clips[key] = CachedClip(request['source'])
                result = {}
            elif request['op'] == 'release':
                clips.pop(key, None)
                result = {}
            else:
                if key not in clips:  # First call after a transport reconnect.
                    clips[key] = CachedClip(request['source'])
                result = {'spans': [run(None, cache=clips[key], binary=True, **span) for span in request['spans']]}
        except Exception as exc:
            result = {'error': str(exc)}
        images = [sheet.pop('data') for span in result.get('spans', []) for sheet in span['sheets']]
        with output:
            print(json.dumps([seq, result]), flush=True)
            sys.stdout.buffer.writelines(images)
            sys.stdout.buffer.flush()

    with ThreadPoolExecutor() as pool:
        print('ready', flush=True)
        for line in sys.stdin.buffer:
            pool.submit(handle, *json.loads(line))


def main(argv=None):
    if (sys.argv[1:] if argv is None else argv) == ['--serve']:
        serve()
        return 0
    p = argparse.ArgumentParser(prog='frames', description=__doc__.splitlines()[0])
    p.add_argument('--video', required=True)
    p.add_argument('--origin', type=float, default=0.0)
    p.add_argument('--t0', type=float, required=True)
    p.add_argument('--t1', type=float, required=True)
    p.add_argument('--interval', type=float, required=True)
    p.add_argument('--width', type=int, required=True)
    p.add_argument('--rotate', type=int, default=0)
    p.add_argument('--max-frames', type=int, default=48)
    p.add_argument('--prefix', default='sheet')
    p.add_argument('--save')
    a = p.parse_args(argv)
    json.dump(run(a.video, a.origin, a.t0, a.t1, a.interval, a.width, a.rotate, a.max_frames, a.prefix, a.save), sys.stdout)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
