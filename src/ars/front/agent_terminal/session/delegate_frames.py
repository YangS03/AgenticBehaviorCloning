"""The source video and frame ranges a delegated worker gets (session/delegate.py): the scene's rec
workspace videos, `frames` validated against the video's frame count, the text of its opening message, and the frames
it sampled with `rec video frames --out <its .agent>/video`."""
import functools
import json
import math
from pathlib import Path

from .common import ToolError

MAX_FRAME_RANGES = 16
VIDEO_SUFFIXES = frozenset({'.mp4', '.mov', '.mkv', '.avi', '.webm'})
FRAMES_DIR = 'video'  # the worker's cwd (its .agent/) relative `rec video frames --out video` of worker.md


def source_videos(repo):
    """(inputs root, sorted video names relative to it) of the scene's rec workspace; (None, []) outside one."""
    config = repo.workspace() if hasattr(repo, 'workspace') else None
    inputs = (config or {}).get('inputs') or {}
    if not inputs.get('root'):
        return None, []
    return Path(inputs['root']), sorted(n for n in inputs.get('files') or {} if Path(n).suffix.lower() in VIDEO_SUFFIXES)


@functools.lru_cache(maxsize=8)
def _frame_times(path, size, mtime_ns):
    from ars.base.project.media import frame_times
    return frame_times(path)


def _ms(t, rounding):
    return f'{rounding(t * 1000) / 1000:.3f}'


def worker_frames(root, videos, frames, video):
    """The worker's source video(s) and frame ranges: [{video, count, ranges, times, chosen}] (chosen False: the whole
    video, no ranges given), or [] without a source video. `times` are [t0, t1] strings for rec video frames that
    select exactly the range's frames (t0 rounded down, t1 up to the millisecond)."""
    if video is not None and video not in videos:
        raise ToolError(f"video {video!r} is not a source video of the scene inputs ({', '.join(videos) or 'none'})")
    if frames is None:
        names = [video] if video is not None else videos
    elif video is None and len(videos) != 1:
        raise ToolError('frames: the scene inputs have no source video' if not videos else
                        f"frames: name the video ({', '.join(videos)})")
    else:
        names = [video or videos[0]]
    if frames is not None and (not isinstance(frames, list) or not 1 <= len(frames) <= MAX_FRAME_RANGES or not all(
            isinstance(r, list) and len(r) == 2 and all(isinstance(v, int) and not isinstance(v, bool) for v in r)
            for r in frames)):
        raise ToolError(f'frames must be 1-{MAX_FRAME_RANGES} [first, last] pairs of source frame numbers')
    out = []
    for name in names:
        path = (root / name).resolve()
        try:
            stat = path.stat()
            times = _frame_times(str(path), stat.st_size, stat.st_mtime_ns)
        except Exception as exc:  # a missing or unreadable video (OSError, PyAV's errors)
            raise ToolError(f'source video {name}: {type(exc).__name__}: {exc}') from None
        last = len(times) - 1
        ranges = [[0, last]] if frames is None else [list(r) for r in frames]
        for first, end in ranges:
            if not 0 <= first <= end <= last:
                raise ToolError(f'frames [{first}, {end}] out of range: {name} has {len(times)} frames, numbered 0-{last}'
                                + (' (first after last)' if first > end else ''))
        out.append(dict(video=name, count=len(times), ranges=ranges, chosen=frames is not None,
                        times=[[_ms(times[a], math.floor), _ms(times[b], math.ceil)] for a, b in ranges]))
    return out


def format_frames(frames):
    if not frames:
        return 'none (the inputs have no source video)'
    parts = []
    for f in frames:
        spans = ', '.join(f'{a}-{b} (t {t0}-{t1} s)' for (a, b), (t0, t1) in zip(f['ranges'], f['times']))
        parts.append(f"`{f['video']}` frames {spans}" + ('' if f['chosen'] else ', the whole video (no ranges given)'))
    return '; '.join(parts)


def frames_viewed(folder):
    """[{video, frames}] of every frame folder the worker sampled anywhere under its `folder` (the index.json that rec
    video frames/strip writes, whatever --out it chose; T27 workers used .agent/video0/, video1/). The worker can write
    there: an unreadable index, or one not shaped like rec's, is skipped, as are rows without a frame."""
    out = []
    for index in sorted(Path(folder).rglob('index.json')):
        try:
            data = json.loads(index.read_text(encoding='utf-8'))
        except (OSError, ValueError):  # UnicodeDecodeError is a ValueError
            continue
        video, rows = (data.get('video'), data.get('frames')) if isinstance(data, dict) else (None, None)
        if not isinstance(video, dict) or not isinstance(rows, list):
            continue
        frames = [r['frame'] for r in rows if isinstance(r, dict) and isinstance(r.get('frame'), int)]
        out.append(dict(video=video.get('file') if isinstance(video.get('file'), str) else None, frames=frames))
    return out

