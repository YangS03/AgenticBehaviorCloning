"""Input directories: a video-human-single input from a file-time cut, and a robot-withheld copy of a replay input."""
import json
import os
import re
import shutil
from pathlib import Path

import av

from ars.agent_workflows_verified.driver.input_edit import start_text, write_manifest


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


def trim(src, dst, start, end):
    partial = dst.with_suffix('.part.mp4')
    with av.open(str(src)) as source, av.open(str(partial), 'w') as output:
        stream = source.streams.video[0]
        stream.thread_type = 'AUTO'
        first = next(source.decode(stream)).pts
        source.seek(first + int(start / stream.time_base), stream=stream, backward=True)
        encoder = output.add_stream('libx264', rate=stream.average_rate)
        encoder.width, encoder.height = stream.width, stream.height
        encoder.pix_fmt = stream.codec_context.pix_fmt
        encoder.time_base = encoder.codec_context.time_base = stream.time_base
        encoder.options = {'crf': '16', 'preset': 'medium'}
        base = None
        for frame in source.decode(stream):
            t = float((frame.pts - first) * stream.time_base)
            if t < start - 1e-6:
                continue
            if t > end + 1e-6:
                break
            if base is None:
                base = frame.pts
            frame.pts -= base
            output.mux(encoder.encode(frame))
        output.mux(encoder.encode(None))
    partial.replace(dst)


def frame_times(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        pts = sorted(p.pts for p in container.demux(stream) if p.pts is not None)
        return [float((p - pts[0]) * stream.time_base) for p in pts], stream.width, stream.height, float(stream.average_rate)


def keyframes(path, times, out):
    picks = sorted({round(i * (len(times) - 1) / 8) for i in range(9)})
    with av.open(str(path)) as container:
        for n, frame in enumerate(container.decode(video=0)):
            if n in picks:
                frame.to_image().save(out / f'{n}.png')
    return picks


def write_input(root, media, window, view):
    """A media-only human2sim input: the cut video, its timestamps, nine key frames, cameras.json and the generic
    task.md (input_edit.start_text; no task sentence, robot or source line). Provenance stays outside the input."""
    root = Path(root)
    for directory in ('videos', 'timestamps', 'frames/ego'):
        (root / directory).mkdir(parents=True, exist_ok=True)
    start, end = window
    video = root / 'videos/ego.mp4'
    trim(media, video, start, end)
    times, width, height, fps = frame_times(video)
    write_json(root / 'timestamps/ego.json', dict(role='ego', sample=list(range(len(times))), t_s=times))
    picks = keyframes(video, times, root / 'frames/ego')
    frames = [dict(file=f'frames/ego/{n}.png', frame_id=n, width=width, height=height, intrinsic_matrix=None,
                   camera_to_world_opencv=None, status='unknown', camera='ego', role='ego', t_s=times[n],
                   sample=n, video='videos/ego.mp4', video_frame=n, extrinsics_verified=False) for n in picks]
    ego = bool(re.search('ego|first', view, re.I))
    note = ('Head-mounted first-person camera that moves throughout the video; intrinsics and camera-to-world '
            'extrinsics are unknown.' if ego else f'Camera view: {view}; intrinsics and extrinsics are unknown.')
    write_json(root / 'cameras.json', dict(calibration='unknown', note=note, frames=frames))
    (root / 'task.md').write_text(start_text(), encoding='utf-8', newline='\n')
    return dict(frames=len(times), duration_s=round(times[-1], 3), keyframes=picks, files=write_manifest(root) + 1)


# video-replay-compose: the Robots line that names no robot, and the recording fields that name the robot or the source episode
UNNAMED_ROBOTS = "Robots: the single robot seen in the videos; identify it yourself."
WITHHELD = ("robot", "episode_uuid", "source", "source_files")
NAMED_SCHEMA = "ars.droid-recording.v1"  # the v1 id names its dataset; a missing schema reads as v1 (base.contracts.recording.streams)


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def withhold_robot(src, out):
    """Write a video-replay-compose copy of a converted replay input: the same videos, frames, timestamps, cameras and
    recorded actions, with the robot and the source episode withheld (task.md profile, Robots and Source lines; recording
    `robot`, `episode_uuid`, `source`, `source_files`, and the v1 `schema` id). Files are hard links where the file
    system allows, else copies."""
    src, out = Path(src).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    for path in sorted(src.rglob("*")):
        relative = path.relative_to(src).as_posix()
        if not path.is_file() or relative in ("task.md", "recording.json", "manifest.json"):
            continue
        target = out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, target)
        except OSError:
            shutil.copy2(path, target)
    lines = (src / "task.md").read_text(encoding="utf-8").splitlines()
    task = [line for line in lines if not re.match(r"\s*(profile|Robots?|机器人|Source)\s*[:：]", line, re.I)]
    (out / "task.md").write_text("\n".join(["profile: video-replay-compose", *task, UNNAMED_ROBOTS]) + "\n", encoding="utf-8")
    recording = json.loads((src / "recording.json").read_text(encoding="utf-8"))
    withheld = [k for k in recording if k in WITHHELD or (k == "schema" and recording[k] == NAMED_SCHEMA)]
    _write_json(out / "recording.json", {k: v for k, v in recording.items() if k not in withheld})
    write_manifest(out)
    return dict(out=str(out), withheld=withheld)
