"""Input metadata without raw trajectories or image arrays (build tier)."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from ars.agent_workflows_verified.driver.replay import clock
from ars.base.contracts.recording.streams import streams


FIELD_TAGS = {'*': 'world', 'files': 'structure', 'task': 'meta'}


def video_info(path):
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        return dict(fps=float(stream.average_rate), frames=stream.frames,
                    duration_s=float(stream.duration * stream.time_base), resolution=[stream.width, stream.height])


def summarize(inputs, task):
    files = [dict(path=p.relative_to(inputs).as_posix(), bytes=p.stat().st_size)
             for p in sorted(inputs.rglob('*')) if p.is_file()]
    videos = [dict(path=f['path'], **video_info(inputs/f['path'])) for f in files
              if Path(f['path']).suffix.lower() in {'.mp4', '.mov', '.mkv', '.avi'}]
    recording_path = inputs/'recording.json'
    recording = json.loads(recording_path.read_text(encoding="utf-8")) if recording_path.exists() else {}
    tracks = {c['video']: c['timestamps'] for c in recording.get('cameras', {}).values() if 'timestamps' in c}
    for video in videos:
        video['duration_source'] = 'container'
        if video['path'] in tracks:
            timestamps = json.loads((inputs/tracks[video['path']]).read_text(encoding="utf-8"))['t_s']
            video.update(container_duration_s=video['duration_s'], duration_s=timestamps[-1]-timestamps[0],
                         duration_source='timestamps')
    cameras = {}
    path = inputs/'cameras.json'
    if path.exists():
        for frame in json.loads(path.read_text(encoding="utf-8")).get('frames', []):
            key = str(frame.get('camera', frame['frame_id']))
            cameras[key] = dict(id=key, resolution=[frame['width'], frame['height']],
                                status=frame.get('status', 'given'), extrinsics_verified=frame.get('extrinsics_verified'))
    else:
        cameras = {v['path']: dict(id=v['path'], resolution=v['resolution'], status='inferred (pending)') for v in videos}
    result = dict(tags=['world', 'structure'], files=files, videos=videos, cameras=list(cameras.values()), task=task)
    if recording:
        times, period, assumption = clock(recording, inputs/videos[0]['path'] if videos else None)
        ranges = lambda values: [[round(min(v), 6), round(max(v), 6)] for v in zip(*values)]
        result['recording'] = dict(samples=len(times), duration_s=round(times[-1]-times[0], 6),
            streams=[dict(name=name, kind=stream['kind'], role=stream['role'], width=len(stream['names']),
                          ranges=ranges(stream['values'])) for name, stream in streams(recording).items()],
            clock_assumption=assumption)
    return result


def compact(summary, path):
    lines = ['Details: '+path.name, 'Task: '+summary['task'].strip()]
    for v in summary['videos']:
        timing = (f"{v['duration_s']:.2f} s by timestamps (container {v['fps']:g} fps)"
                  if v['duration_source'] == 'timestamps' else f"{v['duration_s']:.2f} s, {v['fps']:g} fps (container)")
        lines.append(f"Video {Path(v['path']).stem}: {v['frames']} frames, {timing}")
    cameras = defaultdict(list)
    for c in summary['cameras']:
        cameras[(*c['resolution'], c['status'], c.get('extrinsics_verified'))].append(c['id'])
    for (width, height, status, verified), ids in cameras.items():
        note = '; extrinsics unverified' if verified is False else ''
        lines.append(f"Cameras {','.join(ids)}: {width}x{height}, {status}{note}")
    if 'recording' in summary:
        r = summary['recording']
        lines.append(f"Recording: {r['samples']} samples, {r['duration_s']:g} s")
        for stream in r['streams']:
            ranges = ','.join(f'{lo:.4g}..{hi:.4g}' for lo, hi in stream['ranges'])
            lines.append(f"Stream {stream['name']}: {stream['kind']}, width {stream['width']}; [{ranges}]")
        if r['clock_assumption']:lines.append(r['clock_assumption'])
    directories = defaultdict(list)
    for f in summary['files']:directories[Path(f['path']).parent.as_posix()].append(f)
    groups = []
    for directory, files in directories.items():
        types = Counter(Path(f['path']).suffix.lstrip('.') or 'extensionless' for f in files)
        size = sum(f['bytes'] for f in files)
        size = f'{size/1e6:.1f} MB' if size >= 1e6 else f'{size/1e3:.1f} KB'
        groups.append(f"{directory}: "+', '.join(f'{n} {ext}' for ext, n in sorted(types.items()))+', '+size)
    lines.append('Files: '+'; '.join(groups))
    text = '\n'.join(lines)
    if len(text.encode('utf-8')) > 2048:
        suffix = '\n[truncated; full metadata in inputs_summary.json]'
        text = text.encode('utf-8')[:2048-len(suffix.encode())].decode('utf-8', errors='ignore')+suffix
    return text
