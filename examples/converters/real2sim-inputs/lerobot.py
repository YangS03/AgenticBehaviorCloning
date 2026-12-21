"""LeRobot rollout -> ARS input directory (recording v2, offline); dataset stream semantics live in lerobot_streams.json beside this file.

Run from a checkout: python examples/converters/real2sim-inputs/lerobot.py ROLLOUT_DIR OUT_DIR [--profile ...]
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess

from ars.base.process.ffmpeg import resolve_ffmpeg

SPEC_FILE = Path(__file__).resolve().with_name('lerobot_streams.json')


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def _sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):h.update(block)
    return h.hexdigest()


def load_control(rollout_dir):
    """Read the column dump, or lazily read the two parquet tables."""
    src = Path(rollout_dir)
    if (src / 'control.json').exists():
        return json.loads((src / 'control.json').read_text(encoding='utf-8'))
    import pyarrow.parquet as pq
    result = {}
    for name in ('actions', 'states'):
        table = pq.read_table(src / (name + '.parquet'))
        result[name] = {c: table.column(c).to_pylist() for c in table.column_names
                        if c in ('timestamp', 'frame_index') or c.startswith(('action', 'observation.state'))}
    result['source_sha256'] = {name + '.parquet': _sha(src / (name + '.parquet')) for name in ('actions', 'states')}
    return result


def apply_spec(columns, spec):
    """Return (streams, initial) from an actions/states column dump and dataset spec."""
    result, initial = {}, {}
    for name, entry in spec['streams'].items():
        column = entry['column']
        table = columns['actions' if entry['role'] == 'action' else 'states']
        start, stop = entry['slice']
        scale = math.pi / 180 if entry.get('input_unit') == 'deg' else 1.
        values = [[float(x) * scale for x in (row if isinstance(row, list) else [row])[start:stop]] for row in table[column]]
        stream = {key: entry[key] for key in ('kind', 'role', 'names', 'unit', 'frame', 'rotation', 'note') if key in entry}
        stream.update(values=values, source=f'{column}[{start}:{stop}]')
        if any(len(row) != len(stream['names']) for row in values):raise ValueError(f'streams.{name}.values: width')
        result[name] = stream
        if entry['role'] == 'state':initial[name] = values[0]
    for name, entry in spec['streams'].items():
        if 'state_stream' in entry:initial[name] = initial[entry['state_stream']]
    return result, initial


def recording(meta, columns, spec):
    """Build v2 control data without decoding video."""
    mapped, initial = apply_spec(columns, spec)
    raw = columns['actions']['timestamp']
    times = [float(t - raw[0]) for t in raw]
    if not times or times[0] != 0 or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('control.t_s: order')
    for name, stream in mapped.items():
        if len(stream['values']) != len(times):raise ValueError(f'streams.{name}.values: rows')
    state_times = columns['states']['timestamp']
    if len(raw) != len(state_times) or any(abs(a - b) > 1e-5 for a, b in zip(raw, state_times)):
        raise ValueError('states.timestamp: differs from control.t_s')
    principal = meta.get('main_view') or meta['views'][0]['file']
    principal = next(v['name'] for v in meta['views'] if principal in (v['file'], v['name']))
    cameras = {v['name']: dict(role=v['name'], video=v['file'], frames=[], t_s=[],
        leading_extra_frames=int(v.get('leading_extra_frames') or 0)) for v in meta['views']}
    result = dict(schema='ars.recording.v2',
        source=dict(dataset=meta['source_dataset'], url=meta['source_url'], revision=meta['source_revision'],
                    episode=meta['episode_index'], license=meta['license']),
        robot=dict(description=meta['robot']), control=dict(t_s=times), streams=mapped, initial=initial,
        principal_camera=principal, cameras=cameras,
        world_frame='unverified: camera-to-world calibration is absent; stream frames are recorded separately',
        source_files=columns.get('source_sha256', {}))
    if spec.get('note'):result['robot']['note'] = spec['note']
    return result


def _decode(path, keep=None):
    import av
    images, count = {}, 0
    with av.open(str(path)) as container:
        codec = container.streams.video[0].codec_context.name
        for frame in container.decode(video=0):
            if keep is not None and count in keep:images[count] = frame.to_image()
            count += 1
    return count, codec, images


def _videos(src, out, meta, rec, ffmpeg):
    # Ported from the rollout prep converter: trim preceding-episode frames before pairing.
    for folder in ('videos', 'timestamps', 'frames'):(out / folder).mkdir()
    frames, alignment = [], {}
    times = rec['control']['t_s']
    for vi, view in enumerate(meta['views']):
        name, extra = view['name'], int(view.get('leading_extra_frames') or 0)
        source, target = src / view['file'], out / 'videos' / (name + '.mp4')
        try:
            count, codec, _ = _decode(source)
            decodable = count > 0
        except Exception:
            decodable = False
        if decodable and not extra:
            shutil.copyfile(source, target)
            handling = 'original bytes'
        else:
            vf = f"select='gte(n\\,{extra})',setpts=N/FRAME_RATE/TB" if extra else 'null'
            ffmpeg = ffmpeg or resolve_ffmpeg()
            subprocess.run([ffmpeg, '-hide_banner', '-y', '-i', str(source), '-map', '0:v:0',
                '-vf', vf, '-r', f"{view['fps']:g}", '-c:v', 'libx264', '-crf', '18', '-preset', 'medium',
                '-pix_fmt', 'yuv420p', '-an', str(target)], check=True, capture_output=True)
            handling = f'transcoded to H.264 (crf 18); {extra} preceding frames dropped'
            count, codec, _ = _decode(target)
        ts = [i / float(view['fps']) for i in range(count)]
        control = [min(i, len(times) - 1) for i in range(count)]
        track = dict(role=name, sample=list(range(count)), t_s=ts, control_sample=control,
            control_offset_ms=[(t - times[c]) * 1000 for t, c in zip(ts, control)],
            dropped_samples=list(range(count, len(times))), pairing_verified=False,
            pairing='video frame i -> dataset step i (LeRobot frame_index); t_s = i / fps',
            video_source=dict(file=view['file'], codec=view['codec'], sha256=_sha(source),
                              handling=handling, leading_extra_frames_dropped=extra))
        _write(out / 'timestamps' / (name + '.json'), track)
        selected = sorted({round(i * (count - 1) / 8) for i in range(9)})
        _, _, images = _decode(target, set(selected))
        (out / 'frames' / name).mkdir()
        ids = []
        for i in selected:
            fid = vi * 100000 + i
            image = out / 'frames' / name / f'{fid}.png'
            images[i].save(image)
            ids.append(fid)
            frames.append(dict(file=image.relative_to(out).as_posix(), frame_id=fid,
                width=images[i].width, height=images[i].height, intrinsic_matrix=None,
                camera_to_world_opencv=None, status='unknown', camera=name, role=name,
                t_s=ts[i], sample=i, video=f'videos/{name}.mp4', video_frame=i,
                control_sample=control[i], extrinsics_verified=False))
        rec['cameras'][name] = dict(role=name, frames=ids, t_s=[ts[i] for i in selected],
                                   video=f'videos/{name}.mp4', timestamps=f'timestamps/{name}.json')
        alignment[name] = dict(role=name, frames=count, samples=len(times), duration_s=ts[-1],
            first_offset_s=0., last_offset_s=ts[-1] - times[-1],
            nearest_control_max_abs_ms=max(abs(x) for x in track['control_offset_ms']),
            dropped_samples=track['dropped_samples'], pairing_verified=False, codec=codec, handling=handling)
    rec['alignment'] = alignment
    _write(out / 'cameras.json', dict(calibration='unknown',
        note='No calibration in the source dataset; intrinsics and camera-to-world extrinsics are unknown.', frames=frames))


def convert(rollout_dir, out_dir, *, spec=None, robots=None, ffmpeg=None, profile='video-replay', recording_only=False):
    """Write an input directory, or only recording.json alongside existing rollout videos."""
    src, out = Path(rollout_dir), Path(out_dir)
    meta = json.loads((src / 'meta.json').read_text(encoding='utf-8'))
    if spec is None:
        spec = json.loads(SPEC_FILE.read_text(encoding='utf-8'))[meta['source_dataset']]
    rec = recording(meta, load_control(src), spec)
    out.mkdir(parents=True, exist_ok=recording_only)
    if recording_only:
        # Relative source paths remain usable when the JSON is written elsewhere.
        if out.resolve() != src.resolve():
            for view in meta['views']:rec['cameras'][view['name']]['video'] = str((src / view['file']).resolve())
        _write(out / 'recording.json', rec)
        return rec
    _videos(src, out, meta, rec, ffmpeg)
    if robots is None:robots = spec.get('robots_line', f"{meta['robot']}.")
    (out / 'task.md').write_text(f"profile: {profile}\n{meta['task_instruction'].strip()}\nRobots: {robots}\n"
        f"Source: real-robot rollout, LeRobot dataset {meta['source_dataset']} ({meta['source_revision']}) "
        f"episode {meta['episode_index']}; scene: {meta.get('scene_description', '')}. Cameras are uncalibrated.\n", encoding='utf-8')
    if profile in ('video-replay', 'video-replay-compose'):_write(out / 'recording.json', rec)
    _write(out / 'manifest.json', dict(files=[dict(path=p.relative_to(out).as_posix(), sha256=_sha(p))
        for p in sorted(out.rglob('*')) if p.is_file()]))
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('rollout_dir', type=Path)
    parser.add_argument('out_dir', type=Path)
    parser.add_argument('--spec', type=Path, help='dataset-id keyed stream spec file')
    parser.add_argument('--robots', help='task.md Robots line (overrides dataset spec)')
    parser.add_argument('--ffmpeg', help='ffmpeg executable (overrides automatic lookup)')
    parser.add_argument('--profile', choices=('video-replay', 'video-replay-compose', 'video-task'), default='video-replay')
    parser.add_argument('--recording-only', action='store_true')
    parser.add_argument('--extract-control', action='store_true', help='write the column dump to out_dir/control.json')
    args = parser.parse_args()
    if args.extract_control:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        _write(args.out_dir / 'control.json', load_control(args.rollout_dir))
        return
    spec = None
    if args.spec:
        meta = json.loads((args.rollout_dir / 'meta.json').read_text(encoding='utf-8'))
        spec = json.loads(args.spec.read_text(encoding='utf-8'))[meta['source_dataset']]
    rec = convert(args.rollout_dir, args.out_dir, spec=spec, robots=args.robots, ffmpeg=args.ffmpeg,
                  profile=args.profile, recording_only=args.recording_only)
    print(json.dumps(dict(out=str(args.out_dir), samples=len(rec['control']['t_s']), streams=list(rec['streams']))))


if __name__ == '__main__':main()
