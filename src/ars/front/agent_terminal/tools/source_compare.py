"""Build-mode renders against the source: a rec workspace's source frames (a replay's recorded cameras or the frames
rec sampled from the source video) and each rendered still's tone against the nearest-in-time frame
(SceneTools._render, ars_recording_render), and compare_frames: chosen source video frames beside the stills, returned as images."""
import json
from pathlib import Path


def source_frames(repo):
    """('recorded' | 'video', [{path, t_s, camera}]) of a rec workspace's source frames: a replay's recorded camera
    frames (input cameras.json, one camera each) or the frames rec sampled from the source video
    (.recon/video/*/index.json); (None, []) outside a rec workspace."""
    config = repo.workspace()
    if config is None:
        return None, []
    cameras = (config.get('inputs') or {}).get('cameras')
    if isinstance(cameras, str) and Path(cameras).is_file():
        frames = json.loads(Path(cameras).read_text(encoding='utf-8')).get('frames') or []
        rows = [dict(path=Path(cameras).parent / f['file'], t_s=float(f['t_s']), camera=f['camera'])
                for f in frames if f.get('camera')]
        if rows:
            return 'recorded', rows
    rows = [dict(path=index.parent / f['file'], t_s=float(f['t_s']), camera=None)
            for index in sorted((repo.root / '.recon' / 'video').glob('*/index.json'))
            for f in json.loads(index.read_text(encoding='utf-8')).get('frames') or []]
    return ('video', rows) if rows else (None, [])


def source_comparison(repo, stills):
    """Per still, its tone against the nearest-in-time source frame (image_content.compare): the same recorded camera
    in a replay, else the source video's sampled frames (cells line up only when the camera matches the video's)."""
    from PIL import Image
    import numpy as np
    from ars.base.contracts.render.camera import recorded_camera_id
    from ars.base.contracts.render.image_content import compare
    kind, frames = source_frames(repo)
    rows = []
    for still in stills:
        pool = [f for f in frames if kind == 'video' or recorded_camera_id(f['camera']) == still['view']]
        if not pool:
            continue
        frame = min(pool, key=lambda f: abs(f['t_s'] - still['time_s']))
        try:
            with Image.open(still['path']) as render, Image.open(frame['path']) as source:
                result = compare(np.asarray(render.convert('RGB')), np.asarray(source.convert('RGB')))
        except OSError:
            continue
        path = Path(frame['path'])
        rows.append(dict(view=still['view'], time_s=still['time_s'], frame=path.relative_to(repo.root).as_posix()
                         if path.is_relative_to(repo.root) else str(path), frame_t_s=frame['t_s'], frames=kind, **result))
    return rows


VIDEO_SUFFIXES = ('.mp4', '.mov', '.mkv')
PAIR_HEIGHT = 540  # px per side-by-side image (about 1,200 input tokens at 1,920 px wide)
PAIRS_RETURNED = 8  # images returned by one call; the others are written and listed only


def source_video(config):
    """The rec workspace's one source video (inputs root + manifest files); a ToolError when there is none or several."""
    from ..session.common import ToolError
    inputs = (config or {}).get('inputs') or {}
    videos = sorted(name for name in inputs.get('files') or {} if Path(name).suffix.lower() in VIDEO_SUFFIXES)
    if len(videos) != 1:
        raise ToolError(f'compare_frames needs one source video in the rec inputs; found {videos or "none"}')
    return Path(inputs['root']) / videos[0]


def video_frames(video, numbers):
    """{number: (t_s, RGB image)} of source video frames by decode index, the numbering of `rec video frames`
    (frame_<number>.jpg); t_s is relative to the first frame."""
    import av
    from ..session.common import ToolError
    wanted, out, origin = set(numbers), {}, None
    with av.open(str(video)) as container:
        for number, frame in enumerate(container.decode(container.streams.video[0])):
            t = frame.pts * frame.time_base
            origin = t if origin is None else origin
            if number in wanted:
                out[number] = (float(t - origin), frame.to_image().convert('RGB'))
                if len(out) == len(wanted):
                    break
    if len(out) != len(wanted):
        raise ToolError(f'compare_frames {sorted(wanted - set(out))}: past the last source video frame')
    return {number: out[number] for number in numbers}


def beside(source, render, left, right):
    """The source frame (left) and the render (right) at one height, each labelled in a bar above it."""
    from PIL import Image, ImageDraw
    height = min(PAIR_HEIGHT, render.height)
    halves = [image.resize((max(1, round(image.width * height / image.height)), height)) for image in (source, render)]
    bar, gap = 18, 4
    canvas = Image.new('RGB', (halves[0].width + gap + halves[1].width, height + bar), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for x, image, text in ((0, halves[0], left), (halves[0].width + gap, halves[1], right)):
        canvas.paste(image, (x, bar))
        draw.text((x + 4, 3), text, fill=(0, 0, 0))
    return canvas


def compare_requests(items, cameras):
    """compare_frames as [(frame, camera or None)]: N pairs frame N with every rendered camera, [N, "cam"] with that
    camera only, [N, "estimated"] with frame N's estimated camera (estimated_cameras); plain frames as many as
    `cameras` pair positionally (frames[i] with cameras[i])."""
    from ..session.common import ToolError
    pairs = [(item, None) if type(item) is int else tuple(item) if isinstance(item, list) and len(item) == 2 else None
             for item in items]
    if len(pairs) > PAIRS_RETURNED or any(p is None or type(p[0]) is not int or p[0] < 0 or not (p[1] is None or
                                          isinstance(p[1], str)) for p in pairs):
        raise ToolError(f'compare_frames: up to {PAIRS_RETURNED} items, each a source video frame number (>= 0) or '
                        '[frame, camera]')
    if cameras and ESTIMATED in cameras:
        raise ToolError(f'compare_frames: "{ESTIMATED}" pairs in compare_frames only ([N, "{ESTIMATED}"]), not in cameras')
    if cameras and len(cameras) == len(pairs) and all(camera is None for _, camera in pairs):
        pairs = [(frame, camera) for (frame, _), camera in zip(pairs, cameras)]
    if cameras and any(camera not in (None, ESTIMATED) and camera not in cameras for _, camera in pairs):
        raise ToolError(f'compare_frames: a paired camera is not in cameras {cameras}')
    return pairs


ESTIMATED = 'estimated'  # compare_frames [N, "estimated"]: frame N's own estimated camera


def estimated_cameras(repo, numbers):
    """{N: camera-rig row} for compare_frames [N, "estimated"]: frame N's camera as the scene's committed
    evidence/video.json `cameras` file estimates it, read by the reader CAM-01 uses (base.contracts.render.
    camera_estimates; frame identity by frame_id from evidence/video.json frames), as a world-fixed pinhole camera
    `estimated_<N>` for this render only."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from ars.base.contracts.scene.repo import resolve_reference
    from ars.base.contracts.render.camera_estimates import FORM, read_estimates
    from ..session.common import ToolError
    try:
        video = repo.root / 'evidence' / 'video.json'
        evidence = json.loads(video.read_text(encoding='utf-8')) if video.is_file() else {}
        ref = evidence.get('cameras')
        path = resolve_reference(repo.root, ref['path']) if isinstance(ref, dict) and isinstance(ref.get('path'), str) else None
        rows = read_estimates(path, evidence.get('frames') or ()) if path and path.is_file() else {}
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ToolError(f'compare_frames "{ESTIMATED}": cannot read the camera estimates of evidence/video.json: {exc}')
    missing = sorted(set(numbers) - set(rows))
    if missing:
        raise ToolError(f'compare_frames "{ESTIMATED}": no estimated camera for frames {missing}; the committed '
                        'evidence/video.json `cameras` file has ' + (f'frames {sorted(rows)}' if rows else 'none') +
                        f'; {FORM}')
    from ars.base.contracts.render.camera import Camera
    out = {}
    for number in numbers:
        row = rows[number]
        k, pose = np.asarray(row['K']), np.asarray(row['c2w'])
        try:
            scale = min(1., 2048 / max(row['width'], row['height']))  # rig rows are at most 2048 px a side
            q = Rotation.from_matrix(pose[:3, :3]).as_quat()
            camera = dict(id=f'{ESTIMATED}_{number}', model='pinhole', width=max(1, round(row['width'] * scale)),
                          height=max(1, round(row['height'] * scale)),
                          intrinsics={key: float(k[i, j] * scale) for key, (i, j) in
                                      dict(fx=(0, 0), fy=(1, 1), cx=(0, 2), cy=(1, 2)).items()},
                          mount=dict(kind='world', position=[float(x) for x in pose[:3, 3]],
                                     quaternion=[float(x) for x in q / np.linalg.norm(q)]))
            Camera.from_dict(camera)
        except (KeyError, TypeError, ValueError) as exc:
            raise ToolError(f'compare_frames "{ESTIMATED}": frame {number} estimate: {exc}; {FORM}')
        out[number] = camera
    return out


def frame_pairs(frames, stills, target, requests, skip=()):
    """Per requested (frame, camera or None = every rendered view but `skip`, the estimated views): the source frame
    beside that view's still nearest in time, written as <out stem>-frame<number>-<view>.jpg next to the stills; each
    row carries the advice-only image_content.colour of the still against its frame.
    Returns (rows, MCP image blocks of the first PAIRS_RETURNED)."""
    import base64
    import io
    import numpy as np
    from PIL import Image
    from ars.base.contracts.render.image_content import colour, problem, stats
    from ..session.common import ToolError
    rows, blocks = [], []
    views = list(dict.fromkeys(still['view'] for still in stills))
    for number, camera in dict.fromkeys(requests):
        t_s, source = frames[number]
        if camera is not None and camera not in views:
            raise ToolError(f'compare_frames: camera {camera} was not rendered; rendered {views}')
        for view in [camera] if camera else [v for v in views if v not in skip]:
            still = min((s for s in stills if s['view'] == view), key=lambda s: abs(s['time_s'] - t_s))
            with Image.open(still['path']) as image:
                rgb = image.convert('RGB')
            pair = beside(source, rgb, f'source frame {number} ({t_s:.2f} s)', f"render {view} ({still['time_s']:.2f} s)")
            pixels = np.asarray(rgb)
            measured = colour(pixels, np.asarray(source))
            why = problem(stats(pixels))
            data = io.BytesIO()
            pair.save(data, format='JPEG', quality=90)
            path = target.with_name(f'{target.stem}-frame{number}-{view}.jpg')
            path.write_bytes(data.getvalue())
            returned = len(blocks) < PAIRS_RETURNED
            if returned:
                blocks.append(dict(type='image', data=base64.b64encode(data.getvalue()).decode('ascii'), mimeType='image/jpeg'))
            rows.append(dict(frame=number, t_s=round(t_s, 3), view=view, still_s=still['time_s'], path=str(path),
                             size=list(pair.size), returned=returned, colour=measured))
            if why:
                rows[-1]['warning'] = f'{view} comparison for source frame {number} at {still["time_s"]:.2f} s is {why}'
    return rows, blocks
