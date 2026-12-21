"""Section/plan view helper for `ars_recording_render(section=...)` (built-in Warp raycaster via `ars render-view`)."""
import asyncio
import base64 as b64
import io
import json
from pathlib import Path
import tempfile

from ..session.common import ToolError
from .source_compare import source_video, video_frames


RECORDING_RENDER_PROPS = {
    'samples': {'type': 'string'},
    'out': {'type': 'string', 'description': 'Recording basename ending in .mp4, including for stills alone; section requires .png.'},
    'renderer': {'type': 'string'},
    'cameras': {'type': 'array', 'items': {'type': 'string'}},
    'stills': {'type': 'array', 'items': {'type': 'number'}},
    'video': {'type': 'boolean'},
    'options': {'type': 'object'}, 'fps': {'type': 'integer'}, 'speed': {'type': 'number'},
    'width': {'type': 'integer'}, 'height': {'type': 'integer'},
    'start': {'type': 'number'}, 'end': {'type': 'number'},
    'appearance': {'type': 'string'},
    'view': {'type': 'string', 'enum': ['final', 'physics']},
    'check_geometry': {'type': 'boolean'},
    'compare_frames': {'type': 'array', 'items': {'type': ['integer', 'array']}, 'description': 'N|[N,cam|"estimated"]'},
    'section': {'type': 'object', 'description': 'Section PNG options: view,box,focus,hide,only,persp,reach,beside. Omit recording width and height.'},
}

SECTION_KEYS = frozenset({'view', 'box', 'focus', 'hide', 'only', 'persp', 'reach', 'beside'})
SECTION_TAGS = {
    **dict.fromkeys(('persp', 'section', 'focus', 'm_per_px', 'frame_box', 'cut_face_px', 'image_size', 'beside'), 'meta'),
    'image': 'image-any',
    'visible': 'structure',
    'reach': 'world',
    'reach_line': 'world',
}


def validate_section_call(target, section, kwargs):
    """Refuse non-.png outputs or recording-only parameters when `section` is passed to `ars_recording_render`."""
    if target.suffix.lower() != '.png':
        raise ToolError('out with section must name a .png file')
    bad = [k for k, v in kwargs.items() if k not in ('renderer', 'view') and v not in (None, False)]
    if kwargs.get('renderer', 'auto') != 'auto':
        bad.append('renderer')
    if kwargs.get('view', 'final') != 'final':
        bad.append('view')
    if bad:
        raise ToolError(f"section uses the built-in raycaster and does not combine with: {', '.join(bad)}")


def build_cli_args(scene_root, target, section):
    """Validate `section` dict and return (cli_args, beside_frame_num_or_None)."""
    if not isinstance(section, dict):
        raise ToolError('section must be an object with keys from: view, box, focus, hide, only, persp, reach, beside')
    unknown = sorted(set(section) - SECTION_KEYS)
    if unknown:
        raise ToolError(f"section has unknown key(s): {', '.join(unknown)} (allowed: {', '.join(sorted(SECTION_KEYS))})")
    args = ['--scene', scene_root, '--out', target]
    side = section.get('view', 'top')
    if isinstance(side, list) and len(side) == 3 and all(type(x) in (int, float) for x in side):
        side = ','.join(str(x) for x in side)
    elif not isinstance(side, str) or not side.strip():
        raise ToolError('section.view: top|bottom|+x|-x|+y|-y or DX,DY,DZ')
    args += ['--view', side]
    if 'persp' in section:
        if type(section['persp']) is not bool:
            raise ToolError('section.persp must be a boolean')
        if section['persp']:
            args.append('--persp')
    if 'box' in section and section['box'] is not None:
        box = section['box']
        if isinstance(box, list) and len(box) == 6:
            parts = []
            for x in box:
                if x is None or x == '-':
                    parts.append('-')
                elif type(x) in (int, float):
                    parts.append(str(x))
                else:
                    raise ToolError('section.box: six numbers or "-" / null')
            box = ','.join(parts)
        elif not isinstance(box, str):
            raise ToolError('section.box: "X0,Y0,Z0,X1,Y1,Z1" or 6-item list')
        args += ['--section', box]
    if 'focus' in section and section['focus'] is not None:
        focus = section['focus']
        if isinstance(focus, list) and len(focus) == 6 and all(type(x) in (int, float) for x in focus):
            focus = ','.join(str(x) for x in focus)
        elif isinstance(focus, list) and focus and all(isinstance(x, str) for x in focus):
            focus = ','.join(focus)
        elif not isinstance(focus, str):
            raise ToolError('section.focus: glob(s) or 6-number bbox')
        args += ['--focus', focus]
    if 'hide' in section and section['hide'] is not None:
        hide = section['hide']
        if isinstance(hide, list) and all(isinstance(x, str) for x in hide):
            hide = ','.join(hide)
        elif not isinstance(hide, str):
            raise ToolError('section.hide: glob string or list of globs')
        if hide:
            args += ['--hide', hide]
    if 'only' in section and section['only'] is not None:
        if not isinstance(section['only'], str):
            raise ToolError('section.only: glob string')
        if section['only']:
            args += ['--only', section['only']]
    if 'reach' in section:
        if type(section['reach']) is not bool:
            raise ToolError('section.reach must be a boolean')
        if section['reach']:
            args.append('--reach')
    beside_num = section.get('beside')
    if beside_num is not None and (type(beside_num) is not int or beside_num < 0):
        raise ToolError('section.beside: non-negative source video frame number')
    return args, beside_num


async def render_section_view(tools, repo, target, section, total_limit):
    """Run `ars render-view` for `ars_recording_render(section=...)` and return MCP image + JSON."""
    from PIL import Image
    from .core import McpContent

    args, beside_num = build_cli_args(repo.root, target, section)
    beside_info, frame_img = None, None
    if beside_num is not None:
        video = source_video(repo.workspace() or tools._main_repo().workspace())
        t_s, frame_img = (await asyncio.to_thread(video_frames, video, [beside_num]))[beside_num]
        beside_info = dict(frame=beside_num, t_s=round(t_s, 3))
    root = tools._agent_dir(repo)
    if await asyncio.to_thread(tools._agent_used_bytes, root) >= total_limit:
        raise ToolError('.agent/ is over its 1 GiB budget; remove old outputs first')
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        if frame_img is not None:
            frame_path = Path(tmp) / f'frame_{beside_info["frame"]}.png'
            await asyncio.to_thread(frame_img.save, frame_path)
            args += ['--beside', frame_path, '--beside-label',
                     f'source frame {beside_info["frame"]} ({beside_info["t_s"]:.2f} s)']
        result, _ = await tools._ars('render-view', *args, cwd=root)
    path = Path(result.get('image', target))
    result['image'] = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
    result['status'] = 'OK'
    if beside_info is not None:
        result['beside'] = beside_info
    if target.is_file():
        def encode():
            with Image.open(target) as im:
                buf = io.BytesIO()
                im.convert('RGB').save(buf, format='JPEG', quality=90)
                return b64.b64encode(buf.getvalue()).decode('ascii')
        return McpContent([dict(type='image', data=await asyncio.to_thread(encode), mimeType='image/jpeg'),
                           dict(type='text', text=json.dumps(result))])
    return result
