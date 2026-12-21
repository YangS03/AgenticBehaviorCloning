"""ars_camera_fit: source-frame camera poses refined from the agent's correspondences; a mixin of SceneTools.

The fit (camera_fit.py, numpy/scipy) runs in process on a worker thread, as compare_frames (source_compare.py) does.
Advice only: per-frame errors, uncertainty and flags, no verdict and no commit."""
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path

from ars.base.contracts.scene.repo import resolve_reference

from ..session.common import ToolError, obj
from .camera_fit import fit, intrinsics_problem

CAMERAS_EXAMPLE = ('{"object":"video","scope":"scene","kind":"cameras","payload":{"frames":[{"frame_id":120,"width":1280,'
                   '"height":720,"intrinsic_matrix":[[900,0,640],[0,900,360],[0,0,1]],"camera_to_world_opencv":'
                   '[[1,0,0,0],[0,0,1,-2],[0,-1,0,1.4],[0,0,0,1]]}]}}')


def camera_estimates(root, fields):
    """The canonical video `cameras` evidence of one write (ars_scene_write_evidence stores it content-addressed).
    The payload is the estimates ({"frames": [rows]}) or {"path": file, "sha256"?} (relative to the scene root). Rows
    name frames by frame_id only (base.contracts.render.camera_estimates.canonical), resolved against the `frames` of
    this write or else of evidence/video.json. ValueError: a malformed payload or row, or a frame_id no frames row
    resolves."""
    from ars.base.contracts.render.camera_estimates import canonical
    value = fields['cameras']
    if isinstance(value, dict) and isinstance(value.get('frames'), list) and 'path' not in value:
        data = value
    elif isinstance(value, dict) and isinstance(value.get('path'), str):
        path = Path(os.path.expanduser(value['path']))
        path = path if path.is_absolute() else Path(root) / path
        try:
            raw = path.read_bytes()
            data = json.loads(raw)
        except (OSError, ValueError) as exc:
            raise ValueError(f"cannot read {value['path']}: {exc}") from None
        if value.get('sha256', hashlib.sha256(raw).hexdigest()) != hashlib.sha256(raw).hexdigest():
            raise ValueError(f"{value['path']} has sha256 {hashlib.sha256(raw).hexdigest()}, not the given {value['sha256']}")
    else:
        raise ValueError('cameras takes the estimates {"frames": [rows]} or {"path": "<estimates file>"}')
    if 'frames' in fields:
        frames = fields['frames']
    else:
        video = Path(root) / 'evidence' / 'video.json'
        try:
            frames = json.loads(video.read_text(encoding='utf-8')).get('frames') if video.is_file() else None
        except (OSError, ValueError, AttributeError):
            frames = None
    frames = frames if isinstance(frames, list) else []
    stored, unresolved = canonical(data, frames)
    if unresolved:
        known = sorted(r['frame'] for r in frames if isinstance(r, dict) and 'frame' in r)
        raise ValueError(f'frame_ids {unresolved} name no evidence/video.json frames row (frames: '
                         f'{known[:40] or "none yet"}); write those `frames` rows first or in the same write, or leave '
                         'the camera rows out')
    if not stored['frames']:
        raise ValueError('no row has an estimate (both matrices)')
    return stored



CAMERA_FIT_TOOL = {'ars_camera_fit': (
    'stage', 'Refine source-frame camera poses (intrinsics fixed) from correspondences; per frame fit, held-out and '
    'leave-one-out px, uncertainty, advice. Default: committed video evidence. out: new cameras file.',
    obj({'frames': {'type': 'array', 'items': {'type': 'integer'}},
         'correspondences': {'type': 'array', 'items': {'type': 'object'}}, 'cameras': {'type': 'string'},
         'intrinsics': obj({'fx': {'type': 'number'}, 'fy': {'type': 'number'}, 'cx': {'type': 'number'},
                            'cy': {'type': 'number'}}, ('fx', 'cx', 'cy')),
         'held_out': {'type': 'array', 'items': {'type': 'string'}},
         'out': {'type': 'string'}}))}
# Per frame: pixels, residuals and the fitted camera pose of source video frames (image-any, as compare_frames).
CAMERA_FIT_TAGS = {'ars_camera_fit': ('scene-edit', {'schema': 'meta', 'cameras': 'meta', 'frames': 'image-any',
                                                     'out': 'meta', 'commit': 'meta', 'note': 'meta'})}
# Returned with every result (refs/scene.md#cameras-and-video-evidence).
CAMERA_FIT_NOTE = ('Source-frame cameras only (evidence `cameras`, compare_frames [N, "estimated"]); the fixed scene cameras '
                   'are ars_scene_set_cameras. OpenCV camera_to_world: camera +X right, +Y down, +Z forward, metres. '
                   'Pinhole with fixed intrinsics: lens distortion and object motion between frames stay in the residuals.')


def camera_fit_problem(correspondences, frames, intrinsics, held_out):
    """The first malformed ars_camera_fit argument, or None (camera_fit.fit checks the cameras file)."""
    def numbers(value, n):
        return (isinstance(value, list) and len(value) == n
                and all(type(v) in (int, float) and math.isfinite(v) for v in value))
    if not isinstance(correspondences, list):
        return 'correspondences: a list of {point, xyz, observations: [{frame, uv}]}'
    for index, row in enumerate(correspondences):
        if not isinstance(row, dict) or not numbers(row.get('xyz'), 3) or not isinstance(row.get('observations'), list):
            return f'correspondences[{index}]: needs xyz [x, y, z] (world m) and observations [{{frame, uv}}]'
        if any(not isinstance(o, dict) or type(o.get('frame')) is not int or not numbers(o.get('uv'), 2)
               for o in row['observations']):
            return f'correspondences[{index}].observations: each {{frame: int, uv: [u, v] px}}'
    if frames is not None and (not isinstance(frames, list) or not all(type(f) is int for f in frames)):
        return 'frames: a list of source frame numbers'
    if intrinsics is not None and intrinsics_problem(intrinsics):
        return intrinsics_problem(intrinsics)
    if held_out is not None and (not isinstance(held_out, list) or not all(isinstance(p, str) for p in held_out)):
        return 'held_out: a list of point names'
    return None


class SourceCameraTools:
    """Needs `self._repo` and `self._inside_agent` from SceneTools."""

    async def ars_camera_fit(self, frames=None, correspondences=None, cameras=None, intrinsics=None, held_out=None,
                             out=None):
        """The committed evidence/video.json `cameras` file and `correspondences` unless `cameras` (an .agent/ file) or
        `correspondences` are given. `out` writes the cameras file with the fitted poses as a new .agent/ file; nothing
        is committed (ars_scene_write_evidence commits it, as `commit` names)."""
        repo = self._repo()
        video_path = repo.root / 'evidence' / 'video.json'
        try:
            video = json.loads(video_path.read_text(encoding='utf-8')) if video_path.is_file() else {}
        except ValueError as exc:
            raise ToolError(f'evidence/video.json: {exc}') from None
        video = video if isinstance(video, dict) else {}
        if cameras is not None:
            source = self._inside_agent(repo, cameras)
        else:
            ref = video.get('cameras')
            try:
                source = resolve_reference(repo.root, ref['path']) if isinstance(ref, dict) and isinstance(ref.get('path'), str) else None
            except ValueError as exc:
                raise ToolError(f'evidence/video.json cameras: {exc}') from None
            if source is None or not source.is_file():
                raise ToolError('ars_camera_fit needs a seed cameras file even when intrinsics are supplied: give an '
                                'initial pose for each frame. Pass cameras=<file under .agent/> or commit the '
                                'evidence/video.json cameras reference. Each frames[] row needs frame_id, width, '
                                'height, intrinsic_matrix and camera_to_world_opencv.')
        if correspondences is None:
            correspondences = video.get('correspondences') or []
        problem = camera_fit_problem(correspondences, frames, intrinsics, held_out)
        if problem:
            raise ToolError(f'ars_camera_fit: {problem}')
        target = None
        if out is not None:
            target = self._inside_agent(repo, out, must_exist=False)
            if target.suffix != '.json' or target.exists():
                raise ToolError(f'out: a new .agent/ .json file (.agent/{out} exists or is not .json)')
        request = dict(cameras=str(source), correspondences=correspondences, frames=frames, intrinsics=intrinsics,
                       held_out=held_out, out=str(target) if target else None, evidence_frames=video.get('frames') or [])
        try:
            value = await asyncio.to_thread(fit, request)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ToolError(f'ars_camera_fit: {exc}', 'structure') from None

        def shown(path):
            path = Path(path)
            return path.relative_to(repo.root).as_posix() if path.is_relative_to(repo.root) else str(path)
        value['cameras']['path'] = shown(value['cameras']['path'])
        if value.get('out'):  # written only when a frame is solved
            value['out']['path'] = shown(value['out']['path'])
            value['commit'] = dict(tool='ars_scene_write_evidence', object='video', scope='scene', kind='cameras',
                                   payload=dict(path=value['out']['path']))
        value['note'] = CAMERA_FIT_NOTE
        return value
