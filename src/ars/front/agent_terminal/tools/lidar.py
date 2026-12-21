"""ars_lidar_scan: one scan per LiDAR bound on a scene robot (the worker's observe_lidar .npz,
world.render.observation.capture_lidars) as a compact summary and a top-down image. Measured fields go wherever
designated cameras do; `ideal` and `pose` are the privileged channel, tagged world so only tiers that see world state
get them."""
import base64
import hashlib
import io
import json

import numpy as np

from ..backend import tags
from ..session.common import CALL_ACCESS, ArgumentError, ToolError, obj

LIDAR_GATED = {'save_to': ('scene-read', '`save_to` writes each scan as .npz (points data and the ideal channel).')}
LIDAR_FIELDS = {**dict.fromkeys((tags.IMAGE, 'lidar', 'pack', 'pattern', 'frame', 'beams', 'returns', 'range_m', 'nearest_m'),
                                'image-designated'),
                'step': 'meta', 'time_s': 'meta', 'file': 'meta', 'ideal': 'world', 'pose': 'world'}
# core.ToolSpec fields: write, description, schema, session_allowable, auto_approve, cls, fields, gated.
LIDAR_TOOLS = {
    'ars_lidar_scan': (False, "One scan from each LiDAR bound on a scene robot (a policy session: the policy's `lidars`), or "
                       'from `lidars` (ids <robot>_<binding>_<stream>): '
                       'beams, returns, range stats, nearest return per 45 deg azimuth sector and a top-down image of the '
                       'returns in the LiDAR frame. Changes nothing.',
                       obj({'lidars': {'type': 'array', 'items': {'type': 'string'}},
                            'max_side': {'type': 'integer', 'minimum': 64, 'maximum': 2048},
                            'save_to': {'type': 'string', 'description': 'e.g. .agent/scans/front.npz'}}),
                       True, None, 'view-designated', LIDAR_FIELDS, LIDAR_GATED),
}

FRAME = 'LiDAR frame, m: +X azimuth 0, +Y azimuth 90 (left), +Z up; image: +X up, +Y left, colour = height'
SECTORS = (0, 45, 90, 135, 180, -135, -90, -45)  # azimuth sector centres, deg; each sector spans +-22.5 deg


def _stats(values):
    return dict(min=round(float(values.min()), 3), median=round(float(np.median(values)), 3), max=round(float(values.max()), 3))


def summary(row, scan):
    """The result fields of one scan (`row`: the worker row, `scan`: its .npz arrays)."""
    hit = scan['range'] > 0
    out = dict(lidar=row['lidar'], pack=row['pack'], pattern=row['pattern'], frame=FRAME, step=row['step'], time_s=row['time_s'],
               beams=int(hit.size), returns=int(hit.sum()))
    if hit.any():
        out['range_m'] = _stats(scan['range'][hit])
        azimuth = np.degrees(np.arctan2(scan['direction'][hit, 1], scan['direction'][hit, 0]))
        nearest = {}
        for centre in SECTORS:
            inside = np.abs((azimuth - centre + 180) % 360 - 180) <= 22.5
            if inside.any():
                nearest[str(centre)] = round(float(scan['range'][hit][inside].min()), 3)
        out['nearest_m'] = nearest
    ideal = scan['range_ideal'] > 0
    hits, counts = np.unique(scan['entity'][ideal], return_counts=True)
    out['ideal'] = dict(hits=int(ideal.sum()), dropped=int((ideal & ~hit).sum()),
                        objects={str(scan['entities'][e]): int(c) for e, c in sorted(zip(hits, counts), key=lambda x: -x[1])[:8]})
    if ideal.any():
        out['ideal']['range_m'] = _stats(scan['range_ideal'][ideal])
    from ars.world.render.cameras import xform_from_matrix
    out['pose'] = [round(float(v), 4) for v in xform_from_matrix(scan['world_from_lidar'])]
    return out


def top_view(scan, side):
    """PNG bytes: the returns seen from above in the LiDAR frame, rings every 1 m (5 m beyond 10 m)."""
    from PIL import Image, ImageDraw
    hit = scan['range'] > 0
    points = scan['direction'][hit] * scan['range'][hit, None]
    flat = np.hypot(points[:, 0], points[:, 1])
    extent = max(1., float(np.ceil(np.percentile(flat, 98)))) if len(flat) else 1.
    step = 1. if extent <= 10 else 5.
    scale = (side / 2 - 4) / extent
    image = Image.new('RGB', (side, side), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    centre = side / 2
    for k in np.arange(step, extent + 1e-6, step):
        r = k * scale
        draw.ellipse([centre - r, centre - r, centre + r, centre + r], outline=(215, 215, 215))
    draw.line([centre, centre, centre, centre - min(extent, step) * scale], fill=(60, 60, 60), width=2)  # +X, one ring long
    u, v = (np.round(centre - points[:, k] * scale).astype(int) for k in (1, 0))
    keep = (u >= 1) & (u < side - 1) & (v >= 1) & (v < side - 1)
    if keep.any():
        z = points[keep, 2]
        t = (z - z.min()) / max(float(np.ptp(z)), 1e-6)
        colours = np.stack([255 * t, np.full_like(t, 80), 255 * (1 - t)], 1).astype(np.uint8)  # blue low, red high
        pixels = np.array(image)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                pixels[v[keep] + dy, u[keep] + dx] = colours
        image = Image.fromarray(pixels)
        draw = ImageDraw.Draw(image)
    draw.text((4, 4), f'rings {step:g} m, +X up', fill=(0, 0, 0))
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return buffer.getvalue()


async def worker_scans(bridge, names):
    """One worker scan per bound LiDAR (`names`, empty: all): its row and .npz bytes; the receipt stays internal."""
    from .core import command
    state = await bridge.state()
    cmd = dict(command(state['generation'], 'observe_lidar', {'lidars': names}), schema='ars.command.v2')
    result, folder = await bridge.read('command', cmd, folder=True)
    if result.get('status') != 'APPLIED':
        raise ToolError('observe_lidar: ' + str(result.get('error') or result.get('status')))
    rows = []
    for row in result['data']['lidars']:
        raw = (folder / row['file']['file']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['file']['sha256']:
            raise ToolError('LiDAR scan digest mismatch')
        rows.append(dict(row, raw=raw))
    return rows


class LidarTools:
    async def ars_lidar_scan(self, lidars=None, max_side=None, save_to=None):
        from .vision import options
        if save_to is not None:
            if not save_to.endswith('.npz'):
                raise ToolError('save_to must end in .npz')
            root, path, prefix = self._image_path(save_to)
        side, _ = options(max_side or 512, None)
        from .core import McpContent
        names = list(lidars or [])
        access = CALL_ACCESS.get()
        if access is not None and access.tier == 3:  # as cameras: a policy session reads only what its policy declares
            allowed = (access.policy or {}).get('lidars', [])
            if not allowed:
                raise ToolError("this session's policy declares no LiDAR (policy lidars); only declared LiDARs can be scanned")
            undeclared = sorted(set(names) - set(allowed))
            if undeclared:
                raise ArgumentError(f"LiDAR {undeclared} is not in this session's policy lidars {allowed}")
            names = names or list(allowed)
        rows = await worker_scans(self.bridge, names)
        content = McpContent()
        for index, row in enumerate(rows):
            with np.load(io.BytesIO(row['raw'])) as data:
                scan = {key: data[key] for key in data.files}
            out = summary(row, scan)
            if save_to is not None:
                dest = path if len(rows) == 1 else path.with_name(f'{path.stem}-{index:03d}{path.suffix}')
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open('xb') as stream:
                    stream.write(row['raw'])
                out['file'] = dict(path=prefix + dest.relative_to(root).as_posix(), sha256=row['file']['sha256'])
            content += [dict(type='image', data=base64.b64encode(top_view(scan, side)).decode('ascii'), mimeType='image/png'),
                        dict(type='text', text=json.dumps(out))]
        return content
