"""Read-only agent vision: the editor view the user sees (ars_view_capture) and a view from an agent camera (ars_view_render).

The page renders both. It reports its live camera over /agent/ws (debounced, only on change); a capture is one request
to that page, which answers with one JPEG data URL once its displayed state is at least as new as the step the tool
read when it was called. Designated captures encode worker images separately (designated_content). Page captures do not touch the physics step path: with no capture requested the only
traffic is the page's camera report on the agent socket. A burst guard bounds captures; it is a safety limit only."""
import asyncio
import collections
import itertools
import math
import time

CAPTURE_TIMEOUT = 8.
# Safety burst guard (not a pacing rule): at most BURST[0] captures in any BURST[1] seconds per editor server.
BURST = (8, 4.)
MAX_SIDE = (64, 2048)
DEFAULT_SIDE = 1024
QUALITY = (30, 95)
DEFAULT_QUALITY = 70
FOV = (5., 150.)
DEFAULT_FOV = 45.
MAX_PIXELS = 2048 * 2048


class VisionError(ValueError):
    """A capture the agent should read the reason of (no page, timeout, burst guard, bad camera)."""


def _vector(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise VisionError(f'{name}: expected 3 numbers')
    out = []
    for item in value:
        if type(item) not in (int, float) or not math.isfinite(item):
            raise VisionError(f'{name}: expected 3 finite numbers')
        out.append(float(item))
    return out


def _integer(value, name, low, high, default):
    if value is None:
        return default
    if type(value) is not int or not low <= value <= high:
        raise VisionError(f'{name}: expected an integer in [{low},{high}]')
    return value


def check_camera(value):
    """The page's camera report: perspective flag, position/target/up (m, world), vertical fov (deg), CSS size (px)."""
    if not isinstance(value, dict):
        raise VisionError('camera must be an object')
    camera = dict(perspective=bool(value.get('perspective')), position=_vector(value.get('position'), 'position'),
                  target=_vector(value.get('target'), 'target'), up=_vector(value.get('up', [0, 0, 1]), 'up'))
    fov = value.get('fov')
    camera['fov'] = float(fov) if type(fov) in (int, float) and math.isfinite(fov) else None
    for key in ('width', 'height'):
        size = value.get(key)
        camera[key] = int(size) if type(size) in (int, float) and math.isfinite(size) and 0 < size <= 16384 else None
    return camera


def options(max_side=None, quality=None):
    return (_integer(max_side, 'max_side', *MAX_SIDE, DEFAULT_SIDE), _integer(quality, 'quality', *QUALITY, DEFAULT_QUALITY))


def render_size(camera, width, height, max_side):
    """Explicit width/height, else the user's view aspect with `max_side` on the long side."""
    if width is not None or height is not None:
        if width is None or height is None:
            raise VisionError('give both width and height, or neither')
        width = _integer(width, 'width', 16, MAX_SIDE[1], None)
        height = _integer(height, 'height', 16, MAX_SIDE[1], None)
    else:
        aspect = (camera['width'] / camera['height']) if camera and camera.get('width') and camera.get('height') else 16 / 9
        width, height = (max_side, round(max_side / aspect)) if aspect >= 1 else (round(max_side * aspect), max_side)
        width, height = max(16, width), max(16, height)
    if width * height > MAX_PIXELS:
        raise VisionError('render size exceeds the pixel budget')
    return width, height


class ViewHub:
    """Editor pages connected to /agent/ws, their reported cameras, and the captures in flight."""
    def __init__(self, clock=time.monotonic, timeout=CAPTURE_TIMEOUT, burst=BURST):
        self.clock = clock
        self.timeout = timeout
        self.burst = burst
        self.pages = {}
        self.pending = {}
        self.ids = itertools.count(1)
        self.recent = collections.deque()
        self.stats = dict(captures=0, refused=0, reports=0)

    def connect(self, key, send):
        """`send(value)` is the socket's coroutine that sends one JSON message to that page."""
        self.pages[key] = dict(send=send, camera=None, visible=True, t=0.)

    def report(self, key, camera, visible=True):
        page = self.pages.get(key)
        if page is None:
            raise VisionError('unknown page')
        page.update(camera=check_camera(camera), visible=bool(visible), t=self.clock())
        self.stats['reports'] += 1

    def disconnect(self, key):
        self.pages.pop(key, None)
        for cid, (owner, future) in list(self.pending.items()):
            if owner == key and not future.done():
                future.set_exception(VisionError('the editor page closed during the capture'))

    def page(self):
        """The page whose view counts: a visible one before a hidden one, then the newest camera report."""
        ready = [(key, page) for key, page in self.pages.items() if page['camera'] is not None]
        if not ready:
            raise VisionError('no editor page is connected to the agent panel (open the editor with the agent panel); '
                              'nothing to capture')
        return max(ready, key=lambda item: (item[1]['visible'], item[1]['t']))

    def camera(self):
        return dict(self.page()[1]['camera'])

    def _admit(self):
        now, (count, window) = self.clock(), self.burst
        while self.recent and now - self.recent[0] >= window:
            self.recent.popleft()
        if len(self.recent) >= count:
            self.stats['refused'] += 1
            raise VisionError(f'capture burst guard: at most {count} images per {window:g} s; retry in '
                              f'{window - (now - self.recent[0]):.1f} s')
        self.recent.append(now)

    async def request(self, mode, params):
        """One capture from the chosen page -> its validated reply dict (image data URL, camera, step, ...)."""
        key, page = self.page()
        self._admit()
        cid = f'view-{next(self.ids)}'
        future = asyncio.get_running_loop().create_future()
        self.pending[cid] = (key, future)
        try:
            await page['send']({'type': 'capture', 'capture': cid, 'mode': mode, **params})
            result = await asyncio.wait_for(asyncio.shield(future), self.timeout)
        except asyncio.TimeoutError:
            raise VisionError(f'the editor page did not answer the capture within {self.timeout:g} s') from None
        finally:
            self.pending.pop(cid, None)
        self.stats['captures'] += 1
        return result

    def resolve(self, key, value):
        """A page's `capture_result`; only the page that was asked may answer, once."""
        entry = self.pending.get(value.get('capture'))
        if entry is None or entry[0] != key or entry[1].done():
            raise ValueError('unknown or finished capture')
        if value.get('error') is not None:
            entry[1].set_exception(VisionError('the editor page could not capture: ' + str(value['error'])[:300]))
        else:
            entry[1].set_result(value)


def image_content(data_url):
    """data:image/jpeg;base64,... -> one MCP image content block."""
    head, _, data = data_url.partition(',')
    return {'type': 'image', 'data': data, 'mimeType': head[len('data:'):].split(';')[0]}


def designated_content(rows, max_side=None, quality=None):
    """Worker images as paired MCP image/name blocks; no receipt or camera pose is exposed."""
    import base64
    import io
    import json
    from PIL import Image
    side, jpeg_quality = options(max_side, quality)
    blocks = []
    for row in rows:
        raw, mime = row['raw'], row['mime']
        if max_side is not None or quality is not None:
            with Image.open(io.BytesIO(raw)) as source:
                image = source.convert('RGB')
            image.thumbnail((side, side))
            output = io.BytesIO()
            image.save(output, format='JPEG', quality=jpeg_quality)
            raw, mime = output.getvalue(), 'image/jpeg'
        blocks.extend([dict(type='image', data=base64.b64encode(raw).decode('ascii'), mimeType=mime),
                       dict(type='text', text=json.dumps({'camera': {'id': row['camera']},
                            **({'missing': row['missing']} if row.get('missing') else {})}))])
    return blocks
