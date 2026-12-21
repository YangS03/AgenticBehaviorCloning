"""Draw pixel-coordinate teacher annotations on a captured student image."""
import base64
import io
import math

from PIL import Image, ImageDraw

from ..session.common import ToolError


def render(data, shapes):
    image = Image.open(io.BytesIO(base64.b64decode(data))).convert('RGB')
    draw = ImageDraw.Draw(image)
    color = '#ff3030'
    for shape in shapes:
        kind, coords = shape['kind'], shape['coords']
        if kind not in {'arrow', 'box', 'circle', 'label'} or len(coords) != (2 if kind == 'label' else 4):
            raise ToolError('annotation coords: label [x,y]; arrow/box/circle [x1,y1,x2,y2] in pixels')
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in coords):
            raise ToolError('annotation coordinates must be finite pixel numbers')
        if kind == 'arrow':
            x1, y1, x2, y2 = coords
            draw.line(coords, fill=color, width=3)
            angle = math.atan2(y2 - y1, x2 - x1)
            head = [(x2, y2)] + [(x2 - 10 * math.cos(angle + d), y2 - 10 * math.sin(angle + d)) for d in (-.5, .5)]
            draw.polygon(head, fill=color)
        elif kind in {'box', 'circle'}:
            x1, y1, x2, y2 = coords
            bounds = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            if kind == 'box':
                draw.rectangle(bounds, outline=color, width=3)
            else:
                draw.ellipse(bounds, outline=color, width=3)
        if shape.get('text'):
            draw.text(tuple(coords[:2]), shape['text'], fill=color)
    out = io.BytesIO()
    image.save(out, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(out.getvalue()).decode('ascii')
