"""Draw content/capabilities/tree as a sunburst for the README (one light SVG that carries its own background).

python tools/dev/capability_tree_svg.py content/capabilities/tree docs/images
"""
import base64
import json
import math
import sys
from pathlib import Path

FONTS = Path(__file__).resolve().parents[2] / 'docs/images/fonts'
W, H, CX, CY = 1424, 620, 726, 310
RINGS = (86, 146, 194, 225, 247, 262, 272)
LEFT, RIGHT = 418, 1058  # inner edges of the label columns
MARGIN = 36
ADVANCE = .62  # advance per em: .6 in the embedded face, up to .62 in the system faces behind it
FONT = '"Diagram Mono", ui-monospace, monospace'
SURFACE, EDGE, INK, MUTED = '#fcfbf9', '#e4e1da', '#1d2126', '#5b6470'
HUES = ('#4a7fc1', '#d9773f', '#1f8a7d', '#c4912a', '#c2608e', '#6a9a4a', '#7d6bc4', '#c85a54')
SIZES = dict(t=26, h=20, k=15, s=17)
# Label and two short lines: what a reader finds there.
LABELS = {
    '1': ('Scene editing', 'model objects, materials, looks', 'hot reload, revisions, undo'),
    '2': ('Mechanisms', 'springs, detents, locks, screws', 'gears, buttons, object logic'),
    '4': ('Robots', 'arms, grippers, hands, mobile bases', 'compose arms, hands and bases'),
    '5': ('Motion and planning', 'TCP targets, IK, waypoints', 'guarded stops, grasp synthesis'),
    '6': ('Perception and rendering', 'RGB, depth and LiDAR sensors', 'path tracing, lighting, looks'),
    '7': ('Goals and evaluation', 'poses, volumes, stains, cuts, forces', 'combined over order and time'),
    '8': ('Trials and delivery', 'record, replay, checkpoints', 'RL training, sealed scenes'),
    '3.1': ('Surfaces', 'stains, wiping, polishing, ink', 'wetting, glow, live displays'),
    '3.2': ('Soft bodies', 'cloth, sponges, dough, cushions', 'ropes, cables, cable ties'),
    '3.3': ('Fluids and grains', 'water, sand, rice, latte art', 'boiling, gas, heat, water bags'),
    '3.4': ('Rigid objects', 'friction, slip, plastic bending', 'magnets, suction, soft pads'),
    '3.5': ('Cutting', 'slicing produce, cutting cables', 'peeling, brittle fracture'),
    '3.6': ('Articulated objects', 'drawers, doors, lids, knobs', 'gears, caps, twisty puzzles')}


def font_css():
    """The embedded open face: GitHub shows SVGs as images, which load no external fonts."""
    faces = []
    for weight, name in ((400, 'regular'), (600, 'semibold')):
        data = base64.b64encode((FONTS / f'diagram-mono-{name}-subset.woff2').read_bytes()).decode()
        faces.append(f'@font-face{{font-family:"Diagram Mono";font-weight:{weight};'
                     f'src:url(data:font/woff2;base64,{data}) format("woff2")}}')
    return ''.join(faces)


def key(node_id):
    return [int(p) for p in node_id.split('.')]


def load(source):
    files = sorted(source.glob('*.jsonl')) if source.is_dir() else [source]
    nodes = [json.loads(line) for f in files for line in f.read_text(encoding='utf-8').splitlines() if line.strip()]
    names = {n['id']: n['title']['en'] for n in nodes}
    children = {}
    for node_id in sorted(names, key=key):
        children.setdefault(node_id.rpartition('.')[0], []).append(node_id)
    return names, children


def mix(a, b, t):
    pa, pb = (tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (a, b))
    return '#' + ''.join(f'{round(x + (y - x) * t):02x}' for x, y in zip(pa, pb))


def esc(text):
    return text.replace('&', '&amp;').replace('<', '&lt;')


def point(r, a):
    return CX + r * math.sin(a), CY - r * math.cos(a)


def arc(r0, r1, a0, a1):
    large = int(a1 - a0 > math.pi)
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = point(r1, a0), point(r1, a1), point(r0, a1), point(r0, a0)
    return (f'M{x0:.1f} {y0:.1f}A{r1} {r1} 0 {large} 1 {x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}'
            f'A{r0} {r0} 0 {large} 0 {x3:.1f} {y3:.1f}Z')


def fits(x, side, *runs):
    """A line of (text, class) runs starting at x must stay inside the margin with the widest font."""
    width = sum(len(text) * SIZES[cls] * ADVANCE for text, cls in runs)
    if (x + width > W - MARGIN) if side > 0 else (x - width < MARGIN):
        raise SystemExit(f'label does not fit: {" ".join(text for text, _ in runs)!r}')


def draw(names, children):
    leaves, out, spans = {}, [], {}

    def count(node_id):
        kids = children.get(node_id, [])
        leaves[node_id] = sum(map(count, kids)) if kids else 1
        return leaves[node_id]

    def size(node_id):
        return sum(1 for m in names if m == node_id or m.startswith(node_id + '.'))

    def place(node_id, start, hue, unit):
        depth = node_id.count('.')
        end = start + unit * leaves[node_id]
        spans[node_id] = (start, end)
        fill = mix(hue, SURFACE, (0, .24, .44, .60, .72, .80)[depth])
        out.append(f'<path d="{arc(RINGS[depth], RINGS[depth + 1], start, end)}" fill="{fill}" '
                   f'stroke-width="{(3, 2, 1, .8, .8, .8)[depth]}"><title>{esc(names[node_id])}</title></path>')
        for kid in children.get(node_id, []):
            place(kid, start, hue, unit)
            start += unit * leaves[kid]

    # The largest area is centred on the right; its children are labelled there, all other areas on the left.
    roots = children['']
    total = sum(map(count, roots))
    main, gap = max(roots, key=leaves.get), .022
    unit = (2 * math.pi - gap * len(roots)) / total
    first = roots.index(main)
    at = math.pi / 2 - unit * leaves[main] / 2 - sum(unit * leaves[r] + gap for r in roots[:first])
    hues = dict(zip(roots, HUES))
    for root in roots:
        place(root, at, hues[root], unit)
        at += unit * leaves[root] + gap

    labels = []

    def column(ids, side, top, bottom):
        rows = sorted(ids, key=lambda n: -math.cos(sum(spans[n]) / 2))
        step = (bottom - top) / (len(rows) - 1)
        x, anchor = (RIGHT, 'start') if side > 0 else (LEFT, 'end')
        for i, n in enumerate(rows):
            y, hue = top + i * step, hues[n.partition('.')[0]]
            if side > 0:  # the same number stands in the wedge
                nx, ny = point((RINGS[1] + RINGS[2]) / 2, sum(spans[n]) / 2)
                labels.append(f'<text x="{nx:.1f}" y="{ny + 6:.1f}" text-anchor="middle" class="w">{i + 1}</text>'
                              f'<circle cx="{x - 26}" cy="{y + 9:.1f}" r="15" fill="{hue}"/>'
                              f'<text x="{x - 26}" y="{y + 14.5:.1f}" text-anchor="middle" class="b">{i + 1}</text>')
            else:
                labels.append(f'<circle cx="{x + 20}" cy="{y - 6.5:.1f}" r="6.5" fill="{hue}"/>')
            title, *lines = LABELS[n]
            number = str(size(n))
            fits(x, side, (title, 'h'), (' ', 'h'), (number, 'k'))
            num = f'<tspan class="k">{number}</tspan>'
            head = f'{title} {num}' if side > 0 else f'{num} {title}'
            labels.append(f'<text x="{x}" y="{y:.1f}" text-anchor="{anchor}" class="h">{head}</text>')
            for j, line in enumerate(lines):
                fits(x, side, (line, 's'))
                labels.append(f'<text x="{x}" y="{y + 23 + 21 * j:.1f}" text-anchor="{anchor}" class="s">{line}</text>')

    column([r for r in roots if r != main], -1, 58, H - 76)
    column(children[main], 1, 134, H - 76)
    title = f'ARS capability tree: {len(names)} entries in {len(roots)} areas'
    fits(RIGHT - 41, 1, (names[main], 't'), (' ', 't'), (str(size(main)), 'k'))
    big = (f'<text x="{RIGHT - 41}" y="66" class="t" fill="{hues[main]}">{esc(names[main])} '
           f'<tspan class="k">{size(main)}</tspan></text>'
           f'<path d="M{RIGHT - 41} 86H{W - MARGIN - 12}" stroke="{EDGE}" stroke-width="1.5"/>')
    nl = '\n'
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="{title}">
<title>{title}</title>
<style>{font_css()}text{{font-family:{FONT}}}.t{{font-size:{SIZES['t']}px;font-weight:600}}.h{{font-size:{SIZES['h']}px;font-weight:600;fill:{INK}}}.k{{font-size:{SIZES['k']}px;font-weight:400;fill:{MUTED}}}.s{{font-size:{SIZES['s']}px;fill:{MUTED}}}.n{{font-size:54px;font-weight:600;fill:{INK}}}.c{{font-size:17px;fill:{MUTED}}}.w{{font-size:18px;font-weight:600;fill:#fff}}.b{{font-size:15px;font-weight:600;fill:#fff}}</style>
<rect x=".75" y=".75" width="{W - 1.5}" height="{H - 1.5}" rx="16" fill="{SURFACE}" stroke="{EDGE}" stroke-width="1.5"/>
<g stroke="{SURFACE}" stroke-linejoin="round">
{nl.join(out)}
</g>
{nl.join(labels)}
{big}
<text x="{CX}" y="{CY + 10}" text-anchor="middle" class="n">{len(names)}</text>
<text x="{CX}" y="{CY + 36}" text-anchor="middle" class="c">entries</text>
</svg>
'''


if __name__ == '__main__':
    tree, folder = Path(sys.argv[1]), Path(sys.argv[2])
    (folder / 'capability-tree.svg').write_bytes(draw(*load(tree)).encode())
