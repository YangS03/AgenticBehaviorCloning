"""Collision pieces of the printed board and its drop-in seat, from the numbers in params.py. cad/board_seat.py builds
the printable solids from the same numbers and measures the difference (cad/README.md).

Board frame: origin on the seat top at the middle hole, x across the row of holes (away from the robot), y along it,
z up; the table is at z = -BOARD_H. The board is a BOARD_L square whose centre is at BOARD_OFF in this frame; its
robot-side face is at x = -RAIL_W / 2.
  board: the body under the pocket floor and the top layer: two blocks beyond the ends of the pocket, the key that
         fills one corner of the pocket, and the slab behind the pocket in pieces around the screw tray.
  tray:  square recess for the screws in the board top: TRAY_L floor, TRAY_D deep, walls at 45 deg (four mitred wedges).
  seat:  a RAIL_W x (3 CELL + 2 BORDER) x SEAT_H block, flush with the board top and with its robot-side face, one
         corner cut off (the key). Three hole cells (convex wedges around countersink and bore) and two end blocks.
         FIT is the gap to the three pocket walls.
Every piece is a box or a convex hull, pieces of one part do not overlap.
"""
import math

import numpy as np

import params as P

NSEG = 16
TOP = P.BOARD_H                           # board top = seat top above the table
HW, HL = P.RAIL_W / 2, 1.5 * P.CELL + P.BORDER
Z_SEAT = -P.SEAT_H                        # seat bottom = pocket floor
PX, PY = HW + P.FIT, HL + P.FIT           # pocket: back wall, end walls
KEY_BOARD = P.KEY + (2 - math.sqrt(2)) * P.FIT   # leg of the pocket's corner fill: FIT away from the seat's cut corner
TF, TO = P.TRAY_L / 2, P.TRAY_L / 2 + P.TRAY_D   # tray: half floor, half opening


def wedge(k):
    """Convex wedge k of a hole cell (RAIL_W x CELL outline, top face at z = 0, down to the seat bottom)."""
    v = []
    for a in (2 * math.pi * k / NSEG, 2 * math.pi * (k + 1) / NSEG):
        ro = min(HW / max(abs(math.cos(a)), 1e-9), P.CELL / 2 / max(abs(math.sin(a)), 1e-9))
        v += [(r * math.cos(a), r * math.sin(a), z) for r, z in
              ((P.BORE_R, Z_SEAT), (P.BORE_R, -P.SINK_D), (P.SINK_R, 0), (ro, 0), (ro, Z_SEAT))]
    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):       # the wedge that spans a corner of the outline gets the corner
        c = math.atan2(sy * P.CELL / 2, sx * HW) % (2 * math.pi)
        if 2 * math.pi * k / NSEG < c < 2 * math.pi * (k + 1) / NSEG:
            v += [(sx * HW, sy * P.CELL / 2, z) for z in (0, Z_SEAT)]
    return v


def _prism(xy, z0, z1):
    return [(x, y, z) for x, y in xy for z in (z0, z1)]


def _box(x0, x1, y0, y1, z0, z1):
    return ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2)


def pieces():
    """{'board': [...], 'seat': [...]}: (name, 'box', centre, half sizes) or (name, 'hull', vertices). The hole cells
    of the seat are not listed: they are `wedge(k)` at y = (i - 1) * CELL."""
    (ox, oy), h = P.BOARD_OFF, P.BOARD_L / 2
    x0, x1, y0, y1 = ox - h, ox + h, oy - h, oy + h
    (tx, ty), d = P.TRAY_XY, -P.TRAY_D
    board = [('board_body', 'box', *_box(x0, x1, y0, y1, -TOP, Z_SEAT)),
             ('top_ym', 'box', *_box(x0, PX, y0, -PY, Z_SEAT, 0)), ('top_yp', 'box', *_box(x0, PX, PY, y1, Z_SEAT, 0)),
             ('key', 'hull', _prism([(PX, PY), (PX - KEY_BOARD, PY), (PX, PY - KEY_BOARD)], Z_SEAT, 0)),
             ('top_x0', 'box', *_box(PX, tx - TO, y0, y1, Z_SEAT, 0)), ('top_x1', 'box', *_box(tx + TO, x1, y0, y1, Z_SEAT, 0)),
             ('top_x2', 'box', *_box(tx - TO, tx + TO, y0, ty - TO, Z_SEAT, 0)), ('top_x3', 'box', *_box(tx - TO, tx + TO, ty + TO, y1, Z_SEAT, 0)),
             ('tray_floor', 'box', *_box(tx - TO, tx + TO, ty - TO, ty + TO, Z_SEAT, d))]
    for k, (ux, uy) in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1))):      # wall k: outward direction u, along v
        pt = lambda r, t, z: (tx + ux * r - uy * t, ty + uy * r + ux * t, z)
        board.append((f'tray_wall{k}', 'hull', [pt(TF, -TF, d), pt(TF, TF, d), pt(TO, -TO, d), pt(TO, TO, d), pt(TO, -TO, 0), pt(TO, TO, 0)]))
    seat = [('seat_end0', 'box', *_box(-HW, HW, -HL, -HL + P.BORDER, Z_SEAT, 0)),
            ('seat_end1', 'hull', _prism([(-HW, HL - P.BORDER), (HW, HL - P.BORDER), (HW, HL - P.KEY), (HW - P.KEY, HL), (-HW, HL)], Z_SEAT, 0))]
    return dict(board=board, seat=seat)


def convex_sets():
    """{'board': [vertex arrays], 'seat': [vertex arrays]} of every collision piece, the hole cells included."""
    out = {}
    for part, items in pieces().items():
        sets = []
        for _, kind, *data in items:
            if kind == 'box':
                c, h = np.array(data[0]), np.array(data[1])
                sets.append(np.array([c + h * [sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]))
            else:
                sets.append(np.array(data[0]))
        out[part] = sets
    out['seat'] += [np.array(wedge(k)) + [0, (i - 1) * P.CELL, 0] for i in range(3) for k in range(NSEG)]
    return out


def _row(a):
    return ' '.join(f'{v:.7f}' for v in a)


def assets_xml():
    """<mesh> elements of the hole wedges and of the hull pieces."""
    out = [f'<mesh name="wedge{k}" vertex="{_row(c for p in wedge(k) for c in p)}"/>' for k in range(NSEG)]
    out += [f'<mesh name="{name}" vertex="{_row(c for p in data[0] for c in p)}"/>'
            for items in pieces().values() for name, kind, *data in items if kind == 'hull']
    return ''.join(out)


def geoms_xml(part, cls):
    """<geom> elements of one part ('board' or 'seat') in the board frame."""
    out = []
    for name, kind, *data in pieces()[part]:
        if kind == 'box':
            out.append(f'<geom name="{name}" class="{cls}" type="box" pos="{_row(data[0])}" size="{_row(data[1])}"/>')
        else:
            out.append(f'<geom name="{name}" class="{cls}" type="mesh" mesh="{name}"/>')
    if part == 'seat':
        out += [f'<geom name="h{i}_w{k}" class="{cls}" type="mesh" mesh="wedge{k}" pos="0 {(i - 1) * P.CELL} 0"/>'
                for i in range(3) for k in range(NSEG)]
    return ''.join(out)
