"""CadQuery model of the printed yam-screw board and its drop-in seat (README.md next to this file).

The functional numbers come from ../params.py, the same ones ../board.py turns into the simulation's collision pieces.
The numbers below are details the simulation does not model (heat-set insert bores, chamfers, corner radius).
All CAD is in millimetres, table frame: origin on the table under the middle hole, x across the row of holes (away from
the robot), y along it, z up.

    python cad/board_seat.py export            # writes screw-board.step/.stl and screw-seat.step/.stl next to this file
    python cad/board_seat.py check             # CAD against the simulation's collision pieces (volumes, sampled points)
    python cad/board_seat.py render out.png    # assembled, exploded, seat alone (MuJoCo offscreen renderer)
"""
import json
import sys
from pathlib import Path

import cadquery as cq
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import board as B  # noqa: E402
import params as P  # noqa: E402

MM = 1000.
# ---- board: a solid block (printed top face up with sparse infill), pockets open upwards
CORNER_R = 4.0                 # vertical corners of the board
# ---- seat
SEAT_CHAMFER = 0.5             # bottom edges: lead-in for dropping it into the pocket
# ---- thread: brass heat-set insert M3 x 5.7, OD 4.6, pressed in from the seat's underside up to the pilot's shoulder
INSERT_OD, INSERT_L, INSERT_HOLE_D = 4.6, 5.7, 4.0

TOP = B.TOP * MM
SIDE, (OX, OY) = P.BOARD_L * MM, (v * MM for v in P.BOARD_OFF)
HW, HL, PX, PY = (v * MM for v in (B.HW, B.HL, B.PX, B.PY))
KEY, KEY_BOARD = P.KEY * MM, B.KEY_BOARD * MM
TX, TY, TF, TO, TD = P.TRAY_XY[0] * MM, P.TRAY_XY[1] * MM, B.TF * MM, B.TO * MM, P.TRAY_D * MM
Z_SEAT = TOP - P.SEAT_H * MM                          # seat bottom = pocket floor
HOLES_Y = [(i - 1) * P.CELL * MM for i in range(3)]
THREAD_TOP = TOP + P.THREAD_Z * MM                    # the insert's upper end: where the simulation's thread starts


def box(x0, x1, y0, y1, z0, z1):
    return cq.Workplane('XY').box(x1 - x0, y1 - y0, z1 - z0).translate(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))


def cyl(x, y, r, z0, z1):
    return cq.Workplane('XY').workplane(offset=z0).center(x, y).circle(r).extrude(z1 - z0)


def cone(x, y, r0, z0, r1, z1):
    return cq.Workplane('XY').add(cq.Solid.makeCone(r0, r1, z1 - z0, pnt=cq.Vector(x, y, z0)))


def corner(x, y, leg, z0, z1):
    """Triangular prism in the (+x, +y) corner at (x, y)."""
    return cq.Workplane('XY').workplane(offset=z0).polyline([(x, y), (x - leg, y), (x, y - leg)]).close().extrude(z1 - z0)


def board():
    h = SIDE / 2
    solid = box(OX - h, OX + h, OY - h, OY + h, 0, TOP).edges('|Z').fillet(CORNER_R)
    pocket = box(-HW - 1, PX, -PY, PY, Z_SEAT, TOP + 1).cut(corner(PX, PY, KEY_BOARD, Z_SEAT - 1, TOP + 2))   # open to the front
    tray = (cq.Workplane('XY').workplane(offset=TOP - TD).center(TX, TY).rect(2 * TF, 2 * TF)
            .workplane(offset=TD).rect(2 * TO, 2 * TO).loft(ruled=True))
    return solid.cut(pocket).cut(tray).clean()


def seat():
    solid = box(-HW, HW, -HL, HL, Z_SEAT, TOP).cut(corner(HW, HL, KEY, Z_SEAT - 1, TOP + 1))
    solid = solid.faces('<Z').edges().chamfer(SEAT_CHAMFER)
    sink_r, bore_r, sink_d = P.SINK_R * MM, P.BORE_R * MM, P.SINK_D * MM
    for y in HOLES_Y:
        solid = solid.cut(cone(0, y, bore_r, TOP - sink_d, sink_r + 1, TOP + 1))            # 90 deg countersink
        solid = solid.cut(cyl(0, y, bore_r, THREAD_TOP, TOP - sink_d + .01))                # pilot 3.2 x 1.0
        solid = solid.cut(cyl(0, y, INSERT_HOLE_D / 2, Z_SEAT - 1, THREAD_TOP))             # insert bore, from the underside
    return solid.clean()


def insert(y):
    """One heat-set insert in place (a plain sleeve: for pictures)."""
    return cyl(0, y, INSERT_OD / 2, THREAD_TOP - INSERT_L, THREAD_TOP).cut(cyl(0, y, 1.25, THREAD_TOP - INSERT_L - 1, THREAD_TOP + 1))


def flipped(solid):
    """A part as printed: top face on the bed."""
    return solid.rotate((0, 0, 0), (0, 1, 0), 180).translate((0, 0, TOP))


def export(folder=HERE):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    b, s = board(), seat()
    files = {'screw-board.step': b, 'screw-board.stl': b, 'screw-seat.step': s, 'screw-seat.stl': flipped(s)}
    for name, solid in files.items():
        cq.exporters.export(solid, str(folder / name), tolerance=.01, angularTolerance=.1)
    vol = lambda w: w.val().Volume() / 1000.
    return dict(files={n: (folder / n).stat().st_size for n in files},
                board_cm3=round(vol(b), 2), seat_cm3=round(vol(s), 2),
                board_g=round(vol(b) * 1.24, 1), seat_g=round(vol(s) * 1.24, 1))


def check(samples=40000, seed=0):
    """CAD solids against the simulation's convex pieces: volumes (mm3) and the volume where a random point is in one
    but not in the other, with the bounding box of those points."""
    from scipy.spatial import ConvexHull
    rng = np.random.default_rng(seed)
    report = {}
    for part, solid in (('board', board()), ('seat', seat())):
        sets = [(np.asarray(v) + [0, 0, B.TOP]) * MM for v in B.convex_sets()[part]]
        hulls = [ConvexHull(v) for v in sets]
        shape = solid.val()
        bb = shape.BoundingBox()
        lo, hi = np.array([bb.xmin, bb.ymin, bb.zmin]), np.array([bb.xmax, bb.ymax, bb.zmax])
        pts = rng.uniform(lo, hi, (samples, 3))
        in_sim = np.zeros(samples, bool)
        for h in hulls:
            in_sim |= np.all(pts @ h.equations[:, :3].T + h.equations[:, 3] <= 1e-9, axis=1)
        in_cad = np.array([shape.isInside(cq.Vector(*p), 1e-6) for p in pts])
        cell = float(np.prod(hi - lo)) / samples
        span = lambda mask: [np.round(pts[mask].min(0), 1).tolist(), np.round(pts[mask].max(0), 1).tolist()] if mask.any() else None
        report[part] = dict(cad_mm3=round(shape.Volume(), 1), sim_mm3=round(sum(h.volume for h in hulls), 1),
                            cad_only_mm3=round(cell * np.sum(in_cad & ~in_sim), 1), cad_only_box=span(in_cad & ~in_sim),
                            sim_only_mm3=round(cell * np.sum(in_sim & ~in_cad), 1), sim_only_box=span(in_sim & ~in_cad))
    return report


def render(path, work=None, size=(960, 720)):
    """One PNG: assembled | exploded (seat lifted, inserts under their bores) | seat alone (top up, and turned over
    with the inserts in place)."""
    import mujoco
    from PIL import Image
    import tempfile
    work = Path(work or tempfile.mkdtemp(prefix="screw-board-render-"))
    work.mkdir(parents=True, exist_ok=True)
    parts = dict(board=board(), seat=seat(), inserts=insert(HOLES_Y[0]).union(insert(HOLES_Y[1])).union(insert(HOLES_Y[2])))
    parts['seat2'], parts['inserts2'] = parts['seat'], parts['inserts']
    for name, solid in parts.items():
        cq.exporters.export(solid, str(work / f'{name}.stl'), tolerance=.005, angularTolerance=.05)
    colour = dict(board='.50 .52 .55 1', seat='.90 .89 .86 1', inserts='.80 .62 .22 1')
    colour['seat2'], colour['inserts2'] = colour['seat'], colour['inserts']

    def shot(poses, lookat, distance, azimuth, elevation):
        bodies = ''.join(f'<body pos="{p[0]} {p[1]} {p[2]}" euler="{e[0]} {e[1]} {e[2]}"><geom type="mesh" mesh="{n}" rgba="{colour[n]}" '
                         f'contype="0" conaffinity="0" material="m_{n}"/></body>' for n, (p, e) in poses.items())
        xml = f'''<mujoco><compiler meshdir="{work}" angle="degree"/>
 <visual><global offwidth="{size[0]}" offheight="{size[1]}"/><quality shadowsize="4096" offsamples="8"/>
  <headlight ambient=".45 .45 .45" diffuse=".35 .35 .35" specular="0 0 0"/><map znear="0.01"/></visual>
 <asset>{"".join(f'<mesh name="{n}" file="{n}.stl" scale=".001 .001 .001"/><material name="m_{n}" specular=".25" shininess=".3"/>' for n in parts)}
  <material name="table" rgba=".28 .30 .34 1" specular="0" reflectance="0"/></asset>
 <worldbody><light pos=".25 -.3 .6" dir="-.35 .4 -1" diffuse=".75 .75 .75" castshadow="true"/>
  <geom type="plane" size="5 5 .1" material="table"/>{bodies}</worldbody></mujoco>'''
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        cam = mujoco.MjvCamera()
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = lookat, distance, azimuth, elevation
        with mujoco.Renderer(m, size[1], size[0]) as r:
            r.update_scene(d, cam)
            return r.render().copy()

    zero = ((0, 0, 0), (0, 0, 0))
    mid = (OX / MM, OY / MM)
    up = lambda dz: ((0, 0, dz), (0, 0, 0))
    views = [shot(dict(board=zero, seat=zero, inserts=zero), (*mid, .01), .40, 35, -38),
             shot(dict(board=zero, seat=up(.055), inserts=up(.030)), (*mid, .03), .43, 35, -30),
             # left: top up, on the table; right: turned over about y (as printed), insert bores up
             shot(dict(seat=((-.018, 0, -Z_SEAT / MM), (0, 0, 0)), seat2=((.018, 0, TOP / MM), (0, 180, 0)),
                       inserts2=((.018, 0, TOP / MM), (0, 180, 0))), (0, 0, .004), .17, 55, -42)]
    Image.fromarray(np.hstack(views)).save(path)
    return path


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'export'
    if cmd == 'export':
        print(json.dumps(export(*sys.argv[2:3])))
    elif cmd == 'check':
        print(json.dumps(check(), indent=1))
    elif cmd == 'render':
        print(render(sys.argv[2], *sys.argv[3:4]))
