"""CadQuery model of the Xiaomi Mijia electric precision screwdriver MJDDLSD003QW and its PH1 bit: the visual meshes
of scene.py and the mass estimate behind params.DRV_COM / DRV_INERTIA.

    python cad/driver.py            # writes cad/driver/*.stl (binary, metres) and prints the mass table

Frame of every mesh: the driver's (origin at the nose tip, z towards the rear, button on +x), the bit's for bit.stl
(origin at the shank end, z towards the tip). Functional dimensions come from params.py; the numbers below are looks
only. Tags as in params.py: [photo] measured from product photos, [est] estimate. Lengths in mm in this file.
"""
import math
import struct
import sys
from pathlib import Path

import cadquery as cq
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import params as P  # noqa: E402

OUT = HERE / 'driver'
MM = 1e3
L, R = P.DRV_L * MM, P.DRV_R * MM
NOSE_L, NOSE_R, NOSE_RT = P.NOSE_L * MM, P.NOSE_R * MM, P.NOSE_R_TIP * MM
KN_END, KN_R = P.KNURL_END * MM, P.KNURL_R * MM
SOCK_D, SOCK_AF = P.SOCKET_D * MM, P.SOCKET_AF * MM
PAD_Z, PAD_LEN, PAD_W = P.PAD_Z * MM, P.PAD_LEN * MM, P.PAD_W * MM
PAD_TOP = R + P.BTN_PROUD * MM
KNOB = L - P.KNOB_L * MM          # torque knob seam
# looks only
KN_RIBS, KN_GROOVE = P.KNURL_RIBS, 0.25        # rib count [photo, +-6], groove depth [est]
KN_CHAMFER = 0.4                               # sleeve end chamfers [photo]
SEAM = 0.2                                     # knob seam groove, width and depth [est]
CAP_R, CAP_DEPTH = 6.7, 0.6                    # recessed plastic end disc [photo, not scaled]
USB = (8.4, 2.6)                               # USB-C opening [std receptacle shell 8.34 x 2.56]
BEZEL = 0.5                                    # dark rim around the pad [photo]
LETTER = 2.1                                   # font size of L / R: 1.5 mm cap height [photo]
MARK_Z, MARK_DEG = (KNOB - 1.8, KNOB + 2.0), 40.0   # I . II below the seam, pointer on the knob; spacing [photo]
SLEEVE_BORE = P.SLEEVE_BORE * MM


def revolve(points):
    """Solid of revolution about z from (r, z) points."""
    return cq.Workplane('XZ').polyline(points).close().revolve(360, (0, 0, 0), (0, 1, 0))


def pill(length, width, x0, x1, z=None):
    """Oblong pad outline (long axis z, centred on the pad) extruded from x0 to x1."""
    z = PAD_Z if z is None else z
    return cq.Workplane('YZ').workplane(offset=x0).center(0, z).slot2D(length, width, 90).extrude(x1 - x0)


def shell():
    """Anodised tube with the torque knob: one part, the seam is a groove."""
    return revolve([(0, KN_END), (R, KN_END), (R, KNOB - SEAM / 2), (R - SEAM, KNOB - SEAM / 2), (R - SEAM, KNOB + SEAM / 2),
                    (R, KNOB + SEAM / 2), (R, L - 0.5), (R - 0.5, L), (CAP_R, L), (CAP_R, L - CAP_DEPTH), (0, L - CAP_DEPTH)])


def sleeve():
    """Knurled grip: straight ribs, chamfered ends, bored for the nose and the socket."""
    pts, pitch = [], 2 * math.pi / KN_RIBS
    for i in range(KN_RIBS):
        for f, r in ((0.0, KN_R), (0.62, KN_R), (0.74, KN_R - KN_GROOVE), (0.88, KN_R - KN_GROOVE)):
            a = (i + f) * pitch
            pts.append((r * math.cos(a), r * math.sin(a)))
    z0, z1 = NOSE_L + KN_CHAMFER, KN_END - KN_CHAMFER
    ribs = cq.Workplane('XY').workplane(offset=z0).polyline(pts).close().extrude(z1 - z0)
    ends = revolve([(0, NOSE_L), (KN_R - KN_CHAMFER, NOSE_L), (KN_R - KN_GROOVE, z0), (0, z0)]).union(
        revolve([(0, z1), (KN_R - KN_GROOVE, z1), (R, KN_END), (0, KN_END)]))
    bore = cq.Workplane('XY').workplane(offset=NOSE_L).circle(SLEEVE_BORE).extrude(SOCK_D + 2 - NOSE_L)
    return ribs.union(ends).cut(bore)


def nose():
    """Rotating nose with the hex socket (part of the spindle)."""
    body = revolve([(0, 0), (NOSE_RT - 0.3, 0), (NOSE_RT, 0.3), (NOSE_R, NOSE_L), (NOSE_R, SOCK_D + 2), (0, SOCK_D + 2)])
    hexagon = cq.Workplane('XY').transformed(rotate=(0, 0, 30)).polygon(6, SOCK_AF / math.cos(math.pi / 6)).extrude(SOCK_D)
    lead = revolve([(0, -0.1), (SOCK_AF / 2 + 0.45, -0.1), (SOCK_AF / 2 + 0.1, 0.35), (0, 0.35)])
    return body.cut(hexagon).cut(lead)


def pad():
    """The rocker pad: flat top (the collision box), rounded rim. Returns (R half, L half)."""
    whole = pill(PAD_LEN, PAD_W, R - 2.2, PAD_TOP).faces('>X').edges().fillet(0.3)
    half = lambda z0, z1: whole.intersect(cq.Workplane('XY').workplane(offset=z0).rect(40, 40).extrude(z1 - z0))
    return half(PAD_Z - PAD_LEN, PAD_Z), half(PAD_Z, PAD_Z + PAD_LEN)


def bezel():
    """Glossy rim around the pad, flush with the tube."""
    tube = cq.Workplane('XY').workplane(offset=PAD_Z - PAD_LEN).circle(R + 0.06).extrude(2 * PAD_LEN)
    return pill(PAD_LEN + 2 * BEZEL, PAD_W + 2 * BEZEL, R - 2.0, R + 1.0).intersect(tube)


def letter(char, z):
    """Raised letter on the pad top, read with the rear end up."""
    plane = cq.Plane(origin=(PAD_TOP - 0.02, 0, z), xDir=(0, 1, 0), normal=(1, 0, 0))
    return cq.Workplane(plane).text(char, LETTER, 0.06, halign='center', valign='center')


def marks():
    """Torque marks (I . II on the tube, the pointer on the knob), the charge light on the end cap and the L."""
    def bar(z, deg, dy=0.0):
        return cq.Workplane('XY').box(0.1, 0.45, 1.5).translate((R, dy, z)).rotate((0, 0, 0), (0, 0, 1), deg)
    dot = cq.Workplane('YZ').workplane(offset=R - 0.05).center(0, MARK_Z[0]).circle(0.5).extrude(0.1)
    light = cq.Workplane('XY').workplane(offset=L - CAP_DEPTH - 0.02).center(USB[1] / 2 + 1.3, 0).circle(0.3).extrude(0.06)
    out = bar(MARK_Z[1], 0).union(bar(MARK_Z[0], -MARK_DEG)).union(dot).union(light)
    out = out.union(bar(MARK_Z[0], MARK_DEG, -0.47)).union(bar(MARK_Z[0], MARK_DEG, 0.47))
    return out.union(letter('L', P.BTN_L_Z * MM))


def endcap():
    disc = cq.Workplane('XY').workplane(offset=L - CAP_DEPTH - 0.4).circle(CAP_R).extrude(0.4)
    return disc.faces('>Z').workplane().slot2D(*USB, 90).cutBlind(-0.3)


def bit():
    """PH1 bit, 4 mm hex shank: the outline of the collision parts (hex, taper, shaft, core, wings) plus the looks."""
    bl, af, hex_l, taper, sr = P.BIT_L * MM, P.BIT_AF * MM, P.BIT_HEX_L * MM, P.BIT_TAPER_END * MM, P.BIT_SHAFT_R * MM
    rc = af / 2 / math.cos(math.pi / 6)
    wing, tip, core0, core1 = np.array(P.BLADE) * MM, np.array(P.BLADE_TIP) * MM, P.BIT_CORE[0] * MM, P.BIT_CORE[1] * MM
    slope = (rc - sr) / (taper - hex_l)
    hexagon = cq.Workplane('XY').transformed(rotate=(0, 0, 30)).polygon(6, 2 * rc).extrude(taper)
    # envelope: end chamfer as the collision hex (0.7 rc at the end, full at 1 mm), cone from the last full hex section
    env = revolve([(0, 0), (0.7 * rc, 0), (rc, 1.0), (rc + 0.01, hex_l), (sr, taper), (0, taper)])
    groove = revolve([(af / 2 - P.BIT_GROOVE[2] * MM, P.BIT_GROOVE[0] * MM), (rc + 1, P.BIT_GROOVE[0] * MM - 0.3),
                      (rc + 1, P.BIT_GROOVE[1] * MM + 0.3), (af / 2 - P.BIT_GROOVE[2] * MM, P.BIT_GROOVE[1] * MM)])
    shank = hexagon.intersect(env).cut(groove)
    z_w = bl - 2 * wing[2]                       # wings start (inside the shaft), full to the taper, then to the point
    core = revolve([(0, taper), (sr, taper), (sr, z_w), (core0, core1), (tip[1] * 1.2, bl), (0, bl)])
    blade = (cq.Workplane('XY').workplane(offset=z_w).rect(2 * wing[0], 2 * wing[1]).workplane(offset=bl - tip[2] - z_w)
             .rect(2 * wing[0], 2 * wing[1]).workplane(offset=tip[2]).rect(2 * tip[0], 2 * tip[1]).loft(ruled=True))
    return shank.union(core).union(blade).union(blade.rotate((0, 0, 0), (0, 0, 1), 90)), slope


def write_stl(shape, path, tolerance=0.01, angular=0.15):
    """Binary STL in metres, facet normals from the triangles (deterministic bytes)."""
    vertices, triangles = shape.val().tessellate(tolerance, angular)
    v = np.array([p.toTuple() for p in vertices]) / MM
    t = np.array(triangles)
    tri = v[t]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    keep = np.linalg.norm(n, axis=1) > 0
    tri, n = tri[keep], n[keep]
    n /= np.linalg.norm(n, axis=1)[:, None]
    rows = np.zeros(len(tri), dtype=[('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])
    rows['n'], rows['v'] = n, tri
    path.write_bytes(b'yam-screw cad/driver.py'.ljust(80, b' ') + struct.pack('<I', len(tri)) + rows.tobytes())
    return len(tri)


def mass_model():
    """Part estimate: (name, grams, z0, z1, outer radius, inner radius) as uniform tubes along the axis. Order of the
    parts from the cutaway picture: socket, gearbox, motor, switch board, cell, charge board and knob."""
    parts = [('nose, spindle, magnet (steel)', 5.0, 0, 15, 4.8, 2.0),
             ('knurled sleeve (aluminium)', 3.0, NOSE_L, KN_END, KN_R, 7.4),
             ('planetary gearbox (steel)', 8.0, 15, 40, 6.5, 0),
             ('motor', 10.0, 40, 63, 6.0, 0),
             ('switch board, pad', 3.0, 47, 80, 7.0, 4.0),
             ('Li-ion cell (10440 class)', 10.0, 83, 127, 5.0, 0),
             ('charge board, USB-C, knob mechanism', 4.0, 140, L, 7.0, 0),
             ('tube shell (aluminium, 0.9 mm wall)', 16.0, NOSE_L, L, R, R - 0.9)]
    m = np.array([p[1] for p in parts]) * 1e-3
    z0, z1, ro, ri = (np.array([p[k] for p in parts]) * 1e-3 for k in (2, 3, 4, 5))
    zc = (z0 + z1) / 2
    com = float(m @ zc / m.sum())
    axial = float((m * (ro ** 2 + ri ** 2) / 2).sum())
    transverse = float((m * ((3 * (ro ** 2 + ri ** 2) + (z1 - z0) ** 2) / 12 + (zc - com) ** 2)).sum())
    return parts, float(m.sum()), com, transverse, axial


def main():
    OUT.mkdir(exist_ok=True)
    pad_r, pad_l = pad()
    bit_shape, _ = bit()
    shapes = dict(drv_shell=shell(), drv_sleeve=sleeve(), drv_nose=nose(), drv_pad_r=pad_r, drv_pad_l=pad_l, drv_bezel=bezel(), drv_marks=marks(),
                  drv_mark_r=letter('R', P.BTN_Z * MM), drv_endcap=endcap(), ph1_bit=bit_shape)
    total = 0
    for name, shape in shapes.items():
        path = OUT / f'{name}.stl'
        n = write_stl(shape, path)
        box = shape.val().BoundingBox()
        total += path.stat().st_size
        print(f'{name:11s} {n:6d} triangles {path.stat().st_size / 1024:7.1f} kB  x {box.xmin:7.2f} {box.xmax:7.2f}  '
              f'y {box.ymin:7.2f} {box.ymax:7.2f}  z {box.zmin:7.2f} {box.zmax:7.2f} mm')
    print(f'total {total / 1024:.0f} kB')
    parts, mass, com, transverse, axial = mass_model()
    for name, grams, z0, z1, *_ in parts:
        print(f'  {grams:5.1f} g  z {z0:6.1f} .. {z1:6.1f} mm  {name}')
    print(f'mass {mass * 1e3:.1f} g, centre of mass {com * 1e3:.1f} mm from the nose tip, inertia about it: '
          f'transverse {transverse:.3e}, axial {axial:.3e} kg m^2')
    print(f'params.py: DRV_COM = {com:.4f}, DRV_INERTIA = ({transverse:.2e}, {axial:.2e})')


if __name__ == '__main__':
    main()
