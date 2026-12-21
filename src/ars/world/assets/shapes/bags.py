"""Bottom-sealed tube and integral straps or folded hem."""
import numpy as np

from ars.base.contracts.scene.deformables import Rod


def cut(bag, flat=False):
    """Flat stock for the shell rest metric, or the open loading pose before settling."""
    carrier = bag.handles == 'loops'
    n = 64 if carrier else 56
    origin = np.array(bag.position)
    r, h = bag.radius, bag.height
    angles = np.arange(n) * (2 * np.pi / n)
    radial = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(n)))
    half = n//2
    # Centre the slit on a panel, away from the folded edges.
    sector = (np.arange(n) + (0 if carrier else n//4)) % n
    column = np.minimum(sector, n-sector)
    side_sign = np.where(sector <= half, 1., -1.)
    u = 1 - 2*column/half
    x = u*np.pi*r/2
    if flat and carrier:
        # Return the last three strips on each side into the flat tube.
        x -= 2*np.sign(x)*np.maximum(abs(x) - np.pi*r*(.5-3/half), 0.)
    # Front and back share the entire weld. Vertex zero tracks its midpoint.
    seal = list(range(half+1))
    seal[0], seal[half//2] = half//2, 0
    stock = x[seal] if carrier else np.linspace(1, -1, half+1)[seal]*np.pi*r/2
    points = list(np.column_stack((stock, np.zeros((half+1, 2)))))
    faces, seam = [], []

    def strip(a, b):
        for i, j, k, l in zip(a, a[1:], b[1:], b):
            faces.extend(((i, j, k), (i, k, l)))

    def ring(radius, z, indices=range(n)):
        start = len(points)
        idx = np.array(indices)
        if flat:
            y = side_sign*(radius-r)
            # Stock includes the diagonal run from seal to full opening.
            length = z + (np.hypot(1., 1.3)-1.3)*min(z/1.3, r)
            points.extend(np.column_stack((x[idx], y[idx], np.full(len(idx), length))))
        else:
            # Open the two panels for loading. Their material coordinates stay flat.
            angle = np.pi/2*min(z/(1.3*r), 1.)
            scale = radius*np.pi/(2*angle)
            row = np.column_stack((scale*np.sin(u*angle),
                                   scale*(np.cos(u*angle)-np.cos(angle))*side_sign,
                                   np.full(n, z)))
            points.extend(row[idx])
        return list(range(start, len(points)))

    prev = np.array(seal)[column].tolist()
    hem = .009 if carrier else .003
    for z in np.linspace(0., h-hem, 24 if carrier else 19)[1:]:
        row = ring(r, z)
        strip(prev + prev[:1], row + row[:1])
        prev = row
    rim = ring(r, h)
    strip(prev + prev[:1], rim + rim[:1])
    wall = len(faces)
    cord = None
    if carrier:
        # Fuse the returns into the transverse weld at both ends.
        for fold in (3, half-3):
            seam.extend((seal[fold-i], seal[fold+i]) for i in range(1, 4))
        for side in (-1, 1):
            base = 16 if side == 1 else 48
            last = rim[base-9:base-5]
            end = rim[base+6:base+10][::-1]
            a, b = np.array(points)[last], np.array(points)[end]
            for theta in np.linspace(0., np.pi, 29)[1:-1]:
                row = list(range(len(points), len(points)+4))
                arc = (a+b)/2 + np.cos(theta)*(a-b)/2
                if not flat:
                    arc[:, 1] += (.014*side-arc[:, 1])*np.sin(theta)
                arc[:, 2] += np.linspace(.12, .093, 4)*np.sin(theta)
                points.extend(arc)
                strip(last, row)
                last = row
            strip(last, end)
    else:
        # A single slit at +X interrupts the folded return, leaving the inner wall intact.
        indices = np.arange(1, n)
        last = rim[1:]
        for dr, dz in ((hem, 0), (hem, -hem), (.00085, -hem)):
            row = ring(r+dr, h+dz, indices)
            strip(last, row)
            last = row
        seam.extend(zip(last, prev[1:]))
        points = np.array(points)
        points[:, :2] = points[:, [1, 0]]*[1, -1]
        nodes = list((r+hem/2)*radial[1:] + [0., 0., h-hem/2])
        # Both ends emerge at the slit and meet above the fork.
        for sign in (-1, 1):
            leg = [[r+.007, .005, h-hem/2], [r+.012, .007, h+.002]]
            leg.extend([r+.013, .012, z] for z in np.linspace(h+.011, h+.055, 6))
            if sign == 1:
                for t in np.linspace(0, np.pi, 9)[1:-1]:
                    nodes.append([r+.013, -.012*np.cos(t), h+.055+.012*np.sin(t)])
                leg.reverse()
            nodes.extend(np.array(leg)*[1, sign, 1])
        cord = Rod(bag.name+'_cord', (), (), 0, 0, .0006, 850., 2e9, 0., 90e6, 0., 0., 0.,
                   bag.feed_friction, 0., nodes=(np.array(nodes + nodes[:1])+origin).tolist())
    return np.array(points)+origin, np.int32(faces), rim, wall, seam, cord


def _goal(name, condition, statement):
    return dict(kind='python', statement=statement, obvious='The moving bag encloses item centres up to its rim.',
                source=f"def check(s):\n    b = s['cloth_uipc']['bags'][{name!r}]\n    return {condition}")


def inside(name, items):
    return _goal(name, f"all(i in b['inside'] for i in {list(items)!r})", 'All required items are in the bag.')


def closed(name, width):
    return _goal(name, f"b['width'] <= {width!r}", 'The clear circular opening is within the target width.')


def carry(name, items, lift, destination):
    return _goal(name, f"b['z'] >= {lift!r} and b['x'] >= {destination!r} and "
                 f"all(i in b['retained'] for i in {list(items)!r})",
                 'The lifted bag reached the destination with all items retained since takeoff.')
