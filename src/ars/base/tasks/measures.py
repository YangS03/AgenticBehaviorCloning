"""Interval measurements of the speed, cut, contact, indentation, rod and region Goal leaves (definition.EXTRA_FIELDS) on host samples.

measure(goal, sample, rest) returns the leaf's value, or None when the sample does not yet hold what it measures (no
cut yet, no such piece, no piece with two adjacent cut faces): the leaf then fails with `<label>.present` false.
Sample fields read: body_qd (body speed), cut_history and piece_shapes (cutting), contact_pairs (the worker's trial adds it for contact_force
leaves), particle_q/particle_spans/particle_sets (indentation, cables), body_q/rod_spans (rods). Units: metres, radians,
newtons; positions in world units are scaled by METRES_PER_UNIT as relative_pose does.
"""
import math
from functools import lru_cache
from ars.base.contracts.scene.rules import resolve
from ars.base.contracts.world_frame import METRES_PER_UNIT, rotation_matrix
from ars.base.tasks.particle_goals import normalised, particle_points, shell_readout


def _stat(values, stat):
    values = list(values)
    if not values:return None
    return sum(values)/len(values) if stat == 'mean' else min(values) if stat == 'min' else max(values)


def _frame(sample, frame):
    """(origin, basis) of `frame` ('world' or a body) in the sample: local = basis^T (p - origin)."""
    if frame == 'world':return (0., 0., 0.), ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
    pose = sample['body_q'][resolve(sample['body_names'], frame)]
    return pose[:3], rotation_matrix(normalised(pose[3:]))


def _local(points, origin, basis):
    return [[sum(basis[j][i]*(float(p[j])-origin[j]) for j in range(3)) for i in range(3)] for p in points]


# --- cutting -----------------------------------------------------------------------------------------------------------
def cut_normals(sample, root):
    """Unit normals, in the cuttable's own frame, of its completed cuts in the order they split a piece."""
    rows = [e['normal'] for e in sample.get('cut_history', ()) if e['parent'].split('/', 1)[0] == root]
    return [[v/math.sqrt(sum(x*x for x in n)) for v in n] for n in rows]


def _cut_angle(goal, sample):
    """Angle in [0, pi/2] between a cut plane's normal and the object's local axis: 0 = the plane is square to the
    axis (a crosswise slice of a produce lying along it), pi/2 = the plane contains the axis (a lengthwise cut)."""
    angles = [math.acos(min(1., abs(n[goal.axis]))) for n in cut_normals(sample, goal.subject)]
    if goal.index >= 0:return angles[goal.index] if goal.index < len(angles) else None
    return _stat(angles, goal.stat)


def _pieces(goal, sample):
    root, sep, _ = goal.subject.partition('/')
    shapes = sample.get('piece_shapes')
    if shapes is None:raise ValueError(f'{goal.kind} needs piece_shapes in the sample (published by a cutting scene)')
    pieces = shapes.get(root, {})
    return [pieces[goal.subject]] if sep and goal.subject in pieces else [] if sep else list(pieces.values())


def _piece_shape(goal, sample):
    """piece_extent: oriented-box extent (longest, middle, shortest; m); piece_aspect: longest/middle, middle/shortest
    or longest/shortest; piece_face_angle: interior angle (rad) between two adjacent cut faces (a wedge's edge angle)."""
    values = []
    for shape in _pieces(goal, sample):
        e = shape['extents']
        if goal.kind == 'piece_extent':values.append(e[goal.index]*METRES_PER_UNIT)
        elif goal.kind == 'piece_aspect':
            a, b = ((0, 1), (1, 2), (0, 2))[goal.index]
            values.append(e[a]/e[b] if e[b] > 0 else math.inf)
        else:values.extend(shape['face_angles'])
    return _stat(values, goal.stat)


# --- contact and indentation -------------------------------------------------------------------------------------------
def _matches(label, name):
    if label == name or label.startswith(name + '/'):return True
    instance, sep, link = name.partition('/')
    return bool(sep and label.startswith(instance + '/') and label.endswith('/' + link))


def _contacts(goal, sample):
    record = sample.get('contact_pairs')
    if record is None:
        raise ValueError(f'{goal.kind} needs contact samples: record contact_pairs from a backend that publishes solved contact')
    if not record['valid']:raise ValueError(f"{goal.kind}: no valid contact sample ({record['reason']})")
    rows = record.get('patches', ()) if goal.kind == 'contact_patch_area' else record['pairs']
    for a, b, *_, value in rows:
        for x, y in ((a, b), (b, a)):
            if _matches(x, goal.subject) and not _matches(y, goal.subject):
                if not goal.targets or any(_matches(y,target) for target in goal.targets):yield x,y,value
                break


def _contact_time(goal, sample, state):
    now = sample['time_s']
    dt = now-state.get('time',now)
    current = {}
    for tool,target,force in _contacts(goal,sample):
        if force<=0:continue
        if not goal.min_speed:
            current['touching'] = True
            break
        world = body_points(sample,tool,goal.points or [(0.,0.,0.)])
        current[tool+" "+target] = _local(world,*_frame(sample,target))
    previous = state.get('contact',{})
    moving = current and previous and (not goal.min_speed or any(
        math.dist(a,b)*METRES_PER_UNIT >= goal.min_speed*dt
        for pair in current.keys() & previous.keys() for a,b in zip(current[pair],previous[pair])))
    total = state.get('seconds',0.) + (dt if moving else 0.)
    state.update(time=now, contact=current, seconds=total)
    return total


def _contact_force(goal, sample):
    return sum((force for _,_,force in _contacts(goal,sample)), 0.)


def _contact_patch_area(goal, sample):
    return max((area for _, _, area in _contacts(goal, sample)), default=0.)


def _indentation(goal, sample, rest):
    """Depth (m) the set is pressed in along -axis of frame since the first evaluated sample: per particle
    rest[axis] - now[axis] in frame coordinates, reduced by stat (max: the deepest point)."""
    origin, basis = _frame(sample, goal.frame)
    now = _local(particle_points(sample, goal.subject), origin, basis)
    if 'points' not in rest:rest['points'] = now
    if len(rest['points']) != len(now):raise ValueError('indentation: the particle set changed size during the evaluation')
    return _stat(((r[goal.index]-p[goal.index])*METRES_PER_UNIT for r, p in zip(rest['points'], now)), goal.stat)


def _body_speed(goal, sample):
    """World-frame speed of a body: its centre of mass (linear, m/s) or its rotation (angular, rad/s)."""
    twist = sample['body_qd'][resolve(sample['body_names'], goal.subject)]
    return math.hypot(*twist[3:6]) if goal.stat == 'angular' else math.hypot(*twist[:3])*METRES_PER_UNIT


# --- rods and cables ---------------------------------------------------------------------------------------------------
def rod_nodes(sample, name):
    """(points, rotations): a rod's polyline from its start node through its segment centres to its end node (capsule
    bodies, local +z along the segment, as newton add_rod builds them) and each segment's rotation; a cable's vertices
    (MuJoCo flex particles) and no rotations."""
    for span in sample.get('rod_spans') or ():
        if span['name'] == name:
            poses = [sample['body_q'][i] for i in range(span['start'], span['end'])]
            centres = [[float(v) for v in p[:3]] for p in poses]
            rotations = [rotation_matrix(normalised(p[3:])) for p in poses]
            ends = []
            for k, other in ((0, 1), (-1, -2)):
                half = math.dist(centres[k], centres[other])/2 if len(centres) > 1 else 0.
                sign = -1. if k == 0 else 1.
                ends.append([centres[k][i] + sign*half*rotations[k][i][2] for i in range(3)])
            return [ends[0], *centres, ends[1]], [normalised(p[3:]) for p in poses]
    for span in sample.get('particle_spans') or ():
        if span['name'] == name:return [sample['particle_q'][i] for i in range(span['start'], span['end'])], None
    raise ValueError(f'no rod or cable {name!r} in this sample')


def _to_segment(p, a, b):
    d = [y-x for x, y in zip(a, b)];length = sum(v*v for v in d)
    t = 0. if length == 0 else max(0., min(1., sum((p[i]-a[i])*d[i] for i in range(3))/length))
    return math.dist(p, [a[i]+t*d[i] for i in range(3)])


def _rod_path(goal, sample):
    """Distance (m) of the rod's nodes from the polyline `points` in frame, reduced by stat (max: the worst node)."""
    origin, basis = _frame(sample, goal.frame)
    nodes = _local(rod_nodes(sample, goal.subject)[0], origin, basis)
    return _stat((min(_to_segment(p, a, b) for a, b in zip(goal.points, goal.points[1:]))*METRES_PER_UNIT for p in nodes),
                 goal.stat)


def _rod_end(goal, sample):
    """Distance (m) of the rod's start (index 0) or end (index 1) node from `position` in frame."""
    origin, basis = _frame(sample, goal.frame)
    node = _local([rod_nodes(sample, goal.subject)[0][-goal.index]], origin, basis)[0]
    return math.dist(node, goal.position)*METRES_PER_UNIT


def _rod_route(goal, sample):
    """How many of the pegs `points` (in frame, in order) the rod passes in order: a peg counts when a rod node
    further along the rod than the previous peg's comes within position_tolerance (m) of it (of the line through
    it along the frame axis `axis` when given: a post or a hole's axis). Counting stops at the first missed peg."""
    origin, basis = _frame(sample, goal.frame)
    nodes = _local(rod_nodes(sample, goal.subject)[0], origin, basis)
    after, count = -1, 0
    for peg in goal.points:
        def gap(p):
            d = [p[i]-peg[i] for i in range(3)]
            if goal.axis is not None:d[goal.axis] = 0.
            return math.sqrt(sum(v*v for v in d))*METRES_PER_UNIT
        near = next((k for k in range(after+1, len(nodes)) if gap(nodes[k]) <= goal.position_tolerance), None)
        if near is None:break
        after, count = near, count+1
    return count


def _quat_twist(q, r):
    """Signed angle (rad) of the twist about local +z of rotation r relative to q (xyzw): conj(q) * r."""
    x1, y1, z1, w1 = -q[0], -q[1], -q[2], q[3]
    x2, y2, z2, w2 = r
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    angle = 2.*math.atan2(z, w)
    return angle - 2*math.pi if angle > math.pi else angle + 2*math.pi if angle <= -math.pi else angle


def _rod_twist(goal, sample):
    """Total signed twist (rad) along a rod: the sum over its joints of the relative rotation of the next segment about
    the segment axis, right-handed about the direction from start to end; zero for a rod at rest (newton rods carry
    twist-free rest frames)."""
    _, rotations = rod_nodes(sample, goal.subject)
    if rotations is None:raise ValueError(f'rod_twist: {goal.subject!r} is a cable; cables simulate no torsion')
    return sum(_quat_twist(a, b) for a, b in zip(rotations, rotations[1:]))


# --- regions (part-level and content checks) ----------------------------------------------------------------------------
def _inside(p,region,position,axis):
    d = [p[i]-position[i] for i in range(3)]
    if region[0] == 'box':return all(abs(d[i]) <= region[1+i] for i in range(3))
    radial = math.sqrt(sum(d[i]*d[i] for i in range(3) if i != axis))
    return radial <= region[1] and abs(d[axis]) <= region[2]


def body_points(sample, body, points):
    """World positions of body-local `points` (a tool tip, a spoon bowl's centre) of `body` in the sample."""
    pose = sample['body_q'][_body(sample,body)]
    basis = rotation_matrix(normalised(pose[3:]))
    return [[float(pose[j]) + sum(basis[j][i]*p[i] for i in range(3)) for j in range(3)] for p in points]


def _body(sample,name):
    """An instance names its unique articulation root. A single-link instance also works in pose-only samples."""
    labels = sample['body_names']
    if '/' in name or name in labels:return resolve(labels,name)
    links = [i for i,label in enumerate(labels) if label.startswith(name+'/')]
    if len(links)==1:return links[0]
    for entity in sample.get('articulations',{}).get('entities',()):
        if entity.get('entity_id')==name:
            roots = [b['index'] for b in entity['bodies'] if b['parent'] not in links]
            if len(roots)==1:return roots[0]
    raise ValueError(f'{name} needs a unique root body; give <instance>/<link> or record articulations')


def _piece_points(goal,sample,root):
    shapes = sample.get('piece_shapes',{}).get(root)
    if shapes is None or any('centre' not in shape for shape in shapes.values()):
        raise ValueError('record the cutting scene with piece_shapes including local centre of mass')
    for name,shape in shapes.items():
        if goal.min_volume is not None or goal.max_volume is not None:
            volume = sample['pieces'][root][name]
            if goal.min_volume is not None and volume<goal.min_volume:continue
            if goal.max_volume is not None and volume>goal.max_volume:continue
        centre = shape['centre']
        if goal.from_region and not _inside(shape.get('material_centre', centre),*goal.from_region):continue
        yield body_points(sample,name,[centre])[0]


def _members(goal,sample,names):
    particles = {span['name'] for span in sample.get('particle_spans',())}
    for name in names:
        if name in sample.get('piece_shapes',{}) or name in sample.get('pieces',{}):
            yield from _piece_points(goal,sample,name)
        elif name.split('/',1)[0] in particles:
            yield from particle_points(sample,name)
        elif name.split('/',1)[0] in ((sample.get('cloth_uipc') or {}).get('sheets') or {}):
            sh = sample['cloth_uipc']['sheets'][name.split('/',1)[0]]
            lo, hi = sh['bbox']['min'], sh['bbox']['max']
            yield sh['centroid']
            for bx in (lo[0], hi[0]):
                for by in (lo[1], hi[1]):
                    for bz in (lo[2], hi[2]): yield (bx, by, bz)
        elif goal.points:
            yield from body_points(sample,name,goal.points)
        else:
            yield sample['body_q'][_body(sample,name)][:3]


@lru_cache(maxsize=16)
def _mask(hex_mask):
    return bytes.fromhex(hex_mask)


def _region(goal,sample):
    """Frame, lower corner, widths and point test for the shared region and mixing measures."""
    shape = goal.region
    if shape[0]=='named':
        row = sample.get('container_regions',{}).get(shape[1])
        if row is None:raise ValueError(f'record a trial with the declared container {shape[1]} in the goal')
        lo,pitch,dims = row['origin'],row['pitch'],row['dims']
        mask = _mask(row['mask'])
        def inside(p):
            ijk = [math.floor((x-a)/pitch) for x,a in zip(p,lo)]
            if any(i<0 or i>=n for i,n in zip(ijk,dims)):return False
            i,j,k = ijk
            index = (i*dims[1]+j)*dims[2]+k
            return bool(mask[index//8] & (1 << (7-index%8)))
        return _frame(sample,row['body']),lo,[pitch*n for n in dims],inside
    half = shape[1:] if shape[0]=='box' else [shape[2] if i==goal.axis else shape[1] for i in range(3)]
    lo = [c-h for c,h in zip(goal.position,half)]
    return _frame(sample,goal.frame),lo,[2*h for h in half],lambda p:_inside(p,shape,goal.position,goal.axis)


def _mixing(goal,sample):
    """Occupancy-weighted local label variance divided by global label variance."""
    frame,lo,width,inside = _region(goal,sample)
    grid = goal.grid or (2,2,2)
    pitch = [goal.cell_size/METRES_PER_UNIT if goal.cell_size else w/n for w,n in zip(width,grid)]
    dims = [math.ceil(w/h) for w,h in zip(width,pitch)] if goal.cell_size else grid
    groups = goal.groups()
    cells = {}
    totals = [0]*len(groups)
    for label,names in enumerate(groups):
        for p in _local(_members(goal,sample,names),*frame):
            if not inside(p):continue
            cell = tuple(min(n-1,math.floor((x-a)/h)) for x,a,h,n in zip(p,lo,pitch,dims))
            counts = cells.setdefault(cell,{})
            counts[label] = counts.get(label,0)+1
            totals[label] += 1
    if not min(totals) or len(cells)<2:return None
    def variance(counts):
        n = sum(counts)
        return n-sum(x*x for x in counts)/n
    return min(1.,sum(variance(c.values()) for c in cells.values())/variance(totals))


def _count_inside(goal,sample,points):
    """How many world `points` lie in the goal's region. A dough or a liquid has thousands of points per sample, so plain
    lists of floats are tested in one written-out loop; those within rounding of the surface are left to the exact test, so
    the count is the same."""
    frame,_,_,inside = _region(goal,sample)
    shape,slack = goal.region,1e-9
    if shape[0]=='named' or not points or type(points[0][0]) is not float:return sum(map(inside,_local(points,*frame)))
    (ox,oy,oz),basis = map(float,frame[0]),frame[1]
    # Local axes in the order (u, v, w); for a cylinder w is its axis.
    order = (0,1,2) if shape[0]=='box' else (*(i for i in range(3) if i != goal.axis),goal.axis)
    rows = []
    for i in order:
        x,y,z = (float(basis[j][i]) for j in range(3))
        rows.append((x,y,z,x*ox+y*oy+z*oz+goal.position[i]))
    (ux,uy,uz,u0),(vx,vy,vz,v0),(wx,wy,wz,w0) = rows
    count,close = 0,[]
    if shape[0]=='box':
        a,b,c = (h-slack for h in shape[1:])
        A,B,C = (h+slack for h in shape[1:])
        for p in points:
            x,y,z = p
            u = ux*x+uy*y+uz*z-u0
            if -A <= u <= A:
                v = vx*x+vy*y+vz*z-v0
                if -B <= v <= B:
                    w = wx*x+wy*y+wz*z-w0
                    if -a <= u <= a and -b <= v <= b and -c <= w <= c:count += 1
                    elif -C <= w <= C:close.append(p)
    else:
        a,A,c,C = max(shape[1]-slack,0.)**2,(shape[1]+slack)**2,shape[2]-slack,shape[2]+slack
        for p in points:
            x,y,z = p
            w = wx*x+wy*y+wz*z-w0
            if -C <= w <= C:
                u,v = ux*x+uy*y+uz*z-u0,vx*x+vy*y+vz*z-v0
                r = u*u+v*v
                if r <= a and -c <= w <= c:count += 1
                elif r <= A:close.append(p)
    return count+sum(map(inside,_local(close,*frame)))


def _in_region(goal,sample):
    count = total = 0
    names = goal.subject
    if goal.region[0]=='named':
        # The backend already classifies whole liquids and excludes inactive particles.
        liquids = sample.get('particle_regions',{})
        names = []
        for name in goal.subject:
            if name.removesuffix('/all') in liquids:
                row = liquids[name.removesuffix('/all')]
                if 'counts' not in row:
                    names.append(name)
                    continue
                count += row['counts'][goal.region[1]]
                total += row['active']
            else:names.append(name)
    if names:
        points = list(_members(goal,sample,names))
        count += _count_inside(goal,sample,points)
        total += len(points)
    return count if goal.stat=='count' else count/total if total else 0.


# kind -> measurement (definition.EXTRA_FIELDS has the same kinds: their fields).

# --- thin sheets / origami creases (cloth_uipc snapshot) ----------------------------------------------------------------
def _sheet(sample, subject):
    uipc = sample.get('cloth_uipc')
    sheets = uipc.get('sheets') if isinstance(uipc, dict) else None
    if not isinstance(sheets, dict) or subject not in sheets:
        raise ValueError(f'sample lacks cloth_uipc sheet readout for {subject!r}')
    return sheets[subject]


def _line_distance_2d(o, d, a, b):
    """Perpendicular distance [m] from crease origin `o` (with direction `d`) to line through 2D points a -> b,
    plus an alignment penalty when |cos(angle)| < 0.7 (more than ~45 deg off the target line direction)."""
    ab = [b[0] - a[0], b[1] - a[1]]
    nrm = math.hypot(ab[0], ab[1])
    if nrm <= 1e-12:
        raise ValueError('target fold line endpoints must be distinct')
    t = [ab[0] / nrm, ab[1] / nrm]
    n = [-t[1], t[0]]
    perp = abs((o[0] - a[0]) * n[0] + (o[1] - a[1]) * n[1])
    cos_a = abs(d[0] * t[0] + d[1] * t[1])
    return perp, cos_a


def _line_distance_3d(o, d, a, b):
    ab = [b[i] - a[i] for i in range(3)]
    nrm = math.sqrt(sum(v * v for v in ab))
    if nrm <= 1e-12:
        raise ValueError('target fold line endpoints must be distinct')
    t = [v / nrm for v in ab]
    rel = [o[i] - a[i] for i in range(3)]
    proj = sum(rel[i] * t[i] for i in range(3))
    perp = math.sqrt(max(0., sum((rel[i] - proj * t[i]) ** 2 for i in range(3))))
    cos_a = abs(sum(d[i] * t[i] for i in range(3)))
    return perp, cos_a


def _matching_creases(sheet, sign):
    creases = sheet.get('creases', ())
    return [c for c in creases if not sign or c.get('sign') == sign]


def _line_span_coverage(c, a, b):
    """Projected interval [t0, t1] along normalized segment a->b covered by crease `c`'s rest endpoints."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    L = math.hypot(dx, dy)
    if L <= 1e-12:
        return None
    ux, uy = dx / L, dy / L
    eps = c.get('rest_endpoints')
    if not eps:
        return None
    t0 = ((eps[0][0] - a[0]) * ux + (eps[0][1] - a[1]) * uy) / L
    t1 = ((eps[1][0] - a[0]) * ux + (eps[1][1] - a[1]) * uy) / L
    lo, hi = max(0., min(t0, t1)), min(1., max(t0, t1))
    return (lo, hi) if hi > lo else None


def _union_coverage(intervals):
    segs = sorted(intervals)
    if not segs:
        return 0.
    total = 0.
    cur_lo, cur_hi = segs[0]
    for lo, hi in segs[1:]:
        if lo <= cur_hi:
            cur_hi = max(cur_hi, hi)
        else:
            total += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
    return total + (cur_hi - cur_lo)


def _crease_pairs_on_line(creases, a, b, sign):
    """Return (perp_err, straight, angle_rad) candidates covering >=60% of segment a->b.
    When `sign` is None (e.g. a quarter crease that flips valley<->mountain across an earlier fold),
    also accepts complementary valley+mountain segments aligned along a->b whose union covers >=60%."""
    singles = []
    aligned = []
    for c in creases:
        perp, cos_a = _line_distance_2d(c['rest_origin'], c['rest_direction'], a, b)
        if cos_a < .85:
            continue
        straight = float(c.get('straightness_m', 0.))
        eps = c.get('rest_endpoints')
        err = (max(_point_line_2d(eps[0], a, b), _point_line_2d(eps[1], a, b)) + straight) if eps else perp + straight
        ang = abs(float(c['angle_rad']))
        cov = _line_span_coverage(c, a, b)
        coverage = float(c.get('span_frac', 1.))
        if eps:coverage = cov[1]-cov[0] if cov else 0.
        if coverage >= .6:
            singles.append((err, straight, ang, perp))
        if not sign and float(c.get('span_frac', 0.)) >= .35:
            if cov is not None:
                aligned.append((c.get('sign'), cov, err, straight, ang, perp))
    if not sign and len(aligned) >= 2:
        for i in range(len(aligned)):
            for j in range(i + 1, len(aligned)):
                s1, cov1, e1, st1, a1, p1 = aligned[i]
                s2, cov2, e2, st2, a2, p2 = aligned[j]
                if s1 == s2:
                    continue
                if _union_coverage((cov1, cov2)) >= .6:
                    singles.append((max(e1, e2), max(st1, st2), min(a1, a2), max(p1, p2)))
    return singles


def _crease_angle(goal, sample):
    """Detected crease fold angle magnitude [rad] (0 when no matching crease exists)."""
    sheet = _sheet(sample, goal.subject)
    creases = _matching_creases(sheet, goal.other)
    if not creases:
        return 0.
    if goal.points:
        a, b = goal.points[0][:2], goal.points[1][:2]
        scored = _crease_pairs_on_line(creases, a, b, goal.other)
        return min(scored, key=lambda r: r[0])[2] if scored else 0.
    angles = [abs(float(c['angle_rad'])) for c in creases]
    if goal.index >= 0:
        return angles[goal.index] if goal.index < len(angles) else 0.
    return _stat(angles, goal.stat)


def _point_line_2d(p, a, b):
    ab = [b[0] - a[0], b[1] - a[1]]
    nrm = math.hypot(ab[0], ab[1])
    if nrm <= 1e-12:
        raise ValueError('target fold line endpoints must be distinct')
    return abs((p[0] - a[0]) * (-ab[1] / nrm) + (p[1] - a[1]) * (ab[0] / nrm))


def _point_line_3d(p, a, b):
    ab = [b[i] - a[i] for i in range(3)]
    nrm = math.sqrt(sum(v * v for v in ab))
    if nrm <= 1e-12:
        raise ValueError('target fold line endpoints must be distinct')
    t = [v / nrm for v in ab]
    rel = [p[i] - a[i] for i in range(3)]
    proj = sum(rel[i] * t[i] for i in range(3))
    return math.sqrt(max(0., sum((rel[i] - proj * t[i]) ** 2 for i in range(3))))


def _fold_line_error(goal, sample):
    """Worst-case perpendicular distance [m] from the full matching crease (endpoints + straightness) to `points=[a, b]`.
    Requires a full-span crease (`span_frac >= 0.6`) aligned within `|cos| >= 0.85`; stat='straightness' returns only
    internal straightness deviation of that crease."""
    sheet = _sheet(sample, goal.subject)
    creases = _matching_creases(sheet, goal.other)
    fallback = float(sheet.get('diagonal_m', 1.))
    if not creases:
        return fallback
    scored = []
    if goal.frame == 'rest':
        a, b = goal.points[0][:2], goal.points[1][:2]
        scored = [(e, st) for e, st, _, _ in _crease_pairs_on_line(creases, a, b, goal.other)]
    else:
        origin, basis = _frame(sample, goal.frame)
        a, b = goal.points[0], goal.points[1]
        for c in creases:
            if float(c.get('span_frac', 1.)) < .6:
                continue
            wo = _local([c['world_origin']], origin, basis)[0]
            wd = [sum(basis[j][i] * c['world_direction'][j] for j in range(3)) for i in range(3)]
            perp, cos_a = _line_distance_3d(wo, wd, a, b)
            if cos_a < .85:
                continue
            straight = float(c.get('world_straightness_m', 0.))
            eps = c.get('world_endpoints')
            if eps:
                w0, w1 = _local(eps, origin, basis)
                err = max(_point_line_3d(w0, a, b), _point_line_3d(w1, a, b)) * METRES_PER_UNIT + straight
            else:
                err = perp * METRES_PER_UNIT + straight
            scored.append((err, straight))
    if not scored:
        return fallback
    best = min(scored, key=lambda r: r[0])
    return best[1] if goal.stat == 'straightness' else best[0]


def _bilinear_rest_sample(grid, u, v):
    n = int(grid.get('n', 0))
    if n < 2:
        return None
    u0, u1 = float(grid['u'][0]), float(grid['u'][1])
    v0, v1 = float(grid['v'][0]), float(grid['v'][1])
    du, dv = u1 - u0, v1 - v0
    if du <= 1e-12 or dv <= 1e-12:
        return None
    eps = 1e-4 * max(du, dv)
    if u < u0 - eps or u > u1 + eps or v < v0 - eps or v > v1 + eps:
        return None
    fu = min(max((u - u0) / du, 0.), 1.) * (n - 1)
    fv = min(max((v - v0) / dv, 0.), 1.) * (n - 1)
    i0 = min(int(math.floor(fu)), n - 2)
    j0 = min(int(math.floor(fv)), n - 2)
    tu, tv = fu - i0, fv - j0
    rows = grid['xyz']
    c00, c10 = rows[i0 * n + j0], rows[(i0 + 1) * n + j0]
    c01, c11 = rows[i0 * n + (j0 + 1)], rows[(i0 + 1) * n + (j0 + 1)]
    if c00 is None or c10 is None or c01 is None or c11 is None:
        return None
    return [((1 - tu) * (1 - tv) * c00[k] + tu * (1 - tv) * c10[k]
             + (1 - tu) * tv * c01[k] + tu * tv * c11[k]) for k in range(3)]


def _fold_alignment(goal, sample):
    """Edge/corner alignment error [m] across target fold line `points=[a, b]` in rest XY: 3D Euclidean distance
    between perimeter points (incl. corners) and their reflections across `a -> b` that fall inside the sheet."""
    sheet = _sheet(sample, goal.subject)
    fallback = float(sheet.get('diagonal_m', 1.))
    grid = sheet.get('rest_samples')
    if not isinstance(grid, dict) or int(grid.get('n', 0)) < 2:
        return fallback
    n = int(grid['n'])
    u0, u1 = float(grid['u'][0]), float(grid['u'][1])
    v0, v1 = float(grid['v'][0]), float(grid['v'][1])
    a, b = goal.points[0][:2], goal.points[1][:2]
    ab = [b[0] - a[0], b[1] - a[1]]
    nrm = math.hypot(ab[0], ab[1])
    if nrm <= 1e-12:
        raise ValueError('target fold line endpoints must be distinct')
    nx, ny = -ab[1] / nrm, ab[0] / nrm
    rows = grid['xyz']
    dists = []
    for i in range(n):
        for j in range(n):
            if i not in (0, n - 1) and j not in (0, n - 1):
                continue
            p_xyz = rows[i * n + j]
            if p_xyz is None:
                continue
            u = u0 + (u1 - u0) * i / (n - 1)
            v = v0 + (v1 - v0) * j / (n - 1)
            perp = (u - a[0]) * nx + (v - a[1]) * ny
            if abs(perp) < .05 * fallback:
                continue
            q_xyz = _bilinear_rest_sample(grid, u - 2. * perp * nx, v - 2. * perp * ny)
            if q_xyz is None:
                continue
            dists.append(math.sqrt(sum((p_xyz[k] - q_xyz[k]) ** 2 for k in range(3))))
    if not dists:
        return fallback
    return max(dists) if goal.stat == 'max' else sum(dists) / len(dists)


def _sheet_layers(goal, sample):
    sheet = _sheet(sample, goal.subject)
    return int(sheet['layer_count'] if goal.stat == 'median' else sheet['layer_count_max'])


def _sheet_flatness(goal, sample):
    sheet = _sheet(sample, goal.subject)
    keys = dict(height='height_span_m', thickness='flatness_m', rms='plane_rms_m',
                panel='panel_flatness_m', panel_rms='panel_rms_m')
    key = keys[goal.stat]
    return float(sheet[key])


def _sheet_outline(goal, sample):
    sheet = _sheet(sample, goal.subject)
    if goal.stat == 'extent':
        ext = sheet['outline_extents_m']
        idx = goal.index if goal.index >= 0 else 0
        return float(ext[idx])
    if goal.stat == 'aspect':
        return float(sheet['outline_aspect'])
    if goal.stat == 'coverage':
        return float(sheet['coverage'])
    if goal.stat == 'diagonal':
        lo, hi = sheet['bbox']['min'], sheet['bbox']['max']
        return float(math.sqrt(sum((hi[i] - lo[i]) ** 2 for i in range(3))))
    if goal.stat == 'bbox_volume':
        lo, hi = sheet['bbox']['min'], sheet['bbox']['max']
        return float(max(0.0, hi[0] - lo[0]) * max(0.0, hi[1] - lo[1]) * max(0.0, hi[2] - lo[2]))
    return float(sheet['outline_rectangularity'])


MEASURES = {'beanbag_shape': lambda g, s: shell_readout(s, g.subject)[g.stat],
            'body_speed': _body_speed, 'cut_angle': _cut_angle, 'piece_aspect': _piece_shape, 'piece_extent': _piece_shape,
            'piece_face_angle': _piece_shape, 'contact_force': _contact_force, 'contact_patch_area': _contact_patch_area, 'indentation': _indentation,
            'rod_path': _rod_path, 'rod_end': _rod_end, 'rod_route': _rod_route, 'rod_twist': _rod_twist,
            'contact_time': _contact_time, 'mixing_index': _mixing,
            'bodies_in_region': _in_region, 'pieces_in_region': _in_region,
            'point_in_region': _in_region, 'particles_in_region': _in_region,
            'crease_angle': _crease_angle, 'fold_line_error': _fold_line_error,
            'fold_alignment': _fold_alignment, 'sheet_layers': _sheet_layers,
            'sheet_flatness': _sheet_flatness, 'sheet_outline': _sheet_outline}


def measure(goal, sample, rest):
    """The value of a definition.EXTRA_FIELDS leaf; rest: the leaf's per-evaluation state (indentation start)."""
    if goal.kind in ('contact_force', 'contact_time', 'contact_patch_area') and (sample.get('contact_pairs') or {}).get('valid'):
        record = sample.get('contact_pairs') or {}
        rows = record.get('pairs', ())
        names = {*sample.get('body_names', ()), 'world', *(n for row in rows for n in row[:2])}
        if 'body_names' in sample and any(not any(_matches(n, ref) for n in names) for ref in (goal.subject, *goal.targets)):return None
        if any(not math.isfinite(row[-1]) for group in (rows,record.get('patches', ())) for row in group):
            if goal.kind=='contact_time':rest.update(time=sample['time_s'],contact={})
            return None
    if goal.kind in ('indentation', 'contact_time'):return MEASURES[goal.kind](goal, sample, rest)
    return MEASURES[goal.kind](goal, sample)
