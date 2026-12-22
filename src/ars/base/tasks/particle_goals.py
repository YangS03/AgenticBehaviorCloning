"""Interval measurements on host particle snapshots."""
import math
from ars.base.contracts.scene.rules import resolve
from ars.base.contracts.world_frame import rotation_matrix


def normalised(q):
    """A quaternion scaled to unit length (published float32 poses drift a few ulps off it)."""
    n = math.sqrt(sum(float(v)*float(v) for v in q))
    return [float(v)/n for v in q] if n > 0 else [math.nan]*4


def particle_points(snapshot, subject):
    """Resolve a cloth set bound at compile time, including the implicit all set."""
    entity, _, selection = subject.partition('/')
    span = next(s for s in snapshot['particle_spans'] if s['name'] == entity)
    indices = range(span['start'], span['end']) if selection in ('', 'all') else snapshot['particle_sets'][subject]
    flags = snapshot.get('particle_flags')
    if flags is not None:
        indices = [i for i in indices if (flags[i] & 1) != 0]
    return [snapshot['particle_q'][i] for i in indices]


def body_index(sample,name):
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


def particle_value(goal, snapshot):
    """Host float64 interval measurement shared by goals and cloth state reads."""
    points = particle_points(snapshot, goal.subject)
    if not points:return None
    if goal.kind == 'particle_set_distance':
        other = particle_points(snapshot, goal.other)
        if not other:return None
        return math.sqrt(sum((sum(p[i] for p in points)/len(points)-sum(p[i] for p in other)/len(other))**2 for i in range(3)))
    if goal.frame != 'world':
        pose = snapshot['body_q'][body_index(snapshot, goal.frame)]
        basis = rotation_matrix(normalised(pose[3:]))
        points = [[sum(basis[j][i]*(p[j]-pose[j]) for j in range(3)) for i in range(3)] for p in points]
    values = [float(p[goal.index]) for p in points]
    if goal.stat == 'extent':  # max - min: a soft's height (loft) or width along the axis
        return max(values) - min(values)
    return sum(values)/len(values) if goal.stat == 'mean' else min(values) if goal.stat == 'min' else max(values)


def beanbag_shape(points):
    """World COM and heights in metres. Compare the centre with opposite shoulders."""
    x, y, z = zip(*points)
    cx, cy = math.fsum(x)/len(x), math.fsum(y)/len(y)
    dx, dy = max(x)-min(x), max(y)-min(y)

    def top(values):
        heights = sorted(values)
        return float(heights[round(.99*(len(heights)-1))])

    north = top(h for j, h in zip(y, z) if j > cy + .18*dy)
    south = top(h for j, h in zip(y, z) if j < cy - .18*dy)
    centre = top(h for i, j, h in points if ((i-cx)/dx)**2 + ((j-cy)/dy)**2 < .14**2)
    heights = sorted(z)
    k = round(.001*(len(z)-1))
    return dict(x=cx, y=cy, z=math.fsum(z)/len(z), loft=float(heights[-1-k]-heights[k]),
                dent=max(0., max(north, south)-centre), rim=north-south)


def shell_readout(snapshot, subject):
    return {**beanbag_shape(particle_points(snapshot, subject)), **snapshot.get('filled_shells', {}).get(subject, {})}
