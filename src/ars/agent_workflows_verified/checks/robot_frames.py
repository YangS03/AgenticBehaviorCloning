"""Compare robot evidence in the nearest rigidly attached body frame."""
import math

from ars.base.contracts.world_frame import compose_pose


POSITION_M = 1e-6
ROTATION_RAD = 1e-6


def pose_errors(a, b):
    distance = math.dist(a[:3], b[:3])
    if len(a) == len(b) == 3:
        return distance, 0.
    qa, qb = ([x / math.hypot(*q) for x in q] for q in (a[3:], b[3:]))
    # Shortest SO(3) angle from unit quaternion chord lengths, including antipodal quaternions.
    minus, plus = math.dist(qa, qb), math.dist(qa, [-x for x in qb])
    return distance, 4 * math.atan2(min(minus, plus), max(minus, plus))


def ir_pose(row):
    w, x, y, z = row['quat']
    return [*row['pos'], x, y, z, w]


class RobotFrames:
    def __init__(self, ir):
        self.bodies = {b['id']: b for b in ir.bodies}
        self.body_ids = {b['name']: b['id'] for b in ir.bodies}
        self.sites = {s['name']: s for s in ir.sites}
        self.moving = {j['bodyid'] for j in ir.joints}
        self.moving.update(b['id'] for b in ir.bodies if b.get('mocapid', -1) >= 0)

    def resolve(self, frame, prefix):
        if 'site' in frame:
            site = self.sites.get(prefix + frame['site'])
            if site is None:
                return None
            body, pose = site['bodyid'], ir_pose(site)
        else:
            body = self.body_ids.get(prefix + frame['body']) if 'body' in frame else None
            if body is None:
                return None
            pose = [*frame['position'], *frame.get('quaternion', [0, 0, 0, 1])]
        while body and body not in self.moving:
            row = self.bodies[body]
            pose = compose_pose(ir_pose(row), pose)
            body = row['parentid']
        return body, pose

    def compare(self, a, b, left_prefix='', right_prefix=''):
        left, right = self.resolve(a, left_prefix), self.resolve(b, right_prefix)
        if left is None or right is None:
            return {'matches': False, 'reason': 'unresolved frame', 'reference': a, 'actual': b}
        if left[0] != right[0]:
            return {'matches': False, 'reason': 'different moving attachments', 'reference': a, 'actual': b}
        pos, angle = pose_errors(left[1], right[1])
        return dict(matches=pos <= POSITION_M and angle <= ROTATION_RAD, position_m=pos, rotation_rad=angle)


def split_semantics(semantics):
    """Separate physical frames from their names, channel bindings and other exact-match metadata."""
    rest, frames = dict(semantics), {}
    def split(path, frame):
        keys = {'site'} if 'site' in frame else {'body', 'position', 'quaternion'}
        frames[path] = {k: v for k, v in frame.items() if k in keys}
        return {k: v for k, v in frame.items() if k not in keys}

    if rest.get('tcp'):
        rest['tcp'] = split(('tcp',), rest['tcp'])
    if 'tcp_frames' in rest:
        rest['tcp_frames'] = {name: split(('tcp_frames', name), frame)
                              for name, frame in semantics['tcp_frames'].items()}
    for kind in ('gripper_tips', 'hand_tips'):
        if kind in rest:
            rest[kind] = {channel: {side: split((kind, channel, side), frame) for side, frame in tips.items()}
                          for channel, tips in semantics[kind].items()}
    return rest, frames


def compare_semantics(ir, reference, actual):
    expected, left = split_semantics(reference)
    prepared, right = split_semantics(actual)
    resolver = RobotFrames(ir)
    rows = {}
    for path in sorted(left.keys() | right.keys()):
        label = ''.join(f'[{key!r}]' for key in path[1:])
        rows[path[0] + label] = resolver.compare(left.get(path, {}), right.get(path, {}))
    if 'body' in actual.get('tcp', {}):
        rows['tcp.generated_site'] = resolver.compare(actual['tcp'], {'site': 'ars_tcp'})
    return expected == prepared and all(r['matches'] for r in rows.values()), rows


def transform_matches(a, b):
    # Composition mount records carry port edges. Library records carry a pose in metres/xyzw.
    if len(a) == len(b) and len(a) in (3, 7) and all(isinstance(x, (float, int)) for x in [*a, *b]):
        pos, angle = pose_errors(a, b)
        return pos <= POSITION_M and angle <= ROTATION_RAD
    return a == b
