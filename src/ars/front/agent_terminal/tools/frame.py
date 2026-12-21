"""ars_frames: every coordinate frame of the running scene as one tree, and the pose of one frame in another.

The static part (bodies with their parent body and joint, sites and TCP sites, cameras, declared statics, robot base
frames; geoms on request) is the worker's `frame_tree` read (ars.app.runtime.observe.frames), once per worker session. Poses come
from the published state that ars_state reads (body_q, static_poses) or, with state='reference', from the reset pose
in that read. Every pose is composed with ars.base.contracts.world_frame (metres, xyzw), so no backend is special here.

Frame names are the ones the scene tools and Goals use: a root body by its name, a body of an instance as
`<instance>/<leaf>` (base.contracts.scene.rules.resolve; the full model label when that is ambiguous), a site the same way,
a camera by its rig id, a robot's base frame by the bare instance name (ars_fk's base frame: the fixed mount pose, or
the base body of a mobile robot). A name taken by an earlier frame gets `#<kind>` appended."""
import math

from ars.base.contracts.world_frame import QUAT_ORDER, compose_pose, rpy_from_quat, tcp_pose_in_base

from ..session.common import ToolError, obj

IDENTITY = [0., 0., 0., 0., 0., 0., 1.]
FORMAT = ('one line per frame, two spaces per tree level: name kind <parent p=x,y,z q=qx,qy,qz,qw [j=joint:type], '
          'p/q local to the parent')
UNITS = dict(length='m', angle='rad', quaternion=QUAT_ORDER, rpy='extrinsic XYZ: R = Rz(yaw) Ry(pitch) Rx(roll)',
             camera='optical axes: x right, y down, z forward')

FRAME_TOOLS = {
    'ars_frames': ('Every scene frame as one tree (world, robot bases, links with joints, sites/TCPs, cameras, statics; '
                   'geoms on request), poses local to the parent. a [b=world]: pose of a in b and the path. '
                   'under/depth: subtree. state: live or reference.',
                   obj({'under': {'type': 'string'}, 'depth': {'type': 'integer', 'minimum': 0},
                        'a': {'type': 'string'}, 'b': {'type': 'string'}, 'state': {'enum': ['live', 'reference']},
                        'geoms': {'type': 'boolean'}})),
}
# Poses of other entities are world state; the tree's shape (the path) is scene structure.
FRAME_FIELDS = {'schema': 'meta', 'units': 'meta', 'format': 'meta', 'state': 'meta', 'step': 'meta', 'time_s': 'meta',
                'count': 'meta', 'unavailable': 'meta', 'a': 'meta', 'b': 'meta', 'tree': 'world', 'pose': 'world',
                'path': 'structure'}


def short_names(labels):
    """label -> `<instance>/<leaf>` when that resolves to this label alone among `labels`, else the label."""
    out = {}
    for label in labels:
        name = label
        if label.count('/') > 1:
            instance, leaf = label.split('/', 1)[0], label.rsplit('/', 1)[1]
            candidate = f'{instance}/{leaf}'
            same = [x for x in labels if x == candidate or (x.startswith(instance + '/') and x.endswith('/' + leaf))]
            if same == [label]:
                name = candidate
        out[label] = name
    return out


def _num(v):
    text = f'{v:.4f}'.rstrip('0').rstrip('.')
    return '0' if text in ('-0', '') else text


class Frames:
    """The scene's frames in one tree: rows {name, kind, parent, world, label, joint, tcp} by name, in tree order."""

    def __init__(self, description, body_q, static_poses=None, reference=False):
        self.rows, self.children = {}, {'world': []}
        bodies = description['bodies']
        if len(body_q) < len(bodies):
            raise ToolError(f'state has {len(body_q)} body poses, the scene {len(bodies)}')
        self._add('world', 'world', None, IDENTITY)
        fixed = {r['instance']: r for r in description['robots'] if r['base_body'] is None}
        for r in description['robots']:
            if r['base_body'] is None:
                self._add(r['instance'], 'robot', 'world', r['mount_pose'])
        instances = {r['instance'] for r in description['robots']}
        body_names = short_names([b['label'] for b in bodies])
        names = {}
        for i in self._parents_first(bodies):
            b = bodies[i]
            instance = b['label'].split('/', 1)[0] if '/' in b['label'] else None
            robot = instance in instances
            if b['parent'] >= 0:
                parent = names[b['parent']]
            else:
                parent = instance if instance in fixed else 'world'
            joint = b['joint']
            text = None
            if joint and joint['type'] != 'fixed':
                text = 'free' if joint['type'] == 'free' else f"{joint['label'].rsplit('/', 1)[-1]}:{joint['type']}"
            names[i] = self._add(body_names[b['label']], 'link' if robot else 'body', parent, list(body_q[i]),
                                 label=b['label'], joint=text)
        for r in description['robots']:
            if r['base_body'] is not None:
                self._add(r['instance'], 'robot', names[r['base_body']], list(body_q[r['base_body']]))
        attached = description['attached']
        site_names = short_names([a['label'] for a in attached if a['kind'] in ('site', 'tcp')])
        geom_names = short_names([a['label'] for a in attached if a['kind'] == 'geom'])
        for a in attached:
            parent = names[a['body']] if a['body'] >= 0 else 'world'
            base = self.rows[parent]['world']
            if a['kind'] == 'static':
                pose = a['reference'] if reference else (static_poses or {}).get(a['label'], a['local'])
                world = list(pose)
            else:
                world = compose_pose(base, a['local'])
            name = (site_names if a['kind'] in ('site', 'tcp') else geom_names).get(a['label'], a['label'])
            self._add(name, a['kind'], parent, world, label=a['label'], tcp=a.get('tcp'), shape=a.get('type'))

    @staticmethod
    def _parents_first(bodies):
        order, seen = [], set()
        for i in range(len(bodies)):
            chain = []
            while i >= 0 and i not in seen:
                chain.append(i)
                seen.add(i)
                i = bodies[i]['parent']
            order.extend(reversed(chain))
        return order

    def _add(self, name, kind, parent, world, **extra):
        if name in self.rows:
            name = f'{name}#{kind}'
        if name in self.rows:
            name = f"{name}{sum(n.startswith(name) for n in self.rows) + 1}"
        self.rows[name] = dict(name=name, kind=kind, parent=parent, world=[float(v) for v in world],
                               **{k: v for k, v in extra.items() if v is not None})
        self.children[name] = []
        if parent is not None:
            self.children[parent].append(name)
        return name

    def find(self, name):
        if name in self.rows:
            return name
        found = [n for n, r in self.rows.items() if r.get('label') == name]
        if len(found) == 1:
            return found[0]
        close = [n for n in self.rows if name.lower() in n.lower()][:12]
        raise ToolError(f'unknown frame {name!r}; ' + (f'similar: {close}' if close else
                        'ars_frames without arguments lists every frame'), 'structure')

    def local(self, name):
        row = self.rows[name]
        if row['parent'] is None:
            return IDENTITY
        return list(tcp_pose_in_base(self.rows[row['parent']]['world'], row['world']))

    def line(self, name, depth):
        row = self.rows[name]
        local = self.local(name)
        kind = row['kind'] + (f"({','.join(row['tcp'])})" if row.get('tcp') else '') + (f"({row['shape']})" if row.get('shape') else '')
        if row['parent'] is None:
            return '  ' * depth + name
        text = '  ' * depth + f"{name} {kind} <{row['parent']} p={','.join(map(_num, local[:3]))} q={','.join(map(_num, local[3:]))}"
        if row.get('joint'):
            text += f" j={row['joint']}"
        return text

    def tree(self, under='world', depth=None):
        out, stack = [], [(under, 0)]
        while stack:
            name, level = stack.pop()
            out.append(self.line(name, level))
            if depth is None or level < depth:
                stack.extend((child, level + 1) for child in reversed(self.children[name]))
        return out

    def ancestors(self, name):
        chain = [name]
        while self.rows[chain[-1]]['parent'] is not None:
            chain.append(self.rows[chain[-1]]['parent'])
        return chain

    def relative(self, a, b):
        """Pose of a in b (position, quaternion, rpy, distance) and the tree path a -> common ancestor -> b."""
        pose = list(tcp_pose_in_base(self.rows[b]['world'], self.rows[a]['world']))
        up, down = self.ancestors(a), self.ancestors(b)
        common = next(n for n in up if n in down)
        path = up[:up.index(common) + 1] + list(reversed(down[:down.index(common)]))
        return dict(position=[round(v, 6) for v in pose[:3]], quaternion=[round(v, 9) for v in pose[3:]],  # reusable in a scene or Goal (norm check 1e-6)
                    rpy=[round(v, 6) for v in rpy_from_quat(pose[3:])],
                    distance=round(math.sqrt(sum(v * v for v in pose[:3])), 6)), path


class FrameTools:
    async def ars_frames(self, under=None, depth=None, a=None, b=None, state='live', geoms=False):
        if b is not None and a is None:
            raise ToolError('b needs a: the pose of a is expressed in b')
        if a is not None and (under is not None or depth is not None):
            raise ToolError('pass either a [b] (one relative pose) or under/depth (a subtree)')
        description = await self.bridge.frames(bool(geoms))
        published = await self.bridge.state()
        reference = state == 'reference'
        body_q = description['reference_body_q'] if reference else published.get('body_q') or []
        frames = Frames(description, body_q, published.get('static_poses'), reference)
        out = dict(schema='ars.agent-frames.v1', state=state, units=UNITS)
        if not reference:
            out.update(step=published.get('step'), time_s=published.get('time_s'))
        if description.get('unavailable'):
            out['unavailable'] = description['unavailable']
        if a is not None:
            a, b = frames.find(a), frames.find(b or 'world')
            out['a'], out['b'] = a, b
            out['pose'], out['path'] = frames.relative(a, b)
            return out
        lines = frames.tree(frames.find(under or 'world'), depth)
        out.update(format=FORMAT, count=len(lines), tree=lines)
        return out
