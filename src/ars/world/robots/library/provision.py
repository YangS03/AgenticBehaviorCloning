"""The robot library index (content/robots/README.md) and the robot rows a run's driver reads:
resolve a task's robot line to one index entry, robot_spec of a prepared pack. Provisioning the packs:
ars.world.robots.parts.provision."""
import json
from pathlib import Path
import re
from ars.world.robots.bindings import position_joints
from ars.world.robots.manager import RobotManager
from ars.world.robots.validation import channel_kind


FIELD_TAGS = {'*': 'structure', 'reason': 'meta', 'status': 'meta'}


def _matches(index, text):
    """Rows whose entry or names, and declared end-effector names if any, occur in ``text``."""
    def found(name):
        pattern = r'[\s_-]*'.join(re.escape(part) for part in re.split(r'[\s_-]+', name.casefold()))
        return re.search(r'(?<![a-z0-9])'+pattern+r'(?![a-z0-9])', text.casefold())
    return [row for row in index if any(found(n) for n in [row['entry'], *row['names']])
            and (not row.get('gripper', row.get('end_effectors', []))
                 or any(found(n) for n in row.get('gripper', row.get('end_effectors', []))))]


def load_index(library):
    """The robot-index rows of ``library``/README.md. Rejects malformed rows, repeated entries and any row
    that its own name (with its first end-effector name) does not select alone."""
    index = json.loads(Path(library, 'README.md').read_text(encoding='utf-8').split('```json robot-index\n')[1].split('```')[0])
    common = {'entry', 'names', 'gripper', 'arm_count'}
    for row in index:
        whole = ('pack' in row and {'entry', 'names', 'pack'} <= set(row)
                 and set(row) <= {'entry', 'names', 'pack', 'gripper', 'end_effectors', 'arm_count'}
                 and not {'gripper', 'end_effectors'} <= set(row))
        composed = ('composition' in row and {'entry', 'names', 'composition'} <= set(row)
                    and set(row) <= {'entry', 'names', 'composition', 'end_effectors'})
        if not whole and not composed and set(row) != common | {'arm', 'gripper_pack', 'mount'}:
            raise ValueError(f"robot-index entry {row.get('entry')}: expected either pack or arm, gripper_pack, mount with common fields, or composition")
        if 'arm_count' in row and (type(row['arm_count']) is not int or row['arm_count'] < 1):
            raise ValueError(f"robot-index entry {row['entry']}: arm_count must be positive")
        if not whole and not composed and row['arm_count'] != 1:
            raise ValueError(f"robot-index entry {row['entry']}: exactly one arm per assembled pack is required")
        for key in ('names', 'gripper', 'end_effectors'):
            if key in row and (not isinstance(row[key], list) or any(not isinstance(n, str) or not n for n in row[key])):
                raise ValueError(f"robot-index entry {row['entry']}: invalid {key}")
    entries = [row['entry'] for row in index]
    if len(set(entries)) != len(entries):
        raise ValueError('robot-index: repeated entries '+', '.join(sorted({e for e in entries if entries.count(e) > 1})))
    for row in index:
        effectors = row.get('gripper', row.get('end_effectors', []))
        for name in row['names']:
            text = name+(' with '+effectors[0] if effectors else '')
            selected = [r['entry'] for r in _matches(index, text)]
            if selected != [row['entry']]:
                raise ValueError(f"robot-index entry {row['entry']}: '{text}' selects {selected}")
    return index


def _support_names(pack_dir, prefix_counts):
    """Lookup names for a support/base pack derived from its pack id and README heading."""
    entry = pack_dir.name
    names, seen = [], set()
    def add(name):
        name = name.strip()
        if name and len(name) >= 3 and name.casefold() not in seen:
            seen.add(name.casefold())
            names.append(name)
    add(entry)
    h1 = ''
    readme = pack_dir / 'README.md'
    if readme.is_file():
        for line in readme.read_text(encoding='utf-8').splitlines():
            if line.startswith('# '):
                h1 = line[2:].strip()
                break
    parts = entry.split('-')
    for piece in re.split(r'\s*/\s*', h1):
        piece = re.sub(r'\s+(?:移动底盘|三全向轮底盘)$', '', piece).strip()
        if not piece:
            continue
        add(piece)
        add(re.sub(r'(\d+)\.0(?![\d.])', r'\1', piece))
        words = piece.split()
        if len(words) >= 3 and words[0].casefold() == parts[0].casefold():
            rest = ' '.join(words[1:])
            add(rest)
            add(re.sub(r'(\d+)\.0(?![\d.])', r'\1', rest))
    if len(parts) >= 2 and prefix_counts.get(parts[0], 0) >= 2:
        tail = '-'.join(parts[1:])
        if len(parts) >= 3 or len(tail) >= 5:
            add(tail)
    return names


def support_index(library):
    """Support/base packs under ``content/robots`` (not standalone whole robots in robot-index, so naming one on a
    Robots line requires composition unless already part of a matched composition entry)."""
    if library is None:
        return []
    resolved = Path(library).resolve()
    robots_dir = resolved if resolved.is_dir() else None
    if robots_dir is None:
        return []
    part_paths = sorted(
        p for p in robots_dir.rglob('part.json')
        if (p.parent / 'manifest.json').is_file() and not (p.parent / 'sensor.json').is_file()
    )
    prefix_counts = {}
    for path in part_paths:
        head = path.parent.name.split('-', 1)[0]
        prefix_counts[head] = prefix_counts.get(head, 0) + 1
    rows = []
    for path in part_paths:
        part = json.loads(path.read_text(encoding='utf-8'))
        if 'support' not in part.get('roles', ()):
            continue
        rel = path.parent.relative_to(robots_dir).as_posix()
        rows.append(dict(entry=path.parent.name, names=_support_names(path.parent, prefix_counts),
                         pack='content/robots/' + rel, role='support'))
    return rows


def _row_packs(row, library):
    if 'pack' in row:
        return {row['pack']}
    if 'composition' in row:
        spec_path = Path(library, row['composition'])
        if spec_path.is_file():
            spec = json.loads(spec_path.read_text(encoding='utf-8'))
            packs = {spec['root']['part']['pack']}
            packs.update(edge['child']['part']['pack'] for edge in spec.get('edges', ()))
            return packs
        return set()
    return {row['arm']}


def resolve(task_text, library):
    line = re.search(r'^\s*(?:机器人|Robots)\s*[:：]\s*(.+)$', task_text, re.I | re.M)
    if not line:return dict(status='agent', reason='No robot line in task.md', instances=[])
    text = line[1]
    if re.match(r'none\b', text.strip(), re.I):  # the run gives no robot: the agent's robot is drawn (parts/draw.py)
        return dict(status='agent', reason='The Robots line gives no robot', instances=[], open=True)
    matches = _matches(load_index(library), text)
    supports = _matches(support_index(library), text)
    if len(matches) == 1 and supports:
        included = _row_packs(matches[0], library)
        extra = [s for s in supports if s['pack'] not in included]
        if extra:
            names = [matches[0]['entry'], *(s['entry'] for s in extra)]
            return dict(status='agent',
                        reason=f"No unique library entry matches robot line: {text} (matches {', '.join(names)}; support pack requires composition)",
                        instances=[])
    if len(matches) != 1:
        seen = {r['entry'] for r in matches}
        names = [r['entry'] for r in matches] + [s['entry'] for s in supports if s['entry'] not in seen]
        suffix = '; support pack requires composition' if supports else ''
        found = f" (matches {', '.join(names)}{suffix})" if names else ''
        return dict(status='agent', reason='No unique library entry matches robot line: '+text+found, instances=[])
    row = matches[0]
    count = re.match(r'(\d+)', text)
    count = int(count[1]) if count else 1
    return dict(status='resolved', reason='Matched library names and end effectors', entry=row,
                instances=[f'robot_{i+1}' for i in range(count)])


def scene_robot_specs(instances, run):
    rows = []
    for item in instances:
        prepared = RobotManager(item.source_root, run/'robot-cache').prepare(item.pack, item.pack_sha256)
        scene = dict(name=item.name, pack=item.pack, source_root=item.source_root)
        rows.append(robot_spec(scene, prepared))
    return rows


def with_mode(row, folder):
    """The scene row of a robot newly put into a scene, with the control mode its pack `folder` recommends
    (controller.scene_choice) unless the row chooses one."""
    from ars.base.contracts.robots import controller
    record = None if 'controller_mode' in row else controller.load(folder)
    choice = None if record is None else controller.scene_choice(record)
    return row if choice is None else dict(row, controller_mode=choice)


def robot_spec(scene, prepared):
    semantics = prepared.ir.semantics
    actuators = {a['name']: a for a in prepared.ir.actuators}
    servos = position_joints(prepared.ir)
    # A rig without named channels is driven actuator by actuator: one channel holds them all.
    declared = semantics.get('channels') or ({'actuators': dict(actuators=list(actuators))} if actuators else {})
    channels = {name: dict(kind=channel_kind(name, channel), actuators=channel['actuators'],
        joints=[prepared.ir.joints[actuators[a]['trnid'][0]]['name']
                if actuators[a]['trntype'] == 0 else None for a in channel['actuators']],
        servo_joints=[servos.get(a) for a in channel['actuators']],
        ranges={a: actuators[a]['ctrlrange'] if actuators[a]['ctrllimited'] else None for a in channel['actuators']})
        for name, channel in declared.items()}
    robot = dict(scene=scene, channels=channels, tcp_frames=semantics.get('tcp_frames')
                 or ({'default': semantics['tcp']} if semantics.get('tcp') else {}))
    if semantics.get('embedded_sensors'):robot['embedded_sensors'] = semantics['embedded_sensors']
    if semantics.get('tcp'):robot['tcp'] = semantics['tcp']
    robot['base'] = semantics.get('base', dict(kind='fixed'))
    arms = [c for c in channels.values() if c['kind'] == 'arm']
    grippers = [c for c in channels.values() if c['kind'] == 'gripper']
    if len(channels) == 2 and len(arms) == len(grippers) == 1 and len(grippers[0]['actuators']) == 1:
        actuator = grippers[0]['actuators'][0]
        limits = grippers[0]['ranges'][actuator]
        robot.update(arm_joints=arms[0]['joints'], joints=arms[0]['actuators'],
                     gripper=dict(actuator=actuator, map=[[0, limits[0]], [1, limits[1]]]))
    return robot
