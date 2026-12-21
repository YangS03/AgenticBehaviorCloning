"""Per-trial diagnostics, the same for every task, robot and object type (ars.trial-diagnostics.v1).

A finished trial's samples ([{t_s, state}], published states) against what the trial was meant to follow:
- tracking: achieved joints per robot joint group (the robot_spec channels) minus the commanded targets and minus the
  recorded joint state (stream <name>_state), when the trial replays a recording;
- objects: the trajectory of every body the Goal names on a non-robot instance, and the source-video mask IoU per
  frame where the replay compared masks;
- contacts: per body pair the contact intervals with start/end events and normal forces; per robot-object relation
  its intervals; flags where a relation contradicts the Goal (an object that moved with a robot link loses that
  contact and no link of that robot touches it again while a Goal predicate on it is unmet; an object still moving
  with a robot link at the end while a Goal predicate on it is unmet; a predicate on an object that stops holding
  while a robot moves the object). Samples whose contacts were not read are unknown, not "no contact"; flags need a
  complete read;
- goals: every Goal node's true intervals and changes (object predicates with the object's contacts around the
  change), the met and unmet top-level Goals, per unmet Goal the predicates false at the end (when each last held,
  else its closest approach) and the unmet Goal that failed first; the trial's progress (best reward, nearest gap);
- falls: bodies that fell well below the lowest support (a scene without ground under them).
Every top-level field is tagged in FIELD_TAGS (agent tier classes). Nothing here knows a task, robot or object type.
"""
from bisect import bisect_left, bisect_right
import math
from ars.base.contracts.agent.goal_references import leaf_references
from ars.base.contracts.recording.streams import streams
from ars.base.contracts.recording.replay_mapping import affine, clip_targets, targets as binding_targets
from ars.base.contracts.scene.rules import resolve
from ars.base.contracts.world_frame import rotation_matrix

SCHEMA = 'ars.trial-diagnostics.v1'
CARRIED_M = .01  # an object displaced at least this far while touching a robot link, and by less than half of it in
                 # that link's frame, moved with the link
GAP_SAMPLES = 2  # contact gaps of at most this many read samples do not end an interval (counted as interruptions)
TRAJECTORY_POINTS = 25
FIELD_TAGS = {'schema': 'meta', 'samples': 'meta', 't_s': 'meta', 'tracking': 'proprio', 'objects': 'world',
              'contacts': 'world', 'goals': 'world', 'hand_evidence': 'world', 'summary': 'world'}


def _r(value, digits=4):
    return None if value is None else round(float(value), digits)


def contact_record(data):
    """A contact_forces sample as {complete, pairs: [[body_a, body_b, contacts, sum |normal force| N]]} over the
    constraint-active contacts, or None when the sample is not valid."""
    if not data.get('sample_valid'):return None
    pairs = {}
    for contact in data['contacts']:
        if not contact['constraint_active']:continue
        key = tuple(sorted(s['body'] for s in contact['shapes']))
        count, force = pairs.get(key, (0, 0.))
        pairs[key] = (count+1, force+abs(contact['force_normal_N']))
    return dict(complete=bool(data['complete']), pairs=[[a, b, n, _r(f)] for (a, b), (n, f) in sorted(pairs.items())])


def _intervals(flags, gap=0):
    """[(first, last, interruptions)] sample indices where flags hold; gaps of at most `gap` samples are bridged."""
    result, start, last, breaks = [], None, None, 0
    for k, flag in enumerate(flags):
        if not flag:continue
        if start is not None and k-last-1 <= gap:
            breaks += k-last > 1
        else:
            if start is not None:result.append((start, last, breaks))
            start, breaks = k, 0
        last = k
    if start is not None:result.append((start, last, breaks))
    return result


def _distance(a, b):
    return math.sqrt(sum((x-y)**2 for x, y in zip(a, b)))


# --- tracking ---------------------------------------------------------------------------------------------------------
def tracking(samples, robots, recording=None, mapping=None):
    """Per (instance, joint group, reference): error = achieved joint - reference, in joint coordinates. References:
    'command' (the clipped target of recorded sample k, against the state after it, samples[k+1]) and
    'recorded_state' (the mapped <stream>_state row k, against samples[k]; samples[0] precedes the first command)."""
    if not recording or not mapping or mapping.get('schema') != 'ars.replay-mapping.v2':return []
    view = streams(recording)
    joints = {(r['scene']['name'], a): (group, j) for r in robots for group, c in r['channels'].items()
              for a, j in zip(c['actuators'], c['servo_joints'], strict=True) if j}
    ranges = {r['scene']['name']: {a: limits for c in r['channels'].values() for a, limits in c['ranges'].items()}
              for r in robots}
    times = [s['t_s'] for s in samples]
    model = {r['instance']: r for r in samples[0]['state'].get('model_robots', [])}
    errors = {}
    for binding in mapping['bindings']:
        if 'transform' in binding or binding['instance'] not in model:continue
        stream = view[binding['stream']]
        commands, _ = clip_targets(binding_targets(stream, binding, None), binding, ranges.get(binding['instance'], {}))
        references = [('command', [(k+1, row) for k, row in enumerate(commands) if k+1 < len(samples)])]
        state = view.get(binding['stream']+'_state')
        if state is not None and state['names'] == stream['names']:
            references.append(('recorded_state', [(k, affine(row, binding.get('map')))
                                                  for k, row in enumerate(state['values'][:len(samples)])]))
        coordinates = model[binding['instance']]['coordinates']
        for column, actuator in enumerate(binding['actuators']):
            group, joint = joints.get((binding['instance'], actuator), (None, None))
            if joint not in coordinates:continue
            q = coordinates[joint]
            for reference, rows in references:
                errors.setdefault((binding['instance'], group, reference), {})[joint] = [
                    (times[k], samples[k]['state']['joint_q'][q]-row[column]) for k, row in rows]
    result = []
    for (instance, group, reference), per_joint in sorted(errors.items()):
        rows = []
        for joint, values in per_joint.items():
            if not values:continue
            at, worst = max(values, key=lambda v: abs(v[1]))
            rows.append(dict(joint=joint, rms=_r(math.sqrt(sum(e*e for _, e in values)/len(values))),
                             mean=_r(sum(e for _, e in values)/len(values)), max_abs=_r(abs(worst)), at_s=_r(at, 3)))
        if not rows:continue
        rows.sort(key=lambda j: -j['max_abs'])
        result.append(dict(instance=instance, group=group, reference=reference,
                           samples=max(len(v) for v in per_joint.values()),
                           rms=_r(math.sqrt(sum(j['rms']**2 for j in rows)/len(rows))), max_abs=rows[0]['max_abs'],
                           worst_joint=rows[0]['joint'], worst_at_s=rows[0]['at_s'], joints=rows))
    return result


# --- goals ------------------------------------------------------------------------------------------------------------
def _nodes(node, label='goal', parent=None):
    yield label, node, parent
    for i, child in enumerate(node.get('of', ())):yield from _nodes(child, f'{label}.{i}', label)


def _band(node):
    """The [lower, upper] interval an interval leaf holds in (an open bound is infinite; surface_clean: remaining
    fraction <= threshold, surface_polished: glossy fraction >= fraction, display_text: matched share = 1), or None."""
    if 'lower' in node or 'upper' in node:return node.get('lower',-float('inf')), node.get('upper',float('inf'))
    if 'threshold' in node:return 0., node['threshold']
    if 'fraction' in node:return node['fraction'], 1.
    if node.get('kind') == 'display_text':return 1., 1.  # the matched share of the expected text
    return None


def _describe(node):
    """One line from the leaf's own fields, for any Goal kind."""
    kind = node['kind']
    if kind == 'hold_for':return f"hold_for {node['seconds']:g} s"
    if kind=='at_least':return f"at_least {node.get('k',node.get('fraction'))}"
    if kind in ('all', 'once', 'always','any','sequence'):return kind + ' (strict)'*node.get('strict',False)
    if kind == 'during':return 'during (condition, from, until)' if len(node['of']) > 2 else 'during (condition, from)'
    if kind == 'button_sequence':return "button_sequence " + " then ".join(node['expected'])
    if kind == 'python':return f"python {node['statement']} (obvious: {node['obvious']})"
    if kind == 'display_text':return f"display_text {node['subject']} shows {node['text']!r}"
    name = node.get('subject', node.get('surface', '?'))
    parts = ''.join(f"[{node[k]}]" for k in ('index', 'axis', 'region') if node.get(k) is not None)
    other = f" to {node['other']}" if node.get('other') else f" in {node['container']}" if node.get('container') else ''
    where = f" in {node['frame']}" if node.get('frame') not in (None, 'world') else ''
    stat = f" {node['stat']}" if 'stat' in node else ''
    if 'position_tolerance' in node:
        return f"{kind} {name}{where} within {node['position_tolerance']:g} m"
    band = _band(node)
    return f"{kind}{stat} {name}{parts}{other}{where}" + (f" in [{band[0]:g}, {band[1]:g}]" if band else '')


def _what(node):
    """_describe, or a row saying why the leaf could not be described: diagnostics report, they never fail a stage."""
    try:return _describe(node)
    except Exception as error:  # noqa: BLE001 - a malformed or new leaf is reported, not raised
        return f"{node.get('kind')} (not described: {type(error).__name__}: {error})"


def _named(node):
    """Bodies (or for object_joint, joints; for pieces, the cuttable object or piece) a leaf names."""
    return [name for _, role, name in leaf_references(node)
            if role in ('body', 'object joint', 'cuttable', 'contact body', 'particle body', 'member') and name not in ('world', 'rest')]


def _instance(label):
    return str(label).split('/', 1)[0]


def goals(samples, goal, evaluator):
    """evaluator: a fresh GoalEvaluator of `goal` (once and hold_for keep state); it sees every sample in order."""
    times = [s['t_s'] for s in samples]
    verdicts = [evaluator(s['state']) for s in samples]
    metrics = [v.metrics for v in verdicts]
    rewards = [1. if v.success else float(v.reward) for v in verdicts]
    nodes = list(_nodes(goal))
    timeline, events = [], []
    for label, node, parent in nodes:
        flags = [bool(m.get(label, False)) for m in metrics]
        row = dict(label=label, parent=parent, what=_what(node), final=flags[-1], ever=any(flags),
                   intervals=[[_r(times[a], 3), _r(times[b], 3)] for a, b, _ in _intervals(flags)])
        band = _band(node)
        if not row['ever'] and (band or 'position_tolerance' in node):
            if band:
                lower, upper = band
                excess = [(max(lower-m[label+'.value'], m[label+'.value']-upper), m[label+'.value'])
                          if label+'.value' in m else None for m in metrics]
                scale = upper-lower if math.isfinite(upper-lower) else abs(node.get('lower',upper))
            else:
                excess = [(m[label+'.position_error']-node['position_tolerance'], m[label+'.position_error'])
                          if label+'.position_error' in m else None for m in metrics]
                scale = node['position_tolerance']
            measured = [k for k, e in enumerate(excess) if e is not None]
            if measured:
                k = min(measured, key=lambda i: excess[i][0])
                row['closest'] = dict(excess=_r(excess[k][0]), value=_r(excess[k][1]), at_s=_r(times[k], 3),
                                      relative=_r(max(0., excess[k][0]) / (scale if scale > 0 else 1.)))
        timeline.append(row)
        events += [dict(label=label, became=flags[k], t_s=_r(times[k], 3), sample=k)
                   for k in range(1, len(flags)) if flags[k] != flags[k-1]]
    final = {row['label']: row['final'] for row in timeline}
    kinds = {label: node for label, node, _ in nodes}
    top = [label for label, _, parent in nodes if parent == 'goal'] if goal['kind'] == 'all' else ['goal']
    unmet = [label for label in top if not final[label]]
    inside = lambda label, root: label == root or label.startswith(root+'.')
    failing = []  # per unmet top-level Goal: its predicates false at the end, and when each last stopped holding
    for root in unmet:
        leaves = []
        for row in timeline:
            if not inside(row['label'], root) or 'of' in kinds[row['label']] or row['final']:continue
            lost = [e['t_s'] for e in events if e['label'] == row['label'] and not e['became']]
            leaves.append(dict(label=row['label'], what=row['what'], held_until_s=lost[-1] if lost else None,
                               **({'closest': row['closest']} if 'closest' in row else {})))
        held = [leaf['held_until_s'] for leaf in leaves if leaf['held_until_s'] is not None]
        failing.append(dict(top=root, what=next(r['what'] for r in timeline if r['label'] == root),
                            how='stopped holding' if held else 'never held', at_s=min(held) if held else None,
                            predicates=leaves))
    stopped = [f for f in failing if f['at_s'] is not None]
    first = min(stopped, key=lambda f: f['at_s']) if stopped else failing[0] if failing else None
    best = max(range(len(rewards)), key=rewards.__getitem__)
    return dict(top=[dict(label=label, met=final[label]) for label in top], unmet=unmet, failing=failing,
                first_failed=first, best_reward=dict(value=_r(rewards[best]), at_s=_r(times[best], 3)),
                timeline=timeline, events=sorted(events, key=lambda e: e['sample']))


def progress(goal_result):
    """The trial's plateau measures (plateau.py) from goals(): score = the best reward over the samples; gap = the
    smallest relative excess (closest excess over the band width, or for relative_pose the position excess over the
    position tolerance) of an unmet predicate that never held, else None; predicate = that predicate's label."""
    gaps = sorted((leaf['closest']['relative'], leaf['label']) for failing in goal_result['failing']
                  for leaf in failing['predicates'] if 'closest' in leaf)
    return dict(score=goal_result['best_reward']['value'], gap=gaps[0][0] if gaps else None,
                predicate=gaps[0][1] if gaps else None)


def scored_parts(goal):
    """The parts of a Goal that measure progress: below any outer hold_for, the parts of an `all` (else the Goal
    itself), without `always` keep conditions, which hold from the start by design."""
    while goal.get('kind') == 'hold_for' and len(goal.get('of') or []) == 1:
        goal = goal['of'][0]
    return [p for p in (goal['of'] if goal.get('kind') == 'all' else [goal]) if p.get('kind') not in ('always', 'during')]


def joined(parts):
    """One Goal of the parts (scored_parts): the part itself, or all of them."""
    return parts[0] if len(parts) == 1 else dict(kind='all', of=list(parts))


def instant(goal):
    """The Goal as judged on one state: hold_for becomes all of its parts (holding for a while is no change)."""
    if 'of' not in goal:
        return goal
    node = dict(kind='all') if goal['kind'] in ('hold_for','sequence') else goal
    return dict(node, of=[instant(g) for g in goal['of']])


FALL_M = .5  # a body this far below the lowest support has left the scene: nothing under it caught it


def falls(samples, ground=None, limit=FALL_M):
    """Bodies that fell more than `limit` below the lowest support, one row per instance (its lowest body):
    {body, start_z, lowest_z, at_s, support_z}. The support is the implicit ground height (`ground`, None without one)
    or, if lower, the lowest body at the first sample."""
    first = samples[0]['state']
    start = {name: float(q[2]) for name, q in zip(first['body_names'], first['body_q'])}
    support = min([*start.values(), *([] if ground is None else [float(ground)])])
    rows = {}
    for sample in samples:
        state = sample['state']
        for name, q in zip(state['body_names'], state['body_q']):
            z, row = float(q[2]), rows.get(_instance(name))
            if z < support - limit and (row is None or z < row['lowest_z']):
                rows[_instance(name)] = dict(body=name, start_z=_r(start.get(name)), lowest_z=_r(z),
                                             at_s=_r(sample['t_s'], 3), support_z=_r(support))
    return list(rows.values())


# --- objects and contacts ---------------------------------------------------------------------------------------------
def task_objects(goal, robot_names):
    """Non-robot instance -> the bodies the Goal names on it, in Goal order."""
    result = {}
    for _, node, _ in _nodes(goal):
        if node['kind'] in ('object_joint', 'object_joint_velocity'):continue  # names a joint, not a body
        for name in _named(node):
            if _instance(name) not in robot_names:
                bodies = result.setdefault(_instance(name), [])
                if name not in bodies:bodies.append(name)
    return result


def _position(state, body):
    return state['body_q'][resolve(state['body_names'], body)][:3]


def _label(state, body):
    return state['body_names'][resolve(state['body_names'], body)]


def objects(samples, goal, robot_names, comparisons=()):
    times = [s['t_s'] for s in samples]
    stride = max(1, len(samples)//TRAJECTORY_POINTS)
    result = []
    particles = {r['name'] for r in samples[0]['state'].get('particle_spans',())}
    for instance, bodies in task_objects(goal, robot_names).items():
        if instance in particles:continue
        rows = []
        for body in bodies:
            try:positions = [_position(s['state'], body) for s in samples]
            except (ValueError, KeyError, IndexError):continue
            rows.append(dict(body=body, start=[_r(v) for v in positions[0]], end=[_r(v) for v in positions[-1]],
                             max_displacement_m=_r(max(_distance(p, positions[0]) for p in positions)),
                             path_length_m=_r(sum(_distance(a, b) for a, b in zip(positions, positions[1:]))),
                             trajectory=[dict(t_s=_r(times[k], 3), position=[_r(v) for v in positions[k]])
                                         for k in sorted({*range(0, len(samples), stride), len(samples)-1})]))
        leaves = [label for label, node, _ in _nodes(goal) if any(_instance(n) == instance for n in _named(node))]
        masks = [dict(frame=row['frame'], t_s=_r(row['t_s'], 3), iou=_r(o.get('iou'), 3),
                      offset_px=None if o.get('offset_px') is None else [_r(v, 1) for v in o['offset_px']],
                      size_ratio=_r(o.get('size_ratio'), 3))
                 for row in comparisons for o in row.get('objects', []) if o['object'] == instance]
        result.append(dict(object=instance, bodies=rows, goal_predicates=leaves, video_masks=masks))
    return result


def contacts(samples, records, goal, robot_names, goal_result, reason=None):
    """Contact relations from per-sample contact_record()s and their flags. A None record is unknown (not read): it
    neither starts nor ends an interval. reason: why the reads stopped early; flags then are not reported."""
    times = [s['t_s'] for s in samples]
    sampled = [k for k, r in enumerate(records) if r is not None]
    if not sampled:return dict(sampled=False, pairs=[], relations=[], events=[], flags=[])
    after = lambda k: sampled[bisect_right(sampled, k)]  # the first read sample after k (k < sampled[-1])
    object_bodies = task_objects(goal, robot_names)
    kind = lambda body: ('robot' if _instance(body) in robot_names else 'object' if _instance(body) in object_bodies
                         else 'scene')
    pairs, relations = {}, {}
    for k in sampled:
        for a, b, count, force in records[k]['pairs']:
            pairs.setdefault((a, b), {})[k] = (count, force)
            kinds = kind(a), kind(b)
            if sorted(kinds) == ['object', 'robot']:
                link, item = (a, b) if kinds[0] == 'robot' else (b, a)
                relations.setdefault((_instance(link), _instance(item)), {}).setdefault(k, set()).add((link, item))
    window = lambda found: [(sampled[a], sampled[b], breaks)
                            for a, b, breaks in _intervals([k in found for k in sampled], GAP_SAMPLES)]
    span = lambda found: [[_r(times[a], 3), _r(times[b], 3)] for a, b, _ in window(found)]
    pair_rows, events = [], []
    for (a, b), found in pairs.items():
        forces = [f for _, f in found.values()]
        intervals = window(found)
        pair_rows.append(dict(bodies=[a, b], kinds=[kind(a), kind(b)], intervals=span(found),
                              interruptions=sum(i[2] for i in intervals), samples=len(found),
                              max_normal_N=_r(max(forces), 3), mean_normal_N=_r(sum(forces)/len(forces), 3)))
        for first, last, _ in intervals:
            events.append(dict(bodies=[a, b], change='start', t_s=_r(times[first], 3), sample=first))
            if last < sampled[-1]:
                events.append(dict(bodies=[a, b], change='end', t_s=_r(times[after(last)], 3), sample=after(last)))
    timeline = {row['label']: row for row in goal_result['timeline']}
    inside = lambda label: any(label == u or label.startswith(u+'.') for u in goal_result['unmet'])
    nodes = {label: node for label, node, _ in _nodes(goal)}
    flags, relation_rows = [], []
    for (robot, item), found in sorted(relations.items()):
        intervals = window(found)
        relation_rows.append(dict(robot=robot, object=item, links=sorted({l for p in found.values() for l, _ in p}),
                                  intervals=span(found)))
        unmet = [label for label, node in nodes.items() if 'of' not in node and inside(label)
                 and any(_instance(n) == item for n in _named(node)) and not timeline[label]['final']]
        for first, last, _ in intervals:
            touching = [p for k, found_k in found.items() if first <= k <= last for p in found_k]
            link, body = max(sorted(set(touching)), key=touching.count)  # ties: the first in name order
            try:
                p0, p1 = (_position(samples[k]['state'], body) for k in (first, last))
                index = resolve(samples[first]['state']['body_names'], link)
                l0, l1 = (samples[k]['state']['body_q'][index] for k in (first, last))
            except (ValueError, KeyError, IndexError):continue
            local = lambda p, pose: [sum(rotation_matrix(pose[3:7])[j][i]*(p[j]-pose[j]) for j in range(3)) for i in range(3)]
            moved = _distance(p0, p1)
            carried = moved >= CARRIED_M and _distance(local(p0, l0), local(p1, l1)) < moved/2
            end = after(last) if last < sampled[-1] else last
            released = last < sampled[-1] and not any(k > last for k in found)
            if carried and released and unmet:
                later = _distance(p1, _position(samples[-1]['state'], body))
                flags.append(dict(kind='moved_with_link_then_released', robot=robot, object=item, link=link,
                    t_s=_r(times[end], 3), moved_with_link_m=_r(moved), moved_after_m=_r(later), unmet=unmet,
                    text=f'{item} moved {moved:.3f} m with {link} from {times[first]:.3f} s; the contact ended by '
                         f'{times[end]:.3f} s and no {robot} link touched {item} again; it then moved {later:.3f} m '
                         f'without the robot, and the Goal predicates on {item} {", ".join(unmet)} are unmet'))
            if carried and last == sampled[-1] and unmet:
                flags.append(dict(kind='moved_with_link_at_end', robot=robot, object=item, link=link, t_s=_r(times[first], 3),
                    moved_with_link_m=_r(moved), unmet=unmet,
                    text=f'{item} still moves with {link} at the end ({moved:.3f} m since {times[first]:.3f} s) and '
                         f'the Goal predicates on {item} {", ".join(unmet)} are unmet'))
            if moved >= CARRIED_M:
                for event in goal_result['events']:
                    if (not event['became'] and first < event['sample'] <= max(end, last+1) and inside(event['label'])
                            and 'of' not in nodes[event['label']] and not timeline[event['label']]['final']
                            and any(_instance(n) == item for n in _named(nodes[event['label']]))):
                        flags.append(dict(kind='predicate_lost_in_contact', robot=robot, object=item, link=link,
                            t_s=event['t_s'], predicate=event['label'], moved_m=_r(moved),
                            text=f"{event['label']} ({timeline[event['label']]['what']}) became false at "
                                 f"{event['t_s']:.3f} s while {link} touched {item}, which moved {moved:.3f} m in "
                                 'that contact'))
    complete = reason is None and all(records[k]['complete'] for k in sampled)
    return dict(sampled=True, samples=len(sampled), complete=complete, reason=reason,
                pairs=sorted(pair_rows, key=lambda r: (r['intervals'][0][0], r['bodies'])), relations=relation_rows,
                events=sorted(events, key=lambda e: (e['sample'], e['bodies'])),
                flags=sorted(flags, key=lambda f: (f['t_s'], f['kind'], f['object'])) if complete else [])


def _partners(record, instance):
    if record is None:return None
    return sorted({b if _instance(a) == instance else a for a, b, _, _ in record['pairs']
                   if instance in (_instance(a), _instance(b)) and _instance(a) != _instance(b)})


def diagnose(samples, goal, evaluator, robots, *, contacts_per_sample=None, contacts_reason=None, recording=None,
             mapping=None, comparisons=()):
    """ars.trial-diagnostics.v1 of one finished trial. goal: the episode Goal as a dict (Goal.to_dict());
    evaluator: a fresh GoalEvaluator of it; robots: robot_spec rows (robot instances also come from the
    samples' model_robots); contacts_per_sample: contact_record() per sample (None where not read), or None when
    contacts were not read; contacts_reason: why the reads stopped early (flags are then not reported)."""
    records = list(contacts_per_sample) if contacts_per_sample is not None else [None]*len(samples)
    if len(records) != len(samples):raise ValueError('contacts_per_sample must align with samples')
    robot_names = ({r['scene']['name'] for r in robots}
                   | {r['instance'] for r in samples[0]['state'].get('model_robots', [])})
    goal_result = goals(samples, goal, evaluator)
    nodes = {label: node for label, node, _ in _nodes(goal)}
    sampled = [k for k, r in enumerate(records) if r is not None]
    for event in goal_result['events']:
        named = {_instance(n) for n in _named(nodes[event['label']])} & set(task_objects(goal, robot_names))
        if named and sampled:  # the nearest read samples before, and at or after, the change
            i = bisect_left(sampled, event['sample'])
            before, at = (records[sampled[j]] if 0 <= j < len(sampled) else None for j in (i-1, i))
            event['contacts'] = {item: dict(before=_partners(before, item), after=_partners(at, item))
                                 for item in sorted(named)}
    contact = contacts(samples, records, goal, robot_names, goal_result, contacts_reason)
    track = tracking(samples, robots, recording, mapping)
    worst = {}
    for row in track:
        if row['reference'] not in worst or row['max_abs'] > worst[row['reference']]['max_abs']:
            worst[row['reference']] = {k: row[k] for k in ('instance', 'group', 'worst_joint', 'max_abs', 'worst_at_s')}
    hands = hand_evidence(samples, records, robots, robot_names)
    summary = dict(unmet=goal_result['unmet'], first_failed=goal_result['first_failed'],
                   flags=[f['text'] for f in contact['flags']], worst_tracking=worst, progress=progress(goal_result),
                   contacts=('not sampled' if not contact['sampled'] else 'sampled' if contact['complete'] else
                             'sampled, incomplete: no flags'))
    if hands:
        summary['hand_evidence'] = {
            inst: {k: row[k] for k in ('active_dof', 'total_hand_dof', 'fingers_in_contact', 'peak_simultaneous_fingers')}
            for inst, row in hands.items()
        }
    return dict(schema=SCHEMA, samples=len(samples), t_s=[_r(samples[0]['t_s'], 3), _r(samples[-1]['t_s'], 3)],
                tracking=track, objects=objects(samples, goal, robot_names, comparisons), contacts=contact,
                goals=goal_result, hand_evidence=hands, summary=summary)


ACTIVE_DOF_THRESHOLD_RAD = 0.05


def _infer_finger_from_link(link_name):
    """Best-effort generic finger group name from a robot link name when joint_groups is unavailable."""
    loc = link_name.rsplit('/', 1)[-1] if '/' in link_name else link_name
    low = loc.lower()
    if any(w in low for w in ('palm', 'hand_base', 'hand_link')):
        return 'palm'
    side = 'left_' if low.startswith(('left_', 'l_')) else ('right_' if low.startswith(('right_', 'r_')) else '')
    for finger, tokens in (
        ('thumb', ('thumb', 'th_')),
        ('index', ('index', 'if_', 'ff')),
        ('middle', ('middle', 'mf_')),
        ('ring', ('ring', 'rf_')),
        ('little', ('little', 'pinky', 'lf_', 'pf_')),
    ):
        if any(t in low for t in tokens):
            return side + finger if side else finger
    for tok in ('f0', 'f1', 'f2'):
        if low.startswith(tok + '_') or low.startswith(tok + '/') or f'_{tok}_' in low:
            return tok.upper()
    return None


def hand_evidence(samples, records, robots, robot_names):
    """Per-hand-robot active DoF used and fingers in contact (observational evidence, never a gate)."""
    if not samples:
        return {}
    first_robots = {r['instance']: r for r in samples[0]['state'].get('model_robots', [])}
    spec_by_name = {r['scene']['name']: r for r in (robots or []) if isinstance(r, dict) and 'scene' in r}

    # Identify robots that have a hand channel (from spec or model_robots inputs/channels)
    hand_instances = {}
    for inst in sorted(robot_names):
        spec = spec_by_name.get(inst) or {}
        channels = spec.get('channels') or {}
        joint_groups = spec.get('joint_groups') or {}
        hand_acts = []
        for cname, ch in channels.items():
            if (isinstance(ch, dict) and (ch.get('kind') == 'hand' or 'hand' in cname.lower())):
                hand_acts.extend(ch.get('actuators', ()))
        # Also detect standalone hand robots from joint_groups (e.g. thumb/index/middle/ring or F0/F1/F2)
        finger_jgroups = {
            g: js for g, js in joint_groups.items()
            if any(w in g.lower() for w in ('thumb', 'index', 'middle', 'ring', 'little', 'pinky', 'hand', 'f0', 'f1', 'f2'))
        }
        if not hand_acts and not finger_jgroups:
            # Fallback: inspect input names in samples[0] when spec wasn't passed
            inputs0 = (first_robots.get(inst) or {}).get('inputs') or {}
            finger_inputs = [
                a for a in inputs0
                if any(w in a.lower() for w in ('thumb', 'index', 'middle', 'ring', 'little', 'pinky', 'th_', 'if_', 'mf_', 'rf_', 'lf_', 'pf_', 'ffj', 'mfj', 'rfj', 'lfj', 'thj', 'hand_'))
            ]
            if finger_inputs:
                hand_acts = finger_inputs
        if hand_acts or finger_jgroups:
            hand_instances[inst] = (hand_acts, finger_jgroups)

    if not hand_instances:
        return {}

    out = {}
    for inst, (hand_acts, finger_jgroups) in hand_instances.items():
        # 1. Active DoF used across the trial (from joint_q when available, else actuator inputs)
        joint_names = samples[0]['state'].get('joint_names') or []
        joint_index = {n: i for i, n in enumerate(joint_names)}
        prefix = inst + '/'
        tracked_series = {}  # name -> (min, max)
        group_of = {}
        # Prefer actual measured hand joints from joint_groups
        for gname, jlist in finger_jgroups.items():
            for j in jlist:
                full = prefix + j if (prefix + j) in joint_index else j
                if full in joint_index:
                    tracked_series[j] = [math.inf, -math.inf]
                    group_of[j] = gname
        use_joints = bool(tracked_series)
        if use_joints:
            for s in samples:
                jq = s['state'].get('joint_q') or []
                for j in tracked_series:
                    full = prefix + j if (prefix + j) in joint_index else j
                    idx = joint_index.get(full)
                    if idx is not None and idx < len(jq):
                        v = float(jq[idx])
                        if v < tracked_series[j][0]:tracked_series[j][0] = v
                        if v > tracked_series[j][1]:tracked_series[j][1] = v
        else:
            for a in hand_acts:
                tracked_series[a] = [math.inf, -math.inf]
                group_of[a] = _infer_finger_from_link(a) or 'hand'
            for s in samples:
                r = next((x for x in s['state'].get('model_robots', []) if x['instance'] == inst), None)
                if not r:
                    continue
                inp = r.get('inputs') or {}
                for a in tracked_series:
                    if a in inp:
                        v = float(inp[a])
                        if v < tracked_series[a][0]:tracked_series[a][0] = v
                        if v > tracked_series[a][1]:tracked_series[a][1] = v

        active_joints = []
        per_finger_active = {}
        for name, (lo, hi) in tracked_series.items():
            span = (hi - lo) if math.isfinite(lo) and math.isfinite(hi) else 0.0
            grp = group_of.get(name, 'hand')
            per_finger_active.setdefault(grp, 0)
            if span > ACTIVE_DOF_THRESHOLD_RAD:
                active_joints.append(name)
                per_finger_active[grp] += 1

        # 2. Fingers in contact with non-robot bodies across sampled contact records
        per_finger_forces = {}
        peak_simul = 0
        for rec in records:
            if rec is None:
                continue
            step_fingers = set()
            for a, b, cnt, frc in rec.get('pairs', ()):
                ia, ib = _instance(a), _instance(b)
                if ia == inst and ib not in robot_names and ib != 'world':
                    rlink = a
                elif ib == inst and ia not in robot_names and ia != 'world':
                    rlink = b
                else:
                    continue
                finger = _infer_finger_from_link(rlink)
                if finger is None:
                    continue
                per_finger_forces.setdefault(finger, []).append(float(frc))
                if finger != 'palm':
                    step_fingers.add(finger)
            if len(step_fingers) > peak_simul:
                peak_simul = len(step_fingers)

        fingers_in_contact = sorted(f for f in per_finger_forces if f != 'palm')
        per_finger_contacts = {
            f: dict(samples=len(vals), max_normal_N=_r(max(vals), 3), mean_normal_N=_r(sum(vals) / len(vals), 3))
            for f, vals in sorted(per_finger_forces.items())
        }
        out[inst] = dict(
            active_dof=len(active_joints),
            total_hand_dof=len(tracked_series),
            active_joints=sorted(active_joints),
            per_finger_active_dof=per_finger_active,
            fingers_in_contact=fingers_in_contact,
            peak_simultaneous_fingers=peak_simul,
            per_finger_contacts=per_finger_contacts,
        )
    return out
