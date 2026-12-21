"""HUM-14..19: the task card `<D>`/evidence/task-card.json (`ars.h2s-task-card.v1`), the task the agent poses.

The card turns the video into a clear task (agent_workflows_verified/refs/motion.md#task-card-and-variable-parameters): a short statement, ordered scored steps with one Goal
each, keep conditions that must hold throughout, the difficulty in one line, the expected human time, and every
adjustment from the literal video with its reason and evidence frames. `goals` maps the card to the plan's done_when:
a step's Goal, joined with `always` of every keep Goal, so a keep condition broken at any evaluation tick fails the
step from then on. Missing evidence gives unknown or fail, never pass.

HUM-17 is the blind task-text review `<D>`/evidence/text-review.json (`ars.h2s-text-review.v1`,
agent_workflows_verified/refs/task-text.md): a reader who has not seen the video reads only the statement and the
designated cameras' start views, writes its reading, diffs it against the card's Goals and edits the text; the main
agent confirms each edit. The scene worker writes it, else a fresh reader the driver starts before the first trial
(`review_request`: what that reader gets). `review_problems` turns it into advice; HUM-17 never blocks.

HUM-18 judges the Goals on a trial's initial state (`start_problems`): a scored step, or a part of the final Goal,
that already holds there measures nothing. The driver judges it at the seal on the accepted trial's first sample (a
warning the agent reads; no trial is refused); `card check` has no initial state (unknown).
HUM-19: the subjects (subject, surface) of each scored step Goal, and their most pixels in any designated camera's
start view: the body_pixels the shared checks' camera probe measured on the initial state (task module details,
app/runtime/media/camera_probe.py). A subject in no view fails; with HUM-19.subject_pixels_min unmeasured the counts
are reported, else each subject needs that many. Without the camera measures the row is unknown.

  "$ARS_PYTHON" -m ars.agent_workflows_verified.flows.human2sim.checks.card goals --scene <root>
  "$ARS_PYTHON" -m ars.agent_workflows_verified.flows.human2sim.checks.card check --scene <root> [--plan-store <store> --plan-id <id>]
"""
import argparse
import json
from pathlib import Path
import re

from ars.base.contracts.scene.goal import Goal

from . import bt as tree
from . import records
from ....driver.base import checker_error
from ....driver.diagnostics import instant, joined, scored_parts

SCHEMA = 'ars.h2s-task-card.v1'
# Every adjustment may name the inventory ids it affects (`objects`); a missing or unknown id is advice, never a fail.
ADJUSTMENTS = {  # kind: the fields it must name besides id, kind, text, why, frames
    'drop_step': ('replaces',),        # an incidental action is not scored
    'keep_instead': ('replaces', 'keep'),  # an incidental action becomes a keep condition (e.g. "do not topple")
    'add_prop': ('object',),           # a natural prop the task uses (a mat, a tray)
    'relax_tolerance': ('steps',),     # a looser pass band than the video supports
    'change_end_state': ('steps',),    # an end state other than the last frames (on the added mat, back in place)
}
ITEMS = ('HUM-14', 'HUM-15', 'HUM-16', 'HUM-17', 'HUM-18', 'HUM-19')
REVIEW = 'evidence/text-review.json'
REVIEW_SCHEMA = 'ars.h2s-text-review.v1'
NO_START_VIEWS = 'no start views'
READING = ('referents', 'actions', 'end_conditions', 'keep_conditions', 'ambiguities')  # what the blind reader writes
DIFF_KINDS = ('hidden', 'referent', 'leak', 'contradiction')  # how its reading differs from the Goals
DECISIONS = ('kept', 'reworded', 'reverted', 'scene', 'goal')  # the main agent's verdict on each edit
NAMED = ('subject', 'other', 'frame', 'surface')  # Goal fields that name a body, joint or surface of an instance
_SENTENCE = re.compile(r'[^.!?]+[.!?]*')
_INTERNAL = re.compile(r'\S*[_/]\S*')


def _row(item, verdict, target='scene', reason=None, measure=None):
    return dict(id=item, target=target, verdict=verdict, level='model', reason=reason, measure=measure)


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8')) if Path(path).is_file() else None


def sentences(text):
    return [s for s in (m.strip() for m in _SENTENCE.findall(text or '')) if s]


def words(text):
    return len((text or '').split())


def goals(card):
    """{step id: done_when} in card order: the step's Goal, joined with `always` of every keep Goal, so a keep condition
    must hold at every evaluation tick from the start of the trial to the step (and, for the last step, to the end)."""
    keeps = [dict(kind='always', of=[k['goal']]) for k in card.get('keep') or []]
    return {s['id']: (dict(kind='all', of=[s['goal'], *keeps]) if keeps else s['goal']) for s in card.get('steps') or []}


def _frames(entry):
    frames = entry.get('frames') if isinstance(entry, dict) else None
    return isinstance(frames, list) and frames and all(type(f) is int and f >= 0 for f in frames)


def form_problems(card, limits, scene=None):
    """HUM-14: problems of the statement, difficulty, human time, steps and keep conditions. The statement has no
    length cap: it states every condition the Goal checks (refs/task-text.md)."""
    p = []
    if card.get('schema') != SCHEMA:
        p.append(f'schema is not {SCHEMA}')
    statement = card.get('statement')
    if not isinstance(statement, str) or not statement.strip():
        p.append('no statement')
    else:
        names = {o.get('name') for key in ('objects', 'bodies', 'statics') for o in (scene or {}).get(key) or []}
        internal = sorted({t.strip('.,;:()') for t in _INTERNAL.findall(statement)}
                          | {n for n in names if n and ('_' in n or '/' in n) and n in statement})
        if internal:
            p.append('statement uses internal names: ' + ', '.join(internal))
    difficulty = card.get('difficulty')
    if not isinstance(difficulty, str) or not difficulty.strip():
        p.append('no difficulty line')
    elif len(sentences(difficulty)) > 1 or words(difficulty) > limits['line_words_max']:
        p.append(f'difficulty is not one line of at most {limits["line_words_max"]} words')
    human = card.get('human_s')
    if isinstance(human, bool) or not isinstance(human, (int, float)) or human <= 0:
        p.append('human_s (expected seconds for a person) is not a positive number')
    steps = card.get('steps')
    if not isinstance(steps, list) or not steps:
        p.append('no scored steps')
        steps = []
    seen = set()
    for kind, rows in (('step', steps), ('keep', card.get('keep') or [])):
        for row in rows:
            rid = row.get('id') if isinstance(row, dict) else None
            if not isinstance(rid, str) or not rid or rid in seen:
                p.append(f'{kind} without a unique id')
                continue
            seen.add(rid)
            text = row.get('text')
            if not isinstance(text, str) or not text.strip():
                p.append(f'{kind} {rid}: no pass condition text')
            elif len(sentences(text)) > 1 or words(text) > limits['line_words_max']:
                p.append(f'{kind} {rid}: text is not one sentence of at most {limits["line_words_max"]} words')
            if not isinstance(row.get('goal'), dict) or not row['goal'].get('kind'):
                p.append(f'{kind} {rid}: no Goal')
            else:
                try:
                    Goal.parse(row['goal'])
                except ValueError as exc:
                    p.append(f'{kind} {rid}.goal: {exc}')
            video = row.get('video') or {}
            if not isinstance(video, dict) or not (_frames(video) or video.get('contacts')):
                p.append(f'{kind} {rid}: no video evidence (frames or contacts)')
    return p


def mapping_problems(card, plan, task):
    """HUM-15: each scored step is the plan step with its id and the card's done_when; task.json states the card."""
    p, wanted = [], goals(card)
    steps = [s.get('id') for s in plan.get('steps') or []]
    if steps != list(wanted):
        p.append(f'plan steps {steps} are not the card steps {list(wanted)} in order')
    for step in plan.get('steps') or []:
        if step.get('id') in wanted and step.get('done_when') != wanted[step['id']]:
            p.append(f'plan step {step["id"]}: done_when is not the card Goal (card.py goals)')
    if task is None:
        p.append('no task.json beside the scene')
    else:
        if (task.get('text') or '').strip() != (card.get('statement') or '').strip():
            p.append('task.json text is not the card statement')
        if wanted and not tree.goal_in(list(wanted.values())[-1], task.get('goal')):
            p.append('task.json goal does not contain the last step Goal')
    return p


def adjustment_problems(card, contacts, bt, scene):
    """HUM-16: no scored step rests on an incidental contact, and every change from the video is a listed adjustment."""
    p = []
    def dicts(rows):  # malformed nested input is a problem row, never an AttributeError
        rows = rows if isinstance(rows, list) else []
        if any(not isinstance(r, dict) for r in rows):
            p.append('a list entry is not an object')
        return [r for r in rows if isinstance(r, dict)]
    card = card if isinstance(card, dict) else {}
    contacts, bt = dicts(contacts), bt if isinstance(bt, dict) else None
    card = {**card, **{k: dicts(card.get(k)) for k in ('steps', 'keep', 'adjustments')}}
    incidental = {c.get('id') for c in contacts if c.get('role') == 'incidental'}
    for c in contacts:
        if c.get('role') == 'incidental' and not str(c.get('why') or '').strip():
            p.append(f'contact {c.get("id")}: incidental without a why')
    for step in card.get('steps') or []:
        video = step.get('video') if isinstance(step.get('video'), dict) else {}
        bad = sorted(set(c for c in video.get('contacts') or [] if isinstance(c, str)) & incidental)
        if bad:
            p.append(f'step {step.get("id")} rests on incidental contacts {bad}')
    replaced, steps = set(), {s.get('id') for s in card.get('steps') or []}
    keeps = {k.get('id') for k in card.get('keep') or []}
    names = {o.get('name') for key in ('objects', 'bodies', 'statics') for o in (scene or {}).get(key) or []}
    nodes = {n.get('id'): n for n in (bt or {}).get('nodes') or [] if isinstance(n, dict)}
    for a in card.get('adjustments') or []:
        aid, kind = a.get('id'), a.get('kind')
        if kind not in ADJUSTMENTS:
            p.append(f'adjustment {aid}: kind {kind!r} is not one of {", ".join(ADJUSTMENTS)}')
            continue
        missing = [f for f in ('id', 'text', 'why') if not str(a.get(f) or '').strip()]
        missing += [] if _frames(a) else ['frames']
        missing += [f for f in ADJUSTMENTS[kind] if not a.get(f)]
        if missing:
            p.append(f'adjustment {aid}: no {", ".join(missing)}')
            continue
        if 'replaces' in ADJUSTMENTS[kind]:
            rep = a['replaces']
            if not isinstance(rep, dict):
                p.append(f'adjustment {aid}.replaces: expected an object with contacts or nodes')
                continue
            replaced |= set(c for c in rep.get('contacts') or [] if isinstance(c, str))
            for node in rep.get('nodes') or []:
                label = (((nodes.get(node) or {}).get('attributes') or {}).get('post') or {}).get('label')
                if bt is not None and label != 'free':
                    p.append(f'adjustment {aid}: task-tree node {node} is not free')
        if kind == 'keep_instead' and not set([a['keep']] if isinstance(a['keep'], str) else a['keep']) <= keeps:
            p.append(f'adjustment {aid}: keep {a["keep"]} is not a card keep condition')
        if kind == 'add_prop' and a['object'] not in names:
            p.append(f'adjustment {aid}: prop {a["object"]} is not in scene.json')
        if 'steps' in ADJUSTMENTS[kind] and not set(a['steps']) <= steps:
            p.append(f'adjustment {aid}: steps {a["steps"]} are not card steps')
    for cid in sorted(incidental - replaced):
        p.append(f'incidental contact {cid} is in no drop_step or keep_instead adjustment')
    return p


def adjustment_warnings(card, inventory):
    """HUM-16 advice: an adjustment without `objects` (inventory ids), or naming an id that `inventory`
    (evidence/inventory.json, None when missing) does not list. Never a fail."""
    ids = {o.get('id') for o in (inventory or {}).get('objects') or [] if isinstance(o, dict)}
    out = []
    for a in card.get('adjustments') or []:
        if not isinstance(a, dict):
            continue
        objects = a.get('objects')
        if not isinstance(objects, list) or not objects:
            out.append(f'adjustment {a.get("id")}: no `objects` (the inventory ids it affects)')
        elif inventory is not None and (unknown := [o for o in objects if o not in ids]):
            out.append(f'adjustment {a.get("id")}: objects {unknown} are not inventory ids')
    return out


def _instances(goal):
    """Scene instances a Goal names (NAMED fields, `instance/...` or a bare instance)."""
    from ars.agent_workflows_verified.checks.scope import named
    return sorted({name.split('/', 1)[0] for name in named(goal, NAMED)})


def _check(value, key=None):
    """A Goal with its numbers and the numbers in its instance names masked: equal for the same check on instances of
    one series (tube_1 .. tube_5), whatever their targets."""
    if isinstance(value, dict):
        return {k: _check(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_check(v) for v in value]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return '#'
    return re.sub(r'\d+', '#', value.partition('/')[0]) + '/' + value.partition('/')[2] if key in NAMED and isinstance(value, str) else value


def _label(goal):
    named = next((goal[k] for k in NAMED if isinstance(goal.get(k), str)), None)
    return goal.get('kind', '?') + (f' {named}' if named else f' of {len(goal.get("of") or [])}')


def _repeats(goals):
    """'; ...' per group of Goals that are the same check on different instances, else ''."""
    groups = {}
    for goal in goals:
        groups.setdefault(json.dumps(_check(goal), sort_keys=True), []).append(goal)
    notes = ''
    for group in groups.values():
        names = sorted({', '.join(_instances(g)) for g in group})
        if len(names) > 1:
            notes += (f'; {len(group)} of them are the same check on different instances ({"; ".join(names)}): pose them '
                      'as one scored step on one instance, or make each require a change')
    return notes


def _requires_departure(milestone, part):
    """Disjoint intervals on the same measurement force a return after the milestone."""
    if milestone.get('kind') in ('all','hold_for','once'):
        return any(_requires_departure(child,part) for child in milestone['of'])
    bounds = ('lower','upper')
    if {k:v for k,v in milestone.items() if k not in bounds} != {k:v for k,v in part.items() if k not in bounds}:
        return False
    return any(a.get('upper',float('inf')) < b.get('lower',float('-inf'))
               for a,b in ((milestone,part),(part,milestone)))


def start_problems(steps, goal, holds):
    """HUM-18: what already holds on a trial's initial state, so it measures nothing. steps: [(id, Goal)] of the scored
    steps in order (keep conditions joined with always may stay in); goal: the final Goal (task.json goal) or None;
    holds(goal) -> bool judges one Goal on the initial state. A step holds when its scored parts (diagnostics
    scored_parts) all hold. A reset-true part may follow a still-false once on the same instance ("closed again after it was opened")."""
    problems, held = [], []
    for sid, step in steps:
        parts = scored_parts(step)
        if not parts:
            problems.append(f'step {sid} has only keep conditions (always), so it measures nothing: give it a Goal '
                            'that needs a change')
        elif holds(instant(joined(parts))):
            held.append((sid, joined(parts)))
    if held:
        one = len(held) == 1
        problems.append(f'{"step" if one else "steps"} {", ".join(s for s, _ in held)} already hold{"s" * one} at the start '
                        f'and measure{"s" * one} nothing: score the change itself, as a relation between objects that the task '
                        'changes' + _repeats([g for _, g in held]))
    parts = scored_parts(goal) if isinstance(goal, dict) else []
    if goal and not parts:problems.append('the final Goal has only keep conditions and needs a scored change')
    if parts:
        changes = [p for p in parts if p.get('kind') == 'once' and not holds(instant(p))]
        true = [p for p in parts if holds(instant(p)) and not any(_requires_departure(change,p) for change in changes)]
        if true:
            what = ('the final Goal already holds at the start and measures nothing' if len(true) == len(parts) else
                    f"{len(true)} of the final Goal's {len(parts)} parts already hold at the start and measure nothing "
                    f'({", ".join(map(_label, true))})')
            problems.append(what + ': score the change the task makes, and pose a condition that must only stay true '
                            'as a keep condition (always)' + _repeats(true))
    return problems


def review_request(scene_root, *, scene_hash=None, retry_missing_views=False):
    """What the blind reader gets for the task-text review: {text (the statement only: no steps, keep conditions,
    Goals or reasons from the video), card (the card it opens after its reading), path (the review to write)}. None
    without a card, or when a valid review already exists for `scene_hash` (when given; a review lacking a matching
    driver-captured `scene_hash` or views is treated as stale/ungrounded and re-run with driver-captured views).
    `retry_missing_views` allows one retry when the existing record only reports a start-view capture failure."""
    card_path, path = records.path(scene_root, 'evidence/task-card.json'), records.path(scene_root, REVIEW)
    if not card_path.is_file():
        return None
    if path.exists():
        existing = _read(path)
        if isinstance(existing, dict) and existing.get('status') == NO_START_VIEWS:
            if not retry_missing_views:
                return None
        elif scene_hash is None:
            return None
        elif isinstance(existing, dict) and existing.get('scene_hash') == scene_hash and existing.get('views'):
            return None
    return dict(text=json.loads(card_path.read_text(encoding='utf-8')).get('statement') or '', card=card_path, path=path)


def review_problems(review, statement):
    """(problems, measure) of HUM-17 from the task-text review: what is missing from the reading, the diff or the main
    agent's confirmation, and whether the card states the confirmed text. measure: diff count per kind and the
    decisions, for the scorecard."""
    if not isinstance(review, dict) or review.get('schema') != REVIEW_SCHEMA:
        return [f'task-text review is not {REVIEW_SCHEMA}'], None
    if review.get('status') == NO_START_VIEWS:
        detail = f": {review['error']}" if review.get('error') else ''
        return [f'{NO_START_VIEWS}{detail}'], dict(by=review.get('by'), status=NO_START_VIEWS, diff={}, decisions=[])
    p = []
    reading = review.get('reading') if isinstance(review.get('reading'), dict) else {}
    if missing := [k for k in READING if not isinstance(reading.get(k), list)]:
        p.append('reading has no ' + ', '.join(missing))
    diff = review.get('diff') if isinstance(review.get('diff'), list) else None
    if diff is None:
        p.append('no diff against the Goals')
        diff = []
    if bad := [i for i, d in enumerate(diff) if not isinstance(d, dict) or d.get('kind') not in DIFF_KINDS]:
        p.append(f'diff {bad}: kind is not one of {", ".join(DIFF_KINDS)}')
    if not isinstance(review.get('text_after'), str):
        p.append('no edited text (text_after)')
    confirmed = review.get('confirmed') if isinstance(review.get('confirmed'), dict) else None
    decisions = {}
    if confirmed is None:
        p.append('the main agent has not confirmed the edits')
    else:
        for row in confirmed.get('decisions') or []:
            if isinstance(row, dict) and row.get('verdict') in DECISIONS and str(row.get('why') or '').strip():
                decisions[row.get('diff')] = row['verdict']
        if open_ := [i for i in range(len(diff)) if i not in decisions]:
            p.append(f'diff {open_}: no confirmed decision with a why')
        if (confirmed.get('text') or '').strip() != (statement or '').strip():
            p.append('the card statement is not the confirmed text')
    kinds = {}
    for d in diff:
        if isinstance(d, dict):
            kinds[str(d.get('kind'))] = kinds.get(str(d.get('kind')), 0) + 1
    return p, dict(by=review.get('by'), diff=kinds, decisions=sorted(decisions.values()))


def _load(root):
    root = Path(root)
    card = _read(records.path(root, 'evidence/task-card.json'))
    video = _read(root / 'evidence' / 'video.json') or {}
    return (card, list(video.get('contacts') or []), _read(records.path(root, 'evidence/bt.json')),
            _read(root / 'scene.json'), _read(root.parent / 'task.json'), _read(records.path(root, 'evidence/inventory.json')),
            _read(records.path(root, REVIEW)))


def _camera_measures(root):
    """The camera probe's measures of the last shared check run of the scene's HEAD (task module details), or None."""
    from ars.agent_workflows_verified.scene_tools.workspace import Workspace, head
    ws = Workspace.find(root)
    record = _read(ws.run_dir(head(ws.root)) / 'verdicts' / 'task.json')
    details = _read(record['details']) if record and record.get('details') else None
    return (details or {}).get('cameras')


def _subjects(goal):
    from ars.agent_workflows_verified.checks.scope import named
    return named(goal, ('subject', 'surface'))


def subject_view_row(card, cameras, minimum):
    """HUM-19 row: {subject: most pixels of its bodies in any designated start view} over the scored step Goals."""
    if card is None:
        return _row('HUM-19', 'unknown', reason='no ' + records.label('evidence/task-card.json'))
    if not cameras or cameras.get('unsupported') or not cameras.get('cameras'):
        return _row('HUM-19', 'unknown', reason='no designated camera start views measured'
                    + (f" ({cameras['unsupported']})" if cameras and cameras.get('unsupported') else ''))
    subjects = sorted(set().union(*(_subjects(s['goal']) for s in card.get('steps') or []
                                    if isinstance(s, dict) and isinstance(s.get('goal'), dict))))
    if not subjects:
        return _row('HUM-19', 'n/a', reason='no scored step Goal names a subject')
    seen = {}
    for subject in subjects:
        seen[subject] = max(sum(n for label, n in (c.get('body_pixels') or {}).items()
                                if label == subject or label.split('/')[0] == subject.split('/')[0])
                            for c in cameras['cameras'])
    floor = 1 if minimum is None else minimum
    low = [s for s, n in seen.items() if n < floor]
    measure = dict(subject_pixels=seen, subject_pixels_min=minimum)
    if low:
        return _row('HUM-19', 'fail', measure=measure,
                    reason=f"{', '.join(low[:4])}: {'in no designated start view' if minimum is None else f'fewer than {minimum} pixels in every designated start view'}")
    return _row('HUM-19', 'pass', measure=measure)


def run(scene_root, items, thresholds, context=None):
    """Verdict rows for the applicable HUM-14..19. context: {plan: {store, plan_id} | None, start: holds(goal) -> bool
    on the accepted trial's initial state | None}."""
    root, context = Path(scene_root), context or {}
    try:
        card, contacts, bt, scene, task, inventory, review = _load(root)
    except Exception as exc:
        return [_row(item, 'unknown', reason=checker_error(exc)) for item in items]
    rows = []
    for item in items:
        if item == 'HUM-19':
            try:
                rows.append(subject_view_row(card, _camera_measures(root), (thresholds.get('HUM-19') or {}).get('subject_pixels_min')))
            except Exception as exc:
                rows.append(_row(item, 'unknown', reason=checker_error(exc)))
            continue
        try:
            if card is None:
                rows.append(_row(item, 'fail' if item == 'HUM-14' else 'unknown',
                                 reason='no ' + records.label('evidence/task-card.json')))
                continue
            if item == 'HUM-14':
                limits = thresholds.get('HUM-14') or {}
                if limits.get('line_words_max') is None:
                    rows.append(_row(item, 'unknown', reason='HUM-14 threshold not set'))
                    continue
                problems = form_problems(card, limits, scene)
            elif item == 'HUM-15':
                ref = context.get('plan')
                if not (ref and ref.get('plan_id')):
                    rows.append(_row(item, 'unknown', reason='no plan named (pass --plan-store and --plan-id; '
                                                              'the driver passes the trial plan)'))
                    continue
                problems = mapping_problems(card, tree.read_plan(root / ref['store'], ref['plan_id']), task)
            elif item == 'HUM-16':
                problems, advice = adjustment_problems(card, contacts, bt, scene), adjustment_warnings(card, inventory)
                measure = dict(problems=problems[:10], warnings=advice[:10])
                rows.append(_row(item, 'fail', reason=problems[0], measure=measure) if problems else
                            _row(item, 'pass', reason='advice: ' + advice[0] if advice else None,
                                 measure=measure if advice else None))
                continue
            elif item == 'HUM-18':
                if context.get('start') is None:
                    rows.append(_row(item, 'unknown', reason='no initial state (the driver judges HUM-18 on each '
                                                              "trial's initial state and at the seal)"))
                    continue
                steps = [(s.get('id'), s['goal']) for s in card.get('steps') or [] if isinstance(s.get('goal'), dict)]
                problems = start_problems(steps, (task or {}).get('goal'), context['start'])
            elif item == 'HUM-17':
                if review is None:
                    rows.append(_row(item, 'unknown', reason='no blind task-text review (the driver captures trial-start '
                                                              'views and runs the blind review before the first trial)'))
                    continue
                problems, measure = review_problems(review, card.get('statement'))
                rows.append(_row(item, 'fail' if problems else 'pass', reason=problems[0] if problems else None,
                                 measure=dict(measure or {}, problems=problems[:10])))
                continue
            else:
                continue
            rows.append(_row(item, 'fail', reason=problems[0], measure=dict(problems=problems[:10])) if problems
                        else _row(item, 'pass'))
        except Exception as exc:  # a checker error stays visible as unknown, never pass
            rows.append(_row(item, 'unknown', reason=checker_error(exc)))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(prog='card', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('goals', 'check'))
    parser.add_argument('--scene', required=True)
    parser.add_argument('--plan-store')
    parser.add_argument('--plan-id')
    args = parser.parse_args(argv)
    if args.command == 'goals':
        card = _read(records.path(args.scene, 'evidence/task-card.json'))
        if card is None:
            raise SystemExit('no ' + records.label('evidence/task-card.json'))
        print(json.dumps(goals(card), indent=1))
        return 0
    from ....rubric.loader import Rubric
    plan = dict(store=args.plan_store, plan_id=args.plan_id) if args.plan_store and args.plan_id else None
    for row in run(args.scene, ITEMS, Rubric().thresholds, dict(plan=plan)):
        print(f"{row['id']} {row['target']}: {row['verdict']}" + (f": {row['reason']}" if row['reason'] else ''))
    return 0


if __name__ == '__main__':
    main()
