"""HUM-08..10: the task tree evidence/bt.json (`ars.h2s-bt.v2`) in the build records (records.py) and its revision
diff; the knowledge pointer of a failed trial and the knowledge feedback the driver copies at the seal.

The tree regulates the agent: nodes are sub-goals with conditions, purposes and constraints, not actions to replay
([tree](../../agent_workflows_verified/refs/knowledge.md#task-tree-record)). Fields are in the glossary ("Task tree"). Missing evidence gives unknown or
fail, never pass.

  "$ARS_PYTHON" -m ars.agent_workflows_verified.flows.human2sim.checks.bt check --scene <root> [--plan-store <store> --plan-id <id>]
  "$ARS_PYTHON" -m ars.agent_workflows_verified.flows.human2sim.checks.bt diff --old <bt.json> --new <bt.json> [--history <jsonl>]
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from . import ktree, records
from ....driver.base import checker_error

SCHEMA = 'ars.h2s-bt.v2'
GAP_TAGS = ('no-entry', 'wrong-entry', 'no-candidate', 'missing-predicate', 'missing-constraint')
ATTRIBUTES = ('post', 'order', 'hands', 'grasp', 'path', 'timing')
FIELDS = ('title', 'effect', 'purpose', 'pre', 'post', 'constraints', 'attributes', 'steps')
VOCABULARY = ('1.3', '1.4')
_PLAN = ('import json, sys; sys.path.insert(0, sys.argv[1]); from ars.base.project.store import ProjectStore; '
         'from ars.base.project.plan import read_plan; print(json.dumps(read_plan(ProjectStore.open(sys.argv[2]), sys.argv[3])))')


def _row(item, verdict, target='scene', reason=None, measure=None):
    return dict(id=item, target=target, verdict=verdict, level='model', reason=reason, measure=measure)


def _rows(item, problems_by_target, unknown=()):
    """One row per node: fail with its problems, unknown with its reason, else pass."""
    rows = []
    for target, problems in problems_by_target.items():
        if problems:
            rows.append(_row(item, 'fail', target, problems[0], dict(problems=problems[:10])))
        elif target in dict(unknown):
            rows.append(_row(item, 'unknown', target, dict(unknown)[target]))
        else:
            rows.append(_row(item, 'pass', target))
    return rows


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _under(node_id, prefixes):
    return ktree.is_id(node_id) and any(node_id == p or node_id.startswith(p + '.') for p in prefixes)


def gap(value):
    return value[4:] if isinstance(value, str) and value.startswith('gap:') else None


def _nodes(bt):
    return [n for n in bt.get('nodes') or [] if isinstance(n, dict)]


def required_attributes(node):
    return list(ATTRIBUTES) + ['constraint:' + c.get('name', '') for c in node.get('constraints') or [] if isinstance(c, dict)]


def tree_problems(bt, tree, log, history):
    """HUM-08: {target: problems}; the scene target holds the document and revision-history problems."""
    out = {'scene': []}
    scene = out['scene']
    if bt.get('schema') != SCHEMA:
        scene.append(f'schema must be {SCHEMA}' + (' (v2 has no routes or method: delete them)'
                                                    if bt.get('schema') == 'ars.h2s-bt.v1' else ''))
    if not isinstance(bt.get('revision'), int) or bt['revision'] < 1:
        scene.append('revision must be an integer >= 1')
    nodes = _nodes(bt)
    if not nodes:
        scene.append('nodes must be a nonempty list')
    ids = [n.get('id') for n in nodes]
    if len(set(ids)) != len(ids) or not all(_text(i) for i in ids):
        scene.append('node ids must be unique nonempty strings')
    for node in nodes:
        p = out.setdefault(str(node.get('id')), [])
        if not _text(node.get('title')):
            p.append('title missing')
        effect, tag = node.get('effect'), gap(node.get('effect'))
        if tag is not None:
            if tag not in GAP_TAGS or f'gap:{tag}' not in log:
                p.append(f'effect {effect} must be a gap tag of {GAP_TAGS} that log.md also carries')
        elif not (_under(effect, ('2',)) and ktree.level(effect) >= 3 and tree.node(effect)):
            p.append(f'effect {effect!r} must be a knowledge id under 2 (level >= 3) or gap:<tag>')
        purpose = node.get('purpose')
        if purpose != 'goal' and not (_under(purpose, ('3.2',)) and tree.node(purpose)):
            p.append(f'purpose {purpose!r} must be "goal" or a knowledge id under 3.2')
        if not isinstance(node.get('pre'), list) or not node.get('post'):
            p.append('pre must be a list and post a nonempty list')
        for c in node.get('constraints') or []:
            if not (isinstance(c, dict) and _text(c.get('name')) and _text(c.get('text')) and c.get('level') and c.get('cue')):
                p.append('each constraint needs name, text, level and cue')
        labels = node.get('attributes') if isinstance(node.get('attributes'), dict) else {}
        for name in required_attributes(node):
            label = labels.get(name) or {}
            if label.get('label') not in ('keep', 'free') or not _text(label.get('reason')):
                p.append(f'attribute {name} needs label keep|free and a reason')
        if not node.get('steps') or not all(_text(s) for s in node['steps']):
            p.append('steps must name the plan steps this node maps to')
    revision = bt.get('revision') if isinstance(bt.get('revision'), int) else 1
    if [h.get('revision') for h in history] != list(range(2, revision + 1)):
        scene.append('bt-history.jsonl revisions must run 2..revision, one line per revision')
    for h in history:
        if any(not _text(e.get('reason')) for e in h.get('diff') or []):
            scene.append(f"bt revision {h.get('revision')}: every change needs a reason")
        if f"bt revision {h.get('revision')}" not in log:
            scene.append(f"log.md lacks 'bt revision {h.get('revision')}'")
    return out


def predicate_problems(pred, tree, log):
    if not isinstance(pred, dict):
        return ['a predicate must be an object']
    if 'gap' in pred:
        good = pred['gap'] == 'missing-predicate' and _text(pred.get('text')) and 'gap:missing-predicate' in log
        return [] if good else ['a gap predicate needs gap "missing-predicate", text, and the gap line in log.md']
    problems = []
    if not (_under(pred.get('vocab'), VOCABULARY) and tree.node(pred['vocab'])):
        problems.append(f"vocab {pred.get('vocab')!r} must be a knowledge id under 1.3 or 1.4")
    if not _text(pred.get('name')) or not pred.get('args') or not all(_text(a) for a in pred['args']):
        problems.append('a predicate needs name and nonempty args')
    if 'goal' in pred and not (isinstance(pred['goal'], dict) and _text(pred['goal'].get('kind'))):
        problems.append('goal must be a Goal object (PLAN.md "Goals and hints")')
    return problems


def condition_problems(bt, tree, log):
    """HUM-09: {node: problems} over pre, post and constraint predicates."""
    out = {}
    for node in _nodes(bt):
        preds = list(node.get('pre') or []) + list(node.get('post') or [])
        preds += [c['pred'] for c in node.get('constraints') or [] if isinstance(c, dict) and 'pred' in c]
        out[str(node.get('id'))] = [f'{i}: {p}' for i, pred in enumerate(preds) for p in predicate_problems(pred, tree, log)]
    return out


def keep_predicates(node):
    """[(attribute, predicate or None)] of keep-labelled end states and constraints."""
    labels = node.get('attributes') or {}
    out = []
    if (labels.get('post') or {}).get('label') == 'keep':
        out += [('post', p) for p in node.get('post') or []]
    for c in node.get('constraints') or []:
        if (labels.get('constraint:' + c.get('name', '')) or {}).get('label') == 'keep':
            out.append(('constraint:' + c['name'], c.get('pred')))
    return out


def goal_in(goal, tree):
    if goal == tree:
        return True
    if isinstance(tree, dict):
        return any(goal_in(goal, child) for child in tree.get('of') or [])  # all / once / hold_for
    return False


def keep_problems(bt, plan, verdicts):
    """HUM-10: ({node: problems}, {node: unknown reason}); holding in the trial is TSK-01's ordered step Goals."""
    out, unknown = {}, {}
    steps = {s['id']: (i, s['done_when']) for i, s in enumerate(plan['steps'])} if plan else {}
    trial = [v['verdict'] for v in verdicts if v.get('id') == 'TSK-01']
    last = -1
    for node in _nodes(bt):
        target, p = str(node.get('id')), out.setdefault(str(node.get('id')), [])
        if plan is None:
            unknown[target] = 'no plan named (pass --plan-store and --plan-id; the driver passes the trial plan)'
            continue
        linked = [steps[s] for s in node.get('steps') or [] if s in steps]
        p += [f'step {s} is not in plan' for s in node.get('steps') or [] if s not in steps]
        for attribute, pred in keep_predicates(node):
            if pred is None or 'gap' in pred:
                unknown.setdefault(target, f'{attribute} is kept but has no Goal predicate (gap:missing-predicate)')
            elif 'goal' not in pred:
                p.append(f'{attribute} {pred.get("name")} is kept but has no goal')
            elif not any(goal_in(pred['goal'], done) for _, done in linked):
                p.append(f'{attribute} {pred.get("name")}: goal is not in done_when of steps {node.get("steps")}')
        if ((node.get('attributes') or {}).get('order') or {}).get('label') == 'keep' and linked:
            first = min(i for i, _ in linked)
            if first < last:
                p.append('order is kept but its plan steps come before an earlier kept node')
            last = max(last, first)
        if not p and target not in unknown:
            if 'fail' in trial:
                p.append('TSK-01 failed: the kept Goals were not witnessed in the trial')
            elif 'pass' not in trial:
                unknown[target] = 'no successful trial verdict (TSK-01) yet'
    return out, unknown


def knowledge_ids(bt):
    """The knowledge ids the record names, so the checker fetches them in one batch."""
    ids = []
    for node in _nodes(bt):
        ids += [node.get('effect'), node.get('purpose')]
        preds = [*(node.get('pre') or []), *(node.get('post') or []),
                 *[c.get('pred') for c in node.get('constraints') or [] if isinstance(c, dict)]]
        ids += [p.get('vocab') for p in preds if isinstance(p, dict)]
    return [i for i in ids if ktree.is_id(i)]


def effect_class(effect):
    """The level-3 state-change class of an effect id (its Failures facet is `<class>.4`, Observation `<class>.5`)."""
    return '.'.join(effect.split('.')[:3]) if ktree.is_id(effect) and ktree.level(effect) >= 3 else None


def pointer(scene_root, unmet_steps):
    """trial-failed's knowledge lines: for each sub-goal that maps a plan step whose Goal never held, the Failures and
    Observation nodes of its effect class; '' when there is none or the record is unusable (an optional hint). Plain
    id arithmetic: no tree read, no ranking."""
    try:
        failed = [n for n in _nodes(_bt(scene_root) or {})
                  if any(s in unmet_steps for s in n.get('steps') or ()) and effect_class(n.get('effect'))]
        return '\n'.join(f"Sub-goal {n.get('id')} ({n.get('title')}): a mapped plan step's Goal did not hold. Failures: "
                         f"knowledge {c}.4. Observation: knowledge {c}.5." for n in failed for c in [effect_class(n['effect'])])
    except Exception:
        return ''


def feedback(scene_root):
    """knowledge-feedback.json, copied at the seal for the tree-growth line: each sub-goal's effect, the `## Trial`
    entries and the `gap:` lines of log.md, as written (no interpretation)."""
    log = _log(scene_root)
    return dict(effects=[dict(node=n.get('id'), title=n.get('title'), effect=n.get('effect')) for n in _nodes(_bt(scene_root) or {})],
                trials=[s.strip() for s in re.split(r'(?m)^(?=## )', log) if s.startswith('## Trial')],
                gaps=[line.strip() for line in log.splitlines() if re.search(r'\bgap:[a-z-]+', line)])


def read_plan(store, plan_id):
    """The saved ars.recon-plan.v1 (read in a child process: human2sim does not import ars.base.project)."""
    src = str(Path(__file__).resolve().parents[5])
    result = subprocess.run([sys.executable, '-I', '-c', _PLAN, src, str(store), plan_id], capture_output=True, text=True,
                            encoding='utf-8', errors='replace', timeout=120)
    if result.returncode:
        raise RuntimeError('plan read failed: ' + result.stderr.strip()[-500:])
    return json.loads(result.stdout)


def _bt(root):
    path = records.path(Path(root), 'evidence/bt.json')
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def _log(root):
    path = records.log(Path(root))
    return path.read_text(encoding='utf-8') if path.is_file() else ''


def _load(root):
    history_path = records.path(root, 'evidence/bt-history.jsonl')
    history = [json.loads(line) for line in history_path.read_text(encoding='utf-8').splitlines() if line.strip()] \
        if history_path.is_file() else []
    return _bt(root), history, _log(root)


def run(scene_root, items, thresholds, context=None):
    """Verdict rows for the applicable HUM-08..10. context: {verdicts, plan: {store, plan_id} | None}."""
    root, context = Path(scene_root), context or {}
    rows = []
    try:
        bt, history, log = _load(root)
        tree = ktree.Tree()
        if bt is not None:
            tree.prefetch(knowledge_ids(bt))
    except Exception as exc:
        return [_row(item, 'unknown', reason=checker_error(exc)) for item in items]
    for item in items:
        try:
            if bt is None:
                rows.append(_row(item, 'fail' if item == 'HUM-08' else 'unknown', reason='no ' + records.label('evidence/bt.json')))
            elif item == 'HUM-08':
                rows += _rows(item, tree_problems(bt, tree, log, history))
            elif item == 'HUM-09':
                rows += _rows(item, condition_problems(bt, tree, log))
            elif item == 'HUM-10':
                ref = context.get('plan')
                plan = read_plan(root / ref['store'], ref['plan_id']) if ref and ref.get('plan_id') else None
                rows += _rows(item, *keep_problems(bt, plan, context.get('verdicts') or []))
        except Exception as exc:  # a checker error stays visible as unknown, never pass
            rows.append(_row(item, 'unknown', reason=checker_error(exc)))
    return rows


def diff(old, new):
    """(entries, missing): added/removed nodes and changed fields, each with its reason from new['reasons']."""
    reasons = new.get('reasons') or {}
    before, after = ({n.get('id'): n for n in _nodes(doc)} for doc in (old, new))
    entries = [dict(op='added', node=i) for i in after if i not in before]
    entries += [dict(op='removed', node=i) for i in before if i not in after]
    for i in (i for i in after if i in before):
        for field in FIELDS:
            a, b = before[i].get(field), after[i].get(field)
            if field == 'attributes' and isinstance(a, dict) and isinstance(b, dict):
                entries += [dict(op='changed', node=i, field=f'attributes.{k}', old=a.get(k), new=b.get(k))
                            for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
            elif a != b:
                entries.append(dict(op='changed', node=i, field=field))
    for e in entries:
        e['reason'] = reasons.get(f"{e['node']}.{e['field']}") or reasons.get(e['node']) if 'field' in e else reasons.get(e['node'])
    return entries, [e for e in entries if not _text(e.get('reason'))]


def main(argv=None):
    parser = argparse.ArgumentParser(prog='bt', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    check = sub.add_parser('check')
    check.add_argument('--scene', required=True)
    check.add_argument('--plan-store', help='plan store, relative to the scene root')
    check.add_argument('--plan-id')
    check.add_argument('--profile', default='video-human-single')
    d = sub.add_parser('diff')
    d.add_argument('--old', required=True)
    d.add_argument('--new', required=True)
    d.add_argument('--history', help='append {revision, diff} to this bt-history.jsonl')
    args = parser.parse_args(argv)
    if args.command == 'check':
        from ....driver.session import Session
        plan = dict(store=args.plan_store, plan_id=args.plan_id) if args.plan_id else None
        for row in Session(args.profile).own_verdicts(args.scene, plan=plan).get('h2s.bt', []):
            print(f"{row['id']} {row['target']}: {row['verdict']}" + (f": {row['reason']}" if row['reason'] else ''))
        return 0
    old, new = (json.loads(Path(p).read_text(encoding='utf-8')) for p in (args.old, args.new))
    entries, missing = diff(old, new)
    print(json.dumps(entries, ensure_ascii=False, indent=1))
    if missing:
        print(f'{len(missing)} changes lack a reason: add them to "reasons" in --new', file=sys.stderr)
        return 1
    print(f"log.md: bt revision {new.get('revision')}: " + '; '.join(
        f"{e['op']} {e['node']}{'.' + e['field'] if 'field' in e else ''} ({e['reason']})" for e in entries))
    if args.history:
        with open(args.history, 'a', encoding='utf-8') as out:
            out.write(json.dumps(dict(revision=new.get('revision'), diff=entries), ensure_ascii=False) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
