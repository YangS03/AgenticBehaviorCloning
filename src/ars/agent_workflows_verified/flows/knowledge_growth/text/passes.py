"""Passes over what the attach sessions wrote, between waves (no attach session may run at the same time):

  cleanup:     sol sessions re-check the nodes the run wrote or rewrote (with --since, those of attach sessions from
               that name on), one level-3 subtree at a time, for placement and generality (kx_flag marks an unclear
               placement with the reason, kx_refine rewrites a narrow node into the general principle;
               nothing is deleted) and length (kx_refine shortens, or kx_submit splits into
               children). A node is checked once per prompt sha. prompts/cleanup.md.
  tally:       counts of the cleanup actions (flagged, generalized, refined, split, kept) from
               the replies of the cleanup sessions with a prompt sha.
  restructure: one sol session per parent with more children than the cap, serially: kx_regroup calls put groups
               of its children under new intermediate categories (moves recorded in <root>/moves.jsonl).
               prompts/restructure.md.
  reattach:    one sol session per earlier attach session that reported no_fitting_parent: it re-attaches only
               those recorded concepts (the report notes; the section text is not given or re-read), citing the
               same section, with the attach rules (regroups, pairs under empty nodes). prompts/reattach.md.
               --blocked takes instead the concepts earlier reattach sessions reported no_fitting_parent again.
  judge:       on a root with a ladder, fresh codex exec judges (no tools, never the proposer's session; models
               cycle through config judge.models) for every queued proposal in <root>/proposals/, one verdict each,
               recorded with `kx judge` (model, credits); accepted proposals are applied there at every tier. Caps: --max-credits for the pass, judge.max_credits_per_proposal.
               expand/prompts/judge.md.
  audit:       fresh codex exec auditors (no tools; models cycle through config judge.models) rate the coherence
               (0-3) of --sample categories (host subtrees: half uniform, half weighted by growth; the auditor is
               not told which), one each; results in <local>/audit.jsonl with --label, summarised by metrics.py.
               --same-as LABEL re-audits that audit's categories instead, --nodes the listed ones (paired
               comparison); --repeat N audits each N times (the model alternating), to damp auditor noise.
               expand/prompts/audit.md.
  repair:      one sol session per category the auditors scored at or below --max-score (any label; --nodes
               instead, --exclude left out; a target inside another is folded into it), with the audit findings
               and the judges' reasons of rejected proposals there. It only restructures through the ladder
               (kx_move, kx_regroup, kx_resplit, kx_refine of wording, kx_flag of an emptied duplicate, kx_report
               elsewhere), scoped to the category; kx_submit is closed (node budget 0): no new knowledge.
               prompts/repair.md. Run judge after it, then audit --nodes for the paired comparison. --facets
               (with --nodes: change classes of branch 2) re-sorts the children of their five facets by the facet
               boundaries instead (prompts/repair-facets.md; the facets' own audits are findings too). --notes
               FILE ({node: text}, JSON) adds review findings that no audit recorded (a repair list).
  pull:        pull growth: targets picked by structure (host sparse, or --targets FILE of {id, why} lines; a line
               may name its corpus `units`, best first, and `terms` for the paragraph pick, instead of the match),
               each grown first from the best-matching unit of our corpus (host corpus; prompts/pull.md, citing
               the unit), then, when that grew nothing, from the web (Codex web search, kx_source cites each page;
               prompts/pull-web.md); no_source when neither did. An empty category needs two distinct sources for its
               first split: when the corpus session could only cite it, a unit of a second source card follows
               (then the web, which may cite two pages). Proposals queued for the judges count as growth. pull.jsonl: one line per target with each stage's
               session, credits and growth (nodes below, paper refs); --no-web stops after the corpus stage; a
               target whose best corpus hit scores below config pull.corpus_min_score skips that stage.
  proposals:   collects the no_fitting_parent, vocabulary and regroup reports into <local>/proposals-L1-3.json for
               the review of levels 1-3 (nothing in the tree changes).

usage: python passes.py --run run.json cleanup --prompt-sha SHA [--since S] [--batch N] [--parallel P]
                                                [--max-credits C]
       python passes.py --run run.json tally --prompt-sha SHA
       python passes.py --run run.json restructure --prompt-sha SHA [--max-sessions N]
       python passes.py --run run.json reattach --prompt-sha SHA [--max-credits C] [--parallel P]
                                                 [--sessions s0001,...] [--blocked]
       python passes.py --run run.json judge [--max-credits C] [--parallel P]
       python passes.py --run run.json audit --sample N [--seed S] [--label L] [--same-as LABEL] [--nodes a,b]
                                             [--repeat N] [--max-credits C] [--parallel P]
       python passes.py --run run.json repair --prompt-sha SHA [--max-score 1] [--nodes a,b] [--exclude a,b]
                                              [--facets] [--notes F] [--max-credits C] [--parallel P]
       python passes.py --run run.json pull --prompt-sha SHA [--n N] [--since T | --targets F] [--no-web]
                                            [--budget B] [--max-credits C] [--parallel P]
       python passes.py --run run.json proposals
Results: <local>/passes.jsonl (one line per session), <local>/passes/<s>/ (prompt, events, reply); the kx logs are
on the tree host under <work>/passes/<s>/log.jsonl."""
import argparse
import datetime
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from ars.agent_workflows_verified.flows.knowledge_growth.expand import ladder, proposals as kxp  # noqa: E402
from ars.agent_workflows_verified.flows.knowledge_growth.expand import session as expand_session  # noqa: E402
from ars.agent_workflows_verified.flows.knowledge_growth.text import common, docs  # noqa: E402
from ars.agent_workflows_verified.flows.knowledge_growth.text.attach import kx_server  # noqa: E402

TIMEOUT_S = 40 * 60
HOST = 'ars.agent_workflows_verified.flows.knowledge_growth.text.host'
KX = 'ars.agent_workflows_verified.flows.knowledge_growth.expand.kx'
_LOCK = threading.Lock()


def _rows(text):
    return [json.loads(l) for l in text.splitlines() if l.strip()]


def _used(run):
    """The highest session number used so far: the passes.jsonl line count, or a higher number a session folder
    already has (a pass that numbers its sessions by target leaves gaps, and a later pass must not reuse them)."""
    nums = [int(d.name[1:]) for d in (run.local / 'passes').glob('*') if d.name[1:].isdigit()]
    return max([len(_jsonl(run.local / 'passes.jsonl'))] + nums)


def _jsonl(path):
    path = Path(path)
    return _rows(path.read_text(encoding='utf-8')) if path.exists() else []


def chunks(rows, batch):
    """Batches of at most `batch` nodes, each inside one level-3 subtree (the session's scope)."""
    by = {}
    for r in rows:
        by.setdefault(r['l3'], []).append(r)
    out = []
    for l3, items in by.items():
        out += [(l3, items[i:i + batch]) for i in range(0, len(items), batch)]
    return out


def node_lines(items, shown=None):
    """One entry per node: id, kind, level, `long`; with `shown` (host show rows by id) its path and current text,
    so the session needs no kx_get per node."""
    out = []
    for r in items:
        out.append(f'- {r["id"]} {r["kind"]} L{r["level"]}{" long" if r["long"] else ""}')
        n = (shown or {}).get(r['id'])
        if n and not n.get('missing'):
            text = n['text']
            out.append(f'  path: {n["path"]}')
            out.append(f'  text: {text["zh"]} / {text["en"]}' if isinstance(text, dict) else f'  text: {text}')
    return '\n'.join(out)


def run_session(run, cfg, name, prompt, server, meta, *, model=None, effort=None, codex=None):
    local = run.local / 'passes' / name
    local.mkdir(parents=True, exist_ok=True)
    (local / 'prompt.md').write_text(prompt, encoding='utf-8')
    model = model or cfg['models']['attach']
    start = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    argv = common.codex_argv(run, model, local, effort=effort or cfg['effort']['attach'],
                             codex_cfg=codex or cfg['codex'], server=server)
    events, err, code, wall = common.run_codex(run, argv, prompt, local, TIMEOUT_S, cap=cfg['session_max_credits'],
                                               price=lambda t: common.credits(model, t, cfg))
    (local / 'events.jsonl').write_text(events, encoding='utf-8')
    (local / 'stderr.txt').write_text(err, encoding='utf-8')
    tokens, reply, calls = common.usage(events)
    (local / 'reply.txt').write_text(reply, encoding='utf-8')
    r = dict(meta, session=name, model=model, start=start, wall_s=round(wall, 1), exit=code, tokens=tokens,
             credits=common.credits(model, tokens, cfg), calls=calls, reply_tail=reply[-400:], reply=reply,
             end=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
    with _LOCK:
        with open(run.local / 'passes.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps({k: v for k, v in r.items() if k != 'reply'}, ensure_ascii=False) + '\n')
    print(json.dumps({k: r.get(k) for k in ('session', 'pass', 'exit', 'wall_s', 'credits')}), flush=True)
    if getattr(run, 'strict', False):
        if code or not reply.strip():
            raise RuntimeError(f'{name}: exit {code}, see {local}')
        if server and not common.placed(r):
            raise RuntimeError(f'{name}: session made no kx call')
    return r


def _budget(run, kind, max_credits):
    return common.Budget(max_credits, seed=[r.get('credits') for r in _jsonl(run.local / 'passes.jsonl')
                                            if r.get('pass') == kind])


def _common_prompt(web=False):
    return expand_session.render('common', interface=common.render('interface', web=common.WEB[web]))


def proposal_ids(run):
    return {p['id'] for p in _rows(run.py(KX, 'proposals', '--root', run.root, timeout=600))}


def new_proposals(run, name, known):
    """Proposals session `name` queued: ids not in `known` (taken before it started). Session names repeat across
    runs on one tree, so the name alone counted an older run's proposal as this session's."""
    return sum(1 for p in _rows(run.py(KX, 'proposals', '--root', run.root, timeout=600))
               if p.get('session') == name and p['id'] not in known)


def cleanup(run, cfg, prompt_sha, *, batch, parallel, max_credits, budget, since=None):
    done = {i for r in _jsonl(run.local / 'passes.jsonl') if r.get('pass') == 'cleanup' and r.get('exit') == 0
            and r.get('prompt_sha') == prompt_sha for i in r.get('nodes', [])}
    rows = [r for r in _rows(run.py(HOST, 'written', '--root', run.root, '--work', run.work,
                                    *(['--since', since] if since else []), timeout=600))
            if r['id'] not in done]
    jobs = chunks(rows, batch)
    shown = {}
    for k in range(0, len(rows), 200):
        ids = ','.join(r['id'] for r in rows[k:k + 200])
        shown.update((n['id'], n) for n in _rows(run.py(HOST, 'show', '--root', run.root, '--ids', ids, timeout=600)))
    first = _used(run)
    spend = _budget(run, 'cleanup', max_credits)
    print(json.dumps({'nodes': len(rows), 'sessions': len(jobs), 'long': sum(r['long'] for r in rows)}), flush=True)

    def job(k_job):
        k, (l3, items) = k_job
        if not spend.start():
            return
        name = f'c{first + k + 1:04d}'
        prompt = _common_prompt() + '\n' + common.render('cleanup', budget=budget, nodes=node_lines(items, shown))
        server = kx_server(run, name, prompt_sha, budget, sub='passes', scope=[l3], allow=['kx_flag'])
        r = run_session(run, cfg, name, prompt, server,
                        {'pass': 'cleanup', 'scope': l3, 'nodes': [x['id'] for x in items], 'prompt_sha': prompt_sha})
        spend.finish(r['credits'])

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        list(pool.map(job, enumerate(jobs)))


ACTIONS = ('flagged', 'generalized', 'refined', 'split', 'kept')
_ACTION_LINE = re.compile(r'^[\s|`*-]*(\d+(?:\.\d+)+)[\s|`*,:\u2013\u2014-]+(' + '|'.join(ACTIONS) + r')\b', re.I)


def tally(replies):
    """Counts of the cleanup actions in the replies: lines `id | action | reason` (other separators too), the action
    being one of ACTIONS."""
    out = dict.fromkeys(ACTIONS, 0)
    for reply in replies:
        for line in reply.splitlines():
            m = _ACTION_LINE.match(line)
            if m:
                out[m.group(2).lower()] += 1
    return out


def regroup_proposals(logs, parent):
    out = []
    for e in logs:
        a = e.get('args') or {}
        if e.get('tool') == 'kx_report' and a.get('kind') == 'regroup' and a.get('node') == parent:
            out.append({k: a.get(k) for k in ('split', 'groups', 'note')})
    return out


def restructure(run, cfg, prompt_sha, *, max_sessions, max_credits=None):
    wide = _rows(run.py(HOST, 'wide', '--root', run.root))[:max_sessions]
    logs = _rows(run.py(HOST, 'logs', '--work', run.work, timeout=600))
    first, spend = _used(run), _budget(run, 'restructure', max_credits)
    print(json.dumps({'wide': len(wide), 'parents': [w['parent'] for w in wide]}), flush=True)
    for k, w in enumerate(wide):  # serially: a regroup renumbers ids other sessions may be looking at
        if not spend.start():
            break
        name = f'r{first + k + 1:04d}'
        props = regroup_proposals(logs, w['parent'])
        prompt = _common_prompt() + '\n' + common.render(
            'restructure', parent=w['parent'], count=w['count'], cap=w['cap'], split=w['split'] or 'none',
            proposals='\n'.join(json.dumps(p, ensure_ascii=False) for p in props) or '(none)')
        server = kx_server(run, name, prompt_sha, cfg['budget'], sub='passes', scope=[w['parent']])
        r = run_session(run, cfg, name, prompt, server,
                        {'pass': 'restructure', 'parent': w['parent'], 'children': w['count'],
                         'prompt_sha': prompt_sha})
        spend.finish(r['credits'])


def attach_rules():
    """The rule paragraphs of prompts/attach.md (relevance, generality, length, fan-out, regroup, empty nodes): the
    reattach prompt shares them instead of a copy."""
    text = (common.PROMPTS / 'attach.md').read_text(encoding='utf-8')
    body = text.split('\n\n', 2)[2]  # after the title and the role paragraph
    return body[:body.index('\n1. ')].strip()


def recorded(reports, results):
    """The no_fitting_parent reports grouped by attach session (one source section each), most reports first:
    [{session, unit, source, locator, title, concepts: [{node, target, note}]}]; sessions without a source left out."""
    by = {}
    for r in reports:
        by.setdefault(r['session'], []).append({k: r.get(k) for k in ('node', 'target', 'note')})
    out = []
    for s, concepts in by.items():
        res = results.get(s) or {}
        if res.get('source') and res.get('locator'):
            out.append(dict({k: res.get(k) for k in ('unit', 'source', 'locator', 'title')}, session=s,
                            concepts=concepts))
    return sorted(out, key=lambda g: (-len(g['concepts']), g['session']))


def concept_lines(concepts):
    return '\n'.join(f'{k}. {c["note"]} | closest node: {c.get("target") or c.get("node")}'
                     for k, c in enumerate(concepts, 1))


def reattach(run, cfg, prompt_sha, *, max_credits, parallel, sessions=None, blocked=False, reports_file=None):
    history = _jsonl(run.local / 'passes.jsonl')
    done = {r['of'] for r in history if r.get('pass') == 'reattach' and common.placed(r)
            and r.get('prompt_sha') == prompt_sha}
    if reports_file:
        reports = _jsonl(reports_file)
    elif blocked:  # what earlier reattach sessions still could not place, under the attach session they came from
        of = {r['session']: r['of'] for r in history if r.get('pass') == 'reattach'}
        reports = [dict(r, session=of[r['session']]) for r in
                   _rows(run.py(HOST, 'reports', '--work', run.work, '--kind', 'no_fitting_parent', '--sub', 'passes',
                                timeout=600)) if r.get('session') in of]
    else:
        reports = _rows(run.py(HOST, 'reports', '--work', run.work, '--kind', 'no_fitting_parent', timeout=600))
    results = {r['session']: r for r in _jsonl(run.local / 'results.jsonl')}
    if reports_file:
        tried = {(r['of'], c.get('note')) for r in history if r.get('pass') == 'reattach' and common.placed(r)
                 and r.get('prompt_sha') == prompt_sha for c in r['concepts']}
        reports = [r for r in reports if (r['session'], r.get('note')) not in tried]
    groups = [g for g in recorded(reports, results) if (reports_file or g['session'] not in done)
              and (not sessions or g['session'] in sessions)]
    ids = ','.join(sorted({g['source'] for g in groups}))
    urls = {c['id']: c.get('url') or '' for c in _rows(run.py(HOST, 'cards', '--root', run.root, '--ids', ids))}
    first, spend, rules = _used(run), _budget(run, 'reattach', max_credits), \
        attach_rules()
    print(json.dumps({'reports': len(reports), 'sessions': len(groups),
                      'concepts': sum(len(g['concepts']) for g in groups)}), flush=True)

    def job(k_g):
        k, g = k_g
        if not spend.start():
            return
        name = f'x{first + k + 1:04d}'
        budget = min(cfg['budget'], 3 * len(g['concepts']) + 2)
        prompt = _common_prompt() + '\n' + common.render(
            'reattach', rules=rules, budget=budget, title=g['title'], url=urls.get(g['source'], ''),
            locator=g['locator'], concepts=concept_lines(g['concepts']))
        server = kx_server(run, name, prompt_sha, budget, unit=g, sub='passes')
        r = run_session(run, cfg, name, prompt, server,
                        {'pass': 'reattach', 'of': g['session'], 'unit': g['unit'], 'prompt_sha': prompt_sha,
                         'concepts': g['concepts']})
        spend.finish(r['credits'])

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        list(pool.map(job, enumerate(groups)))


VERDICTS = ('accept', 'reject')


def parse_verdict(reply):
    """The judge's JSON object (the last one in the reply that parses), checked; None when there is none."""
    dec = json.JSONDecoder()
    for k in [i for i, ch in enumerate(reply or '') if ch == '{'][::-1]:
        try:
            v, _ = dec.raw_decode(reply[k:])
        except ValueError:
            continue
        rot = v.get('rot_risk') if isinstance(v, dict) else None
        if (isinstance(v, dict) and v.get('verdict') in VERDICTS and isinstance(rot, int) and 0 <= rot <= 3
                and isinstance(v.get('exclusive', {}), dict)):
            return {'verdict': v['verdict'], 'rot_risk': rot, 'exclusive': v.get('exclusive') or {},
                    'reason': str(v.get('reason', ''))[:600]}
    return None


def in_branch_1(p):
    """Every node the proposal changes is in branch 1 (world description, the vocabulary)."""
    nodes = [str(x.get('node') or '') for x in p.get('parts') or []]
    return bool(nodes) and all(n == '1' or n.startswith('1.') for n in nodes)


def judge_prompt(p, k, need):
    """The judge prompt for verdict k (0-based) of `need` on proposal p: the burden stated is that of the proposal's
    own tier (tree_growth.BURDEN), never a fixed one; a branch-1 change is judged as vocabulary (judge-vocabulary.md),
    not by the rule-card criteria (action titles, examples that need the steps)."""
    return expand_session.render('judge', proposal=kxp.brief(p), reviewer=k + 1, reviewers=need,
                                 burden=ladder.describe(p['tier']), leaf_rules=expand_session.leaf_rules(),
                                 branch_rules=expand_session.render('judge-vocabulary').strip()
                                 if in_branch_1(p) else '')


def judge(run, cfg, *, max_credits, parallel):
    """Judge every queued proposal of the root (apply the judged ones); returns {queued, sessions, credits, status:
    {final status: count}}. Nothing is started when the queue is empty. A proposal another judge pass finished in
    the meantime (two growth runs ending together) is skipped."""
    jc = cfg['judge']
    queued = _rows(run.py(KX, 'proposals', '--root', run.root, '--status', 'queued,judged', '--full', timeout=600))
    spend, names = _budget(run, 'judge', max_credits), [_used(run)]
    print(json.dumps({'queued': len(queued), 'tiers': sorted(p['tier'] for p in queued)}), flush=True)
    out = {'queued': len(queued), 'sessions': 0, 'credits': 0.0, 'status': {}}

    def done(p, status):
        with _LOCK:
            out['status'][status] = out['status'].get(status, 0) + 1

    def job(p):
        try:
            one(p)
        except RuntimeError as e:  # kx refused: the proposal is no longer queued (judged or applied elsewhere)
            if 'not queued' not in str(e) and 'no proposal' not in str(e):
                raise
            done(p, 'taken')

    def one(p):
        if p['status'] == 'judged':
            try:
                run.py(KX, 'apply', '--root', run.root, '--proposal', p['id'])
            except RuntimeError:  # kx apply exits 1 when the proposal went stale; it records that itself
                return done(p, 'not_applied')
            return done(p, 'applied')
        need = ladder.BURDEN[p['tier']].judges
        while p['status'] == 'queued' and len(p['judges']) < need:
            if sum(j.get('credits') or 0 for j in p['judges']) >= jc['max_credits_per_proposal'] or \
                    not spend.start():
                return done(p, 'queued')
            with _LOCK:
                names[0] += 1
                name = f'j{names[0]:04d}'
            k = len(p['judges'])
            model = jc['models'][k % len(jc['models'])]
            prompt = judge_prompt(p, k, need)
            r = {'credits': 0}
            try:
                r = run_session(run, cfg, name, prompt, None, {'pass': 'judge', 'proposal': p['id'], 'tier': p['tier']},
                                model=model, effort=jc['effort'])
            finally:
                spend.finish(r.get('credits'))
                with _LOCK:
                    out['sessions'] += 1
                    out['credits'] = round(out['credits'] + (r.get('credits') or 0), 4)
            if r.get('exit') not in (0, common.CAPPED) and not (r.get('reply') or '').strip():
                return done(p, 'queued')  # the session itself failed (service down, timeout): no verdict, retry later
            if getattr(run, 'strict', False) and not parse_verdict(r.get('reply')):
                raise ValueError(f'{name}: judge returned no verdict')
            v = parse_verdict(r.get('reply')) or {'verdict': 'reject', 'rot_risk': 3, 'exclusive': {},
                                                   'reason': 'no verdict object in the judge reply'}
            entry = dict(v, session=name, model=model, credits=r.get('credits'), tokens=r.get('tokens'))
            p = _rows(run.py(KX, 'judge', '--root', run.root, '--proposal', p['id'],
                             stdin=json.dumps(entry, ensure_ascii=False), timeout=600))[0]
            print(json.dumps({'proposal': p['id'], 'judge': name, 'model': model, 'verdict': v['verdict'],
                              'rot_risk': v['rot_risk'], 'status': p['status']}), flush=True)
        done(p, p['status'])

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        list(pool.map(job, queued))
    print(json.dumps({'judge_pass': out}), flush=True)
    return out


def parse_coherence(reply):
    """The auditor's JSON object (the last one in the reply that parses), checked; None when there is none."""
    dec = json.JSONDecoder()
    for k in [i for i, ch in enumerate(reply or '') if ch == '{'][::-1]:
        try:
            v, _ = dec.raw_decode(reply[k:])
        except ValueError:
            continue
        c = v.get('coherence') if isinstance(v, dict) else None
        if isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 3:
            return {'coherence': c, 'misplaced': [str(x) for x in v.get('misplaced') or [] if x][:40],
                    'title_body': [str(x) for x in v.get('title_body') or []],
                    'duplicates': [[str(x) for x in d] for d in v.get('duplicates') or [] if isinstance(d, list)][:20],
                    'reason': str(v.get('reason', ''))[:600]}
    return None


def subtree_text(row):
    """What an auditor sees of one sampled category (never how it was sampled); flagged children stay listed,
    tagged [flagged]."""
    lines = [f"path: {row['path']}", f"category {row['id']} {row['title'].get('zh', '')} / "
                                     f"{row['title'].get('en', '')}: {row['text']}",
             f"split: {row['split'] or 'none named'}", 'children:']
    for c in row['children']:
        tag = ' [flagged]' if c.get('flagged') else ''
        line = (f"- {c['id']} [{c['kind']}]{tag} {c['title'].get('zh', '')} / {c['title'].get('en', '')}: "
                f"{c['text']}")
        if c['split']:
            line += f" (split: {c['split']})"
        if c['children']:
            line += f" ({len(c['children'])} children: {'; '.join(c['children'][:8])}" + \
                ('; ...)' if len(c['children']) > 8 else ')')
        lines.append(line)
    return '\n'.join(lines)


def audit(run, cfg, *, sample, seed, label, max_credits, parallel, same_as='', nodes=(), repeat=1):
    jc, level = cfg['judge'], (cfg.get('audit') or {}).get('min_level', 3)
    prior = [l['node'] for l in _jsonl(run.local / 'audit.jsonl') if l.get('label') == same_as] if same_as else []
    if same_as and not prior:
        raise SystemExit(f'no audit lines labelled {same_as!r}')
    nodes = list(dict.fromkeys(list(nodes) + prior))
    rows = _rows(run.py(HOST, 'subtrees', '--root', run.root, '--work', run.work, '--n', str(sample), '--seed',
                        str(seed), '--min-level', str(level), *(['--nodes', ','.join(nodes)] if nodes else []),
                        timeout=600))
    spend, names = _budget(run, 'audit', max_credits), [_used(run)]
    print(json.dumps({'samples': len(rows), 'growth': sum(r['weighting'] == 'growth' for r in rows),
                      'repeat': repeat}), flush=True)
    # every category once before any twice, so a budget cut keeps them all; a repeat alternates the model
    jobs = [(k + j, row) for j in range(repeat) for k, row in enumerate(rows)]

    def job(k_row):
        k, row = k_row
        if not spend.start():
            return
        with _LOCK:
            names[0] += 1
            name = f'a{names[0]:04d}'
        model = jc['models'][k % len(jc['models'])]
        r = {'credits': 0}
        try:
            r = run_session(run, cfg, name, expand_session.render('audit', subtree=subtree_text(row)), None,
                            {'pass': 'audit', 'node': row['id'], 'weighting': row['weighting'], 'label': label},
                            model=model, effort=jc['effort'])
        finally:
            spend.finish(r.get('credits'))
        line = dict({'t': r.get('end'), 'label': label, 'seed': seed, 'session': name, 'node': row['id'],
                     'level': row['level'], 'weighting': row['weighting'], 'weight': row['weight'],
                     'children': len(row['children']), 'model': model, 'credits': r.get('credits')},
                    **(parse_coherence(r.get('reply')) or {'coherence': None}))
        with _LOCK:
            with open(run.local / 'audit.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps(line, ensure_ascii=False) + '\n')
        print(json.dumps({k: line[k] for k in ('session', 'node', 'weighting', 'coherence')}), flush=True)

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        list(pool.map(job, jobs))


def audit_rows(run, cfg, path, label, cap):
    """Rate small batches of supplied before/after snapshots; each ID needs its own verdict."""
    rows = _jsonl(path)
    done = {r['node'] for r in _jsonl(run.local / 'audit.jsonl')
            if r.get('label') == label and r.get('coherence') is not None}
    rows = [r for r in rows if r['id'] not in done]
    budget = _budget(run, 'audit', cap)
    model = cfg['judge']['models'][0]
    for start in range(0, len(rows), 6):
        batch = rows[start:start + 6]
        if not budget.start():
            raise SystemExit(f'audit budget exhausted with {len(rows)-start} nodes pending')
        name = f'a{_used(run)+1:04d}'
        prompt = expand_session.render('audit', subtree='\n\n'.join(subtree_text(r) for r in batch))
        prompt = prompt.replace('Reply with one JSON object and nothing else:',
                                'Rate each listed node separately, including leaves for title fit. '
                                'Return one JSON object per line, adding its node id in the id field:')
        r = run_session(run, cfg, name, prompt, None, {'pass':'audit','label':label,'nodes':[n['id'] for n in batch]},
                        model=model, effort=cfg['judge']['effort'])
        budget.finish(r['credits'])
        verdicts = {}
        for line in r['reply'].splitlines():
            verdict = parse_coherence(line)
            if verdict:
                verdicts[json.loads(line)['id']] = verdict
        if not {n['id'] for n in batch} <= set(verdicts):
            raise ValueError(f'{name}: incomplete audit batch')
        with (run.local / 'audit.jsonl').open('a', encoding='utf-8') as f:
            for n in batch:
                f.write(json.dumps(dict(verdicts[n['id']], node=n['id'], weighting='paired', label=label,
                                        session=name, model=model, credits=r['credits']/len(batch),
                                        level=n['level'], weight=n['weight'], children=len(n['children']),
                                        t=r['end'], seed=0), ensure_ascii=False)+'\n')


def _under(i, top):
    return i == top or i.startswith(top + '.')


def repair_targets(audits, *, nodes=(), exclude=(), max_score=1):
    """{target: [nodes it covers]}: `nodes` when given, else every audited category with a coherence at or below
    max_score under any label; less those in `exclude` or under them. A target inside another one is folded into
    it, so each subtree gets one session."""
    picked = list(dict.fromkeys(nodes or [a['node'] for a in audits
                                          if a.get('coherence') is not None and a['coherence'] <= max_score]))
    picked = [i for i in picked if not any(_under(i, x) for x in exclude)]
    tops = [t for t in picked if not any(o != t and _under(t, o) for o in picked)]
    return {t: [i for i in picked if _under(i, t)] for t in tops}


def _change(p):
    a = p.get('args') or {}
    split = a.get('split') or {}
    out = f"{p['tool']} {a.get('node') or a.get('parent') or ', '.join(a.get('nodes') or [])}"
    if split:
        out += f" by {split.get('zh', '')} / {split.get('en', '')}"
    groups = a.get('groups') or ([a['category']] if a.get('category') else [])
    for g in groups:
        out += f"; group {(g.get('title') or {}).get('zh', '')} {g.get('members') or a.get('members') or []}"
    if a.get('to'):
        out += f" to {a['to']}"
    return out


def repair_findings(covered, audits, proposals):
    """What a repair session is told about the categories `covered`: every audit of them (score, reason,
    misplaced, duplicates) and every rejected proposal on them with the change it tried and the judges' reasons."""
    lines = []
    for a in audits:
        if a.get('node') in covered and a.get('coherence') is not None:
            line = (f"- audit {a.get('label') or '-'} of {a['node']}: coherence {a['coherence']}/3. "
                    f"{a.get('reason', '')}")
            if a.get('title_body'):
                line += ' Title/body mismatch: ' + ', '.join(a['title_body']) + '.'
            if a.get('misplaced'):
                line += f" Misplaced: {', '.join(a['misplaced'])}."
            if a.get('duplicates'):
                line += ' Duplicates: ' + '; '.join(' = '.join(d) for d in a['duplicates']) + '.'
            lines.append(line)
    for p in proposals:
        if p.get('status') == 'rejected' and any(_under(x['node'], c) for x in p.get('parts') or [] for c in covered):
            why = ' | '.join(j.get('reason', '') for j in p.get('judges') or [] if j.get('verdict') == 'reject')
            lines.append(f"- rejected proposal {p['id']} ({_change(p)}). Judges: {why}")
    return '\n'.join(lines) or '(none recorded)'


def with_notes(findings, notes, covers):
    """Review findings ({node: text}) on the covered nodes, ahead of the recorded ones."""
    lines = [f'- review of {n}: {notes[n]}' for n in dict.fromkeys(covers) if n in notes]
    if not lines:
        return findings
    return '\n'.join(lines + ([] if findings == '(none recorded)' else [findings]))


def repair(run, cfg, prompt_sha, *, max_credits, parallel, nodes=(), exclude=(), max_score=1, facets=False,
           notes=None):
    audits = _jsonl(run.local / 'audit.jsonl')
    done = {r['node'] for r in _jsonl(run.local / 'passes.jsonl') if r.get('pass') == 'repair'
            and common.placed(r) and r.get('prompt_sha') == prompt_sha}
    targets = {t: c for t, c in repair_targets(audits, nodes=nodes, exclude=exclude, max_score=max_score).items()
               if t not in done}
    rows = {r['id']: r for r in _rows(run.py(HOST, 'subtrees', '--root', run.root, '--n', '0', '--min-level', '1',
                                             '--nodes', ','.join(targets), timeout=600))} if targets else {}
    props = _rows(run.py(KX, 'proposals', '--root', run.root, '--status', 'rejected', '--full', timeout=600))
    first, spend = _used(run), _budget(run, 'repair', max_credits)
    print(json.dumps({'targets': list(targets), 'missing': [t for t in targets if t not in rows]}), flush=True)

    def job(k_t):
        k, t = k_t
        if t not in rows or not spend.start():
            return
        name = f'm{first + k + 1:04d}'
        covers = targets[t] + ([c['id'] for c in rows[t]['children']] if facets else [])
        prompt = _common_prompt() + '\n' + common.render(
            'repair-facets' if facets else 'repair', node=t, subtree=subtree_text(rows[t]),
            findings=with_notes(repair_findings(covers, audits, props), notes or {}, [t] + covers))
        server = kx_server(run, name, prompt_sha, 0 if facets else cfg['budget'], sub='passes', scope=[t], allow=[] if facets else ['kx_flag'])
        r = run_session(run, cfg, name, prompt, server,
                        {'pass': 'repair', 'node': t, 'covers': covers, 'prompt_sha': prompt_sha,
                         **({'mode': 'facets'} if facets else {})})
        spend.finish(r['credits'])

    with ThreadPoolExecutor(max_workers=parallel) as pool:  # the subtrees are disjoint
        list(pool.map(job, enumerate(targets)))


def pull_evidence(stages):
    """The stage whose session grew the target (nodes below, proposals queued for the judges, or paper refs), else
    no_source."""
    return next((s['stage'] for s in stages if s['grown'] or s.get('queued') or s['cited']), 'no_source')


def second_source(units):
    """The best corpus unit after the first that comes from another source card, or None: the first split of an
    empty category needs cited records from two distinct sources (tree_growth.BURDEN), and one session cites one."""
    src = lambda u: u['unit'].rsplit('#', 1)[0]
    return next((u for u in units[1:] if src(u) != src(units[0])), None) if units else None


def pull_plan(stages, units, web):
    """The next stage of a pull target after `stages` (None when done): 'corpus2' when the first corpus stage only
    cited the still empty category and another source has a unit, 'web' while nothing grew or was queued (an empty
    category the corpus only cited still needs its split), else None."""
    grew = any(s['grown'] or s.get('queued') for s in stages)
    cited = any(s['cited'] for s in stages)
    empty = bool(stages) and stages[0].get('empty')
    if grew:
        return None
    if len(stages) == 1 and stages[0]['stage'] == 'corpus' and cited and empty and second_source(units):
        return 'corpus2'
    if web and not any(s['stage'] == 'web' for s in stages) and (not cited or empty):
        return 'web'
    return None


def corpus_units(hit, min_score):
    """The corpus units of a target worth a corpus stage: those scoring at least `min_score` (config
    pull.corpus_min_score); a target whose hits all score lower goes straight to the web stage."""
    return [u for u in (hit or {}).get('units') or [] if u['score'] >= min_score]


def pull(run, cfg, prompt_sha, *, n, since, targets, web, budget, max_credits, parallel, corpus_paras=12):
    rows = [json.loads(x) for x in Path(targets).read_text(encoding='utf-8').splitlines() if x.strip()] if targets \
        else _rows(run.py(HOST, 'sparse', '--root', run.root, '--n', str(n), *(['--since', since] if since else []),
                          timeout=600))
    done = {r['node'] for r in _jsonl(run.local / 'pull.jsonl') if r.get('prompt_sha') == prompt_sha}
    rows = [r for r in rows if r['id'] not in done]
    ids = ','.join(r['id'] for r in rows)
    match = ','.join(r['id'] for r in rows if not r.get('units'))
    hits = {h['id']: h for h in _rows(run.py(HOST, 'corpus', '--root', run.root, '--units', run.units, '--ids', match,
                                             '--k', '4', timeout=1800))} if match else {}
    shown = {r['id']: r for r in _rows(run.py(HOST, 'subtrees', '--root', run.root, '--n', '0', '--min-level', '1',
                                              '--nodes', ids, timeout=600))} if rows else {}
    first = _used(run)
    spend = common.Budget(max_credits, seed=[r.get('credits') for r in _jsonl(run.local / 'passes.jsonl')
                                             if r.get('pass') in ('pull', 'repair')])
    web_cfg = dict(cfg['codex'], web_search='live')
    min_score = (cfg.get('pull') or {}).get('corpus_min_score', 0)
    print(json.dumps({'targets': [r['id'] for r in rows],
                      'corpus': {i: [u['unit'] for u in h['units']] for i, h in hits.items()}}, ensure_ascii=False),
          flush=True)

    def size(t):
        return _rows(run.py(HOST, 'size', '--root', run.root, '--ids', t, timeout=600))[0]

    def stage(t, row, name, kind, unit=None, terms=()):
        if not spend.start():
            return None
        before, sub = size(t), subtree_text(shown[t]) if t in shown else f'category {t}'
        known = proposal_ids(run)
        if unit:
            u = json.loads(run.py(HOST, 'prepare', '--root', run.root, '--units', run.units, '--unit', unit,
                                  '--work', run.work, '--session', name))
            prompt = _common_prompt() + '\n' + common.render(
                'pull', node=t, why=row['why'], subtree=sub, budget=budget, title=u['title'], url=u['url'],
                locator=u['locator'], kind=u['kind'], text=docs.numbered_best(u['text'], terms, corpus_paras))
            server = kx_server(run, name, prompt_sha, budget, unit=u, sub='passes', scope=[t])
            codex = None
        else:
            prompt = _common_prompt(web=True) + '\n' + common.render('pull-web', node=t, why=row['why'], subtree=sub,
                                                                budget=budget)
            server = kx_server(run, name, prompt_sha, budget, sub='passes', scope=[t], allow=['kx_source'])
            codex = web_cfg
        r = run_session(run, cfg, name, prompt, server, {'pass': 'pull', 'stage': kind, 'node': t, 'unit': unit,
                                                         'prompt_sha': prompt_sha}, codex=codex)
        spend.finish(r['credits'])
        after = size(t)
        queued = new_proposals(run, name, known)
        return {'stage': kind, 'session': name, 'unit': unit, 'credits': r['credits'], 'exit': r['exit'],
                'grown': after['below'] - before['below'], 'cited': after['refs'] - before['refs'],
                'queued': queued, 'empty': before['below'] == 0}

    def job(k_row):
        k, row = k_row
        t, stages = row['id'], []
        if row.get('units'):  # a targets file chose the units (best first): no match, no score threshold
            found = units = [{'unit': u, 'score': None, 'hits': []} for u in row['units']]
            terms = row.get('terms') or []
        else:
            found = (hits.get(t) or {}).get('units') or []
            units = corpus_units(hits.get(t), min_score)
            terms = (hits.get(t) or {}).get('terms') or (units[0]['hits'] if units else [])
        if units:
            s = stage(t, row, f'p{first + 3 * k + 1:04d}', 'corpus', units[0]['unit'], terms)
            stages += [s] if s else []
        nxt = pull_plan(stages, units, web) if stages or not units else None
        if nxt == 'corpus2':
            s = stage(t, row, f'p{first + 3 * k + 2:04d}', 'corpus', second_source(units)['unit'], terms)
            stages += [s] if s else []
            nxt = pull_plan(stages, units, web)
        if nxt == 'web':
            s = stage(t, row, f'p{first + 3 * k + 3:04d}', 'web')
            stages += [s] if s else []
        if not stages:
            return
        line = {'node': t, 'why': row['why'], 'prompt_sha': prompt_sha, 'corpus_hits': found,
                'stages': stages, 'evidence': pull_evidence(stages),
                'credits': round(sum(s['credits'] or 0 for s in stages), 4)}
        ran = [s['stage'] for s in stages]
        if line['evidence'] == 'no_source' and not (ran[-1] == 'web' and (not units or ran[0] == 'corpus')):
            line['evidence'] = 'unfinished'  # no_source only after both stages (the web one skipped or turned off)
        with _LOCK:
            with open(run.local / 'pull.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps(line, ensure_ascii=False) + '\n')

    with ThreadPoolExecutor(max_workers=parallel) as pool:  # the targets are disjoint subtrees
        list(pool.map(job, enumerate(rows)))


def json_lines(reply, need):
    """The JSON object lines of a reply that hold every key of `need`."""
    out = []
    for line in (reply or '').splitlines():
        line = line.strip().strip('`').strip()
        if line.startswith('{'):
            try:
                v = json.loads(line)
            except ValueError:
                continue
            if isinstance(v, dict) and all(k in v for k in need):
                out.append(v)
    return out


def _vocabulary():
    from ars.agent_workflows_verified.knowledge import capability
    return '\n'.join(f'- {k}: {", ".join(v)}' + (' (one value per body)' if k in capability.EXCLUSIVE else '')
                     for k, v in capability.TAGS.items())


def tag(run, cfg, prompt_sha, *, patterns, max_credits):
    """One session tags the capability conditions of the leaves below `patterns`; kx tag-apply writes its lines as
    one undoable change (kept in passes/<g####>/tags.jsonl)."""
    from ars.agent_workflows_verified.knowledge import capability
    rows = _rows(run.py(HOST, 'leaves', '--root', run.root, '--patterns', ','.join(patterns), timeout=600))
    spend = _budget(run, 'tag', max_credits)
    print(json.dumps({'leaves': len(rows)}), flush=True)
    if not rows or not spend.start():
        return
    name = f'g{_used(run) + 1:04d}'
    listing = '\n'.join(f'{r["id"]} | {r["parent"]} | {r["title"]} | {r["statement"]}'
                        + (f' | now {json.dumps(r["tags"], ensure_ascii=False)}' if r['tags'] else '') for r in rows)
    prompt = common.render('tags', vocabulary=_vocabulary(), leaves=listing,
                           human=json.dumps(capability.profile('human')['tags']))
    r = run_session(run, cfg, name, prompt, None,
                    {'pass': 'tag', 'prompt_sha': prompt_sha, 'leaves': len(rows), 'patterns': list(patterns)})
    spend.finish(r['credits'])
    text = ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in json_lines(r['reply'], ('id', 'tags')))
    (run.local / 'passes' / name / 'tags.jsonl').write_text(text, encoding='utf-8')
    print(run.py(KX, 'tag-apply', '--root', run.root, '--tags', '-', '--session', name, stdin=text,
                 timeout=600).strip()[-3000:], flush=True)


def _tagged_text(r):
    refs = ''.join(f'  ref [{x["evidence"] or "untyped"}] {x["source"]}; section: {x["section"] or "-"}; '
                   f'gist: {x["gist"] or "-"}\n' for x in r['refs'][:4]) or '  no refs\n'
    return (f'{r["id"]} {r["title"]} (under {r["parent"]}): {r["statement"]}\n'
            f'  tags: {json.dumps(r["tags"], ensure_ascii=False)}\n' + refs)


def tag_audit(run, cfg, *, patterns, sample, seed, max_credits):
    """One judge session checks a seeded sample of the tagged leaves below `patterns`, a verdict per tag
    (supported, plausible, unsupported, contradicted) appended to tag-audit.jsonl."""
    rows = _rows(run.py(HOST, 'leaves', '--root', run.root, '--patterns', ','.join(patterns), '--tagged',
                        '--sample', str(sample), '--seed', str(seed), timeout=600))
    jc, spend = cfg['judge'], _budget(run, 'tag-audit', max_credits)
    if not rows or not spend.start():
        print(json.dumps({'leaves': len(rows), 'ran': False}), flush=True)
        return
    name = f'a{_used(run) + 1:04d}'
    prompt = common.render('audit-tags', vocabulary=_vocabulary(), leaves='\n'.join(map(_tagged_text, rows)))
    r = run_session(run, cfg, name, prompt, None, {'pass': 'tag-audit', 'seed': seed, 'leaves': len(rows)},
                    model=jc['models'][0], effort=jc['effort'])
    spend.finish(r['credits'])
    verdicts = json_lines(r['reply'], ('id', 'tag', 'verdict'))
    with open(run.local / 'tag-audit.jsonl', 'a', encoding='utf-8') as f:
        for v in verdicts:
            f.write(json.dumps(dict(v, session=name, seed=seed, t=r.get('end')), ensure_ascii=False) + '\n')
    counts = {}
    for v in verdicts:
        counts[v['verdict']] = counts.get(v['verdict'], 0) + 1
    print(json.dumps({'session': name, 'leaves': len(rows), 'verdicts': counts}), flush=True)


def proposals(run):
    """no_fitting_parent / vocabulary / regroup reports grouped by the node they name, with their sources."""
    logs = _rows(run.py(HOST, 'logs', '--work', run.work, timeout=600))
    source = {r['session']: (r.get('source'), r.get('locator'), r.get('title'))
              for r in _jsonl(run.local / 'results.jsonl')}
    groups = {}
    for e in logs:
        a = e.get('args') or {}
        if e.get('tool') != 'kx_report' or a.get('kind') not in ('no_fitting_parent', 'vocabulary', 'regroup'):
            continue
        at = a.get('target') or a.get('node')
        src = source.get(e.get('session'), (None, None, None))
        groups.setdefault((a['kind'], at), []).append(
            {'session': e.get('session'), 'node': a.get('node'), 'note': a.get('note'), 'source': src[0],
             'locator': src[1], 'document': src[2], **({'split': a.get('split'), 'groups': a.get('groups')}
                                                       if a['kind'] == 'regroup' else {})})
    out = {'schema': 'ars.knowledge-text-proposals.v1', 'run': str(run.work),
           'note': 'Reports from text-attach sessions for the review of levels 1-3; nothing here changed the tree.',
           'counts': {}, 'items': []}
    for (kind, at), items in sorted(groups.items(), key=lambda kv: (kv[0][0], -len(kv[1]))):
        out['counts'][kind] = out['counts'].get(kind, 0) + len(items)
        out['items'].append({'kind': kind, 'at': at, 'reports': len(items), 'entries': items})
    path = run.local / 'proposals-L1-3.json'
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({'file': str(path), **out['counts'], 'places': len(out['items'])}))


def _ids(text):
    return [x for x in text.split(',') if x]


def main(argv=None):
    p = argparse.ArgumentParser(prog='text.passes', description=__doc__.splitlines()[0])
    p.add_argument('--run', required=True)
    p.add_argument('--strict', action='store_true', help='stop on a failed or unusable session')
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('cleanup')
    c.add_argument('--prompt-sha', required=True)
    c.add_argument('--batch', type=int, default=25)
    c.add_argument('--parallel', type=int, default=3)
    c.add_argument('--max-credits', type=float)
    c.add_argument('--budget', type=int, default=6)
    c.add_argument('--since', help='only nodes of attach sessions from this name on (e.g. s0085)')
    t = sub.add_parser('tally')
    t.add_argument('--prompt-sha', required=True)
    r = sub.add_parser('restructure')
    r.add_argument('--max-credits', type=float)
    r.add_argument('--prompt-sha', required=True)
    r.add_argument('--max-sessions', type=int, default=40)
    x = sub.add_parser('reattach')
    x.add_argument('--prompt-sha', required=True)
    x.add_argument('--max-credits', type=float)
    x.add_argument('--parallel', type=int, default=3)
    x.add_argument('--sessions', default='', help='only these attach sessions (comma-separated)')
    x.add_argument('--reports', help='JSONL of selected original session, note and closest node')
    x.add_argument('--blocked', action='store_true',
                   help='the concepts earlier reattach sessions reported no_fitting_parent again, instead')
    j = sub.add_parser('judge')
    j.add_argument('--max-credits', type=float)
    j.add_argument('--parallel', type=int, default=3)
    u = sub.add_parser('audit')
    u.add_argument('--sample', type=int, required=True)
    u.add_argument('--seed', type=int, default=0)
    u.add_argument('--label', default='', help='names this audit in metrics (e.g. replay, pull)')
    u.add_argument('--rows', help='audit each supplied subtree snapshot in batches')
    u.add_argument('--same-as', default='',
                   help='re-audit the categories of the audit with this label (paired), instead of a new sample')
    u.add_argument('--nodes', default='', help='re-audit these categories (comma-separated, paired)')
    u.add_argument('--repeat', type=int, default=1, help='audit each category this many times')
    u.add_argument('--max-credits', type=float)
    u.add_argument('--parallel', type=int, default=3)
    m = sub.add_parser('repair')
    m.add_argument('--prompt-sha', required=True)
    m.add_argument('--max-score', type=int, default=1)
    m.add_argument('--nodes', default='', help='repair these categories instead (comma-separated)')
    m.add_argument('--exclude', default='', help='leave these categories and their subtrees out')
    m.add_argument('--facets', action='store_true', help='re-sort the five facets of the --nodes change classes')
    m.add_argument('--notes', help='JSON {node: finding}: review findings no audit recorded')
    m.add_argument('--max-credits', type=float)
    m.add_argument('--parallel', type=int, default=3)
    u = sub.add_parser('pull')
    u.add_argument('--prompt-sha', required=True)
    u.add_argument('--n', type=int, default=20)
    u.add_argument('--since', help='leave out targets touched by a change from this ISO time on')
    u.add_argument('--targets', help='JSON lines {id, why} instead of the structural pick')
    u.add_argument('--no-web', action='store_true')
    u.add_argument('--budget', type=int, default=4, help='new nodes per session')
    u.add_argument('--corpus-paras', type=int, default=12,
                   help='the corpus stage reads at most this many paragraphs of its unit (those matching the target)')
    u.add_argument('--max-credits', type=float)
    u.add_argument('--parallel', type=int, default=3)
    tg = sub.add_parser('tag')
    tg.add_argument('--prompt-sha', required=True)
    tg.add_argument('--patterns', required=True, help='dotted leaf patterns, * = any one level (e.g. 4.3,2.*.*.2)')
    tg.add_argument('--max-credits', type=float)
    ta = sub.add_parser('tag-audit')
    ta.add_argument('--patterns', required=True)
    ta.add_argument('--sample', type=int, default=30)
    ta.add_argument('--seed', type=int, default=0)
    ta.add_argument('--max-credits', type=float)
    sub.add_parser('proposals')
    a = p.parse_args(argv)
    run, cfg = common.Run(a.run), common.load_config()
    run.strict = a.strict
    run.local.mkdir(parents=True, exist_ok=True)
    if a.cmd == 'cleanup':
        cleanup(run, cfg, a.prompt_sha, batch=a.batch, parallel=a.parallel, max_credits=a.max_credits,
                budget=a.budget, since=a.since)
    elif a.cmd == 'tally':
        names = [r['session'] for r in _jsonl(run.local / 'passes.jsonl')
                 if r.get('pass') == 'cleanup' and r.get('prompt_sha') == a.prompt_sha]
        replies = [(run.local / 'passes' / n / 'reply.txt').read_text(encoding='utf-8', errors='replace')
                   for n in names if (run.local / 'passes' / n / 'reply.txt').exists()]
        print(json.dumps(dict(tally(replies), sessions=len(names)), ensure_ascii=False))
    elif a.cmd == 'reattach':
        reattach(run, cfg, a.prompt_sha, max_credits=a.max_credits, parallel=a.parallel,
                 sessions={s for s in a.sessions.split(',') if s}, blocked=a.blocked, reports_file=a.reports)
    elif a.cmd == 'judge':
        judge(run, cfg, max_credits=a.max_credits, parallel=a.parallel)
    elif a.cmd == 'audit' and a.rows:
        audit_rows(run, cfg, a.rows, a.label, a.max_credits)
    elif a.cmd == 'audit':
        audit(run, cfg, sample=a.sample, seed=a.seed, label=a.label, max_credits=a.max_credits, parallel=a.parallel,
              same_as=a.same_as, nodes=_ids(a.nodes), repeat=a.repeat)
    elif a.cmd == 'repair':
        repair(run, cfg, a.prompt_sha, max_credits=a.max_credits, parallel=a.parallel, nodes=_ids(a.nodes),
               exclude=_ids(a.exclude), max_score=a.max_score, facets=a.facets,
               notes=json.loads(Path(a.notes).read_text(encoding='utf-8')) if a.notes else None)
    elif a.cmd == 'pull':
        pull(run, cfg, a.prompt_sha, n=a.n, since=a.since, targets=a.targets, web=not a.no_web, budget=a.budget,
             max_credits=a.max_credits, parallel=a.parallel, corpus_paras=a.corpus_paras)
    elif a.cmd == 'tag':
        tag(run, cfg, a.prompt_sha, patterns=_ids(a.patterns), max_credits=a.max_credits)
    elif a.cmd == 'tag-audit':
        tag_audit(run, cfg, patterns=_ids(a.patterns), sample=a.sample, seed=a.seed, max_credits=a.max_credits)
    elif a.cmd == 'restructure':
        restructure(run, cfg, a.prompt_sha, max_sessions=a.max_sessions, max_credits=a.max_credits)
    else:
        proposals(run)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
