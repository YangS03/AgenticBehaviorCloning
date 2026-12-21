"""Trace labelling: digests of finished agent runs in, framework-free knowledge-tree growth out.

  digest   digest.py where the traces are (no model): one run's log.md sections and commentary as numbered units
  label    sol, one request per run (schema ars.trace-cards.v1): candidate cards with a strength and the units that
           show them, and the lessons it rejected with the reason (framework / sim_only / not_transferable / weak)
  guard    code: drops a card that names framework or simulator-artefact terms, cites no unit of its run, or is
           fail_fix_success with fewer than two units
  cluster  the video pipeline's cluster step over the cards of all runs (prompts/cluster.md)
  gate     code: a cluster is kept when a member card is fail_fix_success or its members come from `gate.min_runs`
           runs or more
  judge    the video pipeline's judge, new / refines / exists against the tree (prompts/judge.md)
  review   `--until judge` stops here with rounds/r01/clusters.json; `--drop C3 C7` leaves clusters out of attach
  attach   the video pipeline's attach: kx sessions under the tree's OS lock, every write in changes.jsonl
  cite     one source card per run (trace-<run>, sections = the cited units' locators, evidence sim_verified with the
           run's robot packs) and kx_refine citations on the node a cluster went to (treeops.py; of several written
           nodes only the leaf closest to the cluster, see cite_targets)
The run dir sits on the tree host (frame_host `local`: no ssh); manifest.json records every call, its cost and the
tree writes, as in the video pipeline.

usage: python -m ars.agent_workflows_verified.flows.knowledge_growth.trace.pipeline --run DIR --config C --digests D [D ...]
       [--until label|judge] [--drop C1 C2 ...]"""
import argparse
import collections
import json
import os
import re
import subprocess
import time
from pathlib import Path

from ars.agent_workflows_verified.knowledge import store
from ars.agent_workflows_verified.flows.knowledge_growth.expand import checks, kx, session
from ars.agent_workflows_verified.flows.knowledge_growth.trace import schema
from ars.agent_workflows_verified.flows.knowledge_growth.video import pipeline as video

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / 'prompts'
RND = 1  # one round: every run's cards are clustered together

# Words a framework-free card never needs: this agent's tools and pipeline, snake_case identifiers, check ids.
FRAMEWORK = re.compile(r'\b(ars|rubric|seal(?:ed|ing)?|scorecard|log\.md|bt revision|behaviou?r tree|handoff|replay\w*'
                       r'|trial\w*|driver|task card|teacher|student|privileged|checker|prefix)\b'
                       r'|\b[a-z]+_[a-z_]+\b|\b[A-Z]{2,5}-\d+\b', re.I)
# Simulator artefacts: never a lesson about the world, in any category.
SIM_ONLY = re.compile(r'\b(solver|self-?intersect\w*|intersecting triangles|blows? up|blow-?ups?|blew up|blowing up|substeps?'
                      r'|time ?steps?|nondetermini\w*|open-loop|compile\w*|health|tunnel\w*|jitter\w*|interpenetrat\w*)\b',
                      re.I)
# Simulator vocabulary: allowed only in scene-building craft (modelling, rendering).
SIM_WORDS = re.compile(r'\b(simulat\w*|physics engine|mesh\w*|collision (?:geometry|shape|model)s?|render\w*'
                       r'|inverse kinematics|IK)\b', re.I)
TEXT_FIELDS = ('title', 'statement', 'example', 'depends_on', 'mechanism', 'applies_when')
CRAFT = ('modelling', 'rendering')


def render(name, **values):
    return video.render(name, prompts=PROMPTS, **values)


def guard(card, unit_ids):
    """'' when a labelled card may go on, else why it is dropped."""
    text = ' '.join(str(card.get(f) or '') for f in TEXT_FIELDS)
    m = FRAMEWORK.search(text)
    if m:
        return f'framework: {m.group(0)}'
    m = SIM_ONLY.search(text)
    if m:
        return f'sim_only: {m.group(0)}'
    m = SIM_WORDS.search(text)
    if m and card.get('category') not in CRAFT:
        return f'sim_only: {m.group(0)} in a {card.get("category")} card'
    units = {e.get('unit') for e in card.get('evidence') or []}
    if not units & unit_ids:
        return 'evidence: no unit of the run'
    if card.get('strength') == 'fail_fix_success' and len(units & unit_ids) < 2:
        return 'evidence: fail_fix_success with fewer than two units'
    return ''


def gate(cluster, cards_by_uid, min_runs):
    """'' when a cluster is supported enough to attach, else why not."""
    members = [cards_by_uid[u] for u in cluster['cards'] if u in cards_by_uid]
    if any(c.get('strength') == 'fail_fix_success' for c in members):
        return ''
    runs = {c['clip'] for c in members}
    if len(runs) >= min_runs:
        return ''
    return f'support: no fail_fix_success member and {len(runs)} run(s)'


def units_text(d):
    out = []
    for u in d['units']:
        head = f"[{u['id']}] {u['locator']}" + (f" (during: {u['during']})" if u.get('during') else '')
        out.append(f"{head}\n{u['text']}")
    return '\n\n'.join(out)


class TraceRun(video.Run):
    """The video pipeline's Run on the tree host itself: host commands run locally and the kx server is a local
    child, so frame_host is {"local": true, "python", "src", "repo"}."""
    prompts = PROMPTS

    def __init__(self, folder, cfg):
        super().__init__(folder, cfg)
        self.schemas.update(schema.write(self.dir / 'schemas'))
        self.m.setdefault('runs', {})

    def ssh(self, cmd, data=None, timeout=3600):
        if not self.host.get('local'):
            return super().ssh(cmd, data=data, timeout=timeout)
        r = subprocess.run(['bash', '-c', cmd], input=data, capture_output=True, timeout=timeout)
        if r.returncode:
            raise RuntimeError(f'{cmd[:120]}: ' + r.stderr.decode('utf-8', 'replace')[-1500:])
        return r.stdout.decode('utf-8', 'replace')

    def kx_config(self):
        """expand/config.json with this pipeline's leaf_language, written into the run dir for the kx servers."""
        path = self.dir / 'kx-config.json'
        cfg = dict(session.load_config(), leaf_language=self.cfg.get('leaf_language') or session.leaf_language())
        path.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding='utf-8')
        return path

    def kx_server(self, sess, budget):
        if not self.host.get('local'):
            return super().kx_server(sess, budget)
        argv = session.kx_command(self.host['python'], root=self.tree['root'], index=f'{self.hdir}/idx/{sess}.sqlite',
                                  log=f'{self.hdir}/kxlog/{sess}.jsonl', session=sess, prompt_sha=self.sha,
                                  budget=budget, config=self.kx_config())
        argv[argv.index(kx.SRC)] = self.host['src']
        return argv


def label(run, digests):
    """{run name: reply} of the label requests (a saved reply is reused)."""
    def one(d):
        wdir = run.dir / 'label' / d['run']
        saved = wdir / 'cards.json'
        if saved.exists():
            return d['run'], json.loads(saved.read_text(encoding='utf-8'))
        task = d['task'].get('text') or d['task'].get('name') or '(not recorded)'
        prompt = render('label', run=d['run'], task=task, units=units_text(d), outline=run.outline,
                        leaf_rules=session.leaf_rules())
        rec, out = run.codex('label', wdir, prompt, run.cfg['models']['label'], 'trace_cards',
                             timeout=run.cfg['timeouts']['label'])
        run.m['steps'].append(dict(rec, run=d['run']))
        if out is not None:
            saved.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
        return d['run'], out

    replies = {}
    for d, (name, out) in zip(digests, video._parallel(digests, one, run.cfg['workers']['label'])):
        if not isinstance(name, str):  # the request raised: recorded, the run goes on without it
            run.event(step='label-error', run=d['run'], error=name.get('error'))
            name = d['run']
        replies[name] = out
    return replies


def screen(run, digests, replies):
    """The cards that pass the guard, as cluster input (uid <run>:<id>, `clip` = the run), and the tally."""
    cards, tally = [], collections.Counter()
    for d in digests:
        out = replies.get(d['run']) or {}
        ids = {u['id'] for u in d['units']}
        rec = run.m['runs'].setdefault(d['run'], {})
        rec.update(proposed=len(out.get('cards') or []), dropped=[], rejected_by_model=dict(collections.Counter(
            x.get('reason') for x in out.get('rejected') or [])))
        for x in out.get('rejected') or []:
            tally['model_' + x.get('reason', '?')] += 1
        for c in out.get('cards') or []:
            tally['proposed'] += 1
            why = guard(c, ids)
            if why:
                rec['dropped'].append(dict(card=c.get('id'), title=c.get('title'), why=why))
                tally['guard_' + why.split(':')[0]] += 1
                continue
            cards.append(dict(c, uid=f"{d['run']}:{c['id']}", clip=d['run']))
    return cards, tally


def register(run, digests, units_cited):
    """One source card per run with cited units: sections = those units' locators and the cards' gists."""
    out = []
    for d in digests:
        cited = units_cited.get(d['run'])
        if not cited:
            continue
        by_id = {u['id']: u for u in d['units']}
        secs = [dict(locator=by_id[u]['locator'], gist=g) for u, g in cited.items() if u in by_id]
        card = dict(id=f"trace-{d['run']}", title=f"Agent trial run {d['run']}: {(d['task'].get('text') or '')[:100]}",
                    url=f"{d.get('host') or 'trace-host'}:{d['log']}", read_depth='full', sections=secs, run=d['run'])
        if d.get('embodiment'):
            card.update(evidence='sim_verified', embodiment=','.join(d['embodiment']))
        out.append(card)
    return run.treeops('register', out) if out else {}


def citations(cluster, cards_by_uid, by_unit, limit):
    """[{source, locator, gist, run, unit}] of a cluster: the first evidence unit of each member card, up to `limit`."""
    out = []
    for u in cluster['cards']:
        c = cards_by_uid.get(u)
        for e in (c or {}).get('evidence') or []:
            loc = by_unit.get((c['clip'], e.get('unit')))
            if loc and e.get('what'):
                out.append(dict(source=f"trace-{c['clip']}", locator=loc, gist=' '.join(str(e['what']).split())[:300],
                                run=c['clip'], unit=e['unit']))
                break
    return out[:limit]


def cite_targets(tree, cluster, nodes):
    """The nodes a cluster's evidence is cited on. When an attach wrote several nodes (a first split keeps the old
    leaf as one child; a new category gets sibling leaves), only the written leaf closest to the cluster's text is
    cited, so the old leaf and siblings the evidence does not show get no reference."""
    leaves = [n for n in nodes if n in tree and tree.get(n)['kind'] == 'leaf']
    if len(nodes) < 2 or not leaves:
        return list(nodes)
    want = {k: {'en': cluster.get(k) or ''} for k in ('title', 'statement')}
    return [max(leaves, key=lambda n: checks.similarity(tree.get(n), want))]


def finish(run, digests, cards, drop=()):
    """Attach, cite and record the kept, judged clusters (rounds/r01/clusters.json)."""
    t0 = time.time()
    cards_by_uid = {c['uid']: c for c in cards}
    saved = json.loads((run.dir / 'rounds' / 'r01' / 'clusters.json').read_text(encoding='utf-8'))
    clusters, verdicts = saved['clusters'], saved['verdicts']
    kept = [c for c in clusters if not c.get('gate') and c['id'] not in drop]
    by_unit = {(d['run'], u['id']): u['locator'] for d in digests for u in d['units']}
    if video.attach_paused(run):
        raise RuntimeError('tree writes paused (ATTACH_PAUSED)')
    goes = [c for c in kept if (verdicts.get(c['id']) or {}).get('verdict') in ('new', 'refines', 'exists')]
    units_cited = collections.defaultdict(dict)
    for c in goes:
        for e in citations(c, cards_by_uid, by_unit, run.cfg['attach']['citations_per_node']):
            units_cited[e['run']].setdefault(e['unit'], e['gist'])
    reg = register(run, digests, units_cited)
    run.attach_outcomes = []
    written, refined, review = video.attach(run, RND, kept, verdicts, cards_by_uid) if kept else ({}, {}, [])
    cites = []
    tree = store.load(run.cfg['tree']['root']) if written else None
    for c in kept:
        v = verdicts.get(c['id']) or {}
        nodes = (cite_targets(tree, c, written[c['id']]) if written.get(c['id']) else refined.get(c['id'])
                 or (v.get('nodes') if v.get('verdict') == 'exists' else []))
        for node in nodes or []:
            cites += [dict(e, node=node) for e in citations(c, cards_by_uid, by_unit,
                                                            run.cfg['attach']['citations_per_node'])]
    sess = f'{run.dir.name}-r{RND}-cite'
    cite_res = run.treeops('cite', cites, extra=['--log', f'{run.hdir}/kxlog/{sess}.jsonl', '--session', sess,
                                                 '--prompt-sha', run.sha], index='cite') if cites else []
    R = dict(round=RND, runs=[d['run'] for d in digests], cards=len(cards), clusters=len(clusters), kept=len(kept),
             dropped=sorted(drop), verdicts=dict(collections.Counter((verdicts.get(c['id']) or {}).get('verdict', 'none')
                                                                     for c in kept)),
             written=sorted({n for v in written.values() for n in v}), refined=sorted({n for v in refined.values() for n in v}),
             review=review, sources_registered=reg, attach_outcomes=run.attach_outcomes,
             citations=dict(total=len(cites), ok=sum(1 for c in cite_res if c['ok'])), s=round(time.time() - t0, 1),
             cluster_detail=[dict(id=c['id'], branch=c['branch'], level=c['level'], parent=c['proposed_parent'],
                                  title=c['title'], cards=c['cards'], gate=c.get('gate', ''),
                                  verdict=(verdicts.get(c['id']) or {}).get('verdict'),
                                  judged_parent=(verdicts.get(c['id']) or {}).get('parent'),
                                  written=written.get(c['id'], []), refined=refined.get(c['id'], []))
                             for c in clusters])
    run.m['rounds'] = [R]
    R['tree'] = run.treeops('stats', extra=['--prefix', 'trace-'], index='stats')
    run.save()
    run.event(step='round', cards=len(cards), clusters=len(clusters), kept=len(kept), written=len(R['written']),
              refined=len(R['refined']), s=R['s'])
    return R


def main(argv=None):
    p = argparse.ArgumentParser(prog='trace-pipeline', description=__doc__.splitlines()[0])
    p.add_argument('--run', required=True)
    p.add_argument('--config', action='append', default=[os.environ.get('ARS_KNOWLEDGE_TRACE_CONFIG', str(HERE / 'config.json'))],
                   help='JSON files merged over the defaults (host, tree root), later ones win')
    p.add_argument('--digests', nargs='+', required=True)
    p.add_argument('--until', choices=('label', 'judge'))
    p.add_argument('--drop', nargs='*', default=[], help='cluster ids left out of attach after review')
    a = p.parse_args(argv)
    cfg = {}
    for path in a.config:
        cfg.update(json.loads(Path(path).read_text(encoding='utf-8')))
    cfg.setdefault('host_run_root', str(Path(a.run).resolve().parent))
    run = TraceRun(a.run, cfg)
    digests = [json.loads(Path(x).read_text(encoding='utf-8')) for x in a.digests]
    run.outline = run.treeops('outline', extra=['--depth', str(cfg['outline_depth'])], index='outline')
    replies = label(run, digests)
    cards, tally = screen(run, digests, replies)
    run.m['tally'] = dict(tally)
    run.save()
    if a.until == 'label':
        return 0
    cpath = run.dir / 'rounds' / 'r01' / 'clusters.json'
    if not cpath.exists():
        clusters = video.cluster(run, RND, cards) if cards else []
        cards_by_uid = {c['uid']: c for c in cards}
        for c in clusters:
            c['gate'] = gate(c, cards_by_uid, cfg['gate']['min_runs'])
        verdicts = video.judge(run, RND, [c for c in clusters if not c['gate']]) if clusters else {}
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_text(json.dumps(dict(clusters=clusters, verdicts=verdicts), ensure_ascii=False, indent=1),
                         encoding='utf-8')
        run.save()
    if a.until == 'judge':
        return 0
    finish(run, digests, cards, set(a.drop))
    run.m['finished'] = video.now()
    run.save()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
