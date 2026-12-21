"""Start an agent session, phrase the driver's situational events, and decide what blocks the trial start and the seal.

One Session serves both workflows. Every profile is a verified profile (agent_workflows_verified/profiles): an agent
profile (the human2sim ones, the real2sim ones with the knowledge tree) runs on its base recon profile; a real2sim
recon profile (profiles/__init__.py) is its own base. The recon profile's `workflow` field names the workflow. A
session's text, its on-demand docs (ars_docs_read) and the events come from agent_workflows_verified (`assemble`);
the rubric (rubric/*.json) and both gates are shared.

The agent manages its own flow (FLOW.md, resident in the build session). The driver (agent_workflows_verified/driver) only starts the
session with the run's budget limits, sends events (trial start and result, seal warnings, budget low), runs trials
when the agent hands over a candidate, and seals. No rubric item blocks (rubric v2): the seal always completes, and the
warning and hint items that fail or stay unknown become warning cards (`warning_cards` over every module in
`seal_modules`) that the agent reads once and decides on. The TRIAL_START rows of the driver's own check run on the
candidate are recorded on the trial and never refuse it (framework requirements never void agent trials). This module fills the verified text and holds no instruction text of its own.
"""
import json
import os
from pathlib import Path
import re

from ..flows.human2sim.checks import records
from ..flows.human2sim.checks import video_analysis
from ars.agent_workflows_verified import assemble
from ars.base.contracts.agent.delegation import ROLES
from .base import CHECKS_CLI, base_profile, checker, framework_error, verdict_files
from ..rubric.loader import ForChecks, Rubric, RubricError, check_features, hint

# The recon profile every human2sim profile runs on; it is no profile of its own.
HUMAN2SIM_BASE = 'video-human'
RUN_MODES = ('full', 'scene')
# A trial starts only from a committed scene that loads, whose objects rest and that has no deep initial contact.
TRIAL_START = ('ARS-03', 'PHY-01', 'PHY-02a', 'PHY-02b', 'ROB-03')
# Rubric evidence roots (glossary "Evidence paths") that the scene's physical identity (base/project/bundle.py
# evidence_identity) covers, with the fields it leaves out: scene.json's camera rig and lighting and the entity evidence
# provenance. An item whose evidence stays inside them has the same verdict on every commit with that identity.
# 'O' mirrors base/project/bundle.py PROVENANCE.
PHYSICAL_EVIDENCE = {'S': {'camera_rig', 'lighting'}, 'O': {'params', 'limitations', 'asset_source', 'deformation'},
                     'MJCF': set(), 'pack': set(), 'manifest': set(), 'ARS run': set(), 'ARS initial/state.json': set(),
                     'initial/state.json': set()}
# Check-input paths derived from physical sources only: robot self-contacts at home + initial_joints come from the scene
# robots and their packs (checks/seal.py robot evidence).
PHYSICAL_INPUTS = {'T:robots.*.initial_contacts'}
# Fraction of any budget left at which the driver sends budget-low.
BUDGET_LOW = 0.2
# A verdict reason that names a threshold the rubric leaves unset (checks/common.py Context.th, human2sim checkers).
UNSET = re.compile(r'is not set in thresholds\.json|threshold not set')
# Editor switches (front/agent_terminal/session/config.py) and the knowledge tools' capability class.
WITHOUT_ENV, DENY_READ_ENV, KNOWLEDGE_CLASS = 'ARS_AGENT_TERMINAL_WITHOUT', 'ARS_AGENT_TERMINAL_DENY_READ', 'knowledge-read'
# What an agent command or tool call names when it reaches the tree without a denied path: a tree folder, the
# knowledge CLI, the task-tree CLIs that read the tree, the knowledge tools. Matched on text with `/` separators.
TREE_TRACE = re.compile(r'content/knowledge|\bars(?:\.exe)?\s+knowledge\b|(?:recon_agent|human2sim\.checks)\.ktree\b|ars_knowledge_', re.I)
ITEM_EVENTS = ('item/started', 'item/completed')
# The package whose CLIs the agent text names ({{module}}: `{{module}}.card`, `{{module}}.bt`).
RECON_MOD = 'ars.agent_workflows_verified.flows.human2sim.checks'


# The `{{renderer}}` line of the build and worker sessions when the driver has no host renderer choice
# (ports.renderer_choice).
RENDERER_DEFAULT_LINE = ('`auto` (stills and videos) and `check` (lighting and look checks): the host default renderers; '
                         'the render summary `renderer_choice` names the one used.')


def profile_ids():
    """The agent profiles a task.md `profile:` line can name: the verified profiles that run on another recon profile
    (a real2sim recon profile itself is routed by its own id, real2sim_ids)."""
    return sorted(p for p in assemble.profile_ids() if assemble.load(p).base != p)


def real2sim_ids():
    from ars.agent_workflows_verified.profiles import IDS
    return [p for p in IDS if p != HUMAN2SIM_BASE]


def load_profile(profile_id, rubric=None):
    """A verified profile (agent_workflows_verified/profiles) as {id, base, features, behaviour_scripts}: an agent
    profile, or a real2sim recon profile (its own base)."""
    if profile_id == HUMAN2SIM_BASE:
        raise ValueError(f'{HUMAN2SIM_BASE} is the human2sim base profile; ask for {" or ".join(profile_ids())}')
    if not assemble.is_verified(profile_id):
        raise ValueError(f'unknown agent profile {profile_id!r}; known: {", ".join(profile_ids() + real2sim_ids())}')
    verified = assemble.load(profile_id)
    data = dict(id=verified.id, base=verified.base, features=verified.features, behaviour_scripts=verified.behaviour_scripts)
    check_features(rubric or Rubric(), data['features'])
    return data


def select(task_text):
    """The agent profile (profile_ids) a task.md first line `profile: <id>` names, or None. A UTF-8 BOM before it (a
    Windows editor's) is ignored: it must not send a human2sim input to real2sim."""
    task_text = task_text.removeprefix('\ufeff')
    first = task_text.splitlines()[0] if task_text else ''
    match = re.fullmatch(r'profile:\s*(\S+)\s*', first)
    return match[1] if match and match[1] in profile_ids() else None


def resolve_mode(agent, mode=None):
    """Validate and resolve the pipeline run mode ('full' or 'scene'). 'scene' cuts human2sim at the existing
    build_handoff boundary and runs the scene-seal wrap-up stage without changing profiles, rubrics, or prompts."""
    if mode is None:
        return 'full'
    if mode not in RUN_MODES:
        raise ValueError(f'unknown run mode {mode!r}; expected one of {", ".join(RUN_MODES)}')
    if mode == 'scene' and (agent is None or agent.workflow != 'human2sim'):
        raise ValueError('mode "scene" is only supported for human2sim profiles')
    return mode


def from_task(task_text):
    """A Session when task.md selects an agent profile (profile_ids), else None (the run routes to a real2sim profile)."""
    profile_id = select(task_text)
    return Session(profile_id) if profile_id else None


def robot_line(spec):
    """start.md's robot sentence: provisioning status `agent` (no library entry resolved) leaves composing to the agent."""
    details = [spec['status'] + ': ' + spec['reason'], *(r['scene']['name'] + ': ' + r['scene']['pack'] for r in spec['robots'])]
    details = 'robot_spec.json (' + '; '.join(details) + ')'
    if 'draw' in spec:
        wanted = {k: v for k, v in spec['draw']['requirements'].items() if k != 'schema'}
        return ('No robot is given, ' + details + '; compose and check candidates and draw the robot with '
                '`ars_scene_set_robots` `draw` (refs/motion.md#robots-and-bases), then work with the drawn robot'
                + ('. Robot requirements (taxonomy ids): ' + json.dumps(wanted) if wanted else ''))
    if spec['status'] == 'agent':
        return ('No robot is pre-assembled, ' + details + '; compose the robots the task names (`ars_robot_compose`, '
                'capability tree 4.2) and add them with `ars_scene_set_robots` before the first trial')
    return 'Robots are pre-assembled: ' + details


def _names(item):
    return [item['checker']] if isinstance(item['checker'], str) else item['checker'] or []


def _modules(item):
    """Checker modules that write this item: shared `checks.<module>:run` as `<module>`, human2sim's as `h2s.<module>`."""
    return {c.removeprefix('checks.').split(':')[0] for c in _names(item) if c.startswith(('checks.', 'h2s.'))}


def _issued(item):
    """What an agent item (Codex app-server) issued: a command and its cwd, a tool and its arguments, changed paths."""
    kind = item.get('type')
    if kind == 'commandExecution':
        return [str(item.get('command') or ''), str(item.get('cwd') or '')]
    if kind == 'mcpToolCall':
        return [str(item.get('tool') or ''), json.dumps(item.get('arguments'), ensure_ascii=False)]
    if kind == 'fileChange':
        return [str(c.get('path') or '') for c in item.get('changes') or []]
    return []


def _slashed(text):
    return re.sub(r'[\\/]+', '/', text).lower()


def reason_text(row):
    return f"{row['id']}: {row['verdict']}: {row['reason']}"


def physical_evidence(item):
    """Whether every evidence path of a rubric item is inside the physical identity (PHYSICAL_EVIDENCE): `root` alone
    reads the root's physical part, `root:a,b` reads those fields; an unknown root or excluded field is outside."""
    for part in filter(None, (p.strip() for p in str(item['evidence']).split(';'))):
        if part in PHYSICAL_INPUTS:
            continue
        root, _, fields = part.partition(':')
        excluded = PHYSICAL_EVIDENCE.get(root.strip())
        if excluded is None or {f.strip().split('.')[0].split('[')[0] for f in fields.split(',') if f.strip()} & excluded:
            return False
    return True


def knowledge_env(knowledge_tree, denied):
    """Editor environment for an agent's knowledge access: queries only scoped; without the knowledge_tree feature the
    knowledge tools are withheld and `denied()` paths are unreadable (Session.editor_env, the rollout command)."""
    env = {'ARS_KNOWLEDGE_SCOPED': '1'}
    if not knowledge_tree:
        env.update({WITHOUT_ENV: KNOWLEDGE_CLASS, DENY_READ_ENV: os.pathsep.join(denied())})
    return env


def denied_paths(owner):
    """The paths a run without the tree denies its agent: the launch's ARS_AGENT_TERMINAL_DENY_READ and
    store.content_paths(). Raises when the tree root is not among them (a launch snapshot without the checkout and
    without ARS_CATALOGUE_ROOT or ARS_KNOWLEDGE_ROOT would otherwise deny nothing)."""
    from ars.agent_workflows_verified.knowledge.store import content_paths, default_root
    paths = content_paths()
    if default_root().resolve() not in paths:
        raise RuntimeError(f'{owner}: the knowledge tree {default_root()} does not exist, so its agent cannot be '
                           'denied it; set ARS_CATALOGUE_ROOT or ARS_KNOWLEDGE_ROOT to the tree in use')
    return [p for p in (os.environ.get(DENY_READ_ENV) or '').split(os.pathsep) if p] + list(map(str, paths))


class Session:
    # Every profile is verified; kept for callers that still branch on it (pipeline.py of other branches).
    verified = True

    def __init__(self, profile_id):
        self.rubric = Rubric()
        self.profile = load_profile(profile_id, self.rubric)
        self.id = profile_id
        self.base = base_profile(self.profile['base'])
        self.features = self.profile['features']
        self.workflow = self.base['workflow']

    def feature(self, name):
        return self.rubric.feature(self.features, name)

    def applies(self, item_id):
        """Whether a rubric item applies to this profile's features."""
        return item_id in self.rubric.by_id and item_id not in self.rubric.not_applicable(self.features)

    def feature_values(self):
        """Every profile feature with its value (defaults included): the run record states them (summary.json)."""
        return {name: self.feature(name) for name in self.rubric.selectors['features']}

    def _checkable(self):
        return [i for i in self.rubric.applicable(self.features) if 'pending' not in i]

    def seal_modules(self):
        """Every base-profile check module that writes an applicable, non-pending item; the seal runs all of them."""
        return sorted(set().union(*map(_modules, self._checkable())) & set(self.base['checks']))

    def own_modules(self):
        """human2sim's own checker modules (`h2s.<module>`) that write an applicable, non-pending item."""
        return sorted(m for m in set().union(*map(_modules, self._checkable())) if m.startswith('h2s.'))

    def for_checks(self):
        """This rubric as the shared checkers and scorecard read it: its thresholds, items and applicability."""
        return ForChecks(self.rubric, self.features)

    def checks_command(self):
        """`python` arguments the driver puts before its own for a shared check run with this rubric (checks.py)."""
        return ('-m', CHECKS_CLI, '--profile', self.id, '--shared-only')

    def own_verdicts(self, scene, verdicts=(), plan=None, start=None, ids=None):
        """{module: verdict rows} of human2sim's own checkers for the applicable items; the driver adds them at the seal.

        `verdicts` are the shared checkers' rows (HUM-10 reads TSK-01); `plan` is {store, plan_id} of the trial plan;
        `start` judges a Goal on the accepted trial's initial state (HUM-18, card.start_problems). `ids` keeps only these items
        (and the modules that write them).
        """
        out, context = {}, dict(verdicts=list(verdicts), plan=plan, start=start)
        for module in self.own_modules():
            items = [i['id'] for i in self._checkable() if module in _modules(i) and (not ids or i['id'] in ids)]
            if items:
                out[module] = checker(module + ':run')(scene, items, self.rubric.thresholds, context)
        return out

    def trial_start_modules(self):
        """The check modules that write the TRIAL_START items."""
        return sorted(set().union(*(_modules(self.rubric.by_id[i]) for i in TRIAL_START)))

    def trial_start_reusable(self):
        """(reusable TRIAL_START items, modules to re-run) when the physical identity is unchanged since the last
        trial-start check run: an item whose evidence is all physical keeps its verdict; the modules that write any
        other TRIAL_START item (one that reads the check inputs, records or log) run again."""
        reusable = {i for i in TRIAL_START if physical_evidence(self.rubric.by_id[i])}
        rerun = set().union(*(_modules(self.rubric.by_id[i]) for i in TRIAL_START if i not in reusable))
        return reusable, sorted(rerun)

    def editor_env(self):
        """Environment of the editor whose tools this agent calls: knowledge queries only scoped, never broad (
        front/agent_terminal/tools/knowledge.py SCOPED_ENV). Without the knowledge_tree feature no session gets the
        knowledge tools, and the agent's sandbox may not read the tree (store.content_paths) nor what the launch denies."""
        return knowledge_env(self.feature('knowledge_tree'), self.denied)

    def denied(self):
        """The paths a run without the tree denies its agent: the launch's ARS_AGENT_TERMINAL_DENY_READ and
        store.content_paths(). Raises when the tree root is not among them (a launch snapshot without the checkout and
        without ARS_CATALOGUE_ROOT or ARS_KNOWLEDGE_ROOT would otherwise deny nothing)."""
        return denied_paths(self.id)

    def tree_access(self, run_root):
        """Contamination audit of a run without the tree (summary.json `tree_access`): 'none', or up to 20 agent
        commands, tool calls and file changes in the run's session logs that name a denied path or match TREE_TRACE."""
        from ars.base.contracts.agent.log_codec import records as log_records
        denied = [_slashed(p) for p in self.denied()]
        found, seen = [], set()
        for path in sorted(Path(run_root).glob('**/agent/session-*/rpc.jsonl')):
            for row in log_records(path):
                msg = row.get('msg') if row.get('dir') == 'in' else None
                params = msg.get('params') if isinstance(msg, dict) and msg.get('method') in ITEM_EVENTS else None
                item = params.get('item') if isinstance(params, dict) else None
                if not isinstance(item, dict) or (path, item.get('id')) in seen:
                    continue
                issued = ' '.join(_issued(item))
                text = _slashed(issued)
                if any(d in text for d in denied) or TREE_TRACE.search(text):
                    seen.add((path, item.get('id')))
                    found.append(f"{path.parent.name} {item['type']}: {issued[:200]}")
        return found[:20] or 'none'

    def route_text(self, task_text):
        """task.md with its first line naming the base recon profile, so routing, workspace and checks run on it."""
        lines = task_text.splitlines(keepends=True)
        return f"profile: {self.profile['base']}\n" + ''.join(lines[1:])

    def task_body(self, task_text):
        """task.md without its `profile:` line: the task text the agent and the input summary see."""
        lines = task_text.removeprefix('\ufeff').splitlines(keepends=True)
        return ''.join(lines[1:]) if lines and re.fullmatch(r'profile:\s*\S+\s*', lines[0]) else task_text

    def start(self, docs, **values):
        """The build session's opening text (its manifest's resident FLOW.md and sessions part); its docs are written
        under `docs` for ars_docs_read and its record into `<docs>/../bundle.json`."""
        return self.session_prompt('build', docs, **self._start_values(docs, values))

    def _start_values(self, docs, values):
        """The build session's values: the driver's, with the robot sentence, the records and docs directories and the
        checkout (`<ARS>` in links)."""
        from ars.agent_workflows_verified.knowledge.links import repo_root
        values = dict(values)
        values.setdefault('video_analysis', records.path(values['scene_root'], video_analysis.NAME))
        values.setdefault('video_analysis_note', '')
        return dict(values, robot_spec=robot_line(values['robot_spec']), records_dir=records.root(values['scene_root']),
                    ars_root=repo_root().as_posix(), docs_dir=Path(docs).as_posix())

    def session_prompt(self, name, docs=None, bundle=None, **values):
        """The opening text of session `name` (its manifest's sessions: build, video, worker, ...), with that
        session's docs written under `docs` for ars_docs_read and its record in `bundle` (default
        `<docs>/../bundle.json`)."""
        values = {'module': RECON_MOD, 'renderer': RENDERER_DEFAULT_LINE, **values}
        return assemble.session(self.id, name, values, docs=docs, bundle=bundle).text

    def delegation(self, docs, **values):
        """The build session's delegate config (service.start `delegation`, which lists the ars_delegate tools) when the
        profile's variant has worker sessions, else None. The variant is the delegation mode: `single-worker` has one
        kind of worker (session `worker`, no roles); `multi-worker` has the roles in base/contracts/agent/delegation.py ROLES (sessions `builder`,
        `finisher`; ars_delegate `role`, the first by default). A worker's opening text is its role's session filled
        with the delegate's values (worker_id, role, brief, budget_tokens, result_path, ...) and `values`
        (scene_root); its docs go to `docs`, the build session's docs dir that ars_docs_read reads."""
        sessions = assemble.load(self.id).manifest['sessions']
        roles = [r for r in ROLES if r in sessions]
        if 'worker' not in sessions and not roles:
            return None
        shared = dict(values, records_dir=records.root(values['scene_root']), docs_dir=Path(docs).as_posix())

        def prompt(given):
            given = dict(given)
            return self.session_prompt(given.pop('role', None) or (roles[0] if roles else 'worker'), docs,
                                       **{**shared, **given})
        # The single-worker mode runs its workers one at a time (more calls queue).
        return {'prompt': prompt, 'roles': roles or None, **({} if roles else {'max_workers': 1})}

    def video_prompt(self, bundle=None, **values):
        """The phase-1 session's text: the task input, the frame commands and the understanding instructions, and no
        docs (flows/human2sim/flow.py video_session, flows/human2sim/checks/video_analysis.py)."""
        return self.session_prompt('video', bundle=bundle, **dict(values, records_dir=records.root(values['scene_root'])))

    def event(self, name, **values):
        return assemble.event(self.id, name, values)

    def budget_note(self, usage, caps, sent):
        """The budget-low event text for caps that newly have less than BUDGET_LOW left, else ''.

        `sent` holds the cap names already reported: each crossing is sent once, and its name is added to `sent`.
        """
        low = {k: (usage.get(k, 0), cap) for k, cap in caps.items()
               if k not in sent and cap and cap - usage.get(k, 0) < BUDGET_LOW * cap}
        if not low:
            return ''
        sent.update(low)
        return self.event('budget-low', used=json.dumps({k: u for k, (u, _) in low.items()}),
                          caps=json.dumps({k: c for k, (_, c) in low.items()}),
                          left=json.dumps({k: c - u for k, (u, c) in low.items()}))

    def trial_start_rows(self, verdicts, ran=None):
        """The TRIAL_START rows the driver records on a trial (they never refuse it).

        A fail is always a row; an unknown verdict is one when its reason names an unset threshold (an item without a
        verdict is no row: the seal's warning cards list it). A trial-start module that wrote no verdicts file (`ran`: the modules that did; None
        skips this) is one unknown row. Rows that are framework errors (checks/common.py framework_error: an unset
        threshold, a module without verdicts, a checker crash) are recorded as framework diagnostics.
        """
        items = [self.rubric.by_id[i] for i in TRIAL_START]
        rows = [r for r in self._rows(verdicts, items, unknown=True) if r['verdict'] == 'fail'
                or UNSET.search(str(r['reason'] or ''))]
        rows += [dict(id=f'checks.{m}', target=None, verdict='unknown', reason='check module did not run (no verdicts file)')
                 for m in self.trial_start_modules() if ran is not None and m not in ran]
        return self.hinted(rows)

    def hinted(self, rows):
        """Rows with their item's `fix` and `doc` (rubric records), so the agent reads how to repair each."""
        return [r if r['id'] in ('PHY-02a', 'PHY-02b') else
                dict(r, **hint(self.rubric.by_id.get(r['id'], {}), knowledge=False)) for r in rows]

    def knowledge_pointer(self, scene_root, trial):
        """trial-failed's knowledge lines (bt.pointer) for the sub-goals whose plan steps' Goals never held in this
        trial (trial['plan_steps']); '' without the knowledge tree."""
        if not self.feature('knowledge_tree'):
            return ''
        from ..flows.human2sim.checks.bt import pointer
        return pointer(scene_root, [s['id'] for s in trial.get('plan_steps') or () if s.get('step') is None])

    def knowledge_feedback(self, scene_root):
        """knowledge-feedback.json for the run output (bt.feedback), or None without the knowledge tree or when the
        records do not read (it is optional: it never fails a completed seal)."""
        if not self.feature('knowledge_tree'):
            return None
        from ..flows.human2sim.checks.bt import feedback
        try:
            return feedback(scene_root)
        except Exception:
            return None

    def trial_refusal(self, scene, commit, reuse_from=None):
        """trial_start_rows for the verdicts the driver's pre-trial check run wrote for this commit. With `reuse_from`
        (an earlier commit of the same physical identity whose trial-start checks ran), the reusable items'
        (trial_start_reusable) verdicts come from that commit and only the re-run modules from this one."""
        modules = self.trial_start_modules()
        if reuse_from is None:
            found = verdict_files(scene, commit, modules, phase='pre-trial')
            return self.trial_start_rows([v for rows in found.values() for v in rows], ran=list(found))
        reusable, rerun = self.trial_start_reusable()
        fresh = verdict_files(scene, commit, rerun, phase='pre-trial')
        kept = verdict_files(scene, reuse_from, [m for m in modules if m not in rerun], phase='pre-trial')
        rows = [v for found in fresh.values() for v in found]
        rows += [v for found in kept.values() for v in found if v['id'] in reusable]
        return self.trial_start_rows(rows, ran=[*fresh, *kept])

    def warning_cards(self, verdicts, ran, modules=()):
        """Warning cards of the seal (rubric v2: nothing blocks; the agent reads them once and decides).

        One card per fail or unknown verdict of an applicable, non-pending warning or hint item whose checker module ran
        (`ran`) or was expected (`modules`); an item without a verdict from a module that ran is one unknown card.
        Report items never make a card. A card carries what the agent needs to decide: the property (item text), its
        target, the measured value against the threshold and where it comes from, the impact, who acts (`framework`
        for a framework error: an unset threshold, a module without verdicts, a checker crash; else `agent`), the fix
        and doc pointers and the rework cost.
        """
        expected = set(ran) | set(modules)
        items = [i for i in self._checkable() if i['level'] in ('warning', 'hint') and _modules(i) & expected]
        by_key = {}
        for v in verdicts:
            by_key.setdefault(v['id'], []).append(v)
        cards = []
        for item in items:
            found = by_key.get(item['id']) or [dict(id=item['id'], target=None, verdict='unknown',
                                                     reason='no checker verdict')]
            for v in found:
                if v['verdict'] not in ('fail', 'unknown') or v.get('report_only'):
                    continue
                th = self.rubric.thresholds.get(item['id'])
                cards.append(dict(
                    id=item['id'], level=item['level'], property=item['text'], target=v.get('target'),
                    verdict=v['verdict'], measure=v.get('measure'), threshold=th if isinstance(th, dict) else None,
                    threshold_source=item['threshold_source'], where=v.get('where') or v.get('target'),
                    impact=item['impact'], actor='framework' if framework_error(v) else 'agent',
                    rework_cost=item['rework_cost'],
                    reason=str(v.get('reason') or ('missing evidence' if v['verdict'] == 'unknown' else v.get('measure'))),
                    **hint(item, knowledge=False)))
        return cards

    @staticmethod
    def _rows(verdicts, items, unknown):
        rows = []
        for item in items:
            found = [v for v in verdicts if v['id'] == item['id']]
            if not found and unknown:
                rows.append(dict(id=item['id'], target=None, verdict='unknown', reason='no checker verdict'))
            for v in found:
                if v['verdict'] == 'fail':
                    rows.append(dict(id=v['id'], target=v.get('target'), verdict='fail', reason=str(v.get('reason') or v.get('measure'))))
                elif unknown and v['verdict'] == 'unknown':
                    rows.append(dict(id=v['id'], target=v.get('target'), verdict='unknown', reason=v.get('reason') or 'missing evidence'))
        return rows
