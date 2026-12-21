"""A pipeline stage: its budget, usage and records, the run's file helpers, and the recon stage's workspace setup."""
import asyncio
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

from ars.base.contracts.agent import budgets
from ars.base.contracts.agent.log_codec import records
from ars.base.contracts.agent.usage import USAGE_FIELDS, Outages, charged_tokens
from ars.agent_workflows_verified import profiles
from ars.agent_workflows_verified.driver import run_profile

# Stage limits: `stages` in base/contracts/agent/budgets.json, set per run by --budget-file (budgets.resolve). Token limits
# count output tokens only: ars.base.contracts.agent.usage.charged_tokens.
FINISHED = {'succeeded', 'skipped'}
# Consecutive continue turns without a workspace file change or state-changing ARS tool call -> blocked.
STALL_TURNS = 2
STATE_KEYS = ('generation', 'step', 'history_version', 'sequence')
# Framework requirements are our bar, not the agent's: a violation is a line in the run's
# FRAMEWORK_BUGS file (Pipeline.framework_bug) for our bug queue and never voids or blocks the agent's run. A driver
# infrastructure error is retried INFRA_RETRIES times (INFRA_DELAYS s apart), then the stage ends as framework_error.
FRAMEWORK_BUGS = 'framework-bugs.jsonl'
INFRA_RETRIES = 2
INFRA_DELAYS = (30, 120)
BUDGET_UNITS = dict(tokens='output tokens', wall_s='s wall time', sim_steps='simulation steps')


class FrameworkError(RuntimeError):
    """A driver infrastructure error that persisted through its retries: the stage ends as framework_error."""


class BudgetLimit(RuntimeError):
    pass


class BlockedHandoff(RuntimeError):
    def __init__(self, handoff):
        self.handoff = handoff
        super().__init__(handoff.get('reason') or 'recon blocked: see required_environment_changes and remaining_dependencies')


def framework_bug(out, stage, kind, reason, **fields):
    """One framework diagnostic: a line in `out`/FRAMEWORK_BUGS (our bug queue) and in the stage record
    (framework_diagnostics); the same row is written once per stage. Returns the row."""
    row = dict(kind=kind, reason=str(reason), **fields)
    seen = getattr(stage, 'framework', None)
    if seen is not None:
        if row in seen:return row
        seen.append(row)
    if out is not None:
        line = dict(schema='ars.framework-bug.v1', at=time.time(), stage=getattr(stage, 'name', None),
                    log_dir=str(getattr(stage, 'root', '')), **row)
        with (Path(out)/FRAMEWORK_BUGS).open('a', encoding='utf-8') as file:
            file.write(json.dumps(line, ensure_ascii=False, default=str)+'\n')
    return row


async def infra_retry(run, stage, kind, reason, **fields):
    """A driver infrastructure error (not the agent's): a framework diagnostic, then a retry after INFRA_DELAYS;
    after INFRA_RETRIES retries since the last trial that finished, FrameworkError ends the stage as framework_error."""
    run.framework_bug(stage, kind, reason, attempt=stage.infra_retries+1, **fields)
    if stage.infra_retries >= INFRA_RETRIES:
        raise FrameworkError(f'{kind}: {reason} (after {INFRA_RETRIES} retries)')
    await asyncio.sleep(INFRA_DELAYS[min(stage.infra_retries, len(INFRA_DELAYS)-1)])
    stage.infra_retries += 1


def stalled(stage, problem, idle):
    """Block the stage after STALL_TURNS continue turns without progress."""
    if idle >= STALL_TURNS:
        stage.reason = f'{problem}; stalled: {idle} continue turns without progress'
        stage.blocked = dict(status='blocked', reason=stage.reason)
        raise BlockedHandoff(stage.blocked)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def read_request(path, fields=(), expect={}):
    """An agent-written request: a JSON object with `fields` and the `expect` values; ValueError says what is wrong."""
    value = read(path)
    if not isinstance(value, dict):raise ValueError('must be a JSON object')
    if missing := [key for key in (*fields, *expect) if key not in value]:raise ValueError('missing '+', '.join(missing))
    if wrong := [f'{key} must be {want!r}' for key, want in expect.items() if value[key] != want]:raise ValueError('; '.join(wrong))
    return value


def reject(path, error):
    """Moves an invalid agent-written request aside; the returned text goes back to the agent."""
    path.replace(path.with_name(path.stem+'.rejected'+path.suffix))
    return f'{path} was rejected and moved aside: {error}. Correct it and write it again atomically.'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_records(folder, records):
    """Raise when a recorded file ({path: sha256}) changed or went, or `folder` gained a file."""
    changed = {p for p, sha in records.items() if not p.is_file() or digest(p) != sha}
    changed.update(p for p in folder.rglob('*') if p.is_file() and p not in records)
    if changed:
        raise RuntimeError('replay records changed: '+', '.join(sorted(map(str, changed))))


@contextmanager
def environment(values):
    previous = {key: os.environ.get(key) for key in values}
    for key, value in values.items():
        if value is None:os.environ.pop(key, None)
        else:os.environ[key] = str(value)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:os.environ.pop(key, None)
            else:os.environ[key] = value


def footprint(root):
    """Workspace files: scene tools, commits, scripts and evidence all land here, so a change is progress."""
    return {str(p): (s.st_mtime_ns, s.st_size) for p in Path(root).rglob('*') if p.is_file() for s in (p.stat(),)}


def tool_progress(directory):
    """Completed ARS tool calls in the run's tools.jsonl that moved step/generation/history (scene and plan writes
    land in workspace files, which footprint() covers)."""
    count = 0
    for path in Path(directory).glob('agent/**/tools.jsonl'):
        for row in records(path, metadata_only=True):
            before, after = row.get('before') or {}, row.get('after') or {}
            count += row.get('status') == 'completed' and any(before.get(k) != after.get(k) for k in STATE_KEYS)
    return count


def _stamp():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


class Stage:
    def __init__(self, root, name, ports, limits=None):
        """`limits`: the run's budgets.resolve() (its defaults when None); the stage enforces `stages.<name>`."""
        self.ports = ports
        self.root, self.name = Path(root), name
        self.limits = budgets.resolve() if limits is None else limits
        own = budgets.section(self.limits, 'stages.'+name)
        self.caps = {key: value for key, value in own.items() if key != 'max_resumes' and value is not None}
        self.max_resumes = own['max_resumes']
        self.resumes = 0  # transport failures in a row (Editor.recover); a turn that completes normally resets it
        self.started = time.monotonic()
        self.tokens, self.raw, self.turns = {}, {}, set()
        self.services = {}
        self.reason = None
        self.blocked = None
        self.seal_blocked = None
        self.outcomes = []
        self.last_usage = {}
        self.budget_low = set()  # caps whose budget-low event was sent (human2sim)
        self.success = None  # recon: the last successful trial the driver may auto-finalize (seal.auto_finalize)
        self.early_final = None  # recon: the final video render started at that success (seal.start_final_video)
        self.framework = []  # framework diagnostics of this stage (framework_bug), in the stage record
        self.infra_retries = 0  # driver infrastructure retries (infra_retry, Editor.recover), at most INFRA_RETRIES
        self.env = {}  # extra environment of this stage's child commands (Pipeline.child_env)
        self.outages = Outages()  # agent backend outages: not counted as wall time

    def sample(self, identity, service):
        # usage_sessions: ended and delegated-worker sessions too (a worker can end between two samples); one that
        # this stage never saw running is not its usage.
        for session in getattr(service, 'usage_sessions', service.running)():
            backend = session.backend
            thread = getattr(backend, 'thread', None)
            key = (identity, session.number, thread)
            if not getattr(session, 'active', True) and key not in self.tokens:
                continue
            usage = getattr(backend, 'usage', None)
            if usage is not None:
                self.tokens[key] = max(self.tokens.get(key, 0), charged_tokens(usage))
                self.raw[key] = {k: max(self.raw.get(key, {}).get(k, 0), usage.get(k) or 0) for k in USAGE_FIELDS}
            turn = getattr(backend, 'turn', None)
            if turn is not None:self.turns.add((*key, turn))

    def usage(self):
        for identity, service in self.services.items():self.sample(identity, service)
        outage = self.outages.seconds()
        return dict(wall_s=time.monotonic()-self.started-outage, outage_s=outage, outages=len(self.outages.spans),
                    tokens=sum(self.tokens.values()), turns=len(self.turns),
                    **{k: sum(raw[k] for raw in self.raw.values()) for k in USAGE_FIELDS})

    def tokens_left(self):
        """Remaining stage token budget (cap - used), or None when tokens are uncapped."""
        cap = self.caps.get('tokens')
        if cap is None:
            return None
        return max(0, int(cap) - int(self.usage()['tokens']))

    def check(self):
        blocked = self.root/'workspace/handoff.blocked.json'
        if self.name == 'recon' and blocked.is_file():
            self.blocked = read(blocked)
            error = BlockedHandoff(self.blocked)
            self.reason = str(error)
            raise error
        usage = self.last_usage = self.usage()
        if self.name == 'episodes':
            # One editor per episode: its sessions' tokens against the per-episode cap.
            per = {}
            for (identity, *_), value in self.tokens.items():per[identity] = per.get(identity, 0)+value
            usage['tokens'] = max(per.values(), default=0)
        for key, cap in self.caps.items():
            if usage[key] > 0 and usage[key] >= cap:
                self.reason = f'budget:{key}: used={usage[key]} cap={cap}; limit '+budgets.where(self.limits, f'stages.{self.name}.{key}')
                raise BudgetLimit(self.reason)

    async def watch(self):
        while True:
            if self.reason:
                raise BlockedHandoff(self.blocked) if self.blocked is not None else BudgetLimit(self.reason)
            self.check()
            await asyncio.sleep(.05)

    async def command(self, *args):
        """Runs `python -B args`; commands.log gets its output between a start and an end line with the wall time."""
        path, started = self.root / 'commands.log', time.monotonic()
        with path.open('ab') as log:
            log.write(f'== {_stamp()} start: {" ".join(map(str, args))[:300]}\n'.encode())
            log.flush()
            proc = await asyncio.create_subprocess_exec(sys.executable, '-B', *map(str, args),
                stdout=log, stderr=log, start_new_session=os.name != 'nt', env={**os.environ, **self.env} if self.env else None)
            try:
                code = await proc.wait()
            finally:
                if proc.returncode is None:
                    await asyncio.to_thread(self.ports.kill_tree, proc.pid)
                    await proc.wait()
                log.write(f'== {_stamp()} end: exit {proc.returncode} after {time.monotonic()-started:.1f} s\n'.encode())
            if code:raise RuntimeError(f'command exited {code} ({run_profile.last_error(path)}): {args}; log: {path}')


def phase_records(phases, usage):
    """The recon stage record's `phases`: the phases a flow ran before its build (human2sim's video analysis) as
    recorded and `build`, the rest of the stage's usage (the stage usage counts them all)."""
    before = [phase.get('usage', {}) for phase in phases.values()]
    return dict(phases, build=dict(usage={key: value-sum(u.get(key, 0) for u in before) for key, value in usage.items()}))


async def recon_workspace(run, stage, *, adjust=None, scene_robots=None):
    """The recon stage's workspace: the inputs summary and provisioned robots (prepare_inputs with the flow's
    `adjust`), the inputs manifest, the check environment, the scene repo (`scene_robots(run, scene, robots)` adds the
    flow's robots after `rec init`) and the plan store. Returns (workspace, scene, plan store, handoff path, prompt
    values, {input file: sha256})."""
    workspace = stage.root/'workspace'
    workspace.mkdir()
    scene = workspace/'scene'
    output = workspace/'checks'
    robots, inputs_summary = prepare_inputs(run, workspace, adjust)
    manifest = workspace/'manifest.json'
    write(manifest, dict(files=[dict(path=os.path.relpath(p, manifest.parent), sha256=digest(p))
        for p in sorted(run.inputs.rglob('*')) if p.is_file()]))
    replay_inputs = {p: digest(p) for p in run.inputs.rglob('*') if p.is_file()}
    env = workspace/'env.json'
    # git: agent shells run without git on PATH (codex.without_git); the recon checks they start use this one
    # task: the agent's task.json, whose Goal names the task-relevant objects (checks/scope.py)
    # robot_spec: the provisioned robots, for `<C> --robot-evidence` (driver/checks.py)
    # trial_budgets: the recon trial's limits (the run's episode limits, tokens from the recon stage) for checks/task.py
    settings = dict(ars_python=(getattr(run.ports, 'warm_python', None) or (lambda path: path))(sys.executable), real_python=sys.executable, ars_src=str(run.source_root), ars_candidate=run.candidate,
                    git=shutil.which('git'), task=str(workspace/'task.json'), robot_spec=str(workspace/'robot_spec.json'),
                    trial_budgets=dict(budgets.section(run.limits, 'episode'), tokens=stage.caps['tokens']),
                    behaviour_scripts=run.agent.profile['behaviour_scripts'])  # ars_python: warm (a preloaded worker runs each call) when ports.warm_python has it
    write(env, settings)
    await stage.command('-m', 'ars.agent_workflows_verified.scene_tools.rec', 'init', scene,
        '--inputs', run.inputs, '--manifest', manifest, '--output-root', output, '--env', env,
        '--profile', run.profile['id'])
    if scene_robots is not None:
        scene_robots(run, scene, robots)
    run.ports.SceneRepo.open(scene/'scene.json').prepare_agent_dir()
    recon = workspace/'scene.arsrecon'
    store = workspace/'plan-store'
    await stage.command('-m', 'ars', 'recon', 'pack', scene, '--out', recon)
    await stage.command('-m', 'ars', 'project', 'unpack', recon, store)
    handoff = workspace/'handoff.json'
    values = dict(task_text=run.task_text, inputs_dir=run.inputs, manifest=manifest,
        scene_root=scene, output_root=output, env_config=env, robot_spec=robots, inputs_summary=inputs_summary,
        budgets=budget_text(stage.caps))
    stage.run_dirs = []
    return workspace, scene, store, handoff, values, replay_inputs


def prepare_inputs(run, workspace, adjust=None):
    """The inputs summary and the provisioned robots of a recon workspace; `adjust(run, robots, summary, path)` is the
    flow's change to both before robot_spec.json is written (returns the summary). Returns (robots, compact summary)."""
    from ars.agent_workflows_verified.driver.input_summary import summarize, compact
    summary = summarize(run.inputs, run.task_text)
    path = workspace/'inputs_summary.json'
    write(path, summary)
    robots = run.ports.provision_robots(run.task_text, run.repo, run.out)
    if adjust is not None:
        summary = adjust(run, robots, summary, path)
    write(workspace/'robot_spec.json', robots)
    run.summary['robot_provisioning'] = robots
    return robots, compact(summary, path)


def recon_prompt(run, profile, values, workspace, store, handoff, profile_values=None):
    """The build session's first prompt for `profile` (its flow's sessions/build.md: the handoff of its trial mode and
    the trees' top level are lines there). `profile_values(run, profile, values)`: the flow's extra prompt values."""
    from ars.agent_workflows_verified.driver import session as human2sim
    values = dict(values, task_path=workspace/'task.json', handoff_path=handoff, plan_store=store,
                  tree_overview=tree_overview(run), renderer=renderer_line(run))
    if profile_values is not None:
        values = dict(values, **profile_values(run, profile, values))
    # A route choice other than the running profile gets its own profile's lines (Session.start).
    agent = run.agent if run.agent.profile['base'] == profile['id'] else human2sim.Session(profile['id'])
    return agent.start(workspace/'agent', **values)


def renderer_line(run):
    """The build session's `{{renderer}}` line: the host's renderer choice (ports.renderer_choice, the render registry's
    host_choice: OVRTX or Nyx, ARS_RENDERER_PREFERENCE auto|ovrtx|nyx per host or run), the one `renderer: auto` of the
    render tools follows, so text and tool defaults agree."""
    from ars.agent_workflows_verified.driver.session import RENDERER_DEFAULT_LINE
    choice = getattr(run.ports, 'renderer_choice', None)
    device = str(getattr(run, 'device', 'cuda:0'))
    return choice(ordinal=int(device.split(':')[1]) if device.startswith('cuda:') else 0).line() if choice else RENDERER_DEFAULT_LINE


def budget_text(caps):
    """Caps as prompt text, e.g. '500000 output tokens, 2000 turns' (unset caps left out)."""
    return ', '.join(f'{value} {BUDGET_UNITS.get(key, key)}' for key, value in caps.items() if value is not None) or 'none'


def tree_overview(run):
    """The mandatory first stage of reading the trees (knowledge/overview.py): the top level of the capability tree,
    and of the knowledge tree when the agent reads it, rendered from the shards now (sessions/build.md
    `{{tree_overview}}`)."""
    from ars.agent_workflows_verified.knowledge import overview, store as ktree
    trees = [('Capability tree (ars_capability_*): what ARS can build and simulate.', ktree.capability_root())]
    if run.agent.feature('knowledge_tree'):
        trees.append(('Knowledge tree (ars_knowledge_*): how the world works.', ktree.default_root()))
    return overview.block(trees)


def route_choices(run, workspace, store, handoff, values, profile_values=None):
    """Every allowed profile's prompt for the agent's route selection (route_source None), else the fixed route."""
    if run.route_source is None:
        choices = {}
        for name in sorted(run.allowed):
            profile = profiles.load(name)
            stages = [s for s in profile['stages'] if s in run.stages]
            choices[name] = dict(pin=profiles.pin(name), result=dict(
                prompt=dict(text=recon_prompt(run, profile, values, workspace, store, handoff, profile_values)),
                stages=stages, pre_trial=profile['pre_trial'],
                end_artifact='.arsexec' if 'assemble' in stages else '.arsscene'))
        write(workspace/'route-config.json', dict(choices=choices, route_path=str(workspace/'route.json'),
            workspace_path=str(workspace/'scene/.recon/workspace.json')))
    else:
        write(workspace/'route.json', dict(profile=run.profile['id'], route_source=run.route_source, route_reason=run.route_reason))
