"""A pipeline run: the agent Session and profile the inputs route to, the run's limits and summary, and the stages
the run's flow (flows/) gives in order (STAGES), each in its own stage directory with its usage and caps."""
import asyncio
from contextlib import suppress
from pathlib import Path
import os
import sys
import time
import traceback
import uuid
import warnings

from ars.base.contracts.agent import budgets
from ars.base.contracts.agent.usage import USAGE_FIELDS
from ars.agent_workflows_verified.driver import input_edit
from ars.agent_workflows_verified.driver import session as human2sim
from ars.agent_workflows_verified import profiles
from ars.agent_workflows_verified.driver import segment as segments
from ars.agent_workflows_verified.driver import run_cleanup
from ars.agent_workflows_verified.driver import run_profile
from ars.agent_workflows_verified import flows
from ars.agent_workflows_verified.knowledge.feedback import run_feedback
from .seal import RESEALED, auto_finalize, bind_trial, drop_early_final, identity_matches, log_note, recon_result, seal_gate
from .stage import (FINISHED, FRAMEWORK_BUGS, BlockedHandoff, BudgetLimit, FrameworkError, Stage, environment,
                    framework_bug, phase_records, read, write)

STAGES = ('recon', 'seal', 'episodes', 'review', 'assemble')
SCENE_STAGES = ('recon', 'seal')  # a run ends at the sealed scene unless --stages asks for more; --mode scene always does
STATE_REASON_CHARS = 600  # summary.json state_reason; the full reasons stay in the stage records and failures


def select_stages(value=None):
    stages = SCENE_STAGES if value is None else tuple(value.split(',') if isinstance(value, str) else value)
    order = STAGES if 'review' in stages else tuple(name for name in STAGES if name != 'review')
    if not stages or stages != order[:len(stages)]:
        raise ValueError('stages must be a nonempty ordered prefix of '+','.join(STAGES)+' (review may be left out)')
    return stages


def run_settings(out, repo, keep=False):
    """Environment of a pipeline run: no proxies, the framework checkout, per-run artifact/data/cache roots, and one Warp
    kernel cache (ARS_SHARED_KERNEL_CACHE, the caller's 0/1 wins) for the editor workers, the check and inspect
    subprocesses and the agent's shell: they use different cache roots, so per-root caches compiled every kernel again.
    That cache stays at the caller's root (its ARS_KERNEL_CACHE_ROOT, else <its ARS_ARTIFACT_ROOT>/kernel-cache, which the
    launchers set), not under the run's artifact root, so runs share it instead of each keeping a copy.
    keep (--keep-intermediate) sets ARS_KEEP_INTERMEDIATE=1 for the children: `params validate` keeps its copies.
    ARS_STARTUP_CACHE is the run's startup cache (world/robots/adapters/mesh_parse_cache.py), which run() deletes.
    ARS_ASSET_CACHE_ROOT (convex decompositions) is the caller's cache root, shared by runs as the kernel cache is."""
    from ars.base.contracts.scene.repo import FRAMEWORK_ROOT
    settings = {key: None for key in os.environ if key.lower() in {'http_proxy','https_proxy','all_proxy'}}
    settings[FRAMEWORK_ROOT] = str(repo)
    settings.update(ARS_ARTIFACT_ROOT=str(out/'artifacts'), ARS_DATA_ROOT=str(out/'data'),
        ARS_CACHE_ROOT=str(out/'cache'), ARS_STARTUP_CACHE=str(out/run_cleanup.STARTUP_CACHE), ARS_STEP_PACING='off',
        ARS_SHARED_KERNEL_CACHE=os.environ.get('ARS_SHARED_KERNEL_CACHE') or '1')
    settings['ARS_KERNEL_CACHE_ROOT'] = os.environ.get('ARS_KERNEL_CACHE_ROOT') or (os.environ.get('ARS_ARTIFACT_ROOT') and str(Path(os.environ['ARS_ARTIFACT_ROOT'])/'kernel-cache')) or None
    # Convex decompositions (pack._collision, keyed by mesh content and options) stay at the caller's cache root like the
    # kernels, so a mesh another run decomposed is not decomposed again.
    settings['ARS_ASSET_CACHE_ROOT'] = os.environ.get('ARS_ASSET_CACHE_ROOT') or os.environ.get('ARS_CACHE_ROOT') or (
        os.environ.get('ARS_ARTIFACT_ROOT') and str(Path(os.environ['ARS_ARTIFACT_ROOT'])/'cache')) or None
    settings[run_cleanup.KEEP_ENV] = '1' if keep else None
    return settings



async def not_in_flow(run, stage):
    """A stage the run's flow does not have (human2sim has no review): skipped by design (Pipeline.planned)."""
    return dict(stage_state='skipped', reason=f'not in the {run.agent.workflow} flow')


HEALTH_ORDER = {'OK': 0, 'DEGRADED': 1, 'INVALID': 2}


def worst_health(graded):
    """ars.run-health.v1 reports -> the worst severity, the union of their flags and their count."""
    return dict(worst_severity=max((g['severity'] for g in graded), key=HEALTH_ORDER.get),
                flags=sorted({f for g in graded for f in g.get('flags', [])}), outcomes=len(graded))


class Pipeline:
    def __init__(self, inputs, out, *, ports, episodes=1, gpu=0, budget_file=None, agent_proxy=None, stages=None,
                 keep_intermediate=None, keep_checkpoints=None, session_blobs=False, mode=None):
        self.run_profile = run_profile.Recorder() if run_profile.enabled() else None  # profile.json at run end (run())
        self.stages = select_stages(stages)
        self.session_blobs = session_blobs  # --session-blobs: scene.arsrecon also packs the run's agent/blobs/
        # Run-end cleanup (run_cleanup) is on unless --keep-intermediate or ARS_KEEP_INTERMEDIATE=1 keeps everything.
        self.keep = run_cleanup.keep_intermediate() if keep_intermediate is None else bool(keep_intermediate)
        # Checkpoint retention is separate (--keep-checkpoints / ARS_KEEP_CHECKPOINTS, default 'referenced').
        from ars.base.records.checkpoint.store import keep_checkpoints as checkpoint_keep
        self.keep_checkpoints = checkpoint_keep(keep_checkpoints)
        self.ports = ports
        self.inputs, self.out = Path(inputs).resolve(), Path(out).resolve()
        self.episodes, self.device = episodes, f'cuda:{gpu}'
        self.agent_proxy = agent_proxy
        route_text = (self.inputs/'task.md').read_text(encoding='utf-8')
        # Every run has an agent Session (driver/session.py): a human2sim profile named by task.md runs on its
        # base recon profile (routing, workspace, checks); otherwise the routed real2sim profile is the agent profile.
        # The Session brings the instructions, events, budgets and both gates; the seal runs every module with
        # applicable items. The Session's workflow names the run's flow (flows/: its stages in STAGES).
        self.agent = human2sim.from_task(route_text)
        self.mode = human2sim.resolve_mode(self.agent, mode)
        if self.agent:route_text = self.agent.route_text(route_text)
        from ars.agent_workflows_verified.scene_tools.workspace import source_checkout
        checkout = source_checkout()
        self.repo = checkout or Path.cwd()
        with warnings.catch_warnings(record=True) as route_warnings:
            warnings.simplefilter('always')
            self.allowed, override = profiles.route(self.inputs, route_text, named=self.robot_named())
        self.route_source = 'override' if override else 'only' if len(self.allowed) == 1 else None
        self.route_reason = 'task.md profile override' if override else 'input signals' if self.route_source else None
        self.profile = profiles.load(override or next(p for p in profiles.PRIORITY if p in self.allowed))
        self.agent = self.agent or human2sim.Session(self.profile['id'])  # refuses the bare human2sim base profile
        # The agent and the input summary see the task without its `profile:` line, a driver selector only.
        self.task_text = self.agent.task_body(route_text).strip()
        if (self.profile['requires'].get('robot_task') and self.profile['trial'] == 'agent'
                and not input_edit.ROBOTS_LINE.search(self.task_text)):
            # No Robots line: the run gives no robot and the agent chooses it (provision.resolve draws it).
            self.task_text += '\nRobots: ' + input_edit.NONE_ROBOTS
        if self.profile['id'] != self.agent.profile['base']:
            raise ValueError(f"{self.agent.id} needs base profile {self.agent.profile['base']}; inputs route to {self.profile['id']}")
        self.profile = dict(self.profile, behaviour_scripts=self.agent.profile['behaviour_scripts'])
        self.stages = self.stages[:len(self.profile['stages'])]
        if self.mode == 'scene':
            self.stages = tuple(s for s in self.stages if s in SCENE_STAGES)
        self.source_root = Path(__file__).resolve().parents[3]
        self.editor_root = (checkout/'src/ars' if checkout else Path(__file__).resolve().parents[2])/'front/editor/web'
        self.summary_path = self.out/'summary.json'
        self.out.mkdir(parents=True, exist_ok=True)
        self.summary = read(self.summary_path) if self.summary_path.exists() else dict(
            schema='ars.pipeline-summary.v1', input=str(self.inputs), out=str(self.out), episodes=episodes,
            created_at=time.time(), stages={name: dict(state='pending') for name in STAGES},
            outcomes=[], scorecard_path=None, failures=[])

        self.summary['warnings'] = [str(w.message) for w in route_warnings]
        if self.summary.get('profile') in self.allowed and self.route_source is None and self.summary['profile'] != self.profile['id']:
            self.agent = human2sim.Session(self.summary['profile'])
            self.profile = dict(profiles.load(self.summary['profile']), behaviour_scripts=self.agent.profile['behaviour_scripts'])
            self.route_source = self.summary['route_source']
            self.route_reason = self.summary['route_reason']
        # One set of limits for the whole run; a human2sim profile's own entry replaces its base profile's.
        self.limits = budgets.resolve(budget_file, self.agent.id)

    @property
    def flow(self):
        """The run's flow module (flows/<workflow>/flow.py): its STAGES, episode_text and last_success."""
        return flows.flow(self.agent.workflow)

    def planned(self):
        """The stages a complete run does: through the seal, and the later ones --stages asked for. A stage of the profile
        that the flow does not have is not one of them: it is recorded as skipped (not_in_flow) and takes nothing from the
        run's state."""
        return tuple(name for name in self.profile['stages'] if name in self.flow.STAGES
                     and (name in SCENE_STAGES or name in self.stages))

    def close(self):
        """The run's state from its stages and episodes. selection_state judges the stages this run was asked for (the
        CLI's exit code); state is also partial when --stages left out the seal; state_reason names in one line
        every stage that did not run or finish, and why."""
        stages, planned = self.summary['stages'], self.planned()
        states = [stages[name]['state'] for name in self.stages if name in planned]
        selection = ('succeeded' if all(s == 'succeeded' for s in states) else
            'partial' if all(s in FINISHED for s in states) else 'budget' if 'budget' in states else
            'framework_error' if 'framework_error' in states else 'failed')
        episodes = stages['episodes'].get('result', {}).get('episodes', [])
        outcomes = [r['outcome']['state'] for r in episodes]
        if all(s in FINISHED for s in states) and any(s != 'succeeded' for s in outcomes):
            selection = ('partial' if 'succeeded' in outcomes else 'budget' if 'budget' in outcomes else 'failed')
        left_out = [name for name in planned if name not in self.stages]
        reasons = [f"{name} {stages[name]['state']}: {stages[name].get('reason') or stages[name]['result'].get('reason')}"
                   for name in self.stages if name in planned and stages[name]['state'] not in ('succeeded', 'pending')]
        if waiting := [name for name in self.stages if stages[name]['state'] == 'pending' and name in planned]:
            reasons.append(f"{', '.join(waiting)} not reached")
        if bad := [s for s in outcomes if s != 'succeeded']:
            reasons.append(f"{len(bad)} of {len(outcomes)} episodes did not succeed ({', '.join(sorted(set(bad)))})")
        if left_out:
            reasons.append(f"{', '.join(left_out)} left out by --stages")
        if by_design := [name for name in self.stages if name not in planned]:
            reasons.append(f"{', '.join(by_design)} not in the {self.agent.workflow} flow (by design)")
        self.summary.update(selection_state=selection, pipeline_complete=selection == 'succeeded' and not left_out,
                            state='partial' if selection == 'succeeded' and left_out else selection,
                            state_reason=' '.join('; '.join(reasons).split())[:STATE_REASON_CHARS] or None)

    def save(self):
        self.summary.update(profile=self.profile['id'], mode=getattr(self, 'mode', 'full'), behaviour_scripts=self.profile['behaviour_scripts'],
                            route_source=self.route_source, route_reason=self.route_reason)
        self.summary.update(agent=self.agent.id, agent_features=self.agent.feature_values())
        self.summary['updated_at'] = time.time()
        self.summary['outcomes'] = [o for s in self.summary['stages'].values() for o in s.get('outcomes', [])]
        graded = [o['health'] for o in self.summary['outcomes'] if isinstance(o, dict) and isinstance(o.get('health'), dict)]
        self.summary['health'] = None if not graded else dict(schema='ars.run-health.v1', **worst_health(graded),
                                                              accepted=self.accepted_health())
        self.summary['usage'] = {key: sum(s.get('usage', {}).get(key, 0) for s in self.summary['stages'].values())
                                 for key in ('wall_s', 'outage_s', 'tokens', 'turns', *USAGE_FIELDS)}
        if (self.out/FRAMEWORK_BUGS).is_file():self.summary['framework_bugs'] = str(self.out/FRAMEWORK_BUGS)
        write(self.summary_path, self.summary)

    def accepted_health(self):
        """Health of what the run keeps: the sealed recon trial (stages.recon.result.trial) and the episodes that ran.
        summary.health itself is the worst over every graded outcome, abandoned failed trials included; None before a trial is accepted."""
        stages = self.summary['stages']
        trial = (stages.get('recon', {}).get('result') or {}).get('trial') or {}
        episodes = (stages.get('episodes', {}).get('result') or {}).get('episodes') or []
        graded = [r['health'] for r in (trial, *episodes) if isinstance(r, dict) and isinstance(r.get('health'), dict)]
        if not isinstance(trial.get('health'), dict):return None
        return dict(worst_health(graded), trial_episode_id=(trial.get('outcome') or {}).get('episode_id'))

    def episodes_open(self, result):
        """Whether a finished episodes stage leaves work for a repeated command: an episode that did not succeed, or
        another --episodes. The stage then runs again and keeps its successful episodes (episode-markers)."""
        episodes = result.get('episodes', [])
        return len(episodes) != self.episodes or any(e['outcome']['state'] != 'succeeded' for e in episodes)

    async def stage(self, name, operation):
        marker = self.out/'stages'/f'{name}.json'
        dependencies = {prior: self.summary['stages'][prior].get('result', {}) for prior in STAGES[:STAGES.index(name)]}
        if marker.is_file():
            previous = read(marker)
            if (previous['state'] == 'succeeded' and previous.get('dependencies', {}) == dependencies
                    and not (name == 'episodes' and self.episodes_open(previous['result']))):
                self.summary['stages'][name] = previous
                self.save()
                return True
        attempts = self.out/name
        attempts.mkdir(exist_ok=True)
        root = attempts/uuid.uuid4().hex
        root.mkdir()
        stage = Stage(root, name, self.ports, self.limits)
        stage.env = self.child_env()
        record = dict(schema='ars.pipeline-stage.v1', state='running', started_at=time.time(), finished_at=None,
                      usage={}, caps=stage.caps, log_dir=str(root), result={}, outcomes=[], dependencies=dependencies)
        self.summary['stages'][name] = record
        write(marker, record);self.save()
        task, watcher = asyncio.create_task(operation(self, stage)), asyncio.create_task(stage.watch())
        try:
            try:
                done, _ = await asyncio.wait((task, watcher), return_when=asyncio.FIRST_COMPLETED)
                if watcher in done:await watcher
                record['result'] = await task
                stage.check()
            except BudgetLimit as budget:
                if name != 'recon':raise
                record['result'] = await auto_finalize(self, stage, task, budget)
            record['state'] = record['result'].get('stage_state', 'succeeded')
        except (Exception, asyncio.CancelledError) as exc:
            # Format first: awaiting the finished task again re-raises the same exception object, which replaces its
            # traceback with this frame alone (failure.log then lost the frame that failed).
            failure = traceback.format_exc()
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):await task
            record['state'] = ('budget' if isinstance(exc, BudgetLimit) else
                               'framework_error' if isinstance(exc, FrameworkError) else 'failed')
            record['reason'] = str(exc) or type(exc).__name__
            if stage.seal_blocked and not record['reason'].startswith('seal blocked: '):
                record['reason'] = stage.seal_blocked+'; '+record['reason']
            log = root/'failure.log'
            log.write_text(failure, encoding='utf-8')
            self.summary['failures'].append(dict(stage=name, state=record['state'], reason=record['reason'], log_path=str(log)))
            if isinstance(exc, BlockedHandoff):
                self.summary['failures'][-1].update(
                    required_environment_changes=exc.handoff.get('required_environment_changes', []),
                    remaining_dependencies=exc.handoff.get('remaining_dependencies', []))
            if isinstance(exc, asyncio.CancelledError):raise
        finally:
            watcher.cancel()
            with suppress(asyncio.CancelledError, BudgetLimit, BlockedHandoff):await watcher
            early, stage.early_final = stage.early_final, None  # a seal that never came: stop its early render
            await drop_early_final(early)
            record.update(finished_at=time.time(), usage=stage.usage(), outcomes=stage.outcomes)
            if stage.framework:record['framework_diagnostics'] = stage.framework
            if getattr(stage, 'phases', None):record['phases'] = phase_records(stage.phases, record['usage'])
            write(marker, record)
            self.save()
        return record['state'] in FINISHED

    def child_env(self):
        """Environment the stage commands (check runs, seal) add: a cpu run hides every GPU, so its checks never touch
        CUDA; a CUDA lane they cannot run is an unknown framework row there (checks/ars.py _lane)."""
        return {'CUDA_VISIBLE_DEVICES': ''} if str(self.device) == 'cpu' else {}

    def framework_bug(self, stage, kind, reason, **fields):
        """framework_bug in this run's directory: a framework diagnostic for our bug queue, never the agent's."""
        return framework_bug(self.out, stage, kind, reason, **fields)


    def robot_named(self):
        """task text -> whether its Robots line names one robot library entry; None without a library or the ports."""
        resolve = getattr(self.ports, 'resolve_robots', None)
        library = self.repo/'content/robots'
        if resolve is None or not (library/'README.md').is_file():return None
        return lambda text: resolve(text, library)['status'] == 'resolved'


    async def checkout(self):
        proc = await asyncio.create_subprocess_exec('git', '-C', str(self.repo), 'rev-parse', '--show-toplevel', 'HEAD',
                                                   stdout=asyncio.subprocess.PIPE)
        identity = (await proc.communicate())[0].decode().splitlines()
        if proc.returncode:raise RuntimeError('launch pipeline run from the ARS checkout')
        self.repo, self.candidate = Path(identity[0]), identity[1]

    async def reseal(self):
        """Seal a recon stage that ended failed, budget or framework_error although its last agent or replay trial
        succeeded, without an agent session: bind that trial (flow last_success), run the seal gate, then run() for the
        remaining stages. As in any seal, only what the seal cannot take blocks (seal_gate `reasons`); warning cards and
        framework errors are recorded. When it is blocked the stage keeps its state, with the new reason."""
        await self.checkout()
        marker = self.out/'stages'/'recon.json'
        record = read(marker) if marker.is_file() else {}
        if record.get('state') not in ('failed', 'budget', 'framework_error'):
            raise RuntimeError(f"reseal needs a failed, budget or framework_error recon stage, not {record.get('state', 'none')}")
        stage = Stage(record['log_dir'], 'recon', self.ports, self.limits)
        stage.env = self.child_env()
        workspace = stage.root/'workspace'
        scene, store = workspace/'scene', workspace/'plan-store'
        number, success, accepted = self.flow.last_success(self, workspace)
        stage.run_dirs = list(dict.fromkeys(read(p)['run_dir'] for p in segments.trial_records(workspace)))
        with environment(run_settings(self.out, self.repo, self.keep)):
            repo = self.ports.SceneRepo.open(scene/'scene.json')
            if not identity_matches(self.ports, repo, repo.head(), workspace/'identity-reseal', success['identity'],
                                    trial_commit=success.get('commit'), live_sources=True):
                raise RuntimeError('the committed scene is not the one the trial succeeded on')
            log_note(repo, RESEALED, 'Reseal by the driver')
            if self.profile['trial'] == 'agent':
                await bind_trial(self, stage, workspace, scene, store, accepted, success)
            gate = await seal_gate(self, stage, workspace, scene, store, success['trial'], accepted, {})
            # The summary's failures are this reseal's own: the earlier seal attempt's go (run() adds later stages').
            self.summary['failures'] = []
            if gate['reasons']:
                reason = stage.seal_blocked or 'seal blocked: '+'; '.join(gate['reasons'])
                write(marker, dict(record, reason=reason))
                self.summary['stages']['recon'] = dict(record, reason=reason)
                self.summary['failures'].append(dict(stage='recon', state=record['state'], reason=reason))
                self.save()
                raise RuntimeError(reason)
            result = await recon_result(self, stage, workspace, scene, store, success['raw'], success['trial'], accepted, gate)
        result['resealed'] = dict(trial=number+1, episode_id=success['trial']['outcome'].get('episode_id'), at=time.time())
        record.pop('reason', None)
        write(marker, dict(record, state='succeeded', result=result))
        return await self.run()

    async def run(self):
        await self.checkout()
        self.summary.update(requested_stages=list(self.stages), selection_state='running',
            state='running', state_reason=None, pipeline_complete=False, limits=budgets.summary(self.limits))
        print(budgets.table(self.limits), file=sys.stderr, flush=True)
        # Markers, rather than the previous summary, restore completed stages.
        self.summary['stages'] = {name: dict(state='pending' if name in self.stages else 'not_requested')
                                  for name in STAGES}
        self.save()
        with environment(run_settings(self.out, self.repo, self.keep)):
            for name in STAGES:
                if name not in self.stages:continue
                if not await self.stage(name, self.flow.STAGES.get(name, not_in_flow)):break
            if not self.agent.feature('knowledge_tree'):self.summary['tree_access'] = self.agent.tree_access(self.out)
        self.close()
        # capability-tree usage (retrieved/chosen/succeeded) and review candidates, before cleanup drops the logs
        self.summary['capability_feedback'] = run_feedback(self.out, self.summary)
        self.cleanup()
        self.save()
        print(f"pipeline run {self.summary['state']}" + (f": {self.summary['state_reason']}" if self.summary['state_reason'] else ''),
              file=sys.stderr, flush=True)
        if sealed := (self.summary['stages']['seal'].get('result') or {}).get('scene'):
            task = self.summary['stages']['seal']['result'].get('task')
            print(f'sealed scene: {sealed}'+(f'\ntask: {task}' if task else ''), file=sys.stderr, flush=True)  # also when a later stage failed
        return self.summary

    def cleanup(self):
        """Run-end checkpoint retention, then cleanup (run_cleanup.clean) unless intermediate files are kept; the reports
        go to the summary."""
        try:
            self.summary['checkpoints'] = dict(keep=self.keep_checkpoints,
                                               roots=run_cleanup.retain_checkpoints(self.out, self.keep_checkpoints))
        except Exception as error:  # noqa: BLE001 - a retention problem never changes the run's result
            self.summary['checkpoints'] = dict(keep=self.keep_checkpoints, error=f'{type(error).__name__}: {error}')
        if self.keep:
            self.summary['cleanup'] = dict(schema=run_cleanup.SCHEMA, skipped=f'{run_cleanup.KEEP_ENV}=1')
            return
        try:
            self.summary['cleanup'] = run_cleanup.clean(self.out, self.reseal_episodes())
        except Exception as error:  # noqa: BLE001 - a cleanup problem never changes the run's result
            self.summary['cleanup'] = dict(schema=run_cleanup.SCHEMA, error=f'{type(error).__name__}: {error}')

    def reseal_episodes(self):
        """Episode ids whose samples a later --reseal or a repeated seal stage binds: none once the scene is sealed with
        its final video, else the last trial when it is a final success (flow last_success) and, for a confirmation
        replay, the trial it confirms."""
        marker = self.out/'stages'/'recon.json'
        record = read(marker) if marker.is_file() else {}
        sealed = self.out/'stages'/'seal.json'
        unsealed = record.get('state') in ('failed', 'budget') or record and (read(sealed) if sealed.is_file() else {}).get('state') != 'succeeded'
        if self.profile['trial'] not in ('agent', 'replay') or not unsealed and not run_cleanup.video_missing(record, self.summary):
            return frozenset()
        workspace = Path(record['log_dir'])/'workspace'
        try:
            _, success, _ = self.flow.last_success(self, workspace)
        except (RuntimeError, OSError, ValueError, KeyError):
            return frozenset()
        trials = [success['trial']]
        if trials[0].get('confirmation'):
            earlier = [read(p) for p in segments.trial_records(workspace)[:-1]]
            trials += [t for t in earlier if t['outcome']['state'] == 'succeeded'][-1:]
        ids = {t['outcome'].get('episode_id') for t in trials}
        ids |= {Path(t['samples_path']).name.split('-')[1] for t in trials if t.get('samples_path')}
        return frozenset(i for i in ids if i)


def run(inputs, out, *, reseal=False, **options):
    pipeline = Pipeline(inputs, out, **options)
    try:
        return asyncio.run(pipeline.reseal() if reseal else pipeline.run())
    finally:  # the run's startup cache goes when it ends: any outcome, a crash, or with intermediate files kept
        try:
            if pipeline.run_profile:pipeline.run_profile.write(pipeline)
        except Exception as error:  # noqa: BLE001 - like cleanup, a profile problem never changes the run's result
            print(f'run profile not written: {type(error).__name__}: {error}', file=sys.stderr, flush=True)
        run_cleanup.drop_startup_cache(pipeline.out)
