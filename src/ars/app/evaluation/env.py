"""A synchronous task episode on an isolated ARS worker."""
from ars.app.evaluation.actions import Action
from ars.base.tasks.goals import GoalEvaluator,Verdict,finite,finish
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import uuid

from ars.app.runtime.session.process import WorkerProcess, current_interpreter
from ars.app.runtime.control import policy as policy_actions
from ars.app.runtime.session.visual_resources import manifest_records
from ars.base.contracts.agent.policy import check
from ars.base.contracts.agent.tags import access, filtered
from ars.base.project.bundle import code_link, open_scene
from ars.base.project.sealed_scene import read_scene_manifest
from ars.base.project.revisions import prepare_revision
from ars.app.runtime.session.segments import config_checkpoints, restore_segment, save_segment
from ars.base.contracts.env import dependency_environment
from ars.base.contracts.checkpoint import CheckpointMode
from ars.base.project.store import PackReader
from ars.base.records.artifacts import RunContext
from ars.base.tasks.definition import Budgets, load_task


@dataclass(frozen=True)
class EnvConfig:
    device: str | None = None
    tier: str = 'privileged'
    checkpoints: bool = True
    policy: dict | None = None
    use_cuda_graph: bool | str = 'auto'
    camera_renderer: str | None = None           # 'auto' or a renderer id; None: the scene's
    camera_renderer_default: str | None = None   # for a scene file that names none; None: SceneConfig's default


@dataclass(frozen=True)
class EvalStatus:
    done: bool
    success: bool
    reason: str
    step: int
    leaves: list


@dataclass(frozen=True)
class StepResult:
    observation: dict
    reward: float
    terminated: bool
    truncated: bool
    eval: EvalStatus
    info: dict


def _source(source, context):
    pair = isinstance(source, (list, tuple))
    scene = Path(source[0] if pair else source).resolve()
    manifest = {}
    if scene.suffix == '.arsscene':
        manifest = read_scene_manifest(scene)
        if not pair:
            with PackReader(scene) as reader:
                entries = reader.manifest(reader.head())['entries']
                if 'trial/task.json' not in entries:
                    raise ValueError('sealed scene has no embedded task; pass (bundle, task_path)')
                raw_bytes = b''.join(reader.read_file(reader.head(), 'trial/task.json'))
                raw = json.loads(raw_bytes)
        scene = open_scene(scene, dest=context.temporary/'scene')
    if pair:
        raw_bytes = Path(source[1]).read_bytes()
        raw = json.loads(raw_bytes)
    elif not manifest:
        task = load_task(scene)
        return scene, task, manifest, task.task_sha256
    digest = hashlib.sha256(scene.read_bytes()).hexdigest()
    if pair and 'scene_sha256' in raw and raw['scene_sha256'] != digest:
        raise ValueError('task scene hash mismatch')
    raw.update(scene=str(scene), scene_sha256=digest)
    if raw['schema'] == 'ars.task.v2':
        raw.pop('replay', None)
        raw.setdefault('instructions', [raw['text']])
        raw.setdefault('roles', [dict(role='student', tier=3)])
    path = context.write('task.json', raw)
    return path, load_task(path), manifest, hashlib.sha256(raw_bytes).hexdigest()


def open_env(source, config=EnvConfig(), started=None):
    """`started` is called with the path of the worker's log before the worker starts, which can take minutes."""
    context = RunContext.create(task_id='task-env', candidate_commit=code_link()['id'])
    path, task, manifest, task_digest = _source(source, context)
    revision = prepare_revision(task.scene_path, context, 0)
    recorded = manifest.get('environment', {}).get('device')
    if recorded is None and task.scene.initial_checkpoint:
        from ars.base.records.checkpoint.store import scene_start_device
        recorded = scene_start_device(task.scene.initial_checkpoint)
    device = config.device or recorded or 'cpu'
    tier = access(config.tier)
    if started:
        started(context.path/'worker-0000-stderr.log')
    worker = WorkerProcess(current_interpreter(), revision, context, index=0, device=device,
                           checkpoints=config_checkpoints(CheckpointMode(config.checkpoints, 'boundaries'), task.scene, device, config.use_cuda_graph),
                           use_cuda_graph=config.use_cuda_graph, visual_publication=True)
    try:
        return TaskEnv(worker, context, path, task, device, tier, config, task_digest)
    except BaseException:
        worker.close()
        raise


def camera_choice(config, scene_path, scene):
    """(renderer asked for the designated cameras, where it was named: option, scene or default)."""
    if config.camera_renderer is not None:
        return config.camera_renderer, 'option'
    # Read from the file: SceneConfig fills in the field a scene leaves out.
    if 'camera_renderer' in json.loads(Path(scene_path).read_text(encoding='utf-8')):
        return scene.camera_renderer, 'scene'
    return config.camera_renderer_default or scene.camera_renderer, 'default'


class TaskEnv:
    def __init__(self, worker, context, path, task, device, tier, config, task_digest):
        self.worker, self.context, self.task_path, self.task = worker, context, path, task
        self.config, self.access = config, tier
        self.camera_renderer, self.camera_source = camera_choice(config, task.scene_path, task.scene)
        folder = Path(worker.ready['access_file']).parent
        manifest = worker.client.exchange('manifest')['data']
        self.sites = [record['value'] for record in manifest_records(folder, manifest) if record.get('section') == 'robots']
        self.policy = check(config.policy, arms=True) if config.policy is not None else None
        self.active = False
        self.episode = 0
        self.seed = task.seed
        self.start_state = None  # owner record of the episode's drawn start (app.runtime.session.start_state)
        environment, _ = dependency_environment()
        marker = environment/'ars-env.json'
        lock = json.loads(marker.read_bytes()).get('lock', {}) if marker.is_file() else {}
        replay = json.loads((folder/'config.json').read_bytes())['replay']
        self.fingerprint = dict(ars_commit=replay['candidate_commit'], package_digest=replay['package_sha256'],
                                env_lock=lock.get('sha256'),
                                scene_sha256=task.scene_file_sha256, physics_sha256=task.scene.physics_sha256,
                                task_sha256=task_digest, robot_pack_ids=[r.pack_sha256 for r in task.scene.model_robots],
                                device=device, camera_renderer=self.camera_renderer)

    def _sample(self):
        return self.worker.client.exchange('display')['data']

    def _command(self, name, payload):
        cmd = dict(schema='ars.command.v2', generation=self._sample()['generation'], request_id=uuid.uuid4().hex,
                   name=name, payload=payload)
        while True:
            result = self.worker.client.exchange('command', cmd, timeout=None)
            if result['status'] not in ('RUNNING','not_executed'):
                break
        if result['status'] not in ('APPLIED','INTERRUPTED','STOPPED'):
            raise RuntimeError(f"{name}: {result.get('error') or result['status']}")
        return result

    def _trial(self, action, **fields):
        timeout = None if action in ('start','finish','resume','replay_evidence','control_replay','eval_declare') else ...
        result = self.worker.client.exchange('trial', payload=dict(action=action, **fields), timeout=timeout)
        if result['status'] != 'READY':
            raise RuntimeError(str(result))
        return result.get('data')

    def _observe(self, state):
        fields = {'step':'meta', 'time_s':'meta', 'model_robots':'world', 'body_q':'world',
                  'body_names':'world', 'joint_q':'world', 'joint_names':'world', 'articulations':'world'}
        observation = filtered(state, fields, self.access.tags)
        observation['robots'] = {r.name:policy_actions.robot_reading(state,r.name) for r in self.task.scene.model_robots}
        observation['instruction'] = self.task.instructions[self.seed % len(self.task.instructions)]
        return observation

    def spec(self):
        rig = self.task.scene.camera_rig
        names = [r.name for r in self.task.scene.model_robots]
        shared = {k:v for k,v in (self.policy or {}).items() if k != 'arms'}
        policies = {name:check(dict(shared, schema='ars.agent-policy.v1', robot=name)) for name in names}
        limits = {name:policy_actions.robot_spec(self.sites, policy) for name,policy in policies.items()
                  if any(site['instance']==name for site in self.sites)}
        leaves = []
        if 'world' in self.access.tags or (self.policy or {}).get('goal_progress'):
            from ars.app.evaluation.trial import goal_leaves
            leaves = [dict(label=label, kind=node.kind) for label,node in goal_leaves(self.task.goal)]
        cameras = [c.id for c in rig.cameras] if rig else []
        if self.access.tier == 3 and self.policy and self.policy['cameras']:
            cameras = [name for name in cameras if name in self.policy['cameras']]
        return dict(robots=names, limits=limits, policies=policies, goal_leaves=leaves,
                    cameras=cameras,
                    camera_models={c.id: {k: v for k, v in c.to_dict().items() if k not in ('id', 'mount')}
                                   for c in (rig.cameras if rig else ()) if c.id in cameras},
                    action_modes=list(self.action_modes), goal=self.task.text or self.task.instructions[0],
                    budgets=dict(asdict(self.task.budgets or Budgets()), sim_steps=self.task.max_steps))

    action_modes = ('step','actuators','robot_motion','tcp_target','controller_run','act')

    def reset(self, seed=None):
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ValueError('seed must be a nonnegative integer')
        if self.active:
            self._trial('finish')
            self.active = False
        self.seed = self.task.seed if seed is None else seed
        start = {} if self.task.start_state is None else {'start': dict(spec=self.task.start_state, seed=self.seed)}
        receipt = self._command('reset', start)
        self.episode += 1
        # The drawn start is world state: kept by the owner (here and in the run folder), never observed.
        self.start_state = receipt.get('data') if start else None
        if self.start_state is not None:
            self.context.write(f'episode-{self.episode}-start.json', self.start_state)
        self.samples = self.context.path/f'episode-{self.episode}-samples.npz'
        started = self._trial('start', trial=dict(task=str(self.task_path), period_s=1/self.task.scene.control_hz,
                    agents=False, usage={}, samples=str(self.samples), plan_goals={}, rollout=False, goal_evaluation=False,
                    camera_renderer=self.camera_renderer, keep_camera_renderer=True))
        self._used((started or {}).get('camera_use'))
        self.active = True
        return self._observe(self._sample()), self.evaluate()

    def _used(self, use):
        if use is not None:
            self.fingerprint['camera_renderer'] = use['renderer']
            use = dict(use, source=self.camera_source)
        return use

    def camera_use(self):
        """The renderer that draws the designated cameras of this episode: {requested, source (option, scene or
        default), renderer, note (why not the requested one; what it does not draw), captured (False: planned, no
        image taken yet)}; None without cameras. For whoever runs the episode, never observed."""
        return self._used(self._trial('camera_use'))

    def _evaluation(self):
        result = self._trial('evaluate')
        verdict = result['verdict'] or {}
        leaves = result['leaves']
        if 'world' not in self.access.tags:
            leaves = [{k:v for k,v in row.items() if k != 'value'} for row in leaves] if (self.config.policy or {}).get('goal_progress') else []
        status = EvalStatus(bool(verdict), verdict.get('state') == 'succeeded', verdict.get('reason',''),
                            result['step'], leaves)
        return status, result['usage']

    def evaluate(self):
        return self._evaluation()[0]

    def step(self, action):
        if self.evaluate().done:
            raise RuntimeError('episode has ended')
        name = action['name']
        if name not in self.action_modes:
            raise ValueError(f'unsupported action: {name}')
        payload = action.get('payload', {})
        if name == 'controller_run' and self.access.tier != 1:
            payload = dict(payload, restricted=True)
        if name == 'act':
            arguments = dict(payload)
            robot = arguments.pop('robot', (self.policy or {}).get('robot'))
            shared = {k:v for k,v in (self.policy or {}).items() if k != 'arms'}
            if robot is None and len(self.task.scene.model_robots)==1:
                robot = self.task.scene.model_robots[0].name
            policy = check(dict(shared, schema='ars.agent-policy.v1', robot=robot))
            state = self._sample()
            torques = self._command('joint_torques', {})['data']
            spec = policy_actions.robot_spec(self.sites, policy, torques, state)
            commands, _ = policy_actions.plan(policy, arguments, self.sites, state, spec)
            for command, arguments in commands:
                self._command(command, arguments)
            receipt = self._command('step', {'count':1})
        else:
            receipt = self._command(name, payload)
        state = self._sample()
        status, usage = self._evaluation()
        truncated = status.reason.startswith('budget:')
        return StepResult(self._observe(state), float(status.success), status.done and not truncated,
                          truncated, status, dict(step=state['step'], sim_time=state['time_s'],
                          health=self.health(), usage=usage, status=receipt['status'], request_id=receipt['request_id']))

    def health(self):
        health = self._sample()['run_health']
        return health if 'world' in self.access.tags else filtered(health, {'severity':'meta','valid':'meta'}, self.access.tags)

    def render(self, cameras=None):
        allowed = self.spec()['cameras']
        names = allowed if cameras is None else list(cameras)
        if not set(names).issubset(allowed):
            raise ValueError('camera is not assigned to this environment')
        if not names:
            return {}
        result = self._command('observe_designated_cameras', {'cameras':names})
        folder = Path(self.worker.ready['access_file']).parent
        views = {}
        for row in result['data']['cameras']:
            image = (folder/row['image']['file']).read_bytes()
            if hashlib.sha256(image).hexdigest() != row['image']['sha256']:
                raise ValueError('designated camera image digest mismatch')
            views[row['camera']] = image
        return views

    def checkpoint(self):
        receipt = save_segment(self.worker.client, generation=self._sample()['generation'], label='task-env')
        prefix = Path(self._trial('replay_evidence'))
        saved = prefix.with_name(receipt['checkpoint_id']+'.npz')
        prefix.replace(saved)
        return dict(path=receipt['path'], samples=str(saved), step=receipt['step'], seed=self.seed)

    def restore(self, ref):
        self.reset(ref.get('seed', self.seed))
        self._trial('resume', samples=ref['samples'], step=ref['step'])
        restore_segment(self.worker.client, ref['path'])
        return self._observe(self._sample()), self.evaluate()

    def replay_controls(self, samples):
        """Re-issue the applied control stream recorded in `samples` (an episode's samples file, or a checkpoint's)
        through the control stack from the next tick on, inside the running episode (reset() or restore() first; None
        stops it). Returns {first_tick, last_tick, step} (app.evaluation.control_replay)."""
        if not self.active:
            raise RuntimeError('reset before a control replay')
        return self._trial('control_replay', samples=None if samples is None else str(samples))

    def close(self):
        try:
            if self.active and self.worker.client is not None and not self.worker.client.closed:
                self._trial('finish')
        finally:
            self.active = False
            closed = self.worker.close()
        return closed

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class Env:
    """Native execution adapter for parsed tasks and existing rollout providers."""
    open = staticmethod(open_env)

    def __init__(self,task,*,device,cache,use_cuda_graph=True, checkpoints=False, context=None):
        from ars.world.scene.compiler import compile_scene
        self.task=task
        self.evaluator=GoalEvaluator(task.goal)
        self._done=True;self.episode=None;self.start_state=None  # the episode's drawn start record, set by reset
        from ars.app.evaluation.checkpoint import EvaluationCheckpoint, attach_service
        if checkpoints and context is None:raise ValueError('checkpoint evaluation requires a RunContext')
        owner=EvaluationCheckpoint(self, 1, fleet=False) if checkpoints else None
        self.execution=compile_scene(task.scene,device=device,cache=cache,use_cuda_graph=use_cuda_graph,checkpoints=checkpoints,checkpoint_context=owner)
        from ars.app.runtime.control.articulation import describe_articulations
        from ars.app.runtime.session.observation import PhysicalObservation
        self.physical_observation = PhysicalObservation()
        self.articulations = describe_articulations(self.execution)
        self.containers = {leaf.region[1] for *_, leaf in task.goal.references() if leaf.region[:1] == ('named',)}
        self.contacts = task.goal.uses_contacts()
        self._checkpoint_service=attach_service(self.execution, context) if checkpoints else None

    def reset(self,episode_id=0):
        episode=self.task.episode(episode_id)
        from ars.app.evaluation.checkpoint import reset_execution
        reset_execution(self,start=self.task.start_state and dict(spec=self.task.start_state,seed=episode['seed']))
        self.evaluator.reset();self.episode=episode;self._done=False
        observation=self.observe()
        initial=self.evaluator(observation)
        return observation,{**episode,'initial_success':initial.success}

    def observe(self):
        if self.episode is None:raise RuntimeError('reset required')
        from ars.app.runtime.session.trial_requests import judged_state
        state = self.physical_observation.read(self.execution, self.execution.snapshot(), self.articulations)
        return {**judged_state(self.execution, state, self.containers, self.contacts), **self.episode}

    def step(self,action):
        if self._done:raise RuntimeError('episode ended; reset required')
        if not isinstance(action,Action) or not isinstance(action.stop_reason,str):raise ValueError('Action required')
        # Validate the complete command before any target write.
        seen=set();commands=[]
        for key,values in action.commands:
            if key in seen:raise ValueError('duplicate effector command')
            binding=next((b for b in self.execution.bindings if b.effector_id==key),None)
            if binding is None:raise ValueError('unknown effector')
            from ars.world.physics.core.execution.execution import stored_rounding
            commands.append((key,binding.validate(values,stored_rounding(self.execution.control.joint_target_q))));seen.add(key)
        from ars.app.evaluation.checkpoint import apply_targets
        for key,values in commands:apply_targets(self, key, values)
        self.execution.step();observation=self.observe();diverged=not finite(observation)
        verdict=Verdict() if diverged else self.evaluator(observation)
        terminated,truncated,info=finish(verdict,diverged=diverged,request=action.stop_reason,step=observation['step'],limit=self.task.max_steps,terminate_on_success=self.task.terminate_on_success)
        self._done=terminated or truncated
        return observation,info['reward'],terminated,truncated,info

    def capture_checkpoint(self):
        return self.execution.capture_checkpoint()

    def restore_checkpoint(self, checkpoint):
        from ars.app.evaluation.checkpoint import restore_checkpoint
        return restore_checkpoint(self, checkpoint)

    def close(self):
        self.execution.close()
