"""The trial agent's MCP endpoint on a TaskEnv worker."""
import asyncio
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, field, fields
import json
import secrets
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

from aiohttp import web

from ars.base.tasks.definition import Budgets
from ars.base.contracts.agent import tags
from ars.base.contracts.agent.policy import check, robots
from ars.front.agent_terminal.session import mcp
from .eval_actions import EvalActions
from ars.front.agent_terminal.tools.core import ArsTools, WorkerBridge


PUBLIC_REASONS = {'', 'success', 'diverged', 'physics fault', *('budget:'+f.name for f in fields(Budgets))}


@dataclass(frozen=True)
class Endpoint:
    url: str
    token: str = field(repr=False)
    workspace: Path


class TaskTools(EvalActions, ArsTools):
    def __init__(self, env, bridge):
        async def approve(*args):
            return True
        super().__init__(bridge, approve)
        self.env = env
        self.eval_lock = asyncio.Lock()
        self.declaration = None
        self.eval_arms = {}   # the same for each arm, when the policy names several
        self.eval_info = {}   # what the catalogue says about the policy robot (eval_setup)
        self.shell = None   # the command sandbox, where the host has one

    def catalogue(self, access):
        if access.evaluation:
            return self.eval_catalogue(access)
        return [*super().catalogue(access), dict(name='ars_eval_status',
                description='Read whether the task has ended, whether it succeeded, and why.',
                inputSchema=dict(type='object', properties={}, additionalProperties=False))]

    async def call(self, name, arguments, access):
        if access.evaluation:
            return await self.eval_call(name, arguments, access)
        if name != 'ars_eval_status':
            return await super().call(name, arguments, access)
        if arguments:
            return 'ars_eval_status takes no arguments', True
        status = await asyncio.to_thread(self.env.evaluate)
        view = dict(done=status.done, success=status.success, reason=status.reason if status.reason in PUBLIC_REASONS else 'evaluation failed')
        if (access.policy or {}).get('goal_progress'):
            view['leaves'] = [{k:v for k,v in row.items() if k != 'value'} for row in status.leaves]
        return json.dumps(view), False


@asynccontextmanager
async def attach_mcp(env, *, policy=None, workspace=None, wrap_tools=None):
    with (TemporaryDirectory(prefix='ars-agent-') if workspace is None else nullcontext(workspace)) as directory:
        async with _attach(env, policy, directory, wrap_tools) as endpoint:
            yield endpoint


@asynccontextmanager
async def _attach(env, policy, workspace, wrap_tools):
    worker = env.worker
    async def control(cmd, *, interrupt=None):
        if interrupt is not None:
            return await asyncio.to_thread(worker.client.interrupt_step, interrupt, 'cancelled')
        if cmd is None:
            return {}
        return await asyncio.to_thread(worker.client.exchange, 'command', cmd, timeout=None)

    owner = SimpleNamespace(worker=worker, access=worker.ready['access_file'])
    manifest = await asyncio.to_thread(worker.client.exchange, 'manifest')
    bridge = WorkerBridge(SimpleNamespace(status='READY', owner=owner, context=env.context,
                                          manifest=manifest['data']), control)
    bridge.workspace = Path(workspace).resolve()
    bridge.workspace.mkdir(parents=True, exist_ok=True)
    tools = TaskTools(env, bridge)
    policy = policy or env.config.policy
    if policy is None and env.task.scene.model_robots:
        own = env.task.policy or {}   # what the task says about who the agent controls
        policy = dict(schema='ars.agent-policy.v1', cameras=env.spec()['cameras'], **own) if 'cameras' not in own else dict(own, schema='ars.agent-policy.v1')
        if not {'robot', 'arms'} & set(own):
            policy['robot'] = env.task.scene.model_robots[0].name
    access = tags.access('policy', 'eval')._replace(policy=check(policy, arms=True) if policy else None)
    agent_tools = tools
    if wrap_tools is not None:
        tools = wrap_tools(tools, access)
    token = secrets.token_urlsafe(32)
    def lookup(auth):
        if secrets.compare_digest(auth.encode(), ('Bearer '+token).encode()):
            return access, env.spec()['goal']

    app = web.Application(middlewares=[mcp.local_only], client_max_size=mcp.BODY_LIMIT)
    app.router.add_route('*', '/agent/mcp', mcp.handler(tools, lookup))
    runner = web.AppRunner(app, access_log=None)
    if (await bridge.state())['playback']['running']:
        await asyncio.to_thread(env._command, 'pause', {})
    speed, previous = (access.policy or {}).get('joint', {}).get('speed_fraction'), {}
    for robot in () if speed is None else robots(access.policy):
        receipt = await asyncio.to_thread(env._command, 'eval_speed', dict(instance=robot, fraction=speed))
        previous[robot] = receipt['data']['previous']
    await asyncio.to_thread(env._trial, 'eval_control')
    try:
        await agent_tools.eval_setup(access)
        await runner.setup()
        await web.TCPSite(runner, '127.0.0.1', 0).start()
        yield Endpoint(f'http://127.0.0.1:{runner.addresses[0][1]}/agent/mcp', token, bridge.workspace)
    finally:
        await runner.cleanup()
        try:
            await asyncio.to_thread(agent_tools.declare)
        finally:
            for robot, fraction in previous.items():
                await asyncio.to_thread(env._command, 'eval_speed', dict(instance=robot, fraction=fraction))
            await bridge.close()
