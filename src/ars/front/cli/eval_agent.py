"""Policy-tier adapters for a single evaluation episode."""
import asyncio
import os
import time
from typing import Protocol

from ars.base.contracts.agent import codex_backend
from ars.base.contracts.agent.usage import charged_tokens
from ars.front.agent_terminal.backend.codex import CodexAppServer
from ars.front.agent_terminal.session.config import CODEX_BACKEND_SWITCH, AgentTerminalConfig
from ars.front.agent_terminal.session.eval_actions import CLOCK_RUNS_TEXT

from .eval_results import failure

EVAL_INSTRUCTIONS = ("Use the listed ARS tools to observe and control your policy robot. Positions are in metres, "
                     "angles in radians and quaternions in xyzw order. Read ars_policy_spec for action limits. "
                     "Where ars_run_command is listed, use it for computation and for files in your private workspace.")


def eval_instructions(policy, clock_runs=False):
    text = EVAL_INSTRUCTIONS + (" " + CLOCK_RUNS_TEXT if clock_runs else "")
    if "arms" not in (policy or {}):
        return text
    return text.replace("your policy robot", f"your arms ({', '.join(policy['arms'])})")


class AgentAdapter(Protocol):
    async def solve(self, episode, config, cwd) -> str: ...


class CodexAgent:
    def __init__(self, deny_read):
        self.deny_read = deny_read

    async def solve(self, episode, config, cwd):
        argv, error = CodexAppServer.locate(os.environ)
        if error:
            raise RuntimeError(error)
        finished = asyncio.Event()
        failed = False

        def emit(kind, **fields):
            nonlocal failed
            if kind == "done":
                if fields["status"] != "completed":
                    failed = True
                    episode.error = episode.error or failure(f'agent turn {fields["status"]}', fields.get("error"))
                finished.set()
            if kind == "error" and not fields.get("retrying"):
                failed = True
                episode.error = failure(fields.get("code", "agent error"), fields.get("message"))
                finished.set()

        settings = AgentTerminalConfig(cwd=cwd, sandbox="read-only", approval="never", tools=True,
                                       model=config.model, effort=config.effort, tier=3, ars_cli=False, deny_read=self.deny_read,
                                       codex_backend=codex_backend.check(os.environ.get(CODEX_BACKEND_SWITCH)))
        backend = CodexAppServer(settings, argv, emit, dict(url=episode.url, token=episode.token,
            token_env="ARS_EVAL_MCP_TOKEN", preapprove=episode.preapprove, shell=False,
            instructions=eval_instructions(getattr(episode.access, "policy", None), bool(episode.thinking))))
        if episode.thinking:
            episode.thinking.output_tokens = lambda: (backend.usage or {}).get("output") or 0
        try:
            await backend.start()
            # The h2s policy turn receives the public task text (teacher_student.rollout).
            await backend.send(f"Goal: {episode.task_text}\nUse the ARS MCP tools listed for this session. "
                               "Use ars_finish to declare completion. "
                               "If you judge the goal impossible, call ars_give_up.")
            while True:
                if backend.usage and episode.usage != backend.usage:
                    episode.usage = dict(backend.usage)
                    episode.save_progress()
                if config.input_remaining is not None and ((episode.usage or {}).get("input") or 0) >= config.input_remaining:
                    return "suite_input_budget"
                if episode.verdict:
                    return episode.verdict
                if charged_tokens(episode.usage or {}) >= config.tokens:
                    return "token_budget"
                if failed:
                    return "infra_failure"
                now = time.monotonic()
                if now >= config.deadline:
                    return "wall_budget"
                if finished.is_set():
                    finished.clear()
                    usage = episode.usage or {}
                    inputs = ("uncapped" if config.input_remaining is None else
                              str(config.input_remaining - (usage.get("input") or 0)))
                    message = ("You have not declared finish or give-up; continue, or call ars_finish / ars_give_up. "
                               f"Remaining budgets: {max(0, config.deadline - time.monotonic()):.1f} wall seconds, "
                               f"{episode.steps_left} simulation steps, {config.tool_calls - episode.count} tool calls, "
                               f"{config.tokens - charged_tokens(usage)} output tokens, {inputs} suite input tokens.")
                    await backend.send(message)
                    episode.nudges += 1
                    episode.save_progress()
                await asyncio.sleep(0.05)
        finally:
            await backend.close()
            if backend.usage:
                episode.usage = dict(backend.usage)


class ReplayAgent:
    def __init__(self, ticks, branch):
        self.branch = branch
        self.ticks = ticks

    async def solve(self, episode, config, cwd):
        episode.usage = dict(input=0, cached_input=0, output=0)
        import aiohttp
        async with aiohttp.ClientSession(headers={"Authorization": "Bearer " + episode.token}) as client:
            async def call(name, arguments):
                request = dict(jsonrpc="2.0", id=episode.count + 1, method="tools/call",
                               params=dict(name=name, arguments=arguments))
                async with client.post(episode.url, json=request) as response:
                    response.raise_for_status()
                    reply = await response.json()
                if reply["result"]["isError"]:
                    raise ValueError("recorded policy call failed: " + name)

            for tick in self.ticks:
                for entry in tick:
                    if episode.verdict:
                        return episode.verdict
                    name, args = entry['tool'], dict(entry['arguments'])
                    if name in ('ars_play', 'ars_pause'):
                        continue
                    if name == 'ars_act':
                        name = 'ars_act_for'
                        args['duration_s'] = 1/self.branch.task.scene.control_hz
                    await call(name, args)
            if not episode.verdict:
                await call('ars_finish', {})
        return episode.verdict
