"""Completed model turns continue in one episode until a terminal decision."""
import io
import time
import unittest
from unittest.mock import AsyncMock, Mock, patch

from ars.front.cli.eval_agent import CodexAgent
from ars.front.cli.eval_suite import Agent
from ars.front.cli.eval_tools import EpisodeTools


class ContinuationTests(unittest.IsolatedAsyncioTestCase):
    def test_velocity_at_chassis_origin_in_rotated_base_frame(self):
        from math import sqrt
        from ars.base.contracts.world_frame import base_velocity

        pose = [4, 5, 6, 0, 0, sqrt(.5), sqrt(.5)]
        velocity = base_velocity(pose, [0, 4, 1, 0, 0, 2], [1, 0, 0])
        for actual, expected in zip(velocity, (4, -2, 1, 0, 0, 2), strict=True):
            self.assertAlmostEqual(actual, expected)

    async def test_private_workspace_and_status_reason(self):
        import json
        from contextlib import asynccontextmanager
        from pathlib import Path
        from types import SimpleNamespace
        from ars.front.agent_terminal.session.headless import TaskTools, attach_mcp
        from ars.front.agent_terminal.backend import tags

        env = Mock()
        env.evaluate.return_value = SimpleNamespace(done=True, success=False, reason='ValueError: private marker')
        text, failed = await TaskTools.call(SimpleNamespace(env=env), 'ars_eval_status', {}, tags.access(3))
        self.assertFalse(failed)
        self.assertEqual(json.loads(text)['reason'], 'evaluation failed')

        @asynccontextmanager
        async def endpoint(env, policy, workspace, wrap_tools):
            yield Path(workspace)

        with patch('ars.front.agent_terminal.session.headless._attach', endpoint):
            async with attach_mcp(env) as workspace:
                self.assertTrue(workspace.is_dir())
                self.assertEqual(list(workspace.iterdir()), [])
            self.assertFalse(workspace.exists())

    async def test_completed_turn_and_explicit_give_up(self):
        for limit, declaration, expected in ((20, "ars_give_up", "gave_up"), (20, "ars_finish", "finished"), (5, None, "token_budget")):
            with self.subTest(limit=limit):
                config = Agent("codex", "unused", "medium", 60, 12, limit, 1000, time.monotonic()+60)
                tools = Mock()
                tools.catalogue.return_value = [dict(name='ars_finish'), dict(name='ars_give_up')]
                tools.call = AsyncMock(return_value=('Episode ended.', False))
                ep = EpisodeTools(tools, None, io.StringIO(), config, lambda tool=None: None)
                ep.task_text, ep.sim_s, ep.url, ep.token = "Move the hand.", 2.5, "unused", "unused"
                ep.steps_left = 80
                ep.save_progress = Mock()
                messages = []

                class Server:
                    usage = None

                    def __init__(self, settings, argv, emit, binding):
                        self.emit = emit
                        instructions = binding["instructions"].lower()
                        assert "editor" not in instructions and "teacher" not in instructions
                        assert settings.deny_read == ("/restricted/results",)

                    async def start(self):
                        pass

                    async def send(self, message):
                        messages.append(message)
                        if len(messages) == 1:
                            self.usage = dict(input=400, cached_input=100, output=5)
                        else:
                            await ep.call(declaration, {})
                        self.emit("done", status="completed")

                    async def close(self):
                        pass

                with patch("ars.front.cli.eval_agent.CodexAppServer", Server), \
                     patch.object(Server, "locate", return_value=(["unused"], None), create=True):
                    self.assertTrue(await ep.preapprove("ars_give_up", {}))
                    self.assertEqual(await CodexAgent(("/restricted/results",)).solve(ep, config, "."), expected)
                self.assertIn(ep.task_text, messages[0])
                self.assertIn("ars_finish", messages[0])
                self.assertNotIn("ars_eval_status", messages[0])
                self.assertEqual(len(messages), 1+ep.nudges)
                self.assertEqual(ep.nudges, int(declaration is not None))
                if ep.nudges:
                    self.assertIn("You have not declared finish or give-up", messages[1])
                    self.assertNotIn("success", messages[1])
                    self.assertNotIn("done=", messages[1])
                    self.assertIn("12 tool calls, 15 output tokens, 600 suite input tokens", messages[1])
                    self.assertEqual(ep.count, 1)
