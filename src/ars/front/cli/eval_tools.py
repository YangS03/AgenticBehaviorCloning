"""Count, serialize and record policy calls at the MCP dispatch boundary.

`transcript` gets one JSON line per call with its whole arguments and answer, for whoever checks the run afterwards. It lies
in the judge's result folder, which the agent cannot read."""
import asyncio
import json
import time

from ars.front.agent_terminal.session.common import EVAL_CALL_RECORD
from ars.front.agent_terminal.session.workspace import Workspace

from .eval_results import failure
from .eval_thinking import CHUNK, NOT_YET

CODE_BYTES = 1 << 16   # a controller file; the tool takes no larger one


def readable(answer):
    """A tool answer without image data; JSON text is stored as JSON."""
    if isinstance(answer, list):
        return [dict(type="image", mimeType=block.get("mimeType"), characters=len(block.get("data", "")))
                if block.get("type") == "image" else dict(block, text=readable(block.get("text"))) for block in answer]
    try:
        return json.loads(answer) if isinstance(answer, str) else answer
    except ValueError:
        return answer


class EpisodeTools:
    def __init__(self, tools, access, log, config, status, transcript=None, thinking=None):
        self.tools = tools
        self.access = access
        self.log = log
        self.transcript = transcript
        self.thinking = thinking   # eval_thinking.ThinkingClock when time goes on between the calls
        self.workspace = None
        self.config = config
        self.status = status
        self.started = time.monotonic()
        self.count = 0
        self.nudges = 0
        self.verdict = None
        self.error = None   # why the verdict is infra_failure
        self.usage = None
        self.lock = asyncio.Lock()

    def catalogue(self, access):
        return self.tools.catalogue(access)

    async def preapprove(self, name, arguments):
        return not self.verdict and any(t["name"] == name for t in self.catalogue(self.access))

    async def _let_time_pass(self, arrived, row):
        """Simulate the time since the last answer. Returns what to answer instead of the call if that takes too long."""
        thinking, before = self.thinking, self.thinking.steps
        ticks = thinking.gap(arrived)
        try:
            while ticks > 0 and not thinking.late(arrived):
                done = await self.tools.hold(min(ticks, CHUNK), self.access)
                thinking.steps += done
                ticks -= done or ticks   # nothing moved: do not try forever
        except RuntimeError as exc:   # the simulation cannot go on; the call itself tells the agent
            row["thinking_error"], ticks = str(exc), 0
        steps = thinking.steps - before
        row["thinking"] = dict(steps=steps, simulated_s=round(steps/thinking.hz, 6))
        if ticks > 0:
            thinking.owe(ticks)
            return NOT_YET.format(ticks/thinking.hz)

    async def call(self, name, arguments, access=None):
        arrived = self.thinking.now() if self.thinking else None
        async with self.lock:
            if self.verdict:
                return self.verdict, True
            self.count += 1
            started = time.monotonic()
            row = dict(sequence=self.count, tool=name, elapsed_s=round(started - self.started, 3))
            said = dict(sequence=self.count, tool=name, arguments=arguments, **self._code(name, arguments))
            record_token = EVAL_CALL_RECORD.set(row)
            shell_s = 0.
            try:
                if self.thinking:
                    late = await self._let_time_pass(arrived, row)
                    said["thinking"] = row["thinking"]
                    if late:
                        row["status"], said["result"] = "not run", late
                        return late, True
                    ran = self.thinking.now()
                answer, failed = await self.tools.call(name, arguments, self.access)
                row["status"] = "error" if failed else "ok"
                said["result"] = readable(answer)
                if self.thinking and name == "ars_run_command":
                    shell_s = self.thinking.now() - ran if failed else said["result"]["wall_s"]
                if failed and isinstance(answer, str):
                    row["error"] = answer[:200] if "/" not in answer and "\\" not in answer else "tool refused"
                if not failed and name in ("ars_finish", "ars_give_up"):
                    self.verdict = "finished" if name == "ars_finish" else "gave_up"
                else:
                    self.verdict = self.status()
                if self.verdict is None and self.count >= self.config.tool_calls:
                    self.verdict = "tool_budget"
                return answer, failed
            except BaseException as exc:
                row["diagnostic"] = str(exc)
                row["status"] = "interrupted"
                self.verdict = "infra_failure"
                self.error = failure(type(exc).__name__, exc)
                raise
            finally:
                EVAL_CALL_RECORD.reset(record_token)
                row["wall_s"] = round(time.monotonic() - started, 3)
                self.log.write(json.dumps(row) + "\n")
                self.log.flush()
                if self.transcript is not None:
                    said.update(status=row["status"], elapsed_s=row["elapsed_s"], wall_s=row["wall_s"])
                    self.transcript.write(json.dumps(said, default=str) + "\n")
                    self.transcript.flush()
                if self.thinking:
                    self.thinking.answered(shell_s)

    def _code(self, name, arguments):
        """The text of the controller file a call runs, since the file may change before the next call."""
        if name != "ars_run_controller" or self.transcript is None or self.workspace is None:
            return {}
        try:
            return dict(code=(Workspace(self.workspace).read(arguments["path"], CODE_BYTES) or b"").decode(errors="replace"))
        except (ValueError, OSError, KeyError, TypeError) as exc:
            return dict(code_error=str(exc))
