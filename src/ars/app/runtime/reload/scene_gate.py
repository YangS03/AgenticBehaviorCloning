"""The running scene's readers-writer gate (one per editor, owned by its SceneReloader).

Agent tools run concurrently (the MCP server answers every request on its own task). Tools that read the running
scene or the committed scene files hold the gate shared; scene writes, the deferred-edit flush and every reload hold it
exclusively, so no reader sees a half-written repository or a worker switch. Waiters are served in arrival order, so a
queued writer is not starved by later readers. The holding task (and the tasks it starts) re-enters the gate freely;
asking for it exclusively while holding it shared is an error (it would wait for itself). Robot control tools also
take `control`, one at a time, before the shared hold. A call waiting for the user's approval lets go of both
(`suspended`) and takes them again after the answer.
"""
import asyncio
from collections import deque
from contextlib import asynccontextmanager
from contextvars import ContextVar


class GateTimeout(TimeoutError):
    """The gate was not free within the caller's timeout."""


_HELD = ContextVar('ars_scene_gate_held', default=())  # this task's holds: [gate, exclusive, control, active] each


class SceneGate:
    def __init__(self):
        self.readers = 0
        self.writer = False
        self._holders = {}
        self.waiting = deque()  # [exclusive, future] in arrival order
        self.control = asyncio.Lock()

    def _hold(self):
        return next((h for h in _HELD.get() if h[0] is self and h[3]), None)

    def holds(self, task):
        return task in self._holders

    def blocker(self, *, control):
        for task, hold in self._holders.items():
            if hold[1] or (control and hold[2]):
                return task
        return next(iter(self._holders), None)

    def held(self):
        """'exclusive', 'shared' or None for the calling task."""
        hold = self._hold()
        return None if hold is None else 'exclusive' if hold[1] else 'shared'

    @asynccontextmanager
    async def hold(self, exclusive, timeout=None, control=False):
        """Hold the gate (re-entrant); `control` also takes the control mutex first. `timeout` seconds of waiting raise
        GateTimeout; None waits as long as it takes."""
        held = self.held()
        if held == 'exclusive' or (held == 'shared' and not exclusive):
            yield
            return
        if held == 'shared':
            raise RuntimeError('the scene gate is held shared by this call; it cannot also take it exclusively')
        hold = [self, exclusive, control, False, asyncio.current_task()]
        await self._take(hold, timeout)
        token = _HELD.set((*_HELD.get(), hold))
        try:
            yield
        finally:
            _HELD.reset(token)
            if hold[3]:  # not when taking it back after a suspension failed
                self._give(hold)

    def shared(self, timeout=None):
        return self.hold(False, timeout)

    def exclusive(self, timeout=None):
        return self.hold(True, timeout)

    @asynccontextmanager
    async def suspended(self):
        """Let go of this call's hold while it waits (for the user's approval), then wait for it again."""
        hold = self._hold()
        if hold is None:
            yield
            return
        self._give(hold)
        try:
            yield
        finally:
            await self._take(hold, None)

    async def _take(self, hold, timeout):
        _, exclusive, control, _, task = hold
        if control:
            await self.control.acquire()
        try:
            await self._acquire(exclusive, timeout)
        except BaseException:
            if control:
                self.control.release()
            raise
        hold[3] = True
        self._holders[task] = hold

    def _give(self, hold):
        del self._holders[hold[4]]
        hold[3] = False
        self._release(hold[1])
        if hold[2]:
            self.control.release()

    def _free(self, exclusive):
        return not self.writer and not (exclusive and self.readers)

    def _grant(self, exclusive):
        if exclusive:
            self.writer = True
        else:
            self.readers += 1

    async def _acquire(self, exclusive, timeout):
        if not self.waiting and self._free(exclusive):
            self._grant(exclusive)
            return
        future = asyncio.get_running_loop().create_future()
        entry = [exclusive, future]
        self.waiting.append(entry)
        try:
            await asyncio.wait_for(future, timeout)
        except TimeoutError:
            self._abandon(entry)
            raise GateTimeout(f'the scene gate was busy for {timeout:.0f} s') from None
        except BaseException:
            self._abandon(entry)
            raise

    def _abandon(self, entry):
        exclusive, future = entry
        if future.done() and not future.cancelled():  # granted as the wait ended: give it back
            self._release(exclusive)
            return
        future.cancel()
        if entry in self.waiting:  # _wake drops done entries itself
            self.waiting.remove(entry)
        self._wake()  # a cancelled writer at the head no longer holds back the readers behind it

    def _release(self, exclusive):
        if exclusive:
            self.writer = False
        else:
            self.readers -= 1
        self._wake()

    def _wake(self):
        while self.waiting:
            exclusive, future = self.waiting[0]
            if future.done():
                self.waiting.popleft()
                continue
            if not self._free(exclusive):
                return
            self.waiting.popleft()
            self._grant(exclusive)
            future.set_result(None)
            if exclusive:
                return
