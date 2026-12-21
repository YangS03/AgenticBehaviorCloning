"""ars.app.runtime.reload.scene_gate: shared and exclusive holds in arrival order, re-entry, timeouts and cancelled waiters."""
import asyncio
import contextvars
import unittest

from ars.app.runtime.reload.scene_gate import GateTimeout, SceneGate


async def enter(gate, exclusive):
    async with gate.hold(exclusive):
        return True


def other(coroutine):
    """A task of another call (tasks started under a hold inherit it)."""
    return asyncio.create_task(coroutine, context=contextvars.Context())


class SceneGateTests(unittest.IsolatedAsyncioTestCase):
    async def test_readers_share_and_a_writer_waits_for_them(self):
        gate, order = SceneGate(), []

        async def hold(name, exclusive, seconds):
            async with gate.hold(exclusive):
                order.append(name + '+')
                await asyncio.sleep(seconds)
                order.append(name + '-')
        tasks = [asyncio.create_task(hold('r1', False, 0.05)), asyncio.create_task(hold('r2', False, 0.05))]
        await asyncio.sleep(0)
        tasks.append(asyncio.create_task(hold('w', True, 0.01)))
        await asyncio.gather(*tasks)
        self.assertEqual(order, ['r1+', 'r2+', 'r1-', 'r2-', 'w+', 'w-'])

    async def test_a_queued_writer_holds_back_later_readers(self):
        gate, order = SceneGate(), []

        async def hold(name, exclusive):
            async with gate.hold(exclusive):
                order.append(name)
                await asyncio.sleep(0.02)
        first = asyncio.create_task(hold('r1', False))
        await asyncio.sleep(0)
        writer = asyncio.create_task(hold('w', True))
        await asyncio.sleep(0)
        late = asyncio.create_task(hold('r2', False))
        await asyncio.gather(first, writer, late)
        self.assertEqual(order, ['r1', 'w', 'r2'])

    async def test_reentry_and_child_tasks(self):
        gate = SceneGate()
        async with gate.exclusive():
            async with gate.shared():
                async with gate.exclusive():
                    self.assertEqual(gate.held(), 'exclusive')
            self.assertTrue(await asyncio.wait_for(asyncio.create_task(enter(gate, True)), 1))  # a task it starts holds it too
        self.assertEqual((gate.held(), gate.writer, gate.readers), (None, False, 0))
        async with gate.shared():
            with self.assertRaises(RuntimeError):
                async with gate.exclusive():
                    pass
        self.assertEqual(gate.readers, 0)

    @staticmethod
    async def _timed(gate):
        async with gate.exclusive(timeout=0.02):
            pass

    async def test_timeout_and_cancel_leave_the_gate_usable(self):
        gate = SceneGate()
        async with gate.shared():
            with self.assertRaises(GateTimeout):
                await other(self._timed(gate))
            waiter = other(enter(gate, True))
            await asyncio.sleep(0)
            reader = other(enter(gate, False))  # queued behind the writer
            await asyncio.sleep(0.01)
            self.assertFalse(reader.done())
            waiter.cancel()
            self.assertTrue(await asyncio.wait_for(reader, 1))  # the cancelled writer no longer holds it back
        self.assertEqual((gate.writer, gate.readers, list(gate.waiting)), (False, 0, []))
        self.assertTrue(await asyncio.wait_for(enter(gate, True), 1))


if __name__ == '__main__':
    unittest.main()
