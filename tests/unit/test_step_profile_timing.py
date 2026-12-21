"""Run profile step counter (app.runtime.session.stepping.advance_steps): on a CUDA execution the step time is the
device span of the launched steps, read from timing events without ever waiting for the device on the step path; a
CPU execution counts the call's wall time."""
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

from ars.app.runtime.session import stepping
from ars.app.runtime.session.stepping import advance_steps, settle_step_time


def service(is_cuda, calls):
    execution = SimpleNamespace(step_count=0, model=SimpleNamespace(device=SimpleNamespace(is_cuda=is_cuda)))
    def step(count):
        calls.append(('step', count))
        execution.step_count += count
    execution.step = step
    return SimpleNamespace(execution=execution, watch=SimpleNamespace(active=False), _tcp_goals={}, step_sample=None,
                           profile=dict(steps=0, step_s=0.), checkpoints=None, step_timer=None, goal_step=None)


class FakeWarp:
    """Events complete when the test says the device has reached them; each pair spans 20 ms of device time."""
    def __init__(self, calls):
        self.calls, self.reached = calls, set()
        warp = self
        class Event:
            def __init__(self, device, enable_timing=False):
                assert enable_timing
            @property
            def is_complete(self):
                return id(self) in warp.reached
        self.Event = Event

    def get_stream(self, device):
        return SimpleNamespace(record_event=lambda event: self.calls.append('record'))

    def get_event_elapsed_time(self, begin, end, synchronize=True):
        self.calls.append(('elapsed', synchronize))
        return 20.

    def synchronize_device(self, device):
        raise AssertionError('the step path must not wait for the device')


class StepProfileTiming(unittest.TestCase):
    def test_cuda_steps_never_wait_and_count_device_time(self):
        calls = []
        svc = service(True, calls)
        fake = FakeWarp(calls)
        with patch.dict('sys.modules', warp=fake):
            self.assertIsNone(advance_steps(svc, 5))
            self.assertEqual(calls, ['record', ('step', 5), 'record'])
            self.assertEqual(svc.profile, dict(steps=5, step_s=0.))   # device not there yet: nothing read
            begin, end = svc.step_timer.pending[0]
            fake.reached |= {id(begin), id(end)}
            advance_steps(svc, 2)                                       # the next call reads the finished pair
            self.assertEqual(svc.profile['steps'], 7)
            self.assertAlmostEqual(svc.profile['step_s'], .02)
            self.assertNotIn(('elapsed', True), calls)
            settle_step_time(svc)                                       # end of run: wait for the rest
            self.assertAlmostEqual(svc.profile['step_s'], .04)
            self.assertEqual(svc.step_timer.pending, [])
            self.assertEqual(len(svc.step_timer.free), 4)               # events are reused

    def test_host_wall_is_not_counted_on_cuda(self):
        # A launch blocking on a full queue waits for earlier calls: only this call's device span counts.
        calls = []
        svc = service(True, calls)
        fake = FakeWarp(calls)
        slow = svc.execution.step
        svc.execution.step = lambda count: (slow(count), time.sleep(.05))
        with patch.dict('sys.modules', warp=fake):
            advance_steps(svc, 1)
            settle_step_time(svc)
        self.assertAlmostEqual(svc.profile['step_s'], .02)

    def test_cpu_and_unprofiled_steps_record_no_events(self):
        for is_cuda, profiled in ((False, True), (True, False)):
            calls = []
            svc = service(is_cuda, calls)
            if not profiled:
                svc.profile = None
            with patch.dict('sys.modules', warp=FakeWarp(calls)):
                advance_steps(svc, 3)
                settle_step_time(svc)
            self.assertEqual(calls, [('step', 3)])
            self.assertIsNone(svc.step_timer)
            if profiled:
                self.assertEqual(svc.profile['steps'], 3)


if __name__ == '__main__':
    unittest.main()
