"""Owner loop: display-rate state publication, prompt publish of paused commands, step pacing."""
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from ars.base.records.artifacts import RunContext
from ars.app.runtime.session.bus import QueueExpired, SimBus
from ars.app.runtime.session.commands import CommandService
from ars.app.runtime.session.worker import _Connection, _Controller, _OwnerLoop


class Execution:
    robots = property(lambda self: self)  # Execution.robots (RobotControls): this fake serves the robot commands itself
    generation = 0
    step_count = 0
    sim_time = 0.
    class config:
        control_hz = 100

    def actuator_effort_limits(self, instance): return {}

    def __init__(self):
        self.values = {"arm": 0.}

    def step(self, count):
        self.step_count += count
        self.sim_time = self.step_count / 100

    def snapshot(self):
        return dict(schema="ars.rigid-state.v1", config_sha256="a"*64, world_id=0, generation=self.generation,
                    step=self.step_count, time_s=self.sim_time, body_names=["box"], body_q=[[0, 0, 1, 0, 0, 0, 1]],
                    body_qd=[[0]*6], model_robots=[dict(instance="arm", inputs=dict(self.values))])

    def set_actuator_controls(self, instance, values, **kw):
        self.values.update(values)


class Stream:
    """Render-stream stand-in: counts the publishes that mark the viewport dirty."""
    def __init__(self):
        self.marked = 0

    def mark_dirty(self):
        self.marked += 1

    def service(self):
        pass


class Clock:
    def __init__(self):
        self.now = 1000.

    def __call__(self):
        return self.now


class OwnerQueueTests(unittest.TestCase):
    def test_read_queued_behind_ninety_seconds_of_owner_work(self):
        bus, clock = SimBus(queue_wait_s=.05), Clock()
        entered, release = threading.Event(), threading.Event()
        def work():
            entered.set()
            release.wait()
            clock.now += 90
            bus.progress()
        def read():
            entered.wait()
            try:bus.call_as('query', lambda:None)
            except QueueExpired:pass
            release.set()
            return bus.call_as('query', lambda:clock.now)
        command=threading.Thread(target=lambda:bus.call(work))
        command.start()
        result=[]
        reader=threading.Thread(target=lambda:result.append(read()))
        reader.start()
        while reader.is_alive():
            bus.pump()
            reader.join(.001)
        command.join()
        self.assertEqual(result,[1090.])
        self.assertEqual(bus.stats()['commands']['query']['queue_expired'],1)


class OwnerLoopTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=os.environ.get("ARS_TEST_TMP"))
        self.addCleanup(temp.cleanup)
        context = RunContext.create(task_id="owner-loop", candidate_commit="0"*40,
                                    root=Path(temp.name)/"data", cache=Path(temp.name)/"cache")
        self.clock = Clock()
        clock = patch("time.perf_counter", self.clock)
        clock.start();self.addCleanup(clock.stop)
        self.execution = Execution()
        self.service = CommandService(self.execution, context, realtime=True, recording_policy="operations")
        self.addCleanup(self.service.close)
        self.bus = SimBus(queue_wait_s=5);self.addCleanup(self.bus.close)
        self.bus.pump()   # this thread is the owner
        self.controller = _Controller(self.service, self.bus, "session")
        self.stream = Stream();self.controller.stream = self.stream
        self.loop = _OwnerLoop(self.bus, self.controller, self.service, self.stream, threading.Event())
        self.connection = _Connection()
        self.controller.dispatch(self.connection, {"kind": "acquire"})
        self.controller.publish()
        self.n = 0

    def send(self, name, payload=None):
        """Queue a command from a client thread and run owner iterations until it is answered."""
        self.n += 1
        message = {"kind": "command", "command": dict(schema="ars.command.v1", request_id=str(self.n),
                   name=name, payload=payload or {}, generation=0)}
        out = []
        client = threading.Thread(target=lambda: out.append(self.bus.call(self.controller.dispatch, self.connection, message)))
        client.start()
        while client.is_alive():
            self.loop.iterate()
            client.join(.001)
        return out[0]

    def run_for(self, seconds, slice_s=.001):
        end = self.clock.now + seconds
        while self.clock.now < end:
            self.loop.iterate()
            self.clock.now += slice_s

    def test_paused_commands_publish_at_once_and_idle_publishes_nothing(self):
        self.assertFalse(self.service.running)
        published = self.stream.marked
        version = self.bus.snapshot["history_version"]
        for value in (.1, .2):
            result = self.send("actuators", dict(instance="arm", values={"arm": value}))
            self.assertEqual(result["status"], "APPLIED")
            snapshot = self.bus.snapshot   # no further owner iteration: published by the command itself
            self.assertGreater(snapshot["history_version"], version)
            self.assertEqual(snapshot["history_version"], self.service.history.version)
            self.assertEqual(snapshot["model_robots"][0]["inputs"]["arm"], value)
            version = snapshot["history_version"]
        self.assertEqual(self.stream.marked, published+2)
        self.run_for(.5)
        self.assertEqual(self.stream.marked, published+2)   # paused and idle: no periodic publishes
        self.assertEqual(self.execution.step_count, 0)

    def test_reacquired_lease_clears_the_release_pause_reason(self):
        # Editor startup acquires and releases the worker before a page takes the lease: the release pause reason must
        # not outlive the release (it used to stay "control released" until play).
        self.controller.dispatch(self.connection, {"kind": "release"})
        self.assertEqual(self.bus.snapshot["playback"]["pause_reason"], "control released")
        page = _Connection()
        self.assertEqual(self.controller.dispatch(page, {"kind": "acquire"})["status"], "ACQUIRED")
        self.assertEqual(self.bus.snapshot["playback"]["pause_reason"], "paused")
        self.connection = page
        self.send("pause")
        self.assertEqual(self.bus.snapshot["playback"]["pause_reason"], "requested")

    def test_history_read_publishes_but_changes_no_version(self):
        version = self.bus.snapshot["history_version"]
        result = self.send("history")
        self.assertEqual((result["recording"], result["sequence"]), ("NOT_RECORDED", None))
        self.assertEqual(self.bus.snapshot["history_version"], version)

    def test_playback_publishes_at_display_rate_and_stops_with_latest_state(self):
        self.send("play", {"speed": 1})
        published = self.stream.marked
        self.run_for(1.)
        self.assertIn(self.execution.step_count, (100, 101))
        publishes = self.stream.marked-published
        self.assertGreaterEqual(publishes, 55)
        self.assertLessEqual(publishes, 61)
        self.assertLessEqual(self.execution.step_count-self.bus.snapshot["step"], 2)
        self.send("pause")
        self.assertEqual(self.bus.snapshot["step"], self.execution.step_count)
        self.assertFalse(self.bus.snapshot["playback"]["running"])

    def test_drag_updates_while_running_publish_each_command(self):
        self.send("play", {"speed": 1})
        self.send("interaction_begin", dict(transaction_id="drag", action=dict(name="actuators",
                  payload=dict(instance="arm", values={"arm": 0.}))))
        for n in range(1, 6):
            self.run_for(.02)
            before = self.stream.marked
            self.send("interaction_update", dict(transaction_id="drag", sequence=n, action=dict(name="actuators",
                      payload=dict(instance="arm", values={"arm": n/10}))))
            self.assertGreaterEqual(self.stream.marked, before+1)   # published by the command, not deferred
            self.assertEqual(self.bus.snapshot["model_robots"][0]["inputs"]["arm"], n/10)
            self.assertEqual(self.bus.snapshot["history_version"], self.service.history.version)
        self.assertTrue(self.service.running)

    def test_stop_from_tick_publishes_without_waiting(self):
        self.send("play", {"speed": 1})
        self.run_for(.05)
        self.execution.step = lambda count: (_ for _ in ()).throw(RuntimeError("solver failed"))
        before = self.stream.marked
        self.clock.now = self.service._next_tick
        self.loop.iterate()
        self.assertFalse(self.service.running)
        self.assertEqual(self.stream.marked, before+1)
        self.assertFalse(self.bus.snapshot["playback"]["running"])

    def test_wait_never_sleeps_past_the_next_step(self):
        self.send("play", {"speed": 1})
        self.loop.iterate()
        slept = []
        with patch("ars.app.runtime.session.worker.time.sleep", slept.append):
            self.clock.now = self.service._next_tick-.0004
            self.loop.wait()
        self.assertEqual(len(slept), 1)
        self.assertAlmostEqual(slept[0], .0004, places=9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
