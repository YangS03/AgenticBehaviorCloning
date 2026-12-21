"""The applied control stream (base.records.control_stream, world.physics.control.stream): recording the control
stack's executed waypoints, replaying them through JointSetpoints.set and the ars.samples.v1 round trip."""
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

NAMES = ['j1', 'j2', 'j3', 'g']
SUBSTEPS = 4


class _Robots:
    def __init__(self):
        self.caps, self.calls = {}, []

    def actuator_effort_limits(self, instance):
        return dict(self.caps)

    def set_actuator_effort_cap(self, instance, name, cap, limits):
        self.caps[name] = tuple(float(v) for v in limits)
        self.calls.append(('set', name, self.caps[name]))

    def clear_actuator_effort_cap(self, instance, name):
        self.caps.pop(name, None)
        self.calls.append(('clear', name))


def _stack():
    import warp as wp
    from ars.world.physics.control.setpoints import JointSetpoints
    ctrl = wp.array(np.zeros(5, np.float32), dtype=float, device='cpu')
    sp = JointSetpoints(ctrl, [[0, 1, 2, 3]], np.array([2., 2., 3., 5.]), np.array([40., 40., 0., 0.]),
                        np.array([-1., -1., -2., 0.]), np.array([1., 1., 2., .04]), .002, names=NAMES)
    binding = types.SimpleNamespace(world_id=0, instance='arm', actuators={'j1': 0, 'j2': 1, 'j3': 2, 'g': 3, 'base': 4})
    execution = types.SimpleNamespace(control=types.SimpleNamespace(mujoco=types.SimpleNamespace(ctrl=ctrl)),
                                      model_bindings=[binding], robots=_Robots(), step_count=0, generation=3)
    stack = types.SimpleNamespace(execution=execution, groups={'arm': sp}, fractions={'arm': 1.}, motors=lambda: None)

    def speed(instance, fraction):
        stack.fractions[instance] = fraction
        sp.set_limits(np.array([2., 2., 3., 5.]) * fraction, np.array([40., 40., 0., 0.]))
    stack.set_speed_fraction = speed
    return stack, sp, ctrl


def _run(ticks, script=None, stream=None, record=True):
    """Run `ticks` control ticks; script(tick, stack, sp, ctrl) issues the commands of a tick (the original run);
    stream: replay it instead. Returns (ctrl per substep, recorded stream, effort calls)."""
    from ars.world.physics.control.stream import ControlStreamPlayer, ControlStreamRecorder
    stack, sp, ctrl = _stack()
    recorder = ControlStreamRecorder(stack) if record else None
    player = None if stream is None else ControlStreamPlayer(stack, stream)
    trace = []
    with mock.patch('ars.world.physics.probes.actuator_effort.EffortCap', lambda *a: None):
        for tick in range(ticks):
            stack.execution.step_count = tick
            if script is not None:
                script(tick, stack, sp, ctrl)
            if player is not None:
                player.apply(tick)
            if recorder is not None:
                recorder.record(tick, stack.execution.generation)
            for _ in range(SUBSTEPS):
                sp.before_substep()
                trace.append(ctrl.numpy().copy())
    return np.array(trace), None if recorder is None else recorder.collect(), stack.execution.robots.calls


def _script(tick, stack, sp, ctrl):
    import warp as wp
    rng = np.random.default_rng(tick)
    target = sp.target_numpy(0).copy()
    if tick % 7 == 1:  # as fast as the limits allow, all channels (some beyond range: clipped)
        sp.set(rng.uniform(-1.5, 1.5, (1, 4)).astype(np.float32))
    if tick % 5 == 2:  # a fixed ramp with an action delay on two channels; the same tick, another group
        row = target.copy()
        row[:2] = rng.uniform(-.8, .8, 2)
        sp.set(row[None], steps=12, delay=np.array([3], np.int32))
        row2 = sp.target_numpy(0).copy()
        row2[3] = .03 if tick % 10 == 2 else .0
        sp.set(row2[None], steps=6)
    if tick % 6 == 3:  # re-issuing the current target leaves the ramps alone
        sp.set(target[None])
    if tick % 9 == 4:
        sp.set(np.full((1, 4), 5., np.float32), steps=2)  # far: speed projection keeps the goal near
    if tick == 6:
        stack.set_speed_fraction('arm', .5)
    if tick == 8:
        stack.execution.robots.set_actuator_effort_cap('arm', 'g', None, (-1., 1.))
    if tick == 15:
        stack.execution.robots.clear_actuator_effort_cap('arm', 'g')
    ctrl_host = ctrl.numpy()
    ctrl_host[4] = np.sin(.3 * tick)  # a directly written input (a base drive)
    ctrl.assign(ctrl_host)


class DefaultSpeedTest(unittest.TestCase):
    def test_learning_keeps_its_own_default_and_a_scene_value_wins(self):
        from types import SimpleNamespace
        from unittest import mock
        from ars.app.learning.speed import learning_speed
        from ars.base.contracts.robots.control import DEFAULT_SPEED_FRACTION, RL_SPEED_FRACTION, speed_fraction
        from ars.world.physics.control.stack import ControlStack
        self.assertEqual((DEFAULT_SPEED_FRACTION, speed_fraction(None), RL_SPEED_FRACTION), (.8, .8, .2))
        robots = [SimpleNamespace(name='plain', speed_fraction=None), SimpleNamespace(name='own', speed_fraction=.5)]
        stack = ControlStack(SimpleNamespace(config=SimpleNamespace(model_robots=robots)))
        stack.groups = dict(plain=None, own=None)
        with mock.patch.object(stack, 'set_speed_fraction') as put, \
                mock.patch('ars.world.physics.control.stack.control_stack_of', return_value=stack):
            learning_speed(stack.execution)
        put.assert_called_once_with('plain', RL_SPEED_FRACTION)


class ControlStreamTest(unittest.TestCase):
    def setUp(self):
        import warp as wp
        wp.init()

    def test_replay_executes_the_recorded_inputs_bitwise_and_records_the_same_stream(self):
        original, stream, calls = _run(40, _script)
        self.assertEqual(len(stream['arrays']['tick']), 40)
        self.assertTrue(stream['arrays']['r0.issued'].any())
        replayed, again, replay_calls = _run(40, stream=stream)
        np.testing.assert_array_equal(original, replayed)
        for name, values in stream['arrays'].items():
            np.testing.assert_array_equal(values, again['arrays'][name], err_msg=name)
        self.assertEqual([c[:2] for c in calls], [c[:2] for c in replay_calls])

    def test_samples_round_trip_and_timeline(self):
        from ars.base.records.control_stream import concatenate, contiguous, read_control, timeline
        from ars.base.records.samples import SampleColumns, read_samples, write_columns
        _, stream, _ = _run(20, _script)
        columns = SampleColumns()
        for step in range(21):
            columns.append(dict(step=step, generation=3, value=float(step)))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'samples.npz'
            write_columns(path, columns, timeline(stream, before=20))
            self.assertEqual([s['step'] for s in read_samples(path)], list(range(21)))
            back = read_control(path)
            self.assertIsNone(contiguous(back))
            for name, values in stream['arrays'].items():
                np.testing.assert_array_equal(values, back['arrays'][name], err_msg=name)
            plain = Path(folder) / 'plain.npz'
            write_columns(plain, columns)
            self.assertIsNone(read_control(plain))
        # A restore to tick 10 replaces ticks 10..19; events of the replaced rows go with them.
        tail = timeline(stream, before=20)
        restored = concatenate([stream, {**tail, 'arrays': {k: (v[10:15] if k in ('tick', 'generation') or k.startswith('r0.')
                                                                 else v[:0]) for k, v in tail['arrays'].items()}}])
        kept = timeline(restored)
        self.assertEqual(kept['arrays']['tick'].tolist(), list(range(15)))
        self.assertIsNone(contiguous(kept))
        self.assertEqual(kept['arrays']['effort.tick'].tolist(), [8])  # the release at tick 15 was replaced
        self.assertEqual(timeline(stream, since=4)['arrays']['tick'].tolist(), [])


if __name__ == '__main__':
    unittest.main()
