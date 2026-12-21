"""Generic body spatial drag (editor articulation handles): command contract, owner bookkeeping and history adapter.

Physics is covered by tests/integration/test_body_drag.py; here the model and the wrench owner are stand-ins.
"""
import unittest

import numpy as np
import newton

from ars.base.contracts.protocol.commands import Command
from ars.world.physics.manipulation.body_drag import BodyDrag
from ars.app.runtime.control.control_targets import REVERSIBLE, ControlTargets, target

FIXED, REVOLUTE, PRISMATIC = int(newton.JointType.FIXED), int(newton.JointType.REVOLUTE), int(newton.JointType.PRISMATIC)


class Array:
    def __init__(self, values): self.values = np.asarray(values)
    def numpy(self): return self.values


class Model:
    """world -FIXED- base -REVOLUTE- arm -PRISMATIC- tip ; world -FIXED- post (welded) ; two bodies share a label."""
    def __init__(self, labels=('r/base', 'r/arm', 'r/tip', 'post', 'twin', 'twin')):
        self.body_label = list(labels)
        self.joint_parent = Array([-1, 0, 1, -1])
        self.joint_child = Array([0, 1, 2, 3])
        self.joint_type = Array([FIXED, REVOLUTE, PRISMATIC, FIXED])
        self.body_mass = Array([5., 1., .5, 2., 1., 1.])


class Dragger:
    created = 0
    def __init__(self, model):
        Dragger.created += 1; self.calls = []; self.active = False; self._target_host = np.zeros((1, 7))
    def attach(self, index, position, quat, effective_mass):
        self.calls.append(('attach', index, effective_mass)); self.active = True; self._target_host[0] = [*position, *quat]
    def detach(self): self.calls.append(('detach',)); self.active = False
    def apply(self, state, dt): self.calls.append(('apply', dt))


def command(name, payload):
    return Command.from_dict(dict(schema='ars.command.v1', request_id='r', generation=0, name=name, payload=payload))


class ContractTests(unittest.TestCase):
    def test_body_drag_payload_is_strict(self):
        ok = dict(body='cabinet/drawer', position=[0, 0, 0], quaternion=[0, 0, 0, 1])
        self.assertEqual(command('body_drag', ok).payload['body'], 'cabinet/drawer')
        for bad in (dict(ok, body=''), dict(ok, body=3), dict(ok, body='a\nb'), dict(ok, body='x' * 257),
                    dict(ok, quaternion=[0, 0, 0, 2]), dict(ok, position=[0, 0]), dict(ok, position=[0, 0, float('nan')]),
                    dict(ok, extra=1), {k: v for k, v in ok.items() if k != 'quaternion'}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                command('body_drag', bad)

    def test_release_and_info_take_no_payload(self):
        for name in ('release_body_drag', 'articulation_info'):
            self.assertEqual(command(name, {}).payload, {})
            with self.assertRaises(ValueError): command(name, {'body': 'x'})

    def test_body_drag_is_a_reversible_interaction_action(self):
        self.assertIn('body_drag', REVERSIBLE)
        self.assertEqual(target('body_drag', dict(body='r/arm')), {'kind': 'link', 'entity': 'r/arm'})
        action = dict(name='body_drag', payload=dict(body='r/arm', position=[0, 0, 0], quaternion=[0, 0, 0, 1]))
        cmd = command('interaction_update', dict(transaction_id='t', sequence=1, action=action))
        self.assertEqual(cmd.payload['action']['name'], 'body_drag')


class OwnerTests(unittest.TestCase):
    def setUp(self):
        Dragger.created = 0
        self.drag = BodyDrag(Model(), dragger=Dragger)

    def test_unused_owner_allocates_nothing(self):
        self.assertIsNone(self.drag.dragger); self.assertIsNone(self.drag._topology)
        self.assertFalse(self.drag.active); self.assertIsNone(self.drag.state())
        self.drag.apply(None, .01); self.assertFalse(self.drag.release()); self.assertEqual(Dragger.created, 0)

    def test_resolution_mobility_and_subtree_mass(self):
        self.assertEqual(self.drag.resolve('r/arm'), 1)
        with self.assertRaisesRegex(ValueError, 'unknown'): self.drag.resolve('nope')
        with self.assertRaisesRegex(ValueError, 'ambiguous'): self.drag.resolve('twin')
        self.assertEqual([self.drag.movable(i) for i in range(4)], [False, True, True, False])
        self.assertFalse(self.drag.movable(4))  # no inbound joint: not part of any articulation
        self.assertAlmostEqual(self.drag.subtree_mass(1), 1.5); self.assertAlmostEqual(self.drag.subtree_mass(0), 6.5)

    def test_welded_or_massless_bodies_are_refused(self):
        for label in ('r/base', 'post'):
            with self.assertRaisesRegex(ValueError, 'welded'): self.drag.attach(label, [0, 0, 0], [0, 0, 0, 1])
        self.drag.model.body_mass = Array([5., 0., 0., 2., 1., 1.]); self.drag._topology = None
        with self.assertRaisesRegex(ValueError, 'no mass'): self.drag.attach('r/arm', [0, 0, 0], [0, 0, 0, 1])
        self.assertIsNone(self.drag.dragger)

    def test_kernel_exists_only_while_held(self):
        self.assertTrue(self.drag.attach('r/arm', [1, 2, 3], [0, 0, 0, 1]))
        self.assertFalse(self.drag.attach('r/tip', [1, 2, 3], [0, 0, 0, 1]))  # replaces the body, same kernel
        self.assertEqual(Dragger.created, 1)
        self.assertEqual(self.drag.dragger.calls[-1], ('attach', 2, .5))
        self.assertEqual(self.drag.state(), dict(body='r/tip', body_index=2, active=True, target=[1., 2., 3., 0., 0., 0., 1.], effective_mass=.5))
        self.drag.apply('state', .01); self.assertEqual(self.drag.dragger.calls[-1], ('apply', .01))
        dragger = self.drag.dragger
        self.assertTrue(self.drag.release()); self.assertEqual(dragger.calls[-1], ('detach',))
        self.assertIsNone(self.drag.dragger); self.assertIsNone(self.drag.state()); self.assertFalse(self.drag.release())
        self.assertTrue(self.drag.attach('r/arm', [0, 0, 0], [0, 0, 0, 1])); self.assertEqual(Dragger.created, 2)

    def test_robot_links_are_refused(self):
        drag = BodyDrag(Model(), dragger=Dragger, robots=('r',))
        self.assertEqual(drag.robot('r/arm'), 'r'); self.assertIsNone(drag.robot('rr/arm')); self.assertIsNone(drag.robot('post'))
        for label in ('r/arm', 'r/tip'):
            with self.assertRaisesRegex(ValueError, "robot 'r'.*TCP"): drag.attach(label, [0, 0, 0], [0, 0, 0, 1])
        self.assertIsNone(drag.dragger); self.assertEqual(Dragger.created, 0)
        # A robot that does not own the body changes nothing.
        other = BodyDrag(Model(), dragger=Dragger, robots=('arm',))
        self.assertTrue(other.attach('r/arm', [0, 0, 0], [0, 0, 0, 1]))


class Execution:
    generation = 3
    def __init__(self): self.held = None; self.calls = []
    def body_drag_state(self): return self.held
    def drag_body(self, body, position, quaternion, *, generation=None):
        self.calls.append(('drag', body, list(position), list(quaternion), generation))
        self.held = dict(body=body, target=[*position, *quaternion])
    def release_body(self): self.calls.append(('release',)); self.held = None


class History:
    segment = 0


class Service:
    def __init__(self): self.execution = Execution(); self.history = History()


class HistoryAdapterTests(unittest.TestCase):
    def test_capture_and_restore_link_target(self):
        service = Service(); targets = ControlTargets(service); key = {'kind': 'link', 'entity': 'r/arm'}
        self.assertEqual(targets.capture(key), {'pose': None})
        service.execution.held = dict(body='r/tip', target=[0] * 7)
        self.assertEqual(targets.capture(key), {'pose': None}, 'a drag on another body is not this link')
        service.execution.held = dict(body='r/arm', target=[1, 2, 3, 0, 0, 0, 1])
        self.assertEqual(targets.capture(key), {'pose': [1, 2, 3, 0, 0, 0, 1]})
        record = dict(generation=3, segment=0, target=key, before={'pose': None}, after={'pose': [1, 2, 3, 0, 0, 0, 1]})
        targets.restore(record, {'pose': None})
        self.assertEqual(service.execution.calls[-1], ('release',))
        targets.restore(record, {'pose': [4, 5, 6, 0, 0, 0, 1]})
        self.assertEqual(service.execution.calls[-1], ('drag', 'r/arm', [4, 5, 6], [0, 0, 0, 1], 3))


if __name__ == '__main__':
    unittest.main()
