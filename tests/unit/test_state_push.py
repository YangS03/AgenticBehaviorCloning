"""Publish sequence and the `display` long-poll that the editor's state push is built on."""
import threading
import time
import unittest

from ars.app.runtime.session.bus import BusClosed, SimBus
from ars.app.runtime.session.worker import DISPLAY_WAIT_MAX_S, _display_result


class PublishSequence(unittest.TestCase):
    def test_every_publish_counts_even_without_a_new_step(self):
        bus = SimBus()
        bus.publish({'generation': 0, 'step': 3, 'v': 1});bus.publish({'generation': 0, 'step': 3, 'v': 2})
        self.assertEqual(bus.published, 2)
        self.assertEqual(bus.wait_for_publish(after=1, timeout=0), (2, {'generation': 0, 'step': 3, 'v': 2}))

    def test_waiter_wakes_on_publish_and_skips_to_the_newest(self):
        bus = SimBus();bus.publish({'generation': 0, 'step': 0})
        got = [];started = threading.Event()
        def wait():
            started.set();got.append((time.perf_counter(), bus.wait_for_publish(after=1, timeout=5)))
        thread = threading.Thread(target=wait);thread.start();started.wait(1);time.sleep(.05)
        sent = time.perf_counter()
        bus.publish({'generation': 0, 'step': 1})
        thread.join(2)
        woke, (seq, snap) = got[0]
        self.assertLess(woke - sent, .05, 'a waiter must wake on publish, not on a poll interval')
        self.assertEqual((seq, snap['step']), (2, 1))
        bus.publish({'generation': 0, 'step': 2});bus.publish({'generation': 0, 'step': 3})
        self.assertEqual(bus.wait_for_publish(after=2, timeout=0)[1]['step'], 3, 'a slow reader gets the newest publish')

    def test_returned_snapshot_is_a_copy(self):
        bus = SimBus();bus.publish({'generation': 0, 'step': 0, 'items': [1]})
        bus.wait_for_publish(after=0, timeout=0)[1]['items'].append(2)
        self.assertEqual(bus.snapshot['items'], [1])

    def test_deadline_returns_none_and_close_wakes_waiters(self):
        bus = SimBus();bus.publish({'generation': 0, 'step': 0})
        start = time.perf_counter()
        self.assertIsNone(bus.wait_for_publish(after=1, timeout=.05))
        self.assertGreaterEqual(time.perf_counter() - start, .04)
        errors = []
        thread = threading.Thread(target=lambda: errors.append(self._raises(lambda: bus.wait_for_publish(after=1, timeout=5))))
        thread.start();time.sleep(.05);bus.close();thread.join(2)
        self.assertEqual(errors, [BusClosed])

    def test_invalid_arguments(self):
        bus = SimBus()
        for kwargs in ({'after': -1, 'timeout': 0}, {'after': 1.5, 'timeout': 0}, {'after': True, 'timeout': 0},
                       {'after': 0, 'timeout': -1}, {'after': 0, 'timeout': float('inf')}):
            with self.assertRaises(ValueError):bus.wait_for_publish(**kwargs)

    @staticmethod
    def _raises(fn):
        try:fn()
        except Exception as exc:return type(exc)


class DisplayRequest(unittest.TestCase):
    def test_without_payload_display_is_unchanged(self):
        bus = SimBus();bus.publish({'generation': 0, 'step': 4})
        self.assertEqual(_display_result(bus, None), {'status': 'READY', 'data': {'generation': 0, 'step': 4}})

    def test_long_poll_returns_newer_publish_or_unchanged(self):
        bus = SimBus();bus.publish({'generation': 0, 'step': 4})
        self.assertEqual(_display_result(bus, {'after': 0, 'timeout_s': 1}),
                         {'status': 'READY', 'data': {'generation': 0, 'step': 4}, 'publish_seq': 1})
        self.assertEqual(_display_result(bus, {'after': 1, 'timeout_s': 0}), {'status': 'UNCHANGED', 'publish_seq': 1})

    def test_encoded_display_reply_is_byte_identical(self):
        import hashlib
        from ars.base.contracts.protocol.wire import encode
        bus = SimBus();bus.publish({'generation': 0, 'step': 4, 'body_q': [[0., 0., .5, 0., 0., 0., 1.]]})
        line = lambda result: encode({'schema': 'ars.worker-response.v1', 'session_id': 's', 'id': 'r', 'result': result})
        for payload in (None, {'after': 0, 'timeout_s': 1}, {'after': 1, 'timeout_s': 0}):
            shared, plain = line(_display_result(bus, payload, encoded=True)), line(_display_result(bus, payload))
            self.assertEqual(hashlib.sha256(shared).hexdigest(), hashlib.sha256(plain).hexdigest(), payload)

    def test_payload_is_validated(self):
        bus = SimBus()
        for payload in ({'after': 0}, {'timeout_s': 1}, {'after': -1, 'timeout_s': 1}, {'after': 0, 'timeout_s': DISPLAY_WAIT_MAX_S + 1},
                        {'after': 0, 'timeout_s': '1'}, {'after': 0, 'timeout_s': 1, 'extra': 1}, [0, 1]):
            with self.assertRaises(ValueError, msg=payload):_display_result(bus, payload)


if __name__ == '__main__':
    unittest.main()
