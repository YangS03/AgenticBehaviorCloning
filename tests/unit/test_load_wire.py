"""Fault classification must not confuse peer EOF with a known encoding limit."""
import unittest
from ars.base.contracts.protocol.wire import encode, decode, WireError, MAX_LINE

class LoadWireTests(unittest.TestCase):
    def test_faults(self):
        for data, code in [(b'', 'WIRE_EOF'), (b'{"a":1}', 'WIRE_TRUNCATED'),
                           (b'x'*(MAX_LINE+1), 'WIRE_LIMIT_EXCEEDED'),
                           (b'{bad}\n', 'WIRE_INVALID_JSON'),
                           (b'{"a":1,"a":2}\n', 'WIRE_DUPLICATE_FIELD'),
                           (b'{"a":NaN}\n', 'WIRE_NONFINITE')]:
            with self.subTest(code=code), self.assertRaises(WireError) as raised:
                decode(data)
            self.assertEqual(raised.exception.code, code)
            self.assertEqual(raised.exception.received_bytes, len(data))
    def test_encoded_limit_has_actual_length(self):
        with self.assertRaises(WireError) as raised:
            encode({'data':'x'*MAX_LINE})
        self.assertEqual(raised.exception.code, 'WIRE_LIMIT_EXCEEDED')
        self.assertEqual(raised.exception.encoded_bytes, MAX_LINE+12)
    def test_serialization_failure(self):
        for value in [{'n':float('nan')}, {'n':object()}]:
            with self.assertRaises(WireError) as raised:
                encode(value)
            self.assertEqual(raised.exception.code, 'WIRE_SERIALIZATION_FAILED')
    def test_compatible_round_trip(self):
        self.assertEqual(decode(encode({'schema':'ars.worker-response.v1','result':{'status':'READY'}})),
                         {'schema':'ars.worker-response.v1','result':{'status':'READY'}})
