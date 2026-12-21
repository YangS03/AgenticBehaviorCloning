import unittest
import hashlib
from ars.base.contracts.protocol.wire import RawJSON,WireError,encode,decode,encode_value


class Wire(unittest.TestCase):
    def test_raw_json_splice_is_byte_identical(self):
        state={'generation':3,'step':120,'body_q':[[0.1,-2.5e-08,1/3,0.,0.,0.70710678,0.70710678]],
               'body_names':['caf\u00e9','"q"\\'],'nested':{'a':[],'b':None,'c':True},'x':1e300}
        envelope=lambda data:{'schema':'ars.worker-response.v1','session_id':'s'*32,'id':'i'*32,
                              'result':{'status':'READY','data':data,'publish_seq':7}}
        spliced=encode(envelope(RawJSON(encode_value(state))))
        self.assertEqual(hashlib.sha256(spliced).hexdigest(),hashlib.sha256(encode(envelope(state))).hexdigest())
        self.assertEqual(decode(spliced)['result']['data'],state)
        two=encode({'a':RawJSON(b'[1,2]'),'b':[RawJSON(b'{}'),RawJSON(b'"x"')]})
        self.assertEqual(two,encode({'a':[1,2],'b':[{},'x']}))
        with self.assertRaises(TypeError):RawJSON('[1]')
        with self.assertRaises(WireError):encode({'a':object()})
        with self.assertRaises(WireError):encode_value({'x':float('nan')})

    def test_strict_framing(self):
        self.assertEqual(decode(encode({'data':[1,2]})),{'data':[1,2]})
        for line in (b'{}',b'[]\n',b'{"x":1,"x":2}\n',b'{"x":NaN}\n'):
            with self.assertRaises(ValueError):decode(line)
        with self.assertRaises(ValueError):encode({'x':float('inf')})
