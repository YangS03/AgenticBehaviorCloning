import unittest
import numpy as np
from metrics import exits


class FirstExit(unittest.TestCase):
    def test_rim_before_wall_and_true_wall_crossing(self):
        previous=np.array([[0,0,.08],[0,0,.04],[0,0,.02],[0,0,.08]])
        current=np.array([[.08,0,.12],[.08,0,.04],[0,0,-.02],[.08,0,.12]])
        leak,poured=exits(previous,current,np.array([True,True,True,False]),.005)
        np.testing.assert_array_equal(leak,[False,True,True,False])
        np.testing.assert_array_equal(poured,[True,False,False,False])


if __name__=='__main__':
    unittest.main()
