import unittest
import numpy as np
from types import SimpleNamespace as NS
from .ledger import Source
from .both import surcharge


class TestEntryDrag(unittest.TestCase):
    def setUp(self):
        self.x=NS(raw=np.array([0.,100.,102.]),cap=np.array([100.,103.,102.1]))
        # Minimal dataclass stand-ins with the immutable fields used here.
        from dataclasses import make_dataclass
        start=make_dataclass('X',['cap','raw'])(self.x.cap,self.x.raw)
        result=make_dataclass('Y',['start'])(start)
        self.s=Source('B',[],np.array([0]),y=result,classic='B')

    def test_unchanged_routes_and_cap(self):
        v=surcharge(self.s,50)
        np.testing.assert_allclose(v.y.start.raw,[0.,100.5,102.1])
        np.testing.assert_equal(self.s.y.start.raw,[0.,100.,102.])
        self.assertIs(v.queue,self.s.queue)
        np.testing.assert_equal(surcharge(self.s,0).y.start.raw,self.s.y.start.raw)

    def test_no_opening_or_other_exit_paths(self):
        from dataclasses import replace
        with self.assertRaises(AssertionError):surcharge(replace(self.s,classic=None),5)
        with self.assertRaises(AssertionError):surcharge(replace(self.s,y=None),5)
        with self.assertRaises(AssertionError):surcharge(self.s,-5)
