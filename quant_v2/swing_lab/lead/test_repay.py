import unittest
from unittest.mock import patch
import numpy as np
from .repay import NAMES, TIME, shuffle, compare, accounts, removal
from .overlay import reserve
from .test_paired import mock
from .test_tickets import fixture,bar
from ..pullback.outcomes import play
from ..pullback.book import instructions


class TimeExit(unittest.TestCase):
    def test_no_upside_cap_keeps_the_hard_stop(self):
        db,e,_=fixture()
        bar(db,19,100.,111.,115.,99.)
        bar(db,20,109.,100.,111.,95.)
        z=play(db,e,TIME)
        self.assertFalse(z.hit[0])
        self.assertTrue(z.loss[0])
        self.assertEqual(z.end[0],20)
        self.assertTrue(z.net[0]<-.04)

    def test_omission(self):
        db,e,_=fixture()
        for t in range(19,29):
            bar(db,t,100.,110.,115.,99.)
        out=play(db,e,TIME)
        self.assertEqual(out.end[0],28)
        self.assertTrue(out.net[0]>.08)
        top=[[] for _ in db.dates]
        sel=np.array([True])
        rank=np.array([1.])
        span=(0,129)
        base,_=reserve(db,span,top,e,instructions(db,e,sel,rank),TIME,out)
        z=list(removal(db,e,rank,top,sel,span,base,TIME,out))
        self.assertEqual(len(z),1)
        self.assertEqual(z[0]['pulls'],0)
        self.assertAlmostEqual(z[0]['amountLost'],base.nav[-1]-base.nav[0])

    def test_shuffling(self):
        v=np.arange(38)<17
        bands=[np.arange(i,37,4) for i in range(4)]
        k=shuffle(v,bands,np.random.default_rng(33))
        for band in bands:
            self.assertEqual(k[band].sum(),v[band].sum())
        self.assertFalse(k[-1])
        self.assertFalse(np.array_equal(v,k))

    def test_reproduction(self):
        db,_,_,top,e=mock()
        sel={k:np.ones(len(e),bool) for k in NAMES}
        sp=(0,129)
        with patch('swing_lab.lead.repay.emit') as log:
            compare(db,e,sel,dict(test=sp))
            accounts(db,e,np.ones(len(e)),sel,dict(B=top,low=top),sp,'test',reps=2)
            a=[v.kwargs for v in log.call_args_list if v.args[0]=='ldTimeNull']
            self.assertEqual(a[0]['movable'],0)
            np.testing.assert_array_equal(a[0]['asGood'],[2,2])
