"""Local fixtures only. Keep the original B simulator as independent reference."""
from pathlib import Path
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from ..test_account import fixture, bar
from ..account import simulate
from . import requested
from .book import Strategy, replay, record, TESTS
from .common import states
from .regimes import policy


class TestBook(unittest.TestCase):
    def test_b_parity_without_rotation(self):
        for changes in ({}, {2:bar(100,88),3:bar(85,122)}, {4:bar(102,104,116)},
                        {9:bar(segment=2)}, {9:bar(118,119)}):
            db=fixture(changes)
            rows=[[i] for i in range(23)]
            for test in ('std','lag','cost','hard'):
                ref=simulate(db,rows,None,span=(0,22),costs=TESTS[test].costs)
                now=replay(db,Strategy(rows),(0,22),TESTS[test])
                np.testing.assert_allclose(now.nav,ref.nav,rtol=0,atol=1.e-6)
                self.assertEqual([(x.day,x.end,x.reason) for x in now.trades],
                                 [(x.day,x.end,x.reason) for x in ref.trades])

    def test_exit_on_following_open(self):
        db=fixture({4:bar(92,116,130)})
        rank=np.ones((23,1))
        rank[3,0]=.15
        r=replay(db,Strategy([[0]]+[[]]*22,policy=policy(rank)),(0,22))
        x,=r.trades
        self.assertEqual((x.reason,x.day,x.end),('rotate',1,4))
        self.assertLess(x.pnl,-.08)
        self.assertEqual(record(r)['rotate'],1)

    def test_fixed_size_before_open_and_no_substitution(self):
        def trade(first):
            db=fixture({1:bar(first,100)})
            db.x=np.full((23,50),np.log(5e9))
            db.sid[1]=1
            db.t[1]=0
            db.lut=np.column_stack([db.lut,np.zeros(23,dtype=int)])
            r=replay(db,Strategy([[0,1]]+[[]]*22,slots=1),(0,22),TESTS['strict'])
            return r.trades
        self.assertFalse(trade(106))
        self.assertEqual(trade(95)[0].qty,trade(104)[0].qty)

    def test_market_state_no_future(self):
        a=np.random.default_rng(4).uniform(size=(45,2))
        x=states(SimpleNamespace(breadth=a.copy()))
        a[31:]=0
        y=states(SimpleNamespace(breadth=a))
        for k,v in x.items():
            np.testing.assert_array_equal(v[:31],y[k][:31])
        self.assertAlmostEqual(x['low'][30],a[20:30,0].min())

    def test_manual_only(self):
        with tempfile.TemporaryDirectory() as f, patch.dict(os.environ,
                    GITHUB_EVENT_NAME='workflow_dispatch',GITHUB_EVENT_PATH=str(Path(f)/'example')):
            p=Path(os.environ['GITHUB_EVENT_PATH'])
            p.write_text('{"inputs":{"study":"relative","horizon":"true"}}')
            self.assertTrue(requested('relative'))
            self.assertFalse(requested('prospect'))
            os.environ['GITHUB_EVENT_NAME']='schedule'
            self.assertFalse(requested('relative'))
            os.environ['GITHUB_EVENT_NAME']='workflow_dispatch'
            p.write_text('{"inputs":{"study":"relative","horizon":"false"}}')
            self.assertFalse(requested('relative'))

    def test_closing_auction_never_receives_earlier_high(self):
        db=fixture({1:bar(96,102,120),2:bar(100,100)})
        db.x=np.ones((23,50))*np.log1p(1.e10)
        policy=Strategy([[0]]+[[]]*22)
        a=replay(db,policy,(0,22),TESTS['strict'])
        b=replay(db,policy,(0,22),TESTS['closing'])
        self.assertEqual(a.trades[0].reason,'target')
        self.assertEqual(b.trades[0].reason,'time')
        self.assertLess(b.trades[0].pnl,-.02)
        self.assertEqual(a.trades[0].qty,b.trades[0].qty)
        self.assertEqual(db.tape[1,1],96.)
        db.tape[1,2]=107.
        self.assertFalse(replay(db,policy,(0,22),TESTS['closing']).trades)
