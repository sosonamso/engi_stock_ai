import unittest
import numpy as np
from .fund_rights import Payments,schedule,events
from .fund_cash import execute,open_series,FEE
from .fundcarry import shifts


class Carry(unittest.TestCase):
    def test_reference_dates(self):
        rows=[[str(20230101+i)]for i in range(9)]
        z=events(rows,[('20230103',40)],[('20230104','20230106',44,42)])
        assert z==[['20230103','20230106',44,42,1,4]]
        q,s=schedule([r[0]for r in rows],[z,[]])
        self.assertEqual(q,{2:[(0,5,44,42)]})
        np.testing.assert_equal(s[0],[1,1,1,44,42])

    def test_bad_clock(self):
        d=[[str(20230101+i)]for i in range(9)]
        with self.assertRaises(ValueError):events(d,[('20230103',40)],[('20230104','20230105',43,42)])
        with self.assertRaises(ValueError):events(d,[('20230103',40)],[])
        with self.assertRaises(ValueError):events(d,[('20230103',40)],[('20230104','20230106',44,45)])
        with self.assertRaises(ValueError):schedule([r[0]for r in d[:4]],[[['20230103','20230106',44,42,1,4]],[]])

    def test_earlier(self):
        d=[[str(20210101+i)]for i in range(9)]
        self.assertEqual(events(d,[('20210102',100)],[]),[['20210102','20210105',100,100,0,0]])

    def test_right(self):
        q=Payments({2:[(0,5,100,50),(1,4,10,10)]},6,.154)
        self.assertEqual(q.after_close(1,[2,3]),(0,0))
        cash,value=q.after_close(2,[10,5])
        self.assertEqual(cash,0)
        self.assertAlmostEqual(value,965.30)
        self.assertAlmostEqual(q.after_close(3,[0,0])[1],965.30)
        self.assertAlmostEqual(q.after_close(4,[0,0])[1],923.)
        self.assertAlmostEqual(q.after_close(5,[0,0])[0],923.)
        self.assertAlmostEqual(q.reconcile()['tax'],84.7)

    def test_seller_and_ex_buyer(self):
        data=np.full((25,2,10),10000.)
        v=open_series(data)
        w=np.zeros((6,2))
        w[0,0]=w[1,1]=1
        # The first fund is sold on ex-date. The second was not owned.
        q=Payments({2:[(0,5,100,0),(1,5,300,0)]},6,0)
        x=execute(v,(w,True,0.),1.,slip=0,capital=115000,payments=q)
        self.assertAlmostEqual(x.stats['collected'],1000)
        self.assertAlmostEqual(x.nav[2],116000-21*10000*FEE)
        self.assertAlmostEqual(x.nav[-1],116000-22*10000*FEE)
        self.assertEqual(x.stats['fills'],2)
        w[0,0]=0
        z=execute(v,(w,True,0.),1.,slip=0,capital=115000,
                  payments=Payments({2:[(1,5,300,0)]},6,0))
        self.assertEqual(z.stats['collected'],0)

    def test_no_anticipation(self):
        size=8
        data=np.full((size+19,2,10),10000.)
        v=open_series(data)
        w=np.zeros((size,2))
        w[:,0]=1.
        q=Payments({2:[(0,5,1000,0)]},size,0)
        x=execute(v,(w,False,0.),1.,slip=0,capital=110000.,payments=q)
        # Initial ten units. Claim buys no extra unit until next session.
        self.assertAlmostEqual(x.nav[2],120000-1.e5*FEE)
        self.assertAlmostEqual(x.nav[2],x.nav[5])
        self.assertAlmostEqual(x.nav[5]-x.nav[6],10000*FEE)
        self.assertEqual(x.stats['fills'],2)

    def test_holdings_timing(self):
        w=np.array([[1.,0],[0,0],[1,0]])
        a=dict(shifts(np.array([0.,0]),w,['20210101','20210104','20210105'],4/365.25))
        self.assertAlmostEqual(a[2]['cagr'],100*(1.02**.75-1))

    def test_whole_summary_is_json(self):
        from datetime import date,timedelta
        from contextlib import redirect_stdout
        from types import SimpleNamespace
        from unittest.mock import patch
        from io import StringIO
        import json
        from . import fundcarry as fc
        n=81
        dates=[(date(2024,1,1)+timedelta(i)).strftime('%Y%m%d')for i in range(n+19)]
        base=SimpleNamespace(dates=dates,allowed=np.ones(n+19,bool))
        raw={k:np.zeros(n-1)for k in ('B','standard','zoneWait')}
        paths=[np.full((n,2),.25)for _ in range(3)]
        tape=np.full((n+19,2,10),1.e4)
        tape[:,:,4]=1.e7
        due=({9:[(1,12,100,70)]},np.ones((2,5)))
        with patch.object(fc,'period',return_value=(19,19+n-1)),patch.object(fc,'REPS',16), \
             patch.object(fc,'streams',return_value=(raw,paths)),patch.object(fc,'schedule',return_value=due), \
             redirect_stdout(StringIO()) as f:
            fc.inspect(base,tape,None,None,'all')
        rows=[json.loads(line.split(' ',2)[2])for line in f.getvalue().splitlines()]
        self.assertEqual(rows[0]['official'],1.)
        self.assertEqual(len(rows),1+3*4+len(fc.WATCH)*len(fc.CASES)+2*len(fc.MATCH))
