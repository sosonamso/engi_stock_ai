from types import SimpleNamespace as Obj
import unittest
import numpy as np
from .release_lots import After,fixed,classify,blocked
from .seatclock import estimates


class Release(unittest.TestCase):
    def test_only_preceding_entries(self):
        active=np.array([0,1,1,1,0,1,1,1,1],bool)
        np.testing.assert_equal(fixed(active,3),[0,10,0,0,0,10,0,0,10])
        for i in range(9):
            np.testing.assert_equal(fixed(active[:i],3),fixed(active,3)[:i])

    def test_competing_seats(self):
        daily=np.array([1,0,1,1],bool)
        n=np.array([10,0,2,1])
        trades=[Obj(reason=k,end=t) for t,k in [(1,'stop'),(2,'time'),(3,'break')]]
        out=classify(daily,n,np.array([10,1,2,1]),trades,0)
        np.testing.assert_equal(out['prior'],[10,0,1,0])
        np.testing.assert_equal(out['expiry'],[0,0,1,0])
        np.testing.assert_equal(out['stop'],[0,0,0,0])
        np.testing.assert_equal(out['other'],[0,0,0,1])
        with self.assertRaises(ValueError):classify(daily,n,n+1,trades,0)

    def test_all_stops(self):
        a=After(None,None,'stop1')
        b=After(None,None,'same')
        t=Obj(reason='stop',end=3)
        self.assertFalse(a.reject(3,9))
        for u in (a,b):u.note(9,t)
        self.assertTrue(a.reject(4,11))
        self.assertFalse(b.reject(4,11))
        self.assertTrue(b.reject(4,9))
        self.assertFalse(a.reject(5,9))
        a.note(1,Obj(reason='time',end=4))
        self.assertFalse(a.reject(5,9))

    def test_frozen(self):
        tr=[Obj(reason='stop',day=1,end=5,ix=0),Obj(reason='time',day=5,end=6,ix=1),
            Obj(reason='target',day=6,end=8,ix=2),Obj(reason='time',day=6,end=15,ix=3)]
        s=[0,2,0,4]
        self.assertEqual(blocked(tr,s,'stop1'),tr[2:])
        self.assertEqual(blocked(tr,s,'same'),[tr[2]])
        self.assertFalse(blocked(tr,s,'base'))

    def test_spreads(self):
        mask=np.arange(200)%2
        y=np.tile(mask[:,None],(1,4))
        z=dict(a=np.ones(200),b=mask)
        for r in estimates(y,z,['a','b'],20):
            self.assertAlmostEqual(r['diff'],.5)
            np.testing.assert_allclose(r['interval'],[.5,.5])

    def test_cash_policy_and_aggregate(self):
        import io,json
        from contextlib import redirect_stdout
        from unittest.mock import patch
        from ..test_orders import stub,candle
        from ..ledger import original
        from . import seatclock as sc
        d=stub(132,30)
        d.allowed=np.ones(d.days,bool)
        d.x[:,32]=np.tile(np.arange(30)*.001,d.days)
        d.x[:,44]=np.log1p(5e9)
        d.stops=np.full(d.n,.05)
        for i in (23,53,83,113):
            for j in range(5):candle(d,i,10000,10150,8800,9200,j)
        top=[(t*30+np.arange(10)).tolist()for t in range(d.days)]
        standard=sc.tables(sc.plan(d,top,'regular'))['B']
        empty=original(d,[[]for t in top],tag='rsi')
        with redirect_stdout(io.StringIO()) as f,patch.object(sc,'REPS',32):
            sc.policy(d,standard,empty,(21,d.days-1),'all','regular','solo',None)
        records=[json.loads(r.split(' ',2)[2])for r in f.getvalue().splitlines()if 'rsReleaseBook'in r]
        q={a['mode']:a for a in records}
        self.assertEqual(set(sc.MODES),set(q))
        self.assertGreater(q['stop1']['days'],0)
        self.assertEqual(q['base']['days'],0)
        self.assertGreaterEqual(q['stop1']['original'],10)
        self.assertEqual(q['same']['submitted'],q['stop1']['submitted'])
