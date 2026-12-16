import io
import json
import unittest
from contextlib import redirect_stdout
import numpy as np
from unittest.mock import patch
from ..test_orders import stub
from .nuroute import swap,cut,contribution,Effects,ALL,Family,routes,accounts
from .nu_error import adjusted


class TestNuRoute(unittest.TestCase):
    def test_slots(self):
        rng=np.random.default_rng(121)
        for n in (10,11,23,1300):
            a,b=rng.permutation(n),rng.permutation(n)
            for high in (np.zeros(n,bool),np.ones(n,bool),a%2==0,a<3):
                q=swap(a,b,high)
                self.assertEqual(tuple(q),ALL[:-1])
                np.testing.assert_array_equal(q['B'],a[:10])
                np.testing.assert_array_equal(q['NU'],b[:10])
                for j,k in enumerate(q):
                    z=q[k]
                    self.assertEqual(len(np.unique(z)),10)
                    np.testing.assert_array_equal(high[z],high[(a,b)[j//4][:10]])
                    for g in (0,1):
                        ids=(a,b)[(j>>g)&1]
                        row=z[high[z]==g]
                        np.testing.assert_array_equal(row,ids[high[ids]==g][:len(row)])
    def test_reject(self):
        with self.assertRaises(ValueError):swap(np.arange(5),np.arange(5),np.arange(5)>0)
        with self.assertRaises(ValueError):swap(np.arange(10),np.zeros(10,int),np.arange(10)>0)
        self.assertAlmostEqual(cut(100)/1.e8,152)
        with self.assertRaises(ValueError):cut(0)
    def test_shapley(self):
        v=np.array([4.,7.,9.,16.,-1.,2.,4.,11.,50.])
        w=contribution()@v
        np.testing.assert_allclose(w,[5.,7.,-5.])
        self.assertAlmostEqual(w.sum(),v[7]-v[0])
        x=np.random.default_rng(21).normal(.0001,.02,(252,9))
        g=Effects(Family(x,{},ALL,years=1.))
        info=list(adjusted([g],60,200))
        self.assertEqual(len(info),11)
        self.assertAlmostEqual(sum(q['diff']for q in info[-3:]),info[6]['diff'])
    def test_cash(self):
        db=stub(92,12)
        db.stops=np.full(db.n,.06)
        db.allowed=np.ones(db.days,bool)
        db.x[:,44]=np.log1p(np.tile([3.e9,20.e9],db.n//2))
        seq={k:[list(range(i*12,i*12+10))for i in range(db.days)]for k in ALL}
        q=routes(db,seq,100,'regular')
        for data,flag in q.values():
            self.assertTrue(np.all(np.sum(flag.reshape(-1,10),1)==5))
            s=data['mix']
            for bit,e in enumerate(('touch','B')):
                mask=flag==bit
                np.testing.assert_array_equal(s.y.start.reserve[mask],data[e].y.start.reserve[mask])
        where='swing_lab.conditional.fills.nuroute.period'
        with patch(where,return_value=(0,91)),redirect_stdout(io.StringIO())as fp:
            family=accounts(db,q,None,dict(period='all',size=100,minute=5,entry='mix'))
        self.assertTrue(all(abs(z['diff'])<1.e-7 for z in adjusted([family],60,100)))
        rows=[json.loads(line.split(' ',2)[2])for line in fp.getvalue().splitlines()]
        self.assertEqual(len(rows),len(ALL))
        for r in rows:
            self.assertEqual(r['openShare'],50.)
            self.assertTrue(0<r['openTrades']<r['n'])
