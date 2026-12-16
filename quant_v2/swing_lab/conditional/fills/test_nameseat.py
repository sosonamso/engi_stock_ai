import unittest
import numpy as np
from ..test_orders import stub,candle
from ..ledger import original
from .execution import plan
from .hold_trials import tables
from .seat_account import cells,context,bridge,paired,differences
from .nameseat import attach,distribution


class Slots(unittest.TestCase):
    def test_inventory(self):
        n,m=100,12
        d=stub(n,m)
        d.allowed=np.ones(n,bool)
        d.x[:,32]=np.tile(np.arange(m)*.005,n)
        d.x[:,44]=np.log1p(5e9)
        d.stops=np.full(d.n,.05)
        top=[(t*m+np.arange(10)).tolist() for t in range(n)]
        candle(d,22,10600,10700,10300,10400,0)
        candle(d,22,11200,11600,10000,10600,1)
        standard=tables(plan(d,top,'regular'))['B']
        empty=original(d,[[] for t in top],tag='rsi')
        z=cells(d,standard,empty,(21,n-1))
        self.assertEqual(z.capacity[0],10)
        self.assertEqual(z.capacity[1],2)
        a=context(z)
        self.assertEqual(a.count[0],10)
        self.assertEqual(a.count[1],2)
        self.assertFalse(a.fill[0,0])
        self.assertTrue(a.send[0,0])
        self.assertEqual(a.block[1].sum(),8)
        self.assertFalse(np.any(a.block&a.send))
        _,out=attach(z)
        self.assertEqual(len(out),n-1-21-19)
        levels,diff=bridge(out.sum(0))
        self.assertAlmostEqual(diff.sum(),levels[-1]-levels[0])
        np.testing.assert_allclose(differences(paired(out,out).sum(0)),0.,atol=1.e-10)

    def test_identity(self):
        def samples(ev,k):
            ev,k=np.array(ev),np.asarray(k)
            return np.column_stack([np.ones(2),ev,k,k*ev,k*ev,k*ev,k,k,k*ev])
        left=samples([2.,-2],[2,1])
        right=samples([1.,-1],[1,3])
        pair=paired(left,right)
        z=differences(pair.sum(0))
        self.assertAlmostEqual(z[0],0)
        self.assertAlmostEqual(z[1],2./3+.5)
        self.assertAlmostEqual(z[2],.5*(1./3-.5))
        self.assertAlmostEqual(z[3],z[1]-z[2])
        u=np.stack([pair.sum(0),pair[0],pair[1]])
        np.testing.assert_allclose(differences(u)[0],z)
        self.assertEqual(distribution(differences(u),z)['reps'],3)
        with self.assertRaises(ValueError):paired(left,right[:1])
