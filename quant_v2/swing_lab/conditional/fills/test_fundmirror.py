import unittest
import numpy as np
from .fund_cash import (open_series,execute,targets,reserve,ideal,FEE,KIND)
from .fund_quotes import fetch,check


def data(n):
    a=np.full((n+19,2,10),10000.)
    a[:,:,4]=1.e6
    return a


class Mirror(unittest.TestCase):
    def test_shapes(self):
        w=np.full((20,2),.2)
        t=np.zeros(39,bool)
        t[19:]=True
        out=targets(t,w,w,w)
        self.assertEqual(tuple(out),KIND)
        self.assertEqual(out['gate'][0][0,1],.5)
        self.assertAlmostEqual(out['smooth'][0][0,0],.025)
        self.assertAlmostEqual(out['smooth'][0][-1,0],.5)
        t[20:]=False
        self.assertEqual(targets(t,w,w,w)['smooth'][0][0,0],.025)

    def test_overnight(self):
        c=np.array([[100,100],[130,100],[117,100]],float)
        o=np.array([[100,100],[125,100],[117,100]],float)
        w=np.array([[1,0],[0,0],[0,0]],float)
        np.testing.assert_allclose(ideal(o,c,w,False),[.3,0.])
        np.testing.assert_allclose(ideal(o,c,w,True),[.04,-.1])
        np.testing.assert_allclose(ideal(o,c,w*.5,True),[.02,-.1*.52/1.02])

    def test_reserved_cash(self):
        v=np.array([10000.,10000.])
        sold,bought,limits=reserve(v,np.array([100,0]),0.,
                   np.array([0.,1e6]),np.full(2,1.e9),True)
        np.testing.assert_equal([sold,bought],[[100,0],[0,0]])
        np.testing.assert_equal(limits,[10500.,10500.])

    def test_initialization(self):
        t=open_series(data(50))
        w=np.zeros((50,2))
        w[:,0]=1.
        t.o[1,0]=10500.
        t.bound[1,0]=150000.
        r=execute(t,(w,True,0.),.2,capital=225000.)
        self.assertEqual(r.stats['miss'],1)
        self.assertEqual(r.stats['fills'],2)
        self.assertEqual(r.stats['exits'],1)
        self.assertAlmostEqual(r.nav[1],225000.)
        self.assertAlmostEqual(r.nav[2],225000.+140000*(1-(1+.001)*(1+FEE)))
        self.assertAlmostEqual(r.stats['total'],-r.stats['cost'])

    def test_delayed_mirror(self):
        t=open_series(data(5))
        w=np.zeros((5,2))
        w[0,0]=1.
        w[1:,1]=1.
        t.o[2,1]=8000
        a=execute(t,(w,False,0.),.02,capital=10900.)
        # The other fund cannot be bought until day three.
        self.assertAlmostEqual(a.nav[2],10900.+1.e4*((1-.001)*(1-FEE)-(1+.001)*(1+FEE)))
        self.assertEqual(a.stats['fills'],2)
        self.assertGreater(a.stats['minCash'],0)

    def test_preflight_location(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from . import fund_quotes
        from ...data import folder
        with TemporaryDirectory() as path:
            with patch.dict('os.environ',RUNNER_TEMP=path),patch.object(fund_quotes,'fetch',return_value=[]):
                with patch('builtins.print'):
                    fund_quotes.save()
                self.assertTrue(fund_quotes.location().is_file())
                self.assertFalse(folder().exists())
                folder().mkdir(mode=0o700)

    def test_no_network(self):
        with self.assertRaises(ValueError):fetch('other',None)
        with self.assertRaises(ValueError):check([],'')
