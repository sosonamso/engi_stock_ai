import unittest
import contextlib,io
import numpy as np
from .test_orders import stub,candle
from .features import features,adx,rsi2,true_range
from .setups import signals,activity
from .community import matrix


def sample(n=490,m=4):
    d=stub(n,m)
    d.year=np.asarray([int(t[:4]) for t in d.dates])
    rng=np.random.default_rng(65)
    a=np.exp(np.cumsum(rng.normal(0,.025,(n,m)),axis=0))*10000
    o=np.rint(a*rng.uniform(.98,1.02,a.shape)/10)*10
    c=np.rint(a/10)*10
    hi=np.maximum(c,o)+rng.integers(2,20,(n,m))*10
    lo=np.minimum(c,o)-rng.integers(2,20,(n,m))*10
    vol=rng.integers(300000,900000,(n,m))
    d.tape[1:,1:]=np.column_stack([v.ravel() for v in (o,c,hi,lo,o,vol)])
    d.exchange_data[1:,0]=(vol*c).ravel()
    return d


class Factors(unittest.TestCase):
    def test_rsi(self):
        x=np.array([[100.,101.,100.,102.],[200.,200.,200.,200.],[10.,9.,8.,7.]])
        np.testing.assert_allclose(rsi2(x),[100.*1.25/1.5,50.,0.])
        np.testing.assert_allclose(true_range(x,x+1,x-1)[0],[2,2,3])
        p=np.arange(1.,60.)[None,:]
        self.assertAlmostEqual(adx(p,p-1)[0],100.)
    def test_volume(self):
        d=stub(300,1)
        candle(d,275,10000,10500,9950,10400)
        d.tape[d.lut[275,0],6]=100001
        f=features(d)
        self.assertTrue(f.stockbee[275] and f.upper[275])
        d.tape[d.lut[275,0],6]=100000
        self.assertFalse(features(d).stockbee[275])
        d.tape[1:,5]*=.5
        f=features(d)
        self.assertFalse(f.stockbee[275])
    def test_support(self):
        d=stub(305,1)
        candle(d,265,10300,11300,10200,11200)
        d.tape[d.lut[265,0],6]=500000
        for u in (266,267,268,269):
            candle(d,u,10400,10500,10150,10300)
        f=features(d)
        p60,p120,_=activity(d,f)
        self.assertTrue(p60[267] and p120[267])
        self.assertFalse(p60[268])
    def test_no_leak_and_matrix(self):
        d=sample()
        a=features(d)
        sig=signals(d,a)
        with contextlib.redirect_stdout(io.StringIO()) as w:
            matrix(d,np.flatnonzero(a.only),a,sig,periods=("hist",))
        self.assertIn('rsFixed',w.getvalue())
        i=d.t<=420
        d.tape[1+420*4+4:,1:]*=3.
        d.exchange_data[1+420*4+4:,0]=0
        b=features(d)
        sig2=signals(d,b)
        for k in vars(a):np.testing.assert_array_equal(getattr(a,k)[i],getattr(b,k)[i])
        for k in sig:np.testing.assert_array_equal(sig[k][i],sig2[k][i])
        self.assertEqual(len(sig),27)

    def test_matched(self):
        from .momentum import atr_mask
        d=sample(430,15)
        d.sl=lambda t:slice(15*t,15*(t+1))
        d.exchange_data[1:,1]=d.sid%2
        f=features(d)
        m=atr_mask(d,f)
        for b in range(2):
            ref=(f.board==b)&f.only&f.stockbee
            alt=(f.board==b)&m
            np.testing.assert_array_equal(np.bincount(d.t[ref],minlength=d.days),
                                          np.bincount(d.t[alt],minlength=d.days))
