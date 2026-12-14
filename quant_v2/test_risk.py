"""Standalone offline tests for risk_account.so compiled as in the risk workflow."""
import unittest
import numpy as np
from swing_sim import account
from risk_model import Ledger,allocation
from risk_study import rebound

class RiskTests(unittest.TestCase):
    def setUp(self):
        n=24
        self.bars=np.tile([1,100,100,102,98,100],(n,11,1)).astype(float)
        self.dates=['202401%02d'%(i+1) for i in range(n)]
        self.orders=np.full((n,10),-1,np.int32)
        self.orders[0,0]=0
        self.atr=np.full((n,11),.05)
        self.rank=np.ones_like(self.atr)
        self.ledger=Ledger(self.bars,self.dates,self.atr,self.rank)
    def sim(self,rule='D',risk=0.,cap=1.,lag=1):
        return self.ledger.run(self.orders,(np.full(len(self.bars),float(cap)),risk),rule,15,'test',lag=lag)
    def test_gap_on_close_signal(self):
        a=self.bars
        a[1,0,2:5]=[92,102,91]
        a[2,0,1:5]=[84,90,109,83]
        self.assertLess(self.sim('close')['avg'],-.16)
        self.assertAlmostEqual(self.sim('close')['life'],2)
        self.assertEqual(self.sim()['life'],1)
        a[1,0,2]=101
        a[2,0,2]=99
        self.assertEqual(self.sim('close')['life'],20)
    def test_atr_prior(self):
        self.atr[1,0]=.02
        self.bars[1,0,4]=92
        self.assertEqual(self.sim('atr2')['stop'],0)
        self.assertAlmostEqual(self.sim('atr2')['width'],.10)
        self.assertEqual(self.sim('atr15')['stop'],1)
        self.atr[0,0]=.14
        self.assertAlmostEqual(self.sim('atr2')['width'],.12)
    def test_learning_lag(self):
        self.rank[3,0]=.1
        self.bars[4,0,1:5]=[95,95,112,94]
        v=self.sim('score')
        self.assertEqual(v['model'],1)
        self.assertLess(v['avg'],-.05)
        self.assertEqual(v['life'],4)
    def test_delay(self):
        self.bars[1,0,4]=90
        self.assertEqual(self.sim('wait1')['life'],20)
        self.bars[2,0,1:5]=[86,100,105,84]
        self.assertLess(self.sim('wait1')['avg'],-.14)
    def test_caps(self):
        self.orders[0]=np.arange(10)
        self.assertTrue(.49<self.sim('atr2',risk=.005)['exposure']*24/20<=.501)
        self.assertTrue(.29<self.sim('D',cap=.3)['exposure']*24/20<=.301)
        a=np.array([.35,.45,.55])
        np.testing.assert_equal(allocation('step',a,a,a)[0],[.3,.6,1.])
    def test_recovery(self):
        self.bars[2,0,2:5]=[91,114,89]
        self.bars[3,0,1:5]=[90,91,92,88]
        self.bars[4,0,3]=120
        row=rebound(self.bars,self.orders,0,23)['stats'][0]
        self.assertEqual(row[:3],[1,1,1])
        self.assertEqual(row[8],2)
        self.assertAlmostEqual(row[9],-.12)
    def test_parity(self):
        rng=np.random.default_rng(991)
        for _ in range(10):
            a=self.bars
            a[:,:,2]=100*np.exp(rng.normal(0,.05,a.shape[:2]).cumsum(axis=0))
            a[1:,:,1]=a[:-1,:,2]*np.exp(rng.normal(0,.02,a[1:].shape[:2]))
            a[:,:,3]=a[:,:,1:3].max(axis=2)*1.02
            a[:,:,4]=a[:,:,1:3].min(axis=2)*.98
            a[:,:,5]=a[:,:,1]
            a[10:,0,0]=2
            self.orders[:]=np.array([rng.permutation(11)[:10] for i in range(len(a))])
            for lag in [1,2]:
                prev=account((a,self.dates),dict(enumerate(self.orders.tolist())),'D','20230101','20251231',lag=lag)
                cur=self.sim(lag=lag)
                for field in ['ret','exposure','cagr','avg','dd','trades','early','stop','target','unknown','worst','win']:
                    self.assertAlmostEqual(prev[field],cur[field],places=8)

class FitTests(unittest.TestCase):
    def test_fixed_logit(self):
        from swing_learn import fit_logit
        rng=np.random.default_rng(704)
        x=rng.normal(size=(5000,59))
        # Nearly collinear columns and a small-scale feature.
        x[:,-1]=.5*(x[:,50]+x[:,51])
        x[:,-2]*=.002
        y=rng.integers(0,3,len(x))
        mdl=fit_logit(x,y,x,repeat=True)
        np.testing.assert_allclose(mdl.predict_proba(x).sum(1),1.)
    def test_utility_has_no_future_labels(self):
        import json
        from unittest.mock import patch
        from risk_model import fit_utility
        rng=np.random.default_rng(341)
        dates=[str(y)+'0102' for y in range(2014,2027)]
        n=125
        ptr=[i*n for i in range(len(dates)+1)]
        meta=[[d,'20230103' if d=='20220102' else d[:4]+'0203',d] for d in dates]
        rows=np.zeros((ptr[-1],9))
        rows[:,5]=rng.integers(0,3,len(rows))
        z=rng.uniform(-1,1,(ptr[-1],50))
        reg=rng.uniform(.1,.9,(len(dates),3))
        with patch('risk_model.Path.read_text',return_value=json.dumps([dates,ptr,meta])):
            a=fit_utility(rows,z,reg)
            rows[dates.index('20220102')*n:,5]=1.
            b=fit_utility(rows,z,reg)
        boundary=dates.index('20240102')*n
        np.testing.assert_array_equal(a[:boundary],b[:boundary])
        self.assertFalse(np.allclose(a[boundary:],b[boundary:]))

if __name__=='__main__':unittest.main()
