import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from .four_windows import windows,stats,replay_forward


class Tests(unittest.TestCase):
    def test_full_months(self):
        dates=['20251231','20260102','20260129','20260202','20260226','20260302','20260401']
        self.assertEqual(windows(dates,2,first='202601',through='202603'),[(1,4),(3,5)])
        with self.assertRaises(ValueError):
            windows(['20260101','20260301'],1,first='202601',through='202603')

    def test_include_idle(self):
        base=np.array([[-10,-10,12,80],[20,-5,18,72],[8,-4,10,69]])
        alt=np.array([[0,0,0,0],[15,-6,3,18],[8,-4,10,69]])
        result=stats(alt,base)
        for k in ['above','tied','idle','smallerDD','baseLosses','betterInLosses','both']:
            self.assertEqual(result[k],1)
        self.assertEqual(result['positive'],2)

    def test_parity(self):
        size=66
        days=np.arange(size)
        dates=np.busday_offset('2022-01-03',days).astype(str)
        dates=[str(d).replace('-','') for d in dates]
        tape=np.zeros((size*10+1,7))
        rng=np.random.default_rng(121)
        for t in days:
            for j in range(10):
                price=1000+rng.integers(-100,100)
                tape[t*10+1+j]=[1,price,999,price*1.16,820,price,1e5]
        lut=np.arange(1,1+size*10).reshape(size,10)
        lut[3:5,3]=0
        x=np.ones((size*10,50))
        x[:,32]=np.tile(.03+np.arange(10)*.001,size)
        db=SimpleNamespace(span=lambda *years:(0,size-1),dates=dates,lut=lut,tape=tape,
            stops=2*x[:,32],tax=np.full(size,.0023),sid=np.tile(np.arange(10),size),
            t=np.repeat(days,10),x=x)
        top=[[] if t%5==0 else list(range(t*10,t*10+10)) for t in days]
        methods=dict(base=(top,None),trim=(top,lambda i:.05 if i%10>=8 else .1),
                     mlp=([v[:8] for v in top],None),lstm=([[]for _ in days],None),
                     edge=([v[:5]for v in top],None))
        p={'mlp':np.full((size,10),.61),'lstm':np.full((size,10),.59)}
        edge=np.full((size,10,4),.5)
        with patch('swing_lab.four_windows.emit') as save:
            replay_forward(db,top,methods,p,edge,(2022,2022))
            self.assertEqual(save.call_args.kwargs['observations'],5*(size-1))
