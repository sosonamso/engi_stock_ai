import io,json,unittest
from unittest.mock import patch
from contextlib import redirect_stdout
import numpy as np
from ..test_orders import stub,candle
from ..ledger import original
from .bridge_labels import archive,pairs,group,BOOKS,CASES
from .learn_outcomes import sources,individual
from .test_learn_outcomes import test_panel
from .bridge_contrasts import matrix,resample
from . import fitrules as subject


class Bridge(unittest.TestCase):
    def sample(self):
        d=stub(45,9)
        d.stops=np.full(d.n,.10)
        d.x[:,44]=np.log1p(4e9)
        candle(d,1,10000,10200,8900,9700,0)
        candle(d,2,8700,9320,8600,9200,0)
        candle(d,1,10000,11700,8800,9500,1)
        candle(d,2,12000,13100,8100,8900,2)
        candle(d,1,10000,10200,9100,9200,3)
        candle(d,1,11000,11100,9800,9900,4)
        candle(d,20,10000,10100,7800,7900,5)
        candle(d,20,6600,6600,6600,6600,6)
        d.tape[d.lut[4,7],0]=2
        candle(d,1,10000,10200,8000,8600,8)
        candle(d,2,5600,5600,5600,5600,8)
        candle(d,3,5500,5800,5000,5320,8)
        return d,sources(d,np.arange(9))['B']

    def test_mechanisms(self):
        db,s=self.sample()
        z,w=pairs(db,s)
        self.assertTrue(z['VN'].breach[0])
        self.assertFalse(z['VCN'].stop[0])
        self.assertLess(z['VN'].net[0],-.13)
        self.assertGreater(z['VCN'].net[0],-.01)
        self.assertTrue(z['VN'].both[1])
        self.assertTrue(z['VN'].stop[1])
        self.assertTrue(z['F'].target[1])
        self.assertTrue(z['VCN'].target[1])
        self.assertFalse(z['VN'].both[2])
        self.assertTrue(z['VN'].target[2])
        self.assertFalse(z['VCN'].stop[3])
        self.assertTrue(z['CN'].stop[3])
        self.assertFalse(w.fill[4])
        self.assertTrue(all(m.net[4]==0. for m in z.values()))
        self.assertLess(w.net[5],-.21)
        self.assertLess(z['VC'].net[5],-.10)
        self.assertGreater(z['VC'].net[5],-.11)
        self.assertTrue(np.isnan(w.net[6]))
        self.assertLess(w.net[7],-.30)
        self.assertLess(w.net[8],-.45)
        for i,amt in enumerate(w.net):
            actual=individual(db,s,i)
            np.testing.assert_allclose(amt,actual[1],atol=1.e-9,equal_nan=True)

    def test_late_outcomes_never_reach_training(self):
        d,s=self.sample()
        first=pairs(d,s)[0]
        candle(d,21,5600,5600,5600,5600,6)
        for key,e in pairs(d,s)[0].items():
            np.testing.assert_allclose(e.net,first[key].net,equal_nan=True)
        with self.assertRaises(ValueError):pairs(d,sources(d,np.array([25*9]))['B'])

    def test_groups(self):
        np.testing.assert_equal(group(np.array([.02,.0201,.059,.06])),[0,1,1,2])

    def test_design_and_bootstrap(self):
        desc,p=matrix()
        self.assertEqual(p.shape,(69,len(BOOKS)))
        value=np.array([4*(k=='B') if k not in CASES else
                        1.+3*('V'in k)+2*('C'in k)-1*('N'in k)+6*('C'in k and 'V'in k)
                        +3*('C'in k and 'N'in k and 'V'in k and 'U'in k)for k in BOOKS])
        for t,v in zip(desc,p@value):
            if t['link']=='shapley':
                self.assertAlmostEqual(v,{'V':6,'C':5,'N':-1}[t['factor']]+int(t['control']=='U'))
            elif t['link']=='interaction':self.assertAlmostEqual(v,1)
            else:self.assertAlmostEqual(v,value[BOOKS.index(t['mode'])]-value[BOOKS.index(t['control'])])
        x=np.random.default_rng(69).normal(0.,.01,(79,21))
        out=list(resample(x,79/252,32))
        self.assertEqual(len(out),138)
        for q in out:self.assertAlmostEqual(np.mean(q['simultaneous']),q['diff'])

    def test_complete(self):
        d,top=test_panel()
        with redirect_stdout(io.StringIO())as fp,patch.object(subject,'REPS',18):
            design=archive(d,2048)
            seq=subject.fit(d,top,design)
            self.assertEqual(top,seq['B'])
            valid=np.isfinite(design['VCN'])
            for name in CASES:
                np.testing.assert_equal(valid,np.isfinite(design[name]))
            np.testing.assert_allclose(design['VCN'][valid],design['openNet'][valid])
            np.testing.assert_allclose(design['VCNU'][valid],design['hw'][valid])
            addon=original(d,[[]for _ in top],tag='rsi')
            p={'all':(60,d.days-1)}
            subject.compare(d,p,seq)
            subject.accounts(d,seq,addon,p)
        events=[s.split(' ',2)for s in fp.getvalue().splitlines()]
        def records(t):return [json.loads(v) for _,k,v in events if k==t]
        self.assertEqual(len(records('rsBridgeCash')),21*8)
        self.assertEqual(len(records('rsBridgeCI')),69*8)
        self.assertEqual(len(records('rsBridgeTail')),21*4)
        self.assertEqual(len(records('rsBridgeFit')),21)
        for q in records('rsBridgeCI'):
            if q['link']not in ('event','priority','coverage'):continue
            a,b=[next(c for c in records('rsBridgeCash')if
                      all(c[k]==q[k]for k in ('entry','case','period')) and c['mode']==i)
                      for i in (q['mode'],q['control'])]
            field='dd'if q['metric']=='draw'else 'cagr'
            self.assertAlmostEqual(a[field]-b[field],q['diff'],places=5)
