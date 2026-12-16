import io,json,unittest
from contextlib import redirect_stdout
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from ..ledger import original
from .test_learn_outcomes import test_panel
from .learn_fits import learned
from .learn_outcomes import clipped,archive
from . import fittails as subject
from .payoff_contrasts import utility,matrix,MODELS,TRANSFORMS,resample


class Payoff(unittest.TestCase):
    def test_compound_loss(self):
        x=np.array([-.6,-.07,-.05,0.,.12,.15,.45,np.nan])
        np.testing.assert_allclose(utility(x,'LHW'),clipped(x),equal_nan=True)
        for k in TRANSFORMS:
            y=utility(x,k)
            self.assertAlmostEqual(y[0],(-.07 if 'L'in k else -.6)*(1.5 if 'W'in k else 1.))
            self.assertAlmostEqual(y[6],.15 if 'H'in k else .45)
            self.assertTrue(np.isnan(y[7]))
            self.assertEqual(x[0],-.6)
        with self.assertRaises(ValueError):utility(x,'B')

    def test_attribution_with_interactions(self):
        meta,proj=matrix()
        self.assertEqual(len(meta),len({tuple(t.items())for t in meta}))
        self.assertEqual(sum(m['contrast']=='edge'for m in meta),12)
        # Independent main effects, a two-way effect and a three-way effect.
        values=np.array([4 if k=='B'else 5+1*('L'in k)-4*('H'in k)
            +6*('W'in k)+2*('L'in k and 'H'in k)+9*(k=='LHW')for k in MODELS])
        vec=proj@values
        np.testing.assert_allclose(vec[-4:],[5,0,9,14],atol=1.e-12)
        for x,t in zip(vec,meta):
            if t['contrast']=='shapley':continue
            self.assertAlmostEqual(x,values[MODELS.index(t['mode'])]-values[MODELS.index(t['control'])])

    def test_common_resample(self):
        x=np.random.default_rng(5).normal(0,.01,(147,9))
        x[0,0]=-.3
        rows=list(resample(x,.6,reps=128))
        self.assertEqual(len(rows),48)
        for s in rows:self.assertAlmostEqual(np.mean(s['simultaneous']),s['diff'])
        for key in ('draw','cagr'):
            a=[s for s in rows if s['metric']==key]
            self.assertAlmostEqual(sum(s['diff']for s in a if s['contrast']=='shapley'),a[-1]['diff'])
        for s in resample(np.tile(x[:,0,None],(1,9)),.6,reps=10):
            np.testing.assert_allclose(s['simultaneous'],0.,atol=1.e-9)
        with self.assertRaises(ValueError):list(resample(x[:30],.1))

    def test_overrun_profile(self):
        db=SimpleNamespace(x=np.full((201,50),.04),stops=np.full(201,.08))
        trades=[SimpleNamespace(ix=j,day=2,end=5,reason='stop'if j<80 else 'target',
                          pnl=-.17 if j<80 else .18)for j in range(201)]
        m=subject.profile(db,SimpleNamespace(trades=trades))
        self.assertAlmostEqual(m['bottom'],-17)
        self.assertAlmostEqual(m['stopGap'],9)
        self.assertEqual(m['below12'],80)
        self.assertEqual(m['above15'],121)
        self.assertAlmostEqual(m['lifts'],10*80/201)
        self.assertAlmostEqual(m['cuts'],3*121/201)
        self.assertFalse(subject.profile(db,SimpleNamespace(trades=trades[:5])))

    def test_train_and_run_books(self):
        db,top=test_panel()
        addon=original(db,[[]for _ in top],tag='rsi')
        with redirect_stdout(io.StringIO())as fp,patch.object(subject,'REPS',20):
            box=archive(db,top)
            ref=learned(db,top,box)
            for entry,prefix in [('B','open'),('touch','break')]:
                seq=subject.rankings(db,top,entry,box[entry])
                self.assertEqual(seq['B'],top)
                self.assertEqual(seq['raw'],ref[prefix+'Raw'])
                self.assertEqual(seq['LHW'],ref[prefix+'Net'])
                subject.accounts(db,entry,seq,addon,{'all':(60,db.days-1)})
        events=[s.split(' ',2) for s in fp.getvalue().splitlines()]
        def records(t):return [json.loads(v) for _,k,v in events if k==t]
        self.assertEqual(len(records('rsPayCash')),72)
        self.assertEqual(len(records('rsPayCI')),192)
        self.assertEqual(len(records('rsPayFit')),18)
        for q in records('rsPayCI'):
            if q['contrast']=='shapley':continue
            a,b=[next(c for c in records('rsPayCash') if
               all(c[k]==q[k] for k in ('case','entry','period')) and c['mode']==i)
               for i in (q['mode'],q['control'])]
            col='dd' if q['metric']=='draw'else 'cagr'
            self.assertAlmostEqual(a[col]-b[col],q['diff'],places=5)
