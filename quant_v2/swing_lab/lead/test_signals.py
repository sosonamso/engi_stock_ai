"""Prefix and accounting checks without any archive access."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

from ..data import O,C,H,L,VOL,RAW
from ..pullback.outcomes import play
from .statistics import observed, event_summary, samples, contrast, family_bounds
from .signals import (stack, inverse, leadership, percentiles, coils, coil_path,
                      retests, dedup, follow, retest_flags)


def panel(d=350,n=4):
    t,k = np.indices((d,n))
    ix = np.arange(d*n).reshape(d,n)
    tape = np.ones((d,n,7))
    end = 40.+(k+1)*t/20
    tape[:,:,O] = tape[:,:,C] = tape[:,:,RAW] = end
    tape[:,:,H] = end*1.01
    tape[:,:,L] = end*.99
    tape[:,:,VOL] = 100.
    x = np.zeros((d*n,50))
    x[:,24],x[:,25],x[:,40],x[:,44] = -.10,.5,2.,np.log(1.e10)
    return SimpleNamespace(days=d,n=n*d,t=t.ravel(),sid=k.ravel(),tape=tape.reshape(-1,7),
        lut=ix,x=x,z=np.zeros_like(x),sl=lambda day:slice(n*day,n*(day+1)),
        year=t[:,0]*0+2023,tax=t[:,0]*0.+.002,breadth=np.ones((d,2))*.55,
        allowed=np.ones(d,bool),stops=np.full(d*n,.07))


def launch():
    db = panel()
    bars = db.tape.reshape(350,4,7)[:,3,:]
    # Consolidation with a 100 pivot, 126 high, and a quiet retest.
    bars[254:304,H] = np.maximum(100.,bars[254:304,H])
    bars[270:304,O:L+1] = np.array([98.,98.,100.,97.])
    bars[270:304,RAW] = 98.
    bars[304:309,O:L+1] = [[103,117,126,102],[111,109,111,106],
                          [101,102,104,100],[103,106,108,102],[107,108,112,105]]
    bars[304:309,RAW] = bars[304:309,O]
    bars[304:309,VOL] = [250,70,70,110,110]
    return db


class Signals(unittest.TestCase):
    def test_rank(self):
        np.testing.assert_allclose(percentiles([1,2,3,2]),[.125,.5,.875,.5])
        self.assertTrue(stack(100,90,80,70,.01,-.25,.30,.70))
        self.assertFalse(stack(100,90,80,70,0,-.25,.30,.70))
        self.assertFalse(stack(100,90,80,70,.01,-.25,.30,.69))

    def test_template(self):
        db = panel()
        tr = leadership(db)
        self.assertTrue(tr.trend[-1])
        self.assertFalse(tr.trend[-2])
        self.assertFalse(tr.trend[:251*4].any())
        db.tape[db.lut[120,3],0] = 2
        self.assertFalse(leadership(db).valid[-1])

    def test_first_only(self):
        s = np.zeros(5,int)
        t = np.array([10,10,18,20,21])
        a = np.array([4,7,9,9,9])
        self.assertEqual(dedup(s,t,a).tolist(),[1,4])

    def test_retest(self):
        db = launch()
        tr = leadership(db)
        j = db.lut[304,3]
        self.assertTrue(tr.trend[j] and tr.launch[j])
        self.assertAlmostEqual(tr.pivot[j],100.)
        x = retests(db,tr,inverse(db))
        self.assertEqual(x.e.t.tolist(),[306])
        self.assertEqual(x.e.peak.tolist(),[126])
        self.assertTrue(x.masks['quiet'][0])
        y = follow(db,tr,inverse(db),x,'reclaim')
        self.assertEqual(y.e.t.tolist(),[307])
        self.assertEqual(y.e.origin.tolist(),[306])
        db.tape[db.lut[307:,3],VOL] = 800
        db.tape[db.lut[307:,3],C] = 10.
        alt = retests(db,leadership(db),inverse(db))
        self.assertEqual(alt.e.t.tolist(),[306])
        self.assertTrue(alt.masks['quiet'][0])

    def test_failure_cancels(self):
        db = launch()
        db.tape[db.lut[305,3],L] = 90.
        self.assertEqual(len(retests(db,leadership(db),inverse(db)).e),0)
        db = launch()
        rev = inverse(db)
        rev[306,3] = -1
        self.assertEqual(len(retests(db,leadership(db),rev).e),0)
        db.tape[db.lut[305,3],0] = 2
        self.assertEqual(len(retests(db,leadership(db),inverse(db)).e),0)

    def test_no_late_dryness(self):
        db = launch()
        db.tape[db.lut[305,3],VOL] = 300
        e = retests(db,leadership(db),inverse(db))
        self.assertEqual(len(e.e),1)
        self.assertFalse(e.masks['quiet'][0])

    def test_coil(self):
        h = np.full((3,65),95.)
        l = h-2
        h[:,29],l[:,39],h[:,55],l[:,62] = 100.,80.,98.,92.
        l[1,62] = 84.
        h[2,64] = 101.
        ok,a,i,b,j,d,m = coil_path(h,l,np.array([95,95,95]))
        self.assertEqual(ok.tolist(),[True,False,False])
        self.assertEqual((a[0],i[0],b[0],j[0]),(29,39,55,62))
        self.assertAlmostEqual(d[0],.2)
        self.assertEqual(len(coils(panel(),leadership(panel())).e),0)

    def test_unfinished_outcome(self):
        db = launch()
        x = retests(db,leadership(db),inverse(db))
        out = play(db,x.e)
        self.assertTrue(out.fill[0])
        self.assertFalse(observed(x.e,out,(270,315))[1].fill[0])
        val = event_summary(x.e,out,x.masks['quiet'],(275,315))
        self.assertEqual((val['signals'],val['completed'],val['n']),(1,0,0))

    def test_pair(self):
        z = np.tile([3.,1.,.03,1.,1.,.07],(240,1))
        stat = contrast(z,(0,239),reps=100)
        self.assertAlmostEqual(stat['all'][1],6.)
        self.assertAlmostEqual(stat['other'][1],9.)
        with patch('swing_lab.lead.statistics.emit') as f:
            family_bounds('test',{'full':z[:,:3], 'none':z[:,:3]*0},(0,239))
            self.assertEqual(f.call_count,1)
            np.testing.assert_allclose(f.call_args.kwargs['point'],[100/3,1.])
