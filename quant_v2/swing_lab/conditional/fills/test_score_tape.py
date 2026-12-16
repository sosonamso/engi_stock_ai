import unittest
import numpy as np
from ..test_orders import stub,candle
from .hold_points import Monitor
from .score_tape import events,distances,old_net,transitions,tail
from .score_path import matching,cluster,controls,profile,sample


def history(n=100,m=10):
    d=stub(n,m)
    d.ptr=m*np.arange(n+1)
    d.sl=lambda t:slice(d.ptr[t],d.ptr[t+1])
    d.year=np.full(n,2024)
    d.allowed=np.full(n,False)
    d.span=lambda *_:(0,n-1)
    p=np.full((n,m),50)
    mon=Monitor(np.arange(d.n+1)-1,np.tile(np.arange(m)+1,n),np.ones(d.n,int),
                np.ones(n,int),p.ravel(),np.zeros(d.n,bool))
    return d,mon,p


class JumpTest(unittest.TestCase):
    def test_gap_is_not_intraday(self):
        d,mon,p=history()
        candle(d,1,11100,11200,10600,10800)
        a=events(d,mon)
        v=distances(d,a.t,a.k)
        self.assertAlmostEqual(v['cc'][0],8.)
        self.assertEqual(tail(v['cc'][:10]),1)
        self.assertLess(v['oc'][0],0)
        self.assertFalse(profile(d,[0],'start').fill[0])
        self.assertTrue(np.isnan(v['oc'][-1]))
        self.assertTrue(np.isnan(v['total'][-11]))
        self.assertTrue(np.isfinite(v['oc'][-11]))
        self.assertTrue(np.isfinite(old_net(a,1)[0]))

    def test_new_and_prior(self):
        d,mon,p=history()
        p[0,0]=94
        p[1,0]=92
        p[2,0]=-1
        p[3,0]=96
        p[4,0]=86
        p[23,0]=93
        p[44,0]=90
        a=events(d,mon)
        for key,days in [('high',[0,1,3,23,44]),('reset',[2]),('drop',[4,24,45]),
            ('once',[0,44]),('again',[1]),('lower',[4,24,45])]:
            np.testing.assert_equal(a.t[a.sets[key]],days)
        self.assertEqual(a.before[0],-1)

    def test_prior_observed_only(self):
        d,mon,p=history()
        p[0,0]=94
        p[1,0]=93
        p[2,0]=97
        mon.index[d.lut[0,0]]=-1
        a=events(d,mon)
        self.assertEqual(a.before[10],-1)
        self.assertFalse(a.sets['reset'][0])
        self.assertEqual(a.before[20],93)
        self.assertTrue(a.sets['after'][20])

    def test_no_future_matching(self):
        d,mon,p=history()
        p[1,0]=94
        p[1,1]=93
        p[2,0]=-1
        p[2,1]=94
        a=events(d,mon)
        m=matching(a)
        orig=m.near.copy()
        self.assertTrue((m.level==0).all())
        self.assertTrue((a.v[m.near]<90).all())
        self.assertTrue((a.before[m.near[m.prior]]<90).all())
        self.assertTrue((m.size>=8).all())
        y=np.arange(d.n)
        full,near=controls(m,y)
        self.assertEqual(full[0],15.5)
        self.assertEqual(near[0],13)
        candle(d,2,19000,23000,17000,22000)
        np.testing.assert_equal(orig,matching(a).near)

    def test_fallback_and_distance(self):
        d,mon,p=history()
        d.x[10:20,1]=np.arange(10)*.01
        d.x[10:20,44]=np.arange(10)
        p[1,8]=94
        m=matching(events(d,mon))
        self.assertEqual(m.level[0],1)
        self.assertEqual(set(m.near[0]),{16,17,19})

    def test_losses_unfilled_and_cost(self):
        d,mon,p=history()
        candle(d,1,10000,10100,9300,9400)
        candle(d,1,11000,11300,10900,11200,1)
        y=profile(d,np.arange(20),'breakout')
        self.assertTrue(y.fill[0] and y.late[0])
        self.assertTrue(y.pnl[1][0]<-6)
        self.assertEqual(y.pnl[1][1],0.)
        day=sample(y,1,np.arange(20),d.t,d.sid)
        self.assertAlmostEqual(day['net']*day['n']/20,day['order'])
        # Day 2 jumps over the new cap for asset 0 and never reaches
        # the higher threshold for asset 1. Both orders expire.
        self.assertFalse(y.fill[10] or y.fill[11])
        self.assertEqual(day['n'],17)

    def test_break_on_day_two(self):
        d,mon,p=history()
        d.tape[d.lut[2,0],0]=3
        a=events(d,mon)
        y=profile(d,[0],'start')
        self.assertTrue(y.broken[2][0])
        self.assertFalse(y.broken[1][0])
        self.assertLess(y.pnl[2][0],-30)
        self.assertTrue(np.isnan(old_net(a,5)[0]))
        self.assertTrue(np.isfinite(old_net(a,1)[0]))

    def test_date_vs_name(self):
        t=np.repeat([1,2,10,20,30],[8,4,4,3,1])
        k=np.arange(20)%8
        y=np.where(t==1,4.,-1.)
        v=cluster(t,k,y,y*.5,y*.25,(0,90))
        self.assertEqual(v['runs'],4)
        self.assertEqual(v['n'],20)
        self.assertAlmostEqual(v['own'],1.)
        self.assertAlmostEqual(v['dayOwn'],0.)
        self.assertAlmostEqual(v['diff'],.5)
        self.assertAlmostEqual(v['nearDiff'],.75)
        self.assertAlmostEqual(v['without1'],-.5)
        self.assertAlmostEqual(v['issuerEqual'],np.mean([np.mean((y*.5)[k==j]) for j in range(8)]))

    def test_block_small_cell(self):
        d,mon,p=history()
        p[1,:9]=94
        self.assertEqual(transitions(d,1,p[1],mon),{})
        p[1,9]=94
        p[2,:3]=-1
        p[2,3:6]=94
        mon.index[d.lut[2,9]]=-1
        r=transitions(d,1,p[1],mon)
        self.assertEqual(r['chart'],dict(outside=1,noScore=3,down=3,down10=3,keep=3))
