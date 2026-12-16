import unittest
from unittest.mock import patch
from dataclasses import replace
import io,json
from contextlib import redirect_stdout
import numpy as np
from ...account import Trade
from ..test_orders import stub,candle
from ..ledger import original
from . import exitpaths as xp
from . import exitstarts as xs
from .exit_path import match,totals,result,band,levels,enough,parts,logs

def lot(i,c=1000,n=20):
    return Trade(i,1,5,n,n*1000,n*c,0.,'time')


def sample():
    d=stub(305,30)
    d.allowed=np.arange(d.days)%9!=6
    d.x[:,32]=np.tile(np.arange(30)*.001,d.days)
    d.x[:,44]=np.log1p(5e9)
    d.stops=np.full(d.n,.05)
    for i in range(26,d.days-1,11):
        for j in range(5):candle(d,i,10000,10150,8800,9200,j)
    top=[(t*30+np.arange(10)).tolist() if d.allowed[t]else []for t in range(d.days)]
    standard=xp.tables(xp.plan(d,top,'regular'))['B']
    other=[[] if d.allowed[t]else [t*30+11,t*30+12]for t in range(d.days)]
    return d,standard,original(d,other,tag='rsi',daily=2)


class PauseEffect(unittest.TestCase):
    def test_order_join(self):
        a=[lot(1,900),lot(2,1500)]
        b=[lot(3,1100),lot(1,900,10)]
        z,x,q=match(a,b,.01)
        np.testing.assert_allclose(x,[-100,20,10])
        self.assertNotIn('total',z)
        self.assertEqual(z['resized'],1)
        self.assertFalse(np.any(q))
        with self.assertRaises(ValueError):match(a,a+a,.01)
        with self.assertRaises(ValueError):match([a[0]],[lot(1,890)],1.)
        with self.assertRaises(ValueError):match(a,[replace(a[0],end=4)],.01)

    def test_components(self):
        a=[lot(i,950)for i in range(50)]
        b=[lot(i,950,25)for i in range(30,80)]
        z,x,q=match(a,b,.01)
        self.assertAlmostEqual(z['lost']+z['extra']+z['resizedProfit'],z['total'])
        self.assertAlmostEqual(z['total'],sum(x))
        self.assertEqual(z['resized'],20)
        t=totals(x,q)
        self.assertAlmostEqual(t['central'],np.sort(x)[10:-10].sum())
        self.assertNotIn('interrupt',t)
        g=totals(x,np.arange(len(q))<11)
        self.assertAlmostEqual(g['ordinary']+g['interrupt'],g['diff'])

    def test_summary_label_and_account_capital_do_not_collide(self):
        a=[lot(i,950)for i in range(50)]
        b=[lot(i,950,25)for i in range(30,80)]
        z,x,q=match(a,b,.01)
        with redirect_stdout(io.StringIO()) as fp:
            xp.emit('rsAfterProfit',size=100.,mode='solo',bucket='B',**z)
        row=json.loads(fp.getvalue().split(' ',2)[2])
        self.assertEqual(row['size'],100)
        self.assertEqual(row['resizedProfit'],-50.)

    def test_interaction_and_bands(self):
        values=np.array([[8.,9.,10.,13.],[-20.,-19.,-10.,-13.]])
        np.testing.assert_allclose(result(values),[[1,3,2],[1,-3,-4]])
        x=np.tile(np.log1p(np.array([.01,.015,.009,.014])),(20,1))
        a=levels(x,1.)
        self.assertAlmostEqual(a[0,0],100*(1.01**20-1))
        rows=list(band(x,1.,5,70))
        self.assertEqual(len(rows),6)
        self.assertAlmostEqual(rows[2]['diff'],result(a)[0,-1])
        for r in rows:np.testing.assert_allclose(r['interval'],r['diff'],atol=1.e-8)
        with self.assertRaises(ValueError):list(band(x,1.,21,70))

    def test_window_no_lookahead(self):
        d,s,q=sample()
        y=enough(s,120,20)
        self.assertEqual(y.queue[:101],s.queue[:101])
        self.assertTrue(not any(y.queue[101:]) and any(s.queue[101:]))
        self.assertEqual(list(xs.slices(d,(0,304),100,'separate')),[(0,100),(100,200),(200,300)])
        self.assertEqual(len(list(xs.slices(d,(0,304),252,'monthly'))),2)
        self.assertEqual(list(xs.slices(d,(0,304),305,'monthly')),[])
        self.assertFalse(list(xs.slices(d,(0,304),0,'year')))

    def test_whole_ledger(self):
        d,s,q=sample()
        meta=dict(period='all',group='regular',minute=0,window='any',size=100)
        span=(21,304)
        b=xp.four(d,s,q,span)
        values=levels(logs(b),b[0].length)
        self.assertTrue(len(parts(d,b[2])[1])>0)
        self.assertEqual(len(parts(d,b[0])[1]),0)
        for j,x in enumerate(b):self.assertAlmostEqual(values[1,j],x.metrics()['dd'])
        with redirect_stdout(io.StringIO()) as fp,patch.object(xp,'REPS',32):
            xp.check(d,s,q,span,dict(meta,period='main'))
            xp.check(d,s,q,span,dict(meta,minute=5,window='full'))
            xp.isolated(d,s,q,span,meta)
            xs.windows(d,s,q,span,5,'monthly',60)
        lines=[v.split(' ',2) for v in fp.getvalue().splitlines()]
        def get(label):return [json.loads(u[2]) for u in lines if u[1]==label]
        self.assertEqual(len(get('rsAfterSplit')),2)
        self.assertEqual(len(get('rsAfterCI')),6)
        self.assertEqual(len(get('rsAfterCash')),8)
        self.assertEqual(len(get('rsStartRange')),3)
        self.assertAlmostEqual(get('rsAfterCash')[3]['cagr'],values[0,3],places=6)
        self.assertAlmostEqual(get('rsAfterCI')[2]['diff'],result(values)[0,2],places=6)
        for row in get('rsAfterMatch'):self.assertEqual(row['error'],0.)

    def test_delete(self):
        d=stub(500)
        x=np.ones((499,4))*.00005
        with redirect_stdout(io.StringIO()) as fp:
            xp.deleted(d,(0,499),x,{})
        self.assertEqual(len(fp.getvalue().splitlines()),2)
        retained=[json.loads(s.split(' ',2)[2])['retained']for s in fp.getvalue().splitlines()]
        self.assertEqual(sum(retained),499)

    def test_stats(self):
        a=np.asarray([[[3,2,4,5],[-1,-2,-4,-3]],[[7,7,3,3],[-1,-2,-3,-1]]])
        solo,shared,mix=xs.summarize(a)
        self.assertEqual(mix['better'],1)
        self.assertEqual(mix['tie'],1)
        self.assertEqual(solo['better'],0)
        self.assertEqual(shared['both'],1)
