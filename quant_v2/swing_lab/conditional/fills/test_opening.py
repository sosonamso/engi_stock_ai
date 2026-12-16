import unittest
from dataclasses import replace
import numpy as np
from .opening import CAL,samples,trade,order,contrast,portfolio,breadth


def history():
    q=[]
    ref={}
    for t,day in enumerate(CAL):
        first=2000 if t<20 else 5000
        last=10000
        for clock in range(1,6):q.append([day,clock,10000,10100,9990,10000,first])
        q.extend([[day,6,10000,10140,9960,10120,5000],
                  [day,7,10110,10150,9940,10130,12000],
                  [day,390,last,last,last,last,30000]])
        ref[day]=[10000,10150,9940,last,first*5+47000,0]
    return q,ref


class Range(unittest.TestCase):
    def test_clock(self):
        raw,r=history()
        v,_=samples(11,raw,r)
        x=[q for q in v if q.history==20]
        self.assertEqual(len(x),9)
        self.assertEqual(x[0].rate,2.5)
        f=trade(x[0])
        self.assertEqual(f.first,6)
        self.assertEqual(f.pieces[0].at,6)
        self.assertEqual(f.fill(1.e7).qty,600)
        now=trade(x[0],logic='now')
        self.assertEqual(now.first,5)
        z=order(f,1.e7,3)
        self.assertTrue(z['yes'] and not z['all'])
        self.assertLess(z['ret'],0.)
        self.assertLess(abs(z['ev']),abs(z['ret']))
        r[CAL[0]][4]+=10
        v,_=samples(11,raw,r)
        self.assertEqual(len([q for q in v if q.history==20]),8)

    def test_order_of_data(self):
        raw,r=history()
        r[CAL[22]][-1]=11
        a,_=samples(20,raw,r)
        q=next(d for d in a if d.history==20)
        self.assertEqual(q.t,20)
        self.assertTrue(q.exits[2][1])
        self.assertAlmostEqual(q.exits[2][0],7000)
        f=trade(q)
        self.assertEqual(f.first,6)
        self.assertLess(order(f,1.e7,3)['ret'],-30.)

    def test_clusters(self):
        group=[dict(day=i//20,board=i%2,ret=1. if i%5==0 else 0.,strong=i%5==0,yes=1) for i in range(100)]
        a=contrast(group,reps=100)
        self.assertEqual((a['events'],a['other'],a['dates'],a['blocks']),(20,80,5,10))
        self.assertEqual(a['delta'],1.)
        self.assertEqual(a['higher'],0)
        group[0]['board']=9
        self.assertEqual(contrast(group,reps=0)['events'],19)

    def test_limits(self):
        raw,r=history()
        a,_=samples(12,raw,r)
        seq=[trade(replace(d,name=i,rate=3)) for d in a if d.history==20 for i in range(14)]
        q=portfolio(seq,3,'strong')
        self.assertEqual(q['n'],30)
        self.assertEqual(q['partial'],30)
        self.assertLess(q['total'],0.)
        self.assertLess(q['exposure'],100.)
        r=breadth([order(f,1.e7,1) for f in seq])
        self.assertEqual((r['hit'],r['cluster']),(126,14))
        self.assertAlmostEqual(r['noBest'],r['avg'])
