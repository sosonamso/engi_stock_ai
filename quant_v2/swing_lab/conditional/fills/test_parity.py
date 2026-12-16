from dataclasses import replace
import unittest
import numpy as np
from ..orders import Bid
from .basis import align
from .venues import normal
from .panelstats import Case
from .parity import rules,decide,recent,result
from .intraday import choose,cumulative


class Capacity(unittest.TestCase):
    def setUp(self):
        self.rows=[[1,10000,10050,9950,10040,100],[2,10040,10100,10020,10090,2000],
                   [3,10110,10300,10100,10200,3000],[4,10250,10400,10250,10400,2000],
                   [5,10400,10450,10350,10430,20],[6,10430,10470,10100,10420,2000],
                   [390,10800,10800,10800,10800,75000]]
        self.d=normal('20261216',self.rows)
        self.c=Case(1,10000,0,self.d)
        self.e=self.c.signal(Bid('plus1'))

    def test_timing(self):
        self.assertEqual(recent(self.d,self.e,1),(False,False))
        self.assertEqual(recent(self.d,self.e,2),(True,False))
        self.assertEqual(recent(self.d,self.e,3),(True,True))
        self.assertEqual(recent(self.d,self.e,5),recent(normal('20261216',self.rows[:5]),self.e,5))
        # End of minute 09:04 belongs to morning, 09:05 does not.
        morning=decide(self.c,self.e,'start',rules()['start'])
        touched=decide(self.c,self.e,'breakout',rules()['breakout'])
        self.assertEqual([y.at for y in morning.parts],list(range(5)))
        self.assertEqual([y.at for y in touched.parts],[2,5])
        self.assertEqual(touched.resolve(1.e7).qty,250)
        self.assertEqual(result(self.c,touched,100)['fills'],0)
        self.assertLess(result(self.c,touched,1.e7)['share'],.3)

    def test_venue(self):
        p=self.d
        z=[10000,10800,9950,10800,p.volume]
        x=z[:-1]+[p.volume+900]
        q=align(p,x,z,x)
        self.assertEqual((q['both'],q['sameRegular'],q['sameWhole'],q['regVolume']),(1,0,1,0))

    def test_rvol(self):
        d=self.d
        a=cumulative(d)
        self.assertEqual(a[-1],d.volume-d.v[-1])
        self.assertEqual(choose(self.c,self.e,[d]*20,'orbRvol')[0],'rvol')
        self.assertEqual(choose(self.c,self.e,[d]*20,'fourRvol')[0],'below')
        prior=replace(d,v=.1*d.v)
        s,orders,cap=choose(self.c,self.e,[prior]*20,'fourRvol')
        self.assertEqual(s,'fill')
        self.assertTrue(all(4<=o.at<9 and o.price<=cap for o in orders))
        self.assertEqual(choose(self.c,self.e,[prior]*20,'fourVolume')[0],'below')
        self.assertEqual(choose(self.c,self.e,[prior]*20,'gap')[0],'noNewsProxy')
        self.assertEqual(choose(self.c,self.e,[d]*20,'priorHigh')[0],'gap')
        self.assertTrue(choose(self.c,self.e,[prior]*20,'orbRvol')[1]==())
