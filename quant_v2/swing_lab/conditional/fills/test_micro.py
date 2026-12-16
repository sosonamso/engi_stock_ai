from dataclasses import replace
import unittest
import numpy as np
from ..minute_audit import Day
from .micro import event,tape,settle,BASE,Window,order_size


def session(bars):
    return Day('20261215',*np.array(bars+[(390,10150,10150,10150,10150,200)]).T)


class Paper(unittest.TestCase):
    def setUp(self):
        self.d=session([(0,10080,10110,9980,10000,2000),(1,9900,10020,9840,10010,110),
                        (2,10060,10400,10020,10230,510),(3,10320,10400,10250,10320,440),
                        (6,10200,10300,9600,9800,65000)])
        self.e=event(self.d,10100,10250)

    def test_delayed(self):
        e=self.e
        self.assertEqual((e.trigger,e.close_confirm,e.first,e.proof),(0,2,0,10120))
        _,pieces=tape(self.d,e)
        p=settle(pieces,40)
        self.assertEqual((p.qty,p.first,p.last,p.share),(30,1,2,.75))
        self.assertEqual(p.spent,5*9910+25*10080)
        self.assertEqual(settle(pieces,3).price,9910)
        self.assertEqual(tape(self.d,e,replace(BASE,guard='band'))[0],'lost')
        self.assertEqual(tape(self.d,e,replace(BASE,reaction=3,duration=1))[0],'runaway')
        self.assertEqual(settle(tape(self.d,e,replace(BASE,duration=6))[1],40).last,6)
        self.assertEqual(settle(tape(self.d,e,replace(BASE,volume=0))[1],1000).qty,1000)
        self.assertEqual(settle(tape(self.d,e,replace(BASE,recheck=True))[1],10).first,6)

    def test_gap_and_retreat(self):
        d=session([(0,10400,10500,9700,10110,2000),(1,9900,10000,9900,9940,150)])
        self.assertEqual(event(d,10100,10250).state,'gap')
        self.assertFalse(tape(d,event(d,10100,10250))[1])
        d=session([(0,10000,10100,9700,10100,1000),(1,10400,10500,10200,10280,400)])
        e=event(d,10100,10250)
        self.assertEqual(settle(tape(d,e)[1],30).price,10250)
        self.assertEqual(tape(d,e,replace(BASE,guard='ceiling'))[0],'jump')

    def test_clock(self):
        d=session([(0,10000,10000,9900,9950,1000),(379,10110,10200,10010,10200,1000)])
        e=event(d,10100,10250)
        self.assertEqual(tape(d,e)[0],'late')
        d=session([(0,10000,10000,10000,10000,200)])
        e=event(d,10100,10250)
        self.assertEqual(e.state,'auction')
        self.assertTrue(e.touch)
        self.assertFalse(tape(d,e)[1])
        with self.assertRaises(ValueError):Window(reaction=0)
        self.assertFalse(order_size(10250,10250))
        self.assertFalse(settle((),0).price)

    def test_precommit(self):
        f=event(self.d,10100,10250)
        a=settle(tape(self.d,f)[1],50)
        self.d.v[-1]=100000
        self.d.c[-1]=self.d.o[-1]=self.d.l[-1]=self.d.h[-1]=13000
        b=settle(tape(self.d,event(self.d,10100,10250))[1],50)
        self.assertEqual(a,b)
        self.assertLessEqual(a.spent,a.qty*f.cap)
