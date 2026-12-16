import unittest
import json
import numpy as np
from .test_orders import stub,candle
from .orders import execute,Bid
from .minute_audit import Day,session,parse,rvol,place,liquidate,summary


def make(day='20261209'):
    a=np.ones(381)
    return Day(day,np.r_[np.arange(380),390],a*10000,a*10010,a*9980,a*10000,a*1000)


class TimeTest(unittest.TestCase):
    def test_bad_input(self):
        r=dict(localDateTime='20261208090000',lowPrice=1000,highPrice=1010,
               openPrice=1000,currentPrice=1010,accumulatedTradingVolume=5)
        with self.assertRaises(ValueError):parse(json.dumps([r,r]))
        self.assertEqual(parse(json.dumps([r]))[0].volume,5)
        r['localDateTime']='20261208153200'
        self.assertEqual(parse(json.dumps([r]))[0].volume,0)
    def test_false_stop(self):
        d=make()
        d.l[10]=9500
        d.h[20]=10200
        x=session([make(),d],1,'plus1',0)
        self.assertTrue(x['falseStop'] and x['pre'])
        self.assertEqual(x['reason'],'time')
        self.assertGreater(x['minute'],x['daily'])
        d.l[30]=9500
        y=session([make(),d],1,'plus1',0)
        self.assertFalse(y['falseStop'])
        self.assertEqual(y['reason'],'stop')
    def test_intrabar(self):
        d=make()
        d.h[10]=11100
        d.l[10]=9600
        x=session([make(),d],1,'plus1',0)
        self.assertTrue(x['unsure'] and x['same'])
        self.assertGreater(x['positivePath'],x['minute'])
    def test_volume_clock(self):
        d=make()
        d.h[10]=10200
        z=session([make(),d],1,'plus1',0)
        d.v[11:]*=30
        a=session([make(),d],1,'plus1',0)
        self.assertEqual(z['before'],a['before'])
        self.assertFalse(z['eventual'])
        self.assertTrue(a['eventual'])
        self.assertEqual(a['minute'],z['minute'])
    def test_rvol(self):
        d=make()
        earlier=[make() for _ in range(3)]
        d.v[:5]*=2
        d.v[5:]*=20
        self.assertIsNone(rvol(earlier,2,4))
        self.assertEqual(rvol(earlier+[d],3,4),2)
        d.h[4]=10200
        d.h[5]=10100
        self.assertEqual(session(earlier+[d],3,'orbRvol',0)['state'],'unreached')
    def test_next_open(self):
        d=make()
        d.h[10]=10200
        d.c[10]=10150
        self.assertEqual(session([make(),d],1,'plus1',0,mode='late')['state'],'fell')
        d.o[11]=10150
        d.h[11]=10200
        self.assertEqual(session([make(),d],1,'plus1',0,mode='late')['wait'],11)
    def test_proof(self):
        d=stub()
        candle(d,1,10000,10100,9600,9800)
        self.assertFalse(execute(d,[0],Bid('plus1')).fill[0])
        y=execute(d,[0],Bid('plus1',proof='touch'))
        self.assertTrue(y.fill[0])
        x=execute(d,[0],Bid('plus1',proof='fullCap'))
        self.assertEqual(x.raw[0],x.cap[0])
        self.assertLess(y.raw[0],x.raw[0])
