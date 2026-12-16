"""Synthetic intraday supply and daily-only checks. No credentials or network."""
import datetime as dt
import gzip
import io
import json
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from ..test_orders import stub
from . import nu_inputs as data,nu_tape as tape,nu_daily as daily
from .venues import normal


def mock():
    d=stub(60,15)
    cut=dt.date(2026,12,16)
    today=[cut-dt.timedelta(days=j)for j in range(100)]
    d.dates=[v.strftime('%Y%m%d')for v in today if v.weekday()<5][:60][::-1]
    d.allowed=np.ones(60,dtype=bool)
    d.x[:,44]=np.log1p(3.e9)
    d.x[:,32]=np.tile(np.arange(15)*.002+.01,60)
    d.sl=lambda t:slice(t*15,(t+1)*15)
    d.design=lambda t:np.column_stack([-np.arange(15),np.arange(15)])
    symbols=['%06d'%i for i in range(15)]
    v=[dict(symbols=symbols,date=day,allow=True,closes=10,timely=True,offset=list(range(10)),
            entry=d.dates[t+1]if t<59 else data.DAY,close=[10000]*15)for t,day in enumerate(d.dates)]
    return d,data.map_rows(d,v,np.eye(2))


def corpus(root,bad=None):
    d,m=mock()
    n=data.write(d,m,root,['%06d'%i for i in range(30,110)])
    assert n==95
    for s in range(15):
        market={}
        rows=[]
        for day in d.dates[-24:]:
            amount=100+s*100
            q=[[1,10000,10200,9900,10100,amount],[2,10100,10150,10000,10050,amount],
               [6,10050,10100,10000,10000,500],[390,10000,10000,10000,10000,30]]
            market[day]=[10000,10200,9900,10000,2*amount+530+int((s,day)==bad)]
            rows.extend([[day,*x]for x in q])
        with gzip.open(root/('series%d.gz'%s),'wt')as f:json.dump(rows,f)
        with gzip.open(root/('history%d.gz'%s),'wt')as f:json.dump({'regular':market},f)
    with redirect_stdout(io.StringIO())as f:bank=tape.collect(root)
    return bank,[json.loads(r.split(' ',2)[2])for r in f.getvalue().splitlines()]


class TestNuTape(unittest.TestCase):
    def test_phase(self):
        now=dt.datetime(2026,12,16,23,59,tzinfo=dt.timezone.utc)
        data.phase(now,False)
        with self.assertRaises(ValueError):data.phase(now+dt.timedelta(minutes=1),False)
        with self.assertRaises(ValueError):data.phase(now,True)
        data.phase(now+dt.timedelta(hours=7),True)
    def test_mapping(self):
        d,m=mock()
        t=data.ticket_book(m[-1])
        for k in data.NAMES:
            self.assertAlmostEqual(sum(a[-1]for a in t['books'][k]),.9)
        self.assertEqual(t['books']['NU'][0][-1],.05)
        self.assertEqual(t['books']['B'][0][-1],.10)
        m[-1]['timely']=False
        with self.assertRaises(ValueError):data.ticket_book(m[-1])
        with TemporaryDirectory()as tmp:
            with self.assertRaises(ValueError):data.write(d,m,Path(tmp),[])
    def test_pairing(self):
        with TemporaryDirectory()as tmp:
            bank,(bars,b,nu)=corpus(Path(tmp),(0,data.LAST))
        self.assertEqual(bars['observed']-bars['exact'],1)
        self.assertEqual((b['unverified'],nu['unverified']),(1,0))
        self.assertEqual((b['complete'],nu['complete']),(12,13))
        self.assertEqual((len(bank['B']),len(bank['NU'])),(120,120))
        self.assertEqual(sum(r.common for r in bank['B']),60)
        with redirect_stdout(io.StringIO())as f:tape.examine(bank,[100])
        logged=[(z.split()[1],json.loads(z.split(' ',2)[2]))for z in f.getvalue().splitlines()]
        diff=[z for u,z in logged if u=='rsNuPair'and z['mode']=='start'and z['cap']=='base']
        self.assertEqual(diff[0]['days'],12)
        self.assertGreater(diff[0]['diff'],0.)
        for u,z in logged:
            if u=='rsNuVolume':
                self.assertLessEqual(z['paid'],z['placed']+.000001)
                self.assertEqual(z['full'],z['originalFull']+z['cutFull'])
                self.assertEqual(z['fills'],z['full']+z['partial'])
        self.assertNotIn('000012"',f.getvalue())
    def test_window(self):
        with TemporaryDirectory()as tmp:
            bank,rows=corpus(Path(tmp))
        self.assertEqual(rows[1]['paired'],130)
        v=bank['B'][0]
        start=dict(tape.model(v,'start',100))
        br=dict(tape.model(v,'breakout',100))
        self.assertEqual(start['base']['received'],10)
        self.assertEqual(br['base']['received'],30) # only minutes 1 through 5
        self.assertEqual(start['median']['after'],10)
        self.assertEqual(br['q25']['after'],30)
        self.assertEqual(br['median']['cutFull'],1)
        for u in (br,start):
            self.assertLessEqual(u['flat']['desired'],1000)
            self.assertLessEqual(u['flat']['received'],u['base']['received'])
            self.assertLess(u['flat']['after'],u['base']['after'])
        h=replace(v,history=(None,)+v.history[1:])
        y=dict(tape.model(h,'start',100))['median']
        self.assertEqual((y['reduced'],y['fallback']),(0,1))
        self.assertEqual(list(v.later),[1,3,5,10])
        self.assertEqual(list(bank['B'][-1].later),[1])
        with self.assertRaises(ValueError):
            list(tape.model(replace(v,history=v.history[:-1]+(v.case.d,)),'start',100))
    def test_later(self):
        d,m=mock()
        a=d.tape[d.lut[:,0]]
        a[52:55]=0
        self.assertEqual(tape.later(a,50)[3],(7000.,True))
        self.assertEqual(tape.later(a,50)[10],(7000.,True))
    def test_close_suppressed(self):
        d,m=mock()
        t=data.ticket_book(m[-1])
        market={'%06d'%i:[0,1,10000,10200,9900,10000,1,1]for i in range(15)}
        x=list(daily.assess(t,market))
        self.assertEqual(len(x),32)
        self.assertEqual(set(q['digest']for q in x),{data.digest(t)})
        self.assertTrue(all('mark'in v and 0<v['used']<=100 for v in x))
        market['000009'][3]=10050
        self.assertTrue(all('mark'not in v for v in daily.assess(t,market)if v['entry']=='touch'))
        market['000009'][-1]=2
        self.assertTrue(all(v['verified']==9 and 'mark'not in v for v in daily.assess(t,market)))
    def test_skip_zero(self):
        d=normal('20261216',[[1,10800,10800,10700,10700,100],[390,10700,10700,10700,10700,300]])
        v=tape.Signal(0,.1,1.e9,tape.Case(1,10000,0,d),False,(None,)*10,{1:(10700,False)})
        for key in tape.MODES:
            for k,y in tape.model(v,key,100):
                self.assertFalse(y['fills'] or y['possible'] or y['fallback'])
                self.assertNotIn('win',tape.marks([y]*12,1))
    def test_volume_rounding(self):
        d=normal('20261216',[[1,10,10,10,10,19],[2,10,10,10,10,19],[390,10,10,10,10,10000]])
        self.assertEqual(list(tape.estimate([d]*10,0,5,.05)),[0,0])
        self.assertEqual(list(tape.estimate([d]*10,379,60,.05)),[0,0])
        self.assertIsNone(tape.estimate([d]*9,0,5,.05))
        with self.assertRaises(ValueError):tape.estimate([d]*10,-1,5,.05)
