import io,csv,unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import clean
from ...data import SEG
from ..test_orders import stub,candle
from ..ledger import simulate,original
from .execution import plan
from .hold_trials import tables
from .break_data import (load,attach,restored,ZERO,OTHER,SHARES,REFERENCE,NAME,STALE)
from .break_lot import Guard
from .interruption import alterations


class Interruption(unittest.TestCase):
    def panel(self):
        db=stub(38,1)
        db.stops=np.full(db.n,.08)
        db.x[:,44]=np.log1p(4e9)
        s=tables(plan(db,[[0]]+[[] for _ in range(37)],'regular'))['B']
        aux=np.tile([1,100,10000,0,1,1],(len(db.tape),1)),{db.lut[2,0]:ZERO}
        db.lut[3:5,0]=0
        db.tape[db.lut[5:,0],SEG]=2
        candle(db,5,9100,9400,9000,9250)
        return db,s,aux

    def book(self,db,s,aux,mode='strict',cut=.30):
        g=Guard(s,aux,mode,cut)
        r=simulate(db,[replace(s,on_fill=g.create)],(0,36))
        return r,g.summary()

    def test_locked(self):
        d,s,a=self.panel()
        r,m=self.book(d,s,a,'locked')
        self.assertEqual(m['n'],1)
        self.assertEqual(m['days'],34)
        self.assertEqual(m['reserved'],1)
        self.assertEqual(r.trades[0].end,36)
        self.assertAlmostEqual(r.trades[0].proceeds,7000*r.trades[0].qty)
        x,m=self.book(d,s,a,'locked',1.)
        self.assertEqual(x.trades[0].proceeds,0.)

    def test_next_open(self):
        d,s,a=self.panel()
        r,m=self.book(d,s,a)
        self.assertEqual(m['sold'],1)
        self.assertEqual(m['seen'],1)
        self.assertEqual(r.trades[0].end,6)
        candle(d,6,9900,9900,9900,9900)
        self.assertEqual(self.book(d,s,a)[0].trades[0].end,7)
        d.tape[d.lut[7],SEG]=3
        self.assertEqual(self.book(d,s,a)[1]['another'],1)
        self.assertEqual(self.book(d,s,a)[1]['sold'],0)

    def test_resumption(self):
        d,s,a=self.panel()
        self.assertEqual(restored(d,a,0,3,5),1.)
        a[1][d.lut[2,0]]=OTHER
        self.assertEqual(restored(d,a,0,3,5),0.)
        self.assertEqual(restored(d,a,0,3,5,True),1.)
        a[0][d.lut[5,0],NAME]=10
        self.assertEqual(restored(d,a,0,3,5,True),0.)
        d,s,a=self.panel()
        a[0][d.lut[5,0],SHARES]=200
        self.assertEqual(restored(d,a,0,3,5),0.)
        a[0][d.lut[5,0],REFERENCE]=5000
        candle(d,5,5000,5020,4950,5010)
        self.assertEqual(restored(d,a,0,3,5),2.)

    def test_marker(self):
        def frame(day,payload,arr):
            return (day,{(0,b'000001'):arr}),{}
        with TemporaryDirectory() as path:
            root=Path(path)
            f=attach(frame,root)
            for day,ok in [('20261210',True),('20261211',None),('20261214',True)]:
                q=io.StringIO()
                w=csv.writer(q)
                w.writerow(clean.COLUMNS)
                w.writerow([day,'KOSPI','000001','name',100,105,95,100,0,0,0,1000,
                           'OK' if ok else 'NO_VOLUME','COMMON',100,'RESUME'])
                f(day,q.getvalue().encode(),ok)
            arr,missing=load(SimpleNamespace(root=root,tape=np.zeros(3)))
            self.assertEqual(missing,{1:ZERO})
            self.assertEqual(arr[2,STALE],1)

    def test_interaction(self):
        q=alterations(10,7,6,2)
        self.assertAlmostEqual(q['loss'],-4.5)
        self.assertAlmostEqual(q['ordinary'],-3.5)
        self.assertAlmostEqual(q['interaction'],-1.)
