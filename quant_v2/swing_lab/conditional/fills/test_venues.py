import contextlib
from dataclasses import replace
from datetime import date,timedelta
import io
import gzip
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from .recent import database
from .replay import run
from .venues import normal,quality
from .validation import dated
from nh_minute_sample import pages,unique


class History(unittest.TestCase):
    def test_pagination(self):
        class Reader:
            n=0
            def get(self,code,interval,count,end,cursor):
                self.n+=1
                return [dict(bsop_date='20261216',bsop_time='090100',
                        stck_oprc=100,stck_prpr=110,stck_hgpr=110,stck_lwpr=99,vol=200)],'same'
        rows=list(pages(Reader(),'001000',1,2000,'20261030',18))
        self.assertEqual(len(rows),2)
        q,rep,bad=unique(rows)
        self.assertEqual((len(q),rep,bad),(1,1,0))
        self.assertFalse(unique([q,[replace(q[0],v=1)]])[0])

    def test_market_clock(self):
        bars=[[1,10000,10200,9800,10100,4000],[2,10110,10220,9800,10000,10000],
              [390,10240,10240,10240,10240,2000]]
        d=normal('20261208',bars)
        self.assertEqual(d.at.tolist(),[0,1,390])
        self.assertTrue(quality(d,[10000,10240,9800,10240,16000])['strict'])
        self.assertTrue(quality(d,[10000,10240,9800,10240,20000])['verified'])
        self.assertFalse(quality(d,[10000,10240,9800,10240,20000])['strict'])
        self.assertIsNone(normal('20261208',bars+[bars[0]]))
        moved=[[at+60,*vals] for at,*vals in bars]
        self.assertEqual(normal('20261119',moved).at.tolist(),[0,1,390])
        self.assertIsNone(normal('20261208',[[392,*bars[-1][1:]]]))

    def test_whole_job(self):
        with tempfile.TemporaryDirectory() as base:
            root=Path(base)/'nh-regular-minute-check'
            root.mkdir()
            n,m=25,10
            dates=[(date(2026,11,1)+timedelta(days=j)).strftime('%Y%m%d') for j in range(n)]
            v=[1.,10000.,10000.,10600.,9750.,10000.,34000.,0.,10000.,10600.,9750.,10000.,34000.]
            daily=np.tile(np.array(v),(n,m,1))
            top=np.tile(np.arange(m),(n,1))
            terms=np.tile(np.array([.03,np.log1p(4.e9)]),(n,m,1))
            np.savez(root/'session.npz',daily=daily,days=dates,top=top,terms=terms,
                    allowed=np.ones(n,bool),timely=np.zeros(n,bool),public=np.arange(m))
            db=database(root/'session.npz')
            self.assertEqual(len(db.top),n)
            for s in range(m):
                bars=[]
                for d in dates:
                    bars.extend([[d,1,10000,10500,9750,10110,22000],
                                 [d,2,10120,10600,10100,10200,10000],
                                 [d,390,10000,10000,10000,10000,2000]])
                with gzip.open(root/('series%d.gz'%s),'wt') as f:json.dump(bars,f)
            with patch.dict(os.environ,{'RUNNER_TEMP':base}),contextlib.redirect_stdout(io.StringIO()) as out:
                run()
            lines=out.getvalue().splitlines()
            self.assertEqual(lines[-1],'LAB_COMPLETE nh_bars')
            data=[json.loads(line.split(' ',2)[2]) for line in lines if line.startswith('LABROW rsVenueBook ')]
            one=next(q for q in data if q['mode']=='main')
            self.assertGreaterEqual(one['partial'],10)
            self.assertEqual((one['n'],one['possible']),(20,240))
            active=next(json.loads(line.split(' ',2)[2]) for line in lines if line.startswith('LABROW rsSelection '))
            self.assertEqual(active['passed'],240)
            self.assertFalse(active['preopen'])
            self.assertFalse(any('series0.gz' in v for v in lines))

    def test_dates(self):
        q=dated([2.,1.,-1.,3.],['a','b','b','c'])
        self.assertEqual(q['positive'],2)
        self.assertEqual(q['noDay'],[2./3.,2.5])
