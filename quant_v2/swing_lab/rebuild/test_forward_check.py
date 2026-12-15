import datetime as dt
import unittest
import json
import numpy as np

import collect
import b_tracking
from .forward_check import sessions,is_joint,assemble,accounts,read_private,saved,PREVIOUS,START,COUNT


def panel():
    days=[PREVIOUS]+sessions()
    bars={}
    codes=[f'{i:06d}' for i in range(10)]
    keys=[(0,c.encode()) for c in codes]
    for key in keys:bars[key]=(1,100.,100.,105.,95.,100.)
    def make(n,slow=4):
        x=np.zeros((10,50))
        x[:n,20]=1
        x[:slow,21]=1
        x[:,32]=.035
        x[:,44]=np.log1p(4e9)
        return x
    xs=[make(4) for _ in days]
    xs[1]=make(5)
    xs[2]=make(5)
    xs[4]=make(6,5)
    frames=[(day,bars,keys,x,None) for day,x in zip(days,xs)]
    stocks=[dict(market='KOSPI',code=c,stop=.07,close=100) for c in codes]
    records=[dict(date=d,entry=days[t+2],total=10,above=int((x[:,20]>0).sum()),
                  timely=True,allow=bool((x[:,20]>0).sum()>=5),stocks=stocks)
              for t,(d,_,_,x,_) in enumerate(frames[1:COUNT+1])]
    return frames,records


class TestForwardCheck(unittest.TestCase):
    def test_calendar_and_no_prestart_access(self):
        s=sessions()
        self.assertEqual((s[0],s[1],len(s)),(START,'20261217',140))
        state,report=read_private(None,None,dt.datetime(2026,12,16,5,20,tzinfo=collect.KST))
        self.assertIsNone(report)
        self.assertEqual((state['received'],state['status']),(0,'PENDING'))

    def test_one_shared_observation(self):
        fs,rec=panel()
        db,plans=assemble(fs,rec)
        self.assertEqual([i for i,x in enumerate(plans['B']) if x],[0,1,3])
        self.assertEqual([i for i,x in enumerate(plans['jointB']) if x],[0])
        self.assertEqual(plans['B'][0],plans['jointB'][0])
        self.assertTrue(is_joint(fs[0][3],fs[1][3]))
        x=accounts(fs,rec)
        self.assertEqual(x['B']['strict']['n'],10)
        self.assertEqual(x['jointB']['strict'],x['B']['strict'])
        self.assertLess(x['jointB']['strict']['total'],0)
        with self.assertRaises(ValueError):accounts(fs[:-1],rec)
        bad=rec.copy()
        bad[3]=None
        with self.assertRaises(ValueError):accounts(fs,bad)
        rec[-1]['allow']=True
        with self.assertRaises(ValueError):accounts(fs,rec)

    def test_late_absent_changed_or_duplicate_proof(self):
        day=START
        code=b_tracking.PREFIX+day+'-12345-'+'4'*64+'.es1'
        rec=panel()[1][0]
        class Stub:
            assets={code:1}
            time='2026-12-17T08:24:01+09:00'
            def request(self,path):
                return dict(state='uploaded',name=code,updated_at=self.time)
            def read(self,name,key):
                doc=dict(source='ref',days=[rec],version=b_tracking.VERSION,
                         generated='2026-12-17T08:24:00+09:00')
                return {'track.json':json.dumps(doc)}
        now=dt.datetime(2026,12,17,17,tzinfo=collect.KST)
        store=Stub()
        self.assertEqual(saved(store,'',day,'ref',now),rec)
        with self.assertRaises(ValueError):saved(store,'',day,'altered',now)
        store.time='2026-12-17T09:00:00+09:00'
        self.assertIsNone(saved(store,'',day,'ref',now))
        store.assets[code.replace('12345','12346')]=2
        with self.assertRaises(ValueError):saved(store,'',day,'ref',now)
        store.assets={}
        self.assertIsNone(saved(store,'',day,'ref',now))

    def test_full_read_only_calendar_and_missing(self):
        from unittest.mock import patch
        from . import forward_check as mod
        frames,records=panel()
        days=sessions()
        parts={mod.b.fs.PREFIX+d:[d] for d in days}
        journal=dict(zip(days[:COUNT],records))
        now=dt.datetime(2027,7,20,18,tzinfo=collect.KST)
        def known(store,key,day,source,now):
            return journal[day]
        rows=[(r,None) for r in frames]
        with patch.object(mod.b.panel,'baseline',return_value=[]),patch.object(mod.b.fs,'partitions',
                return_value=({},None,parts,parts,parts)),patch.object(mod,'saved',side_effect=known),patch.object(
                mod.b,'latest_frames',return_value=(rows,None,None)) as read:
            status,data=read_private(None,None,now)
            self.assertEqual((status['status'],status['valid']),('QUALITY_REVIEW',120))
            self.assertEqual(data['jointB']['signals'],1)
            journal[days[3]]=None
            self.assertEqual(read_private(None,None,now)[0]['status'],'INCOMPLETE')
            journal[days[3]]=records[3]
            parts.pop(mod.b.fs.PREFIX+days[-1])
            self.assertEqual(read_private(None,None,now)[0]['status'],'PENDING')
            self.assertEqual(read.call_count,1)
