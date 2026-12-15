import copy
import datetime as dt
import hashlib
import json
import unittest
from unittest.mock import patch
import numpy as np
import collect
import b_tracking
from .frozen_review import horizon,run_once,read_private,VERSION,SEEDS,PREFIX,tickets,b
from .test_prospect import Store


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.days = horizon('20261215')
        keys = [(0,f'{i}'.encode('ascii')) for i in range(10)]
        top = [str(i) for i in range(10)]
        p = {k:[.60]+[.44]*9 for k in ['mlp','cnn','lstm','gru']}
        sub = {k:p[k] for k in ('lstm','gru')}
        ev = np.arange(10).tolist()
        self.x = np.zeros((10,50))
        self.x[:,20] = 1.
        self.x[:,32] = .05
        code = hashlib.sha256(self.x.tobytes()).hexdigest()
        self.record = dict(origin=dict(date=self.days[0],top=top,allow=True),
                           signals=tickets(top,top[:8],top[:5],top[:6],True,p,sub,ev),
                           version=VERSION,featureHash=code,market=p,subset=sub,ev=ev,
                           breadth=[1.,0.],spread=True,seeds=list(SEEDS),stops={k:.10 for k in top})
        self.frames = [(day,{k:(1,100.,101.,116.,98.,10000.) for k in keys},
                        keys,self.x,None) for day in self.days]

    def test_full_horizon_or_no_reporting(self):
        for i in (1,2,19,20):
            self.assertIsNone(run_once(self.record,self.frames[:i]))
        self.assertEqual(self.days[-1],'20270115')
        y = run_once(self.record,self.frames)
        self.assertEqual(len(y),22)
        self.assertEqual(y['B']['target'],10)
        self.assertEqual(y['Bhalf15']['time'],10)
        self.assertGreater(y['B']['total'],y['B13']['total'])
        self.assertGreater(y['B13']['total'],y['B10']['total'])
        self.assertGreater(y['B10']['total'],y['Bhalf15']['total'])
        self.assertEqual(y['lstm']['n'],8)
        self.assertEqual(y['lstm60']['n'],1)
        self.assertEqual(y['lstm5']['n'],5)
        self.assertGreater(y['recent5']['total'],y['recent5cap']['total']*1.99)

    def test_edits_and_gaps(self):
        with self.assertRaises(ValueError):
            run_once(self.record,self.frames[:2]+self.frames[3:])
        for field in ['B','safe','lstm','recent5cap','lstmEV']:
            other=json.loads(b.encode(self.record))
            other['signals'][field].reverse()
            with self.assertRaises(ValueError):
                run_once(other,self.frames)
        self.x[8,25]=9
        with self.assertRaises(ValueError):
            run_once(self.record,self.frames)

    def test_wait_is_not_a_win(self):
        self.x[:,20]=-1.
        self.record.update(featureHash=hashlib.sha256(self.x.tobytes()).hexdigest(),
                           breadth=[0.,0.],spread=False,market={},subset={},ev=[])
        self.record['origin']['allow']=False
        with self.assertRaises(ValueError):
            run_once(self.record,self.frames)
        self.record['signals']=tickets([],[],[],[],False,{}, {}, [])
        for m in run_once(self.record,self.frames).values():
            self.assertEqual((m['n'],m['total'],m['win']),(0,0.,None))

    def test_authenticated_source_and_timestamp(self):
        day,entry=self.days[:2]
        store=Store(day,entry)
        part=b.fs.PREFIX+day
        digest=hashlib.sha256(b.encode(['A','B'])).hexdigest()
        track=json.loads(store.docs[b_tracking.PREFIX+day]['track.json'])
        track['source']=digest
        store.docs[b_tracking.PREFIX+day]['track.json']=b.encode(track)
        now=dt.datetime(2026,12,16,2,28,tzinfo=collect.KST)
        self.record['origin'].update(source=digest,generated='test',entry=entry)
        self.record['generated']=now.isoformat()
        store.docs[PREFIX+day]={'shadow.json':b.encode(self.record)}
        stamp=int(now.timestamp()*1.e9)
        store.assets={PREFIX+day+'-'+str(stamp)+'-'+'a'*64+'.es1':2}
        with patch.object(b.panel,'baseline',return_value={}),patch.object(b.fs,'partitions',
                return_value=({},None,{part:[]},{part:'A'},{part:'B'})),patch.object(b,'latest_frames',
                return_value=([(self.frames[0],{})],[],{})):
            self.assertEqual(read_private(store,'',now,day),(None,0))
            record=copy.deepcopy(self.record)
            record['generated']=now.replace(hour=1).isoformat()
            store.docs[PREFIX+day]={'shadow.json':b.encode(record)}
            with self.assertRaises(ValueError):
                read_private(store,'',now,day)
