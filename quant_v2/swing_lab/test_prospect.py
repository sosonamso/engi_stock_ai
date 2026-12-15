import datetime as dt
import copy
import json
import unittest
import collect
import b_tracking
from .prospect import clockcheck,origin,tickets,persist,VERSION,PREFIX,NAMES


class Store:
    def __init__(self,day,entry):
        self.assets = {}
        record = dict(date=day,entry=entry,timely=True,allow=True,
                      stocks=[dict(code=str(j))for j in range(10)])
        self.docs = {b_tracking.PREFIX+day:{'track.json':json.dumps(
            dict(version=b_tracking.VERSION,source='test',days=[record],generated='test')).encode()}}
    def read(self,name,key):
        return self.docs.get(name,{})
    def write(self,name,key,data):
        assert not self.read(name,key) and name.startswith(PREFIX)
        self.docs[name]=data


class ProspectTests(unittest.TestCase):
    def setUp(self):
        self.day = '20261215'
        self.entry = '20261216'
        self.now = dt.datetime(2026,12,16,8,1,tzinfo=collect.KST)
        self.store = Store(self.day,self.entry)
        self.top = [str(j) for j in range(10)]
        self.p = {k: [.60]+[.42]*9 for k in ('mlp','cnn','lstm','gru')}

    def test_no_live_signal_if_market_closed_to_new_entries(self):
        x = tickets([],[],[],[],True,{}, {},[])
        self.assertEqual(set(x),set(NAMES))
        self.assertFalse(any(x.values()))
        self.p['cnn'] = [.599]*10
        rows = tickets(self.top,self.top[:8],self.top[:5],self.top[:6],
                       True,self.p,self.p,list(range(10)))
        self.assertEqual(rows['lstm60'],['0'])
        self.assertEqual(rows['lstmEV'],list(reversed(self.top[5:])))
        self.assertFalse(rows['cnn'])
        self.assertEqual(rows['lstm'],self.top[:8])
        self.assertEqual(rows['both'],self.top[:8])

    def test_reject_late_and_wrong_day(self):
        clockcheck(self.day,self.entry,self.now)
        for now in (self.now.replace(hour=9,minute=0),self.now-dt.timedelta(days=1)):
            with self.assertRaises(ValueError):
                clockcheck(self.day,self.entry,now)
        with self.assertRaises(ValueError):
            clockcheck(self.day,'20261217',self.now)

    def test_no_overwrite_or_changed_ranking(self):
        anchor = origin(self.store,'',self.day,self.now)
        rows = tickets(self.top,self.top[:8],self.top[:5],self.top[:6],
                       False,self.p,self.p,list(range(10)))
        record = dict(version=VERSION,origin=anchor,featureHash='abc',signals=rows)
        status,mark = persist(self.store,'',record,self.now)
        self.assertEqual(status,'SEALED')
        same = persist(self.store,'',record,self.now+dt.timedelta(minutes=5))
        self.assertEqual(same,('PRESERVED',mark))
        for field in ['B','lstm5']:
            changed = copy.deepcopy(record)
            changed['signals'][field].reverse()
            with self.assertRaises(ValueError):
                persist(self.store,'',changed,self.now)
        self.assertEqual(len(self.store.docs),2)
