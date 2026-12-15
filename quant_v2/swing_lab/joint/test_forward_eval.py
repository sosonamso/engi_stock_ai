import copy
import datetime as dt
import json
import unittest
from unittest.mock import patch

import b_tracking
import collect
import four
import four_review
import forward
from test_four import Store, sample, forecasts
from ..rebuild.test_forward_check import panel
from . import forward_eval as f


def demo():
    store = Store()
    codes, atr, sig, _ = sample()
    now = dt.datetime(2026,12,16,8,59,59,tzinfo=collect.KST)
    locked = four.lock(sig,forecasts(),atr,now)
    source = dict(version=forward.VERSION,next=sig)
    a = dict(version=four.VERSION,source=four.source(sig),next=locked)
    track = dict(sig,stocks=sig['primary'])
    b = dict(days=[track],source='test',version=b_tracking.VERSION,
             generated=now.replace(hour=7).isoformat())
    store.write(b_tracking.PREFIX+f.DEMO,'',{'track.json':json.dumps(b)})
    store.write(forward.PREFIX+f.DEMO,'',{'book.json':json.dumps(source)})
    store.write(four.PREFIX+f.DEMO,'',{'book.json':json.dumps(a)})
    return store,now


def example():
    prices, marks = panel()
    frames = prices[1:1+len(f.dates())]
    records = []
    for sign in marks[:f.COUNT]:
        t = sign['date']
        sites = [dict(s,rank=i+1) for i,s in enumerate(sign['stocks'])]
        sig = dict(sign,primary=sites,stamp=t+'190000')
        pred = dict(forecasts(),lstm=[.65]*10)
        if t[:4]=='2027':
            pred.update(cutoff='20261230', model='b'*64)
        when = dt.datetime.strptime(t,'%Y%m%d').replace(hour=22,tzinfo=collect.KST)
        locked = four.lock(sig,pred,[.035]*10,when)
        records.append((sign,locked))
    return frames,records


class TestRecord(unittest.TestCase):
    def test_timing_and_hash(self):
        raw,now = demo()
        s = four_review.Reader(raw)
        self.assertIsNotNone(f.receipt(s,'',f.DEMO,'test',now))
        with self.assertRaises(ValueError):
            f.receipt(s,'',f.DEMO,'wrong',now)
        doc = raw.files[four.PREFIX+f.DEMO]
        changed = json.loads(doc['book.json'])
        changed['next']['plans']['edge'].reverse()
        doc['book.json'] = json.dumps(changed)
        with self.assertRaises(ValueError):
            f.receipt(s,'',f.DEMO,'test',now)
        del raw.assets[next(n for n in raw.assets if n.startswith(four.PREFIX))]
        self.assertIsNone(f.receipt(s,'',f.DEMO,'test',now))

    def test_cutoff(self):
        raw,now = demo()
        def late(path):
            meta = raw.request(path)
            if meta['name'].startswith(four.PREFIX):
                meta['updated_at'] = '2026-12-16T09:00:00+09:00'
            return meta
        s = four_review.Reader(raw)
        with patch.object(s, 'request', side_effect=late):
            self.assertIsNone(f.receipt(s,'',f.DEMO,'test',now+dt.timedelta(hours=1)))
        with self.assertRaises(ValueError):
            f.receipt(s,'',f.DEMO,'test',now-dt.timedelta(seconds=1))

    def test_no_in_sample_outcome(self):
        raw,now = demo()
        result,outcome = f.read_private(four_review.Reader(raw),'',now)
        self.assertEqual((result['status'],result['due'],outcome),('PENDING',0,None))
        self.assertNotIn(f.DEMO,f.dates())
        self.assertEqual(len(f.dates()),f.COUNT+20)
        self.assertEqual(f.dates()[1],'20261217')

    def test_strict_and_basic(self):
        frames,recs = example()
        reports = f.evaluate(frames,recs)
        for tag in ('std','strict'):
            self.assertEqual(reports['B'][tag]['n'],10)
            self.assertEqual(reports['joint'][tag]['n'],3)
            self.assertEqual(reports['equalB'][tag]['n'],3)
            self.assertLess(reports['joint'][tag]['total'],0.)
        bad = copy.deepcopy(recs)
        bad[1][1]['model'] = 'c'*64
        with self.assertRaises(ValueError):
            f.evaluate(frames,bad)
        with self.assertRaises(ValueError):
            f.evaluate(frames[:-1],recs)
        recs[0][1]['atr'][3] += .001
        with self.assertRaises(ValueError):
            f.build(frames,recs)

    def test_all_or_none(self):
        frames,recs = example()
        cal = f.dates()
        docs = dict(zip(cal[:f.COUNT],recs))
        parts = {f.b.fs.PREFIX+x:x for x in cal}
        now = dt.datetime(2027,6,14,19,tzinfo=collect.KST)
        with patch.object(f.b.panel,'baseline',return_value=[]),patch.object(f.b.fs,'partitions',
                return_value=({},None,parts,parts,parts)),patch.object(f,'receipt',
                side_effect=lambda _,k,d,origin,n:docs[d]),patch.object(f.b,'latest_frames',
                return_value=([(row,{}) for row in frames],None,None)) as prices:
            state,v = f.read_private(None,None,now)
            self.assertEqual((state['status'],state['valid']),('QUALITY_REVIEW',100))
            self.assertEqual(v['B']['signals'],3)
            parts.pop(f.b.fs.PREFIX+cal[-1])
            pending = f.read_private(None,None,now)
            self.assertEqual((pending[0]['status'],pending[1]),('PENDING',None))
            docs[cal[2]] = None
            lost = f.read_private(None,None,now)
            self.assertEqual((lost[0]['status'],lost[1]),('INCOMPLETE',None))
            self.assertEqual(prices.call_count,1)
