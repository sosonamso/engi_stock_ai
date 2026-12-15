import contextlib
import datetime as dt
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import clean
import collect
import export_clean
import master
import panel
import posting
from test_archive import Memory, Sim

KEY = 'fixture-only'
LAST = '20261211'
TODAY = '20261214'
GROUPS = {'2026Q4':[LAST]}


def now(date,hm):
    return dt.datetime.strptime(date+hm,'%Y%m%d%H%M').replace(tzinfo=collect.KST)


def single(day, value=1000, change=0, shares=1000, volume=3000000, code='005930'):
    return dict(BAS_DD=day, ISU_CD=code, ISU_NM='SAMPLE', TDD_OPNPRC=value,TDD_HGPRC=value,
                TDD_LWPRC=value,TDD_CLSPRC=value,CMPPREVDD_PRC=change,
                FLUC_RT=round(100*change/(value-change),2), LIST_SHRS=shares,
                ACC_TRDVOL=volume,ACC_TRDVAL=volume*value)


def push(state,day,**kwargs):
    return clean.advance(state,day,{'KOSPI':[single(day,**kwargs)],'KOSDAQ':[single(day,code='000660')]})[2]


class BlankMeta:
    calls=0
    def __init__(self):
        self.disabled=set()

    def snapshot(self,d,rows):
        return {}


class DailyFeed(Sim):
    def __init__(self, empty=False,short=False):
        self.empty,self.short = empty,short
        self.n=0

    def get(self,d,m):
        if m=='KOSDAQ' and (self.empty or self.short):
            self.n += 1
            rows=[] if self.empty else [single(d,code=f'{i:06d}') for i in range(100)]
            return json.dumps({'OutBlock_1':rows}).encode()
        return super().get(d,m)


class PanelTests(unittest.TestCase):
    def test_weekend_seoul_and_holiday(self):
        self.assertEqual(posting.target(now(TODAY,'0812')),LAST)
        self.assertEqual(posting.target(now(TODAY,'1759')),LAST)
        self.assertEqual(posting.target(now(TODAY,'1817')),TODAY)
        self.assertEqual(posting.target(now('20261213','1950')),LAST)
        self.assertEqual(posting.target(now('20261228','0812')),'20261224')
        self.assertEqual(posting.target(now('20270104','0812')),'20261230')
        self.assertEqual(posting.sessions_after('20261230','20270104'),['20270104'])
        self.assertEqual(posting.target(now('20270720','0812')),'20270716')
        self.assertFalse(posting.overdue(LAST,now(TODAY,'0814')))
        self.assertTrue(posting.overdue(LAST,now(TODAY,'0815')))
        self.assertTrue(posting.overdue(LAST,now(TODAY,'1017')))
        self.assertEqual(posting.target(now(TODAY,'0812').astimezone(dt.timezone.utc)),LAST)

    def test_classes(self):
        for code,name,kind in [('000010','메리츠금융지주','COMMON_EST'),('000010','대우','COMMON_EST'),
                               ('005935','삼성전자우','PREFERRED_EST'),('123450','OO기업인수목적','SPAC'),
                               ('0123A0','OO스팩1호','SPAC'),('0155B0','신한알파리츠','REIT'),
                               ('012340','맥쿼리인프라','FUND'),('00001A','기타','OTHER_EST')]:
            self.assertEqual(clean.classify(code,name),kind)
        self.assertEqual(clean.classify('123450','X','',('우선주','주권')),'PREFERRED')
        self.assertEqual(clean.classify('0123B0','X','',('보통주','주권')),'COMMON')
        mapping={'KOSPI/005930':('SAMPLE','보통주','주권')}
        self.assertIn('KOSPI/005930',master.match(mapping,{'KOSPI':[single(LAST)]}))
        bad=single(TODAY);bad['ISU_NM']='CHANGED'
        self.assertFalse(master.match(mapping,{'KOSPI':[bad]}))
        self.assertFalse(mapping)

    def test_basis_break_and_reentry(self):
        state=clean.make_state(); push(state,LAST)
        k='KOSPI/005930'
        self.assertEqual(push(state,TODAY,value=101,change=1,shares=10000)['SPLIT_LIKE'],1)
        self.assertEqual(state['active'][k]['factor'],10)
        self.assertEqual(push(state,'20261215',value=1010,shares=1000)['MERGE_LIKE'],1)
        self.assertEqual(state['active'][k]['factor'],1)
        stats=push(state,'20261216',value=800)
        self.assertEqual(stats['BASIS_CHANGE'],1)
        self.assertEqual(state['active'][k]['streak'],1)
        self.assertEqual(push(state,'20261217',volume=0)['NO_VOLUME'],1)
        self.assertEqual(state['active'][k]['streak'],0)
        self.assertEqual(push(state,'20261218',value=80,shares=10000)['GAP_SPLIT_LIKE'],1)
        self.assertEqual(state['active'][k]['streak'],1)
        stats=push(state,'20261221',code='999990')
        self.assertEqual(stats['ABSENT_REVIEW'],1)
        self.assertEqual(push(state,'20261222')['RETURN'],1)
        self.assertEqual(state['active'][k]['streak'],1)
        bad=single('20261223'); bad['TDD_HGPRC']=1
        _,_,counts=clean.advance(state,'20261223',{'KOSPI':[bad],'KOSDAQ':[single('20261223')]})
        self.assertEqual(counts['CHECK'],1)
        self.assertEqual(state['active'][k]['streak'],0)

    def test_eligibility_and_no_future_data(self):
        state=clean.make_state()
        days=[d for d in posting.sessions_after('20240101','20251231')]
        for d in days[:251]:
            self.assertEqual(push(state,d,volume=2000000)['eligible'],0)
        self.assertEqual(push(state,days[251],volume=2000000)['eligible'],2)
        self.assertEqual(push(state,days[252],volume=1)['eligible'],1)
        self.assertEqual(push(state,days[253],volume=0)['eligible'],1)
        self.assertEqual(state['active']['KOSPI/005930']['amounts'],[])
        with self.assertRaises(ValueError):
            push(state,days[253])
        self.assertEqual(clean.reference_price({'CMPPREVDD_PRC':10,'FLUC_RT':-1},1010),None)
        self.assertEqual(clean.link(100,1000,2000,100,101),('NORMAL',1.0))

    def test_sealed_recovery_late_pair_and_replay(self):
        store=Memory(); sim=Sim()
        store.write('2026Q4',KEY,{LAST+'_'+m+'.json':sim.get(LAST,m) for m in collect.MARKETS})
        original = dict(store.data)
        def run(feed, day=TODAY, hm='1817'):
            return panel.run(store,KEY,feed,BlankMeta(),now(day,hm),groups=GROUPS,validate=False)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(run(DailyFeed(),hm='0812'),'CURRENT')
            self.assertEqual(run(DailyFeed(empty=True)),'WAITING')
            self.assertEqual(run(DailyFeed(short=True)),'WAITING')
            self.assertEqual(run(DailyFeed(empty=True),'20261215','1017'),'OVERDUE')
            self.assertEqual(len(store.assets),2)
            feed=DailyFeed()
            self.assertEqual(run(feed,'20261215','0842'),'UPDATED')
            self.assertEqual(feed.n,2)
            self.assertEqual(run(feed,'20261215','0842'),'CURRENT')
            self.assertEqual(feed.n,2)
            self.assertEqual(len(store.assets),3)
            self.assertEqual(original[1],store.data[1])
            self.assertFalse(any(b'SAMPLE' in b for b in store.data.values()))
            with tempfile.TemporaryDirectory() as tmp:
                dbfile=Path(tmp)/'panel.sqlite'
                result=export_clean.restore(store,KEY,dbfile,groups=GROUPS,validate=False)
                self.assertEqual(result['rows'],1280)
                with self.assertRaises(FileExistsError):
                    export_clean.restore(store,KEY,dbfile,groups=GROUPS,validate=False)
                db=sqlite3.connect(dbfile)
                self.assertEqual(db.execute('SELECT count(*) FROM sessions').fetchone()[0],2)
                self.assertEqual(db.execute('SELECT count(*) FROM panel WHERE quality="OK"').fetchone()[0],1280)
                db.close()
            self.assertEqual(run(feed,'20261217','1817'),'UPDATED')
            self.assertEqual(feed.n,8)
            self.assertEqual(len(store.assets),6)
            name=panel.catalog(store)['daily1_20261215']
            del store.assets[name]
            with self.assertRaises(ValueError):
                run(feed,'20261217','1817')
        self.assertNotIn(KEY,output.getvalue())
        self.assertNotIn('SAMPLE',output.getvalue())

    def test_metadata_denied_no_retries(self):
        with patch('master.http.client.HTTPSConnection') as conn, patch('master.time.sleep'):
            response=conn.return_value.getresponse.return_value
            response.status=403
            access=master.Metadata('fixture')
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(access.get(LAST,'KOSPI'),{})
            self.assertEqual(access.get(TODAY,'KOSPI'),{})
            self.assertEqual(access.calls,1)


if __name__=='__main__':
    unittest.main()
